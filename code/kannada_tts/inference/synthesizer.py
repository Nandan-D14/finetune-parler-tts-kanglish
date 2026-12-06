"""Core Parler-TTS synthesizer used by CLI inference and showcase runners."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

from .audio import (
    apply_dynamic_projection,
    comfort_pause,
    compact_excess_silences,
    extract_voice_fingerprint,
    measure_internal_pauses,
)
from .text import (
    build_locked_caption,
    detect_dynamic_beat,
    load_local_token,
    normalize_kannada_pronunciation,
    parse_inline_dynamic_segments,
)


class InferenceSynthesizer:
    def __init__(
        self,
        model_id_or_path: str,
        speaker_name: str = "Karthik",
        temperature: float = 0.72,
        no_asr_check: bool = False,
    ):
        self.speaker_name = speaker_name
        self.temperature = temperature
        self.token = load_local_token()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )

        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            model_id_or_path,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
            token=self.token,
        ).to(self.device)
        self.model.eval()

        self.prompt_tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, token=self.token)
        desc_tokenizer_name = self.model.config.text_encoder._name_or_path
        self.description_tokenizer = AutoTokenizer.from_pretrained(desc_tokenizer_name, token=self.token)

        self.asr_verifier = None
        self.compute_cer_fn = None
        if not no_asr_check:
            from check_audio_asr import KannadaASRVerifier, compute_cer as _compute_cer

            self.asr_verifier = KannadaASRVerifier(device=self.device)
            self.compute_cer_fn = _compute_cer

    @property
    def sampling_rate(self) -> int:
        return int(self.model.config.sampling_rate)

    def style_for_speaker(self, style_key: str, spk_override: str | None = None) -> str:
        target_spk = spk_override or self.speaker_name
        return build_locked_caption(target_spk, style_key)

    def generate_turn_array(
        self,
        text_str: str,
        caption_str: str,
        seed_val: int,
        temp_override: float | None = None,
        ref_voice_fp: np.ndarray | None = None,
        mode_hint: str = "natural",
    ) -> tuple[np.ndarray, int, dict]:
        prompt_text = normalize_kannada_pronunciation(text_str)
        desc_ids = self.description_tokenizer(caption_str.strip(), return_tensors="pt").to(self.device)
        prompt_ids = self.prompt_tokenizer(prompt_text, return_tensors="pt").to(self.device)
        sr = self.sampling_rate
        temp_use = temp_override if temp_override is not None else self.temperature

        expected_min = max(1.1, len(prompt_text) * 0.048)
        expected_max = min(17.5, max(4.2, len(prompt_text) * 0.135))
        target_dur = max(1.6, len(prompt_text) * 0.078)
        best_wav = None
        best_score = 1e9
        best_diag = {"stalls": 0, "max_gap_s": 0.0, "voice_sim": 1.0, "fp": None, "cer": None, "asr_text": ""}

        max_tries = 6 if (ref_voice_fp is not None or self.asr_verifier is not None) else 3
        for retry in range(max_tries):
            torch.manual_seed(seed_val + retry * 97)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val + retry * 97)
            temp_try = max(0.66, temp_use - 0.02 * max(0, retry - 2))
            with torch.no_grad():
                generation = self.model.generate(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_ids.attention_mask,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_ids.attention_mask,
                    do_sample=True,
                    temperature=temp_try,
                    min_new_tokens=max(16, int(expected_min * 75)),
                    max_length=1650,
                )
            wav = generation.cpu().float().numpy().squeeze()
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            thr = max(0.007, float(np.max(np.abs(wav))) * 0.032)
            idx_nz = np.where(np.abs(wav) > thr)[0]
            if len(idx_nz) > 100:
                pad = int(0.045 * sr)
                s_i = max(0, int(idx_nz[0]) - pad)
                e_i = min(len(wav), int(idx_nz[-1]) + pad)
                wav = wav[s_i:e_i]
            wav = compact_excess_silences(wav, sr, max_keep_s=0.22, trigger_s=0.35)
            dur = len(wav) / float(sr)
            stalls, max_gap_s = measure_internal_pauses(wav, sr)
            fp = extract_voice_fingerprint(wav, sr)
            voice_sim = float(np.dot(ref_voice_fp, fp)) if (ref_voice_fp is not None and fp is not None) else 1.0

            cer_val = None
            asr_txt = ""
            cer_pen = 0.0
            if self.asr_verifier is not None and self.compute_cer_fn is not None:
                asr_txt = self.asr_verifier.transcribe_array(wav, sr)
                cer_val = self.compute_cer_fn(prompt_text, asr_txt)
                cer_pen = cer_val * 32.0

            voice_drift_pen = max(0.0, 1.0 - voice_sim) * 32.0
            stall_pen = stalls * 2.6 + max(0.0, max_gap_s - 0.30) * 4.5
            dur_pen = abs(dur - target_dur) * 0.55 + (6.0 if (dur < expected_min or dur > expected_max) else 0.0)
            total_pen = dur_pen + stall_pen + voice_drift_pen + cer_pen

            if total_pen < best_score:
                best_score = total_pen
                best_wav = wav
                best_diag = {
                    "stalls": stalls,
                    "max_gap_s": max_gap_s,
                    "voice_sim": round(voice_sim, 4),
                    "fp": fp,
                    "cer": cer_val,
                    "asr_text": asr_txt,
                    "retry_chosen": retry,
                }
            cer_ok = (cer_val is None) or (cer_val <= 0.14)
            if expected_min <= dur <= expected_max and stalls == 0 and voice_sim >= 0.958 and cer_ok:
                break

        wav = best_wav.copy()
        fade = min(int(0.03 * sr), len(wav) // 8)
        if fade > 0:
            edge = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
            wav[:fade] *= edge
            wav[-fade:] *= edge[::-1]
        wav = apply_dynamic_projection(wav, mode_hint)
        peak = float(np.max(np.abs(wav)))
        if peak > 0.95:
            wav = wav * (0.95 / peak)
        return wav.astype(np.float32), sr, best_diag

    def synth_one(self, text_str: str, caption_str: str, out_path: Path, seed_val: int):
        wav_arr, sr_out, diag = self.generate_turn_array(text_str, caption_str, seed_val)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav_arr, sr_out)
        dur = len(wav_arr) / float(sr_out)
        cer_str = (
            f" | CER={diag['cer']*100:.1f}% | ASR={diag['asr_text'][:55]}"
            if diag.get("cer") is not None
            else ""
        )
        print(f"Saved {out_path} ({dur:.2f}s @ {sr_out} Hz{cer_str})")

    def render_dynamic_sequence(
        self,
        turns: list[tuple[str, str]],
        out_file: Path,
        seed_base: int,
        invariant_speaker_mode: str | None = None,
    ) -> dict:
        chunks = []
        sr_out = self.sampling_rate
        speaker_fp_bank: dict[str, np.ndarray] = {}
        turn_metrics = []
        prev_spk = None

        for idx_t, (spk_label, raw_line_txt) in enumerate(turns, 1):
            sub_segs = parse_inline_dynamic_segments(raw_line_txt)
            if not sub_segs:
                continue
            for seg_j, (explicit_tag, line_txt, seg_pause) in enumerate(sub_segs):
                det_mode, auto_pause, beat_temp = detect_dynamic_beat(line_txt)
                if explicit_tag is not None:
                    mode_key = explicit_tag
                    pause_s = seg_pause
                elif invariant_speaker_mode is not None:
                    mode_key = invariant_speaker_mode
                    pause_s = auto_pause
                    beat_temp = 0.74
                else:
                    mode_key = det_mode
                    pause_s = auto_pause

                if prev_spk is not None and prev_spk != spk_label and seg_j == 0:
                    pause_s = max(pause_s, 0.28)

                cap_str = self.style_for_speaker(mode_key, spk_override=spk_label)
                ref_fp = speaker_fp_bank.get(spk_label)
                wav_seg, sr_out, diag = self.generate_turn_array(
                    line_txt,
                    cap_str,
                    seed_base + idx_t * 17 + seg_j * 5,
                    temp_override=beat_temp,
                    ref_voice_fp=ref_fp,
                    mode_hint=mode_key,
                )
                if diag["fp"] is not None:
                    if spk_label not in speaker_fp_bank:
                        speaker_fp_bank[spk_label] = diag["fp"]
                    elif mode_key in ("natural", "expressive_conversational"):
                        blended = 0.88 * speaker_fp_bank[spk_label] + 0.12 * diag["fp"]
                        speaker_fp_bank[spk_label] = blended / (float(np.linalg.norm(blended)) + 1e-8)

                dur_s = len(wav_seg) / float(sr_out)
                cer_disp = f" | CER={diag['cer']*100:4.1f}%" if diag.get("cer") is not None else ""
                print(
                    f"  [{spk_label} | {mode_key:8s} | dur={dur_s:.2f}s | stalls={diag['stalls']}"
                    f"{cer_disp} | voice_sim={diag['voice_sim']:.3f}] {line_txt[:42]}..."
                )
                turn_metrics.append({
                    "turn": idx_t,
                    "speaker": spk_label,
                    "mode": mode_key,
                    "duration_s": round(dur_s, 2),
                    "stalls": diag["stalls"],
                    "max_internal_gap_s": diag["max_gap_s"],
                    "voice_cosine_sim": diag["voice_sim"],
                    "asr_cer": diag.get("cer"),
                    "asr_text": diag.get("asr_text", ""),
                })
                chunks.append(wav_seg)
                if idx_t < len(turns) or seg_j < len(sub_segs) - 1:
                    chunks.append(comfort_pause(pause_s, sr_out, seed_base + idx_t + seg_j))
                prev_spk = spk_label

        arr = np.concatenate(chunks, axis=0)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_file), arr, sr_out)
        total_dur = round(len(arr) / float(sr_out), 2)
        print(f"Saved {out_file} ({total_dur:.1f}s @ {sr_out} Hz)\n")
        return {"file": str(out_file), "duration_s": total_dur, "turns": turn_metrics}

    def raw_generate(self, text_str: str, spk_name: str, seed_val: int) -> np.ndarray:
        caption = f"{spk_name} speaks clearly in a very close-sounding recording with no background noise."
        desc_ids = self.description_tokenizer(caption, return_tensors="pt").to(self.device)
        prompt_ids = self.prompt_tokenizer(text_str.strip(), return_tensors="pt").to(self.device)
        torch.manual_seed(seed_val)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_val)
        with torch.no_grad():
            generation = self.model.generate(
                input_ids=desc_ids.input_ids,
                attention_mask=desc_ids.attention_mask,
                prompt_input_ids=prompt_ids.input_ids,
                prompt_attention_mask=prompt_ids.attention_mask,
            )
        wav = generation.cpu().float().numpy().squeeze()
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        return wav.astype(np.float32)

    def render_raw_sequence(self, turns: list[tuple[str, str]], out_file: Path, seed_base: int):
        sr_out = self.sampling_rate
        chunks = []
        gap = np.zeros(int(0.25 * sr_out), dtype=np.float32)
        for idx_t, (spk_label, raw_line_txt) in enumerate(turns, 1):
            wav_seg = self.raw_generate(raw_line_txt, spk_label, seed_base + idx_t * 17)
            dur_s = len(wav_seg) / float(sr_out)
            print(f"  [RAW {spk_label} | turn {idx_t}/{len(turns)} | dur={dur_s:.2f}s] {raw_line_txt[:42]}...")
            chunks.append(wav_seg)
            if idx_t < len(turns):
                chunks.append(gap)
        arr = np.concatenate(chunks, axis=0)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_file), arr, sr_out)
        print(f"Saved {out_file} ({len(arr)/float(sr_out):.1f}s @ {sr_out} Hz)\n")
