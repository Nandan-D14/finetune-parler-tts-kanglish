"""Inference engine backing the FastAPI Kannada Parler-TTS V5 server."""

import asyncio
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

from check_audio_asr import KannadaASRVerifier, compute_cer
from kannada_tts.inference.audio import (
    apply_dynamic_projection,
    comfort_pause,
    compact_excess_silences,
    extract_voice_fingerprint,
    measure_internal_pauses,
)
from kannada_tts.inference.text import (
    build_locked_caption,
    detect_dynamic_beat,
    load_local_token,
    normalize_kannada_pronunciation,
    parse_inline_dynamic_segments,
)
from .schemas import AUDIO_OUT_DIR, VALID_SPEAKERS


class V5KannadaTTSEngine:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.token = load_local_token()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        print(f"[V5 TTS Engine] Loading Parler-TTS from {self.model_path} on {self.device} ({self.dtype})...")
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            str(self.model_path),
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
            token=self.token,
        ).to(self.device)
        self.model.eval()
        self.sr = int(self.model.config.sampling_rate)

        self.prompt_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), token=self.token)
        desc_tok_name = self.model.config.text_encoder._name_or_path
        self.description_tokenizer = AutoTokenizer.from_pretrained(desc_tok_name, token=self.token)

        print("[V5 TTS Engine] Loading Kannada Whisper ASR pronunciation verifier (vasista22/whisper-kannada-small)...")
        self.asr = KannadaASRVerifier(device=self.device)
        self.gpu_lock = asyncio.Lock()
        vram_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        print(f"[V5 TTS Engine] Ready! Sampling rate={self.sr} Hz | Active VRAM={vram_mb} MiB")

    def _generate_clause(
        self,
        raw_clause: str,
        speaker: str,
        mode_key: str,
        temperature: float,
        seed_val: int,
        asr_verify: bool,
        max_retries: int,
        ref_fp: np.ndarray | None,
    ) -> tuple[np.ndarray, dict]:
        prompt_text = normalize_kannada_pronunciation(raw_clause)
        caption = build_locked_caption(speaker, mode_key)
        desc_ids = self.description_tokenizer(caption.strip(), return_tensors="pt").to(self.device)
        prompt_ids = self.prompt_tokenizer(prompt_text, return_tensors="pt").to(self.device)

        expected_min = max(1.0, len(prompt_text) * 0.046)
        expected_max = min(17.5, max(4.2, len(prompt_text) * 0.14))
        target_dur = max(1.5, len(prompt_text) * 0.078)

        tries = max_retries if asr_verify else 1
        best_wav = None
        best_score = 1e9
        best_meta: dict = {}

        for retry in range(tries):
            cur_seed = int(seed_val + retry * 97)
            torch.manual_seed(cur_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cur_seed)
            temp_try = max(0.65, temperature - 0.02 * max(0, retry - 1))

            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_ids.attention_mask,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_ids.attention_mask,
                    do_sample=True,
                    temperature=temp_try,
                    min_new_tokens=max(14, int(expected_min * 72)),
                    max_length=1650,
                )
            wav = gen.cpu().float().numpy().squeeze()
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)

            thr = max(0.007, float(np.max(np.abs(wav))) * 0.032)
            idx_nz = np.where(np.abs(wav) > thr)[0]
            if len(idx_nz) > 100:
                pad = int(0.045 * self.sr)
                s_i = max(0, int(idx_nz[0]) - pad)
                e_i = min(len(wav), int(idx_nz[-1]) + pad)
                wav = wav[s_i:e_i]
            wav = compact_excess_silences(wav, self.sr, max_keep_s=0.22, trigger_s=0.34)

            dur = len(wav) / float(self.sr)
            stalls, max_gap_s = measure_internal_pauses(wav, self.sr)
            fp = extract_voice_fingerprint(wav, self.sr)
            voice_sim = float(np.dot(ref_fp, fp)) if (ref_fp is not None and fp is not None) else 1.0

            cer_val = None
            asr_txt = ""
            cer_pen = 0.0
            if asr_verify:
                asr_txt = self.asr.transcribe_array(wav, self.sr)
                cer_val = float(compute_cer(prompt_text, asr_txt))
                cer_pen = cer_val * 32.0

            voice_pen = max(0.0, 1.0 - voice_sim) * 30.0
            stall_pen = stalls * 2.5 + max(0.0, max_gap_s - 0.30) * 4.5
            dur_pen = abs(dur - target_dur) * 0.55 + (6.0 if (dur < expected_min or dur > expected_max) else 0.0)
            total_pen = dur_pen + stall_pen + voice_pen + cer_pen

            if total_pen < best_score:
                best_score = total_pen
                best_wav = wav
                best_meta = {
                    "speaker": speaker,
                    "mode": mode_key,
                    "raw_text": raw_clause,
                    "normalized_text": prompt_text,
                    "asr_transcript": asr_txt,
                    "cer": round(cer_val, 4) if cer_val is not None else None,
                    "accuracy_pct": round(max(0.0, (1.0 - cer_val) * 100.0), 1) if cer_val is not None else None,
                    "duration_s": round(dur, 2),
                    "stalls": int(stalls),
                    "max_gap_s": round(float(max_gap_s), 3),
                    "voice_sim": round(float(voice_sim), 4),
                    "seed_used": cur_seed,
                    "try_index": retry + 1,
                    "tries_run": retry + 1,
                    "_fp": fp,
                }
            else:
                best_meta["tries_run"] = retry + 1

            cer_ok = (cer_val is None) or (cer_val <= 0.13)
            min_vsim = 0.93 if mode_key in ("natural", "normal") else 0.85
            if expected_min <= dur <= expected_max and stalls == 0 and voice_sim >= min_vsim and cer_ok:
                break

        wav_out = best_wav.copy()
        fade = min(int(0.03 * self.sr), len(wav_out) // 8)
        if fade > 0:
            edge = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
            wav_out[:fade] *= edge
            wav_out[-fade:] *= edge[::-1]
        wav_out = apply_dynamic_projection(wav_out, mode_key)
        peak = float(np.max(np.abs(wav_out)))
        if peak > 0.95:
            wav_out = wav_out * (0.95 / peak)
        return wav_out.astype(np.float32), best_meta

    def synthesize_turns_sync(
        self,
        turns: list[tuple[str, str]],
        fixed_style: str,
        temperature: float,
        seed: int,
        asr_verify: bool,
        max_retries: int,
    ) -> dict:
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        fp_bank: dict[str, np.ndarray] = {}
        segments_report: list[dict] = []
        prev_spk = None

        for turn_i, (spk_raw, line_raw) in enumerate(turns, 1):
            spk = spk_raw if spk_raw in VALID_SPEAKERS else "Bhavana"
            sub_segs = parse_inline_dynamic_segments(line_raw)
            if not sub_segs:
                continue

            for seg_j, (explicit_tag, seg_txt, seg_pause) in enumerate(sub_segs):
                det_mode, auto_pause, beat_temp = detect_dynamic_beat(seg_txt)
                if explicit_tag is not None:
                    mode_use = explicit_tag
                    pause_s = seg_pause
                    temp_use = temperature
                elif fixed_style != "auto_dynamic":
                    mode_use = fixed_style
                    pause_s = auto_pause
                    temp_use = temperature
                else:
                    mode_use = det_mode
                    pause_s = auto_pause
                    temp_use = min(1.0, max(0.55, (temperature + beat_temp) * 0.5))

                if prev_spk is not None and prev_spk != spk and seg_j == 0:
                    pause_s = max(pause_s, 0.28)

                wav_seg, meta = self._generate_clause(
                    raw_clause=seg_txt,
                    speaker=spk,
                    mode_key=mode_use,
                    temperature=temp_use,
                    seed_val=seed + turn_i * 19 + seg_j * 7,
                    asr_verify=asr_verify,
                    max_retries=max_retries,
                    ref_fp=fp_bank.get(spk),
                )
                fp = meta.pop("_fp", None)
                if fp is not None:
                    if spk not in fp_bank:
                        fp_bank[spk] = fp
                    elif mode_use in ("natural", "normal"):
                        blended = 0.88 * fp_bank[spk] + 0.12 * fp
                        fp_bank[spk] = blended / (float(np.linalg.norm(blended)) + 1e-8)

                meta["turn"] = turn_i
                segments_report.append(meta)
                chunks.append(wav_seg)
                if turn_i < len(turns) or seg_j < len(sub_segs) - 1:
                    chunks.append(comfort_pause(pause_s, self.sr, seed + turn_i + seg_j))
                prev_spk = spk

        if not chunks:
            raise ValueError("No valid Kannada/Kanglish speech text found after parsing.")

        full_wav = np.concatenate(chunks, axis=0)
        fname = f"v5_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        out_path = AUDIO_OUT_DIR / fname
        sf.write(str(out_path), full_wav, self.sr)

        elapsed_s = round(time.perf_counter() - t0, 2)
        total_dur_s = round(len(full_wav) / float(self.sr), 2)
        cers = [s["cer"] for s in segments_report if s.get("cer") is not None]
        mean_cer = round(float(np.mean(cers)), 4) if cers else None
        mean_acc = round(max(0.0, (1.0 - mean_cer) * 100.0), 1) if mean_cer is not None else None

        return {
            "audio_url": f"/audio/{fname}",
            "file_path": str(out_path),
            "sampling_rate": self.sr,
            "duration_s": total_dur_s,
            "generation_time_s": elapsed_s,
            "mean_cer": mean_cer,
            "mean_accuracy_pct": mean_acc,
            "total_stalls": int(sum(s["stalls"] for s in segments_report)),
            "segments": segments_report,
        }
