"""V5 pipeline: Human-fluent multi-speaker dynamic DAC caching and LoRA fine-tuning."""

import gc
import io
import json
import math
import random
import re
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from parler_tts import ParlerTTSForConditionalGeneration
from peft import LoraConfig, get_peft_model
from scipy.signal import resample_poly
from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    AutoTokenizer,
    GenerationConfig,
    get_cosine_schedule_with_warmup,
)

from .config import (
    BASE_MODEL_ID,
    CACHE_DIR,
    DATASET_ID,
    EXTEMPORE_DATASET_ID,
    FINAL_MODEL_V5_DIR,
    MAX_DUR_SEC,
    MIN_DUR_SEC,
    SEED,
)
from .utils import (
    encode_and_delay_labels,
    free_gpu,
    log,
    maybe_kanglish_augment,
    pace_bucket,
    parse_cer_value,
    vram_report,
)
from .v4 import (
    V4_IV_SHARDS,
    V4_RASA_FEMALE_SHARDS,
    V4_RASA_MALE_SHARDS,
    build_v4_prosody_lora_model,
    has_hindi_bleed_words,
    waveform_max_internal_gap_sec,
)


V5_HUMAN_SPEAKERS = {
    "S4258703800390358": ("Nandini", "Female"),   # Bangalore Urban Graduate Female, CER=0.0032, SNR=57.8dB, pstd=46.0Hz
    "S4256696800330352": ("Bhavana", "Female"),   # Bangalore Urban Female, CER=0.0082, SNR=63.3dB, pstd=32.4Hz
    "S4259673400363343": ("Karthik", "Male"),     # Southern KA Urban Graduate Young Male, CER=0.0053, SNR=58.6dB
    "S4259355200305603": ("Darshan", "Male"),     # Southern KA Urban Post-Grad Storyteller Male, CER=0.0113, pstd=32.1Hz
}

V5_SPEAKER_SIGNATURES = {
    "Nandini": "Nandini, a lively young Bangalore woman with a bright warm natural female voice:",
    "Bhavana": "Bhavana, a calm articulate Bangalore woman with a gentle clear natural female voice:",
    "Karthik": "Karthik, a young urban Kannada man with a crisp warm natural male baritone voice:",
    "Darshan": "Darshan, an animated expressive Kannada man with an engaging resonant male voice:",
    "Suresh": "Suresh's clear Kannada male voice:",
    "Anu": "Anu's clear Kannada female voice:",
}

V5_MODE_CLAUSES = {
    "natural": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "expressive_conversational": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "fast": "at a slightly brisk, quickened lively conversational pace with sharp crisp word pronunciation",
    "energetic_storyteller": "at a slightly brisk, quickened lively storyteller pace with dynamic pitch and sharp crisp pronunciation",
    "slow": "at a slightly slower, unhurried, deliberate conversational pace with clear careful pronunciation",
    "casual_calm": "in a relaxed, calm, reassuring human conversational style with crisp pronunciation at an unhurried pace",
    "loud": "in a loud, raised, projected emphatic voice calling out clearly with strong energy and crisp pronunciation",
    "soft": "in a soft, gentle, quiet reassuring voice with clear pronunciation at a calm pace",
    "crisp_professional": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
}

V5_SLUR_RE = re.compile(r"(ವೆಕ್ತಿ|ತಷ್ಣ|ಯೋಳ್|ಸಂದರ್ಬ|ಪ್ರಾರಂಬ|ಸುಲ್ಬ|ಉಡುಕ್ತಾ)")

V5_EMOTION_CAPTIONS = {
    "HAPPY": "{sig} {spk} speaks in a bright, cheerful, and joyful happy tone full of warmth and lively animated pitch at an upbeat pace. Very clear close-sounding audio with no background noise.",
    "SAD": "{sig} {spk} speaks slowly in a soft, low-pitched, deeply sorrowful and heartbroken sad tone heavy with quiet emotion. Very clear close-sounding audio with no background noise.",
    "ANGER": "{sig} {spk} speaks in a sharp, firm, intense, and frustrated angry tone with strong emphasis and forceful delivery. Very clear close-sounding audio with no background noise.",
    "SURPRISE": "{sig} {spk} speaks in a highly animated, higher-pitched, astonished, and amazed surprised tone with wide pitch swings. Very clear close-sounding audio with no background noise.",
    "FEAR": "{sig} {spk} speaks in a tense, anxious, urgent, and fearful tone with worried emotional depth at a slightly hurried pace. Very clear close-sounding audio with no background noise.",
}

V5_HINDI_RE = re.compile(
    r"(ಮತ್ಲಬ್|ಅಚ್ಛಾ|ಭೈಯಾ|ಲೇಖಿನ್|ಯಾನಿ|ಅಸಲಿ|ಬಿಲ್ಕುಲ್|ಶಾಯದ್|ಜರೂರ್|ನಹೀಂ|(?<![\u0C80-\u0CFF])ಕ್ಯಾ(?=[\s,?.!]|$)|(?<![\u0C80-\u0CFF])ಅರೆ(?=[\s,?.!]|$))"
)


def build_v5_caption(spk_name: str, mode_or_emo: str) -> str:
    sig = V5_SPEAKER_SIGNATURES.get(spk_name, f"{spk_name}'s voice:")
    if mode_or_emo in V5_EMOTION_CAPTIONS:
        return V5_EMOTION_CAPTIONS[mode_or_emo].format(sig=sig, spk=spk_name)
    clause = V5_MODE_CLAUSES.get(mode_or_emo, V5_MODE_CLAUSES["expressive_conversational"])
    return (
        f"{sig} {spk_name} speaks natural Kannada smoothly {clause}. "
        f"Very clear close-sounding audio with no background noise."
    )


def compact_training_waveform(
    wav: np.ndarray,
    sr: int,
    max_keep_s: float = 0.18,
    trigger_s: float = 0.28,
    edge_pad_s: float = 0.065,
) -> tuple[np.ndarray, float, float]:
    hop = max(1, int(0.010 * sr))
    win = max(hop, int(0.025 * sr))
    if len(wav) < sr:
        return wav.astype(np.float32), 0.0, 0.15

    n_fr = max(1, (len(wav) - win) // hop + 1)
    rms = np.empty(n_fr, dtype=np.float32)
    for k in range(n_fr):
        seg = wav[k * hop : k * hop + win]
        rms[k] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    p88 = float(np.percentile(rms, 88))
    if p88 < 1e-5:
        return wav.astype(np.float32), 0.0, 0.0

    # Consonant-safe low threshold (0.038 * p88) so unvoiced stops/sibilants/ottaksharas are NEVER treated as silence
    thr = max(0.0035, p88 * 0.038)
    active_idx = np.where(rms >= thr)[0]
    if len(active_idx) < 8:
        return wav.astype(np.float32), 0.0, p88

    orig_len = len(wav)
    pad_samp = int(edge_pad_s * sr)
    s_samp = max(0, int(active_idx[0]) * hop - pad_samp)
    e_samp = min(len(wav), int(active_idx[-1] + 1) * hop + pad_samp)
    wav = wav[s_samp:e_samp].copy()

    n_fr2 = max(1, (len(wav) - win) // hop + 1)
    raw_sil = np.zeros(n_fr2, dtype=bool)
    for k in range(n_fr2):
        seg = wav[k * hop : k * hop + win]
        raw_sil[k] = float(np.sqrt(np.mean(seg * seg) + 1e-12)) < thr

    # Protect 45 ms (4 frames) before and after every active consonant/vowel frame
    guard_fr = 4
    sil = raw_sil.copy()
    act2 = np.where(~raw_sil)[0]
    for a_i in act2:
        lo_g = max(0, int(a_i) - guard_fr)
        hi_g = min(n_fr2, int(a_i) + guard_fr + 1)
        sil[lo_g:hi_g] = False

    trig_fr = int(round(trigger_s / 0.010))
    keep_half_samp = int(0.5 * max_keep_s * sr)
    xfade = max(32, int(0.018 * sr))

    out_parts = []
    write_cursor = 0
    i = 0
    while i < n_fr2:
        if sil[i]:
            j = i
            while j < n_fr2 and sil[j]:
                j += 1
            run_fr = j - i
            if i > 2 and j < n_fr2 - 2 and run_fr > trig_fr:
                gap_start = i * hop
                gap_end = min(len(wav), j * hop)
                left_end = min(len(wav), gap_start + keep_half_samp + xfade)
                right_start = max(left_end, gap_end - keep_half_samp - xfade)
                if right_start > left_end and (left_end - write_cursor) > xfade:
                    seg_a = wav[write_cursor:left_end].copy()
                    tail_a = seg_a[-xfade:].copy()
                    head_b = wav[right_start : right_start + xfade].copy()
                    if len(head_b) == xfade:
                        alpha = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, xfade, dtype=np.float32))
                        seg_a[-xfade:] = tail_a * (1.0 - alpha) + head_b * alpha
                        out_parts.append(seg_a)
                        write_cursor = right_start + xfade
            i = j
        else:
            i += 1

    if write_cursor < len(wav):
        out_parts.append(wav[write_cursor:])
    cleaned = np.concatenate(out_parts, axis=0).astype(np.float32) if out_parts else wav.astype(np.float32)

    fade = min(int(0.015 * sr), len(cleaned) // 10)
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
        cleaned[:fade] *= ramp
        cleaned[-fade:] *= ramp[::-1]

    trimmed_sec = max(0.0, (orig_len - len(cleaned)) / float(sr))
    return cleaned, trimmed_sec, p88


def classify_v5_dynamic_mode(gender: str, pstd: float, sr_val: float, p88_rms: float) -> str:
    hi_pstd = 46.0 if gender.lower() == "female" else 30.0
    if p88_rms >= 0.23 and pstd >= hi_pstd:
        return "loud"
    if sr_val >= 15.8:
        return "fast"
    if sr_val <= 11.9:
        return "slow"
    if p88_rms <= 0.115 and sr_val <= 13.4:
        return "soft"
    return "natural"


def prepare_v5_human_fluent_dac_dataset(token: str, meta: dict) -> dict:
    import difflib

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = CACHE_DIR / "dac_kn_v5_crisp_dynamic.pt"
    if cache_pt.exists():
        log(f"Loading precomputed V5 Crisp-Dynamic Human DAC dataset from {cache_pt}")
        return torch.load(cache_pt, weights_only=False)

    desc_tok = AutoTokenizer.from_pretrained(meta["desc_tokenizer_name"], token=token)
    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)

    log(f"Loading frozen DAC codec ({meta['codec_name']}) onto RTX 3050 for V5 Crisp-Dynamic extraction...")
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    dac = AutoModel.from_pretrained(meta["codec_name"], torch_dtype=torch.float32, token=token).to("cuda:0")
    dac.eval()
    target_sr = meta["sampling_rate"]

    def encode_compacted_wav(wav_bytes: bytes) -> tuple[torch.Tensor, float, float, float, float] | None:
        wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        cleaned, trimmed_s, p88_rms = compact_training_waveform(wav, sr, max_keep_s=0.18, trigger_s=0.28)
        post_gap = waveform_max_internal_gap_sec(cleaned, sr)
        if sr != target_sr:
            g = math.gcd(target_sr, sr)
            cleaned = resample_poly(cleaned, target_sr // g, sr // g).astype(np.float32)
        else:
            cleaned = cleaned.astype(np.float32)
        dur = len(cleaned) / float(target_sr)
        if dur < 1.8 or dur > 11.8:
            return None
        inp = fe(cleaned, sampling_rate=target_sr, return_tensors="pt")
        with torch.no_grad():
            enc_out = dac.encode(inp["input_values"].to("cuda:0"))
            codes = enc_out.audio_codes
            if codes.ndim == 4:
                codes = codes.squeeze(0)
        return (
            encode_and_delay_labels(codes, meta["bos_token_id"], meta["eos_token_id"], meta["num_codebooks"]),
            dur,
            trimmed_s,
            post_gap,
            p88_rms,
        )

    human_by_spk: dict[str, list[dict]] = {name: [] for name, _ in V5_HUMAN_SPEAKERS.values()}
    hindi_dropped = 0
    slur_or_cer_dropped = 0
    total_trimmed_sec = 0.0
    iv_cols = [
        "speaker_id", "gender", "scenario", "verbatim", "text",
        "duration", "snr", "c50", "utterance_pitch_std", "speaking_rate", "cer", "audio",
    ]

    for idx_s, sh in enumerate(V4_IV_SHARDS, 1):
        rel_name = f"Kannada/train-{sh:05d}-of-00061.parquet"
        local_p = hf_hub_download(
            repo_id=EXTEMPORE_DATASET_ID, filename=rel_name, repo_type="dataset", token=token
        )
        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=32, columns=iv_cols):
            d = batch.to_pydict()
            for i, sid in enumerate(d["speaker_id"]):
                if sid not in V5_HUMAN_SPEAKERS:
                    continue
                dur_m = float(d["duration"][i] or 0.0)
                if dur_m < 2.0 or dur_m > 12.5:
                    continue
                cer_v = parse_cer_value(d["cer"][i])
                snr_v = float(d["snr"][i] or 0.0)
                verb = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["verbatim"][i] or "").strip()))
                norm_t = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                if len(norm_t) < 5 and len(verb) < 5:
                    continue
                ortho_sim = difflib.SequenceMatcher(None, verb, norm_t).ratio() if (verb and norm_t) else 1.0
                # Strict pronunciation gate: drop CER > 0.015, low SNR, or consonant-dropping slurs
                if cer_v > 0.015 or snr_v < 46.0 or ortho_sim < 0.87 or V5_SLUR_RE.search(verb):
                    slur_or_cer_dropped += 1
                    continue
                primary_txt = norm_t if len(norm_t) >= 5 else verb
                if V5_HINDI_RE.search(primary_txt) or V5_HINDI_RE.search(verb) or has_hindi_bleed_words(primary_txt):
                    hindi_dropped += 1
                    continue

                spk_name, spk_gender = V5_HUMAN_SPEAKERS[sid]
                enc = encode_compacted_wav(d["audio"][i]["bytes"])
                if enc is None:
                    continue
                labels_t_cb, real_dur, trim_s, post_gap, p88_rms = enc
                total_trimmed_sec += trim_s
                pstd_v = float(d["utterance_pitch_std"][i] or 25.0)
                sr_v = float(d["speaking_rate"][i] or 13.8)
                dyn_mode = classify_v5_dynamic_mode(spk_gender, pstd_v, sr_v, p88_rms)
                colloq_alt = verb if (cer_v == 0.0 and verb != primary_txt and ortho_sim >= 0.91 and len(verb) >= 5) else None
                human_by_spk[spk_name].append({
                    "labels": labels_t_cb,
                    "duration": real_dur,
                    "text_exact": primary_txt,
                    "colloq_alt": colloq_alt,
                    "speaker": spk_name,
                    "mode": dyn_mode,
                    "post_gap_s": post_gap,
                })
            del d
        gc.collect()
        log(
            f"[V5 Crisp IV {idx_s:02d}/{len(V4_IV_SHARDS)}] Crisp human counts="
            f"{ {k: len(v) for k, v in human_by_spk.items()} } | slur_dropped={slur_or_cer_dropped} | hindi_dropped={hindi_dropped}"
        )

    rasa_keep_styles = {
        "PROPER NOUN": ("crisp_professional", 24),
        "CONV": ("natural", 22),
        "BOOK": ("slow", 12),
        "ALEXA": ("crisp_professional", 10),
        "HAPPY": ("HAPPY", 8),
        "SAD": ("SAD", 8),
        "ANGER": ("loud", 8),
        "SURPRISE": ("SURPRISE", 7),
        "FEAR": ("FEAR", 5),
    }

    def collect_v5_rasa_anchors(shard_rels: list[str], target_gender: str, spk_anchor: str) -> list[dict]:
        out_rows = []
        seen: dict[str, int] = {}
        target_total = sum(cap for _, cap in rasa_keep_styles.values())
        for rel_p in shard_rels:
            if len(out_rows) >= target_total:
                break
            local_p = hf_hub_download(repo_id=DATASET_ID, filename=rel_p, repo_type="dataset", token=token)
            pf = pq.ParquetFile(local_p)
            for batch in pf.iter_batches(batch_size=32, columns=["gender", "style", "duration", "text", "audio"]):
                d = batch.to_pydict()
                for i in range(len(d["gender"])):
                    if len(out_rows) >= target_total:
                        break
                    if str(d["gender"][i] or "").strip().lower() != target_gender.lower():
                        continue
                    sty = str(d["style"][i] or "").strip().upper()
                    if sty not in rasa_keep_styles:
                        continue
                    mapped_mode, max_cap = rasa_keep_styles[sty]
                    if seen.get(sty, 0) >= max_cap:
                        continue
                    dur_m = float(d["duration"][i] or 0.0)
                    if dur_m < 2.2 or dur_m > 11.2:
                        continue
                    txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                    if len(txt) < 6 or V5_HINDI_RE.search(txt):
                        continue
                    enc = encode_compacted_wav(d["audio"][i]["bytes"])
                    if enc is None:
                        continue
                    labels_t_cb, real_dur, _, post_gap, _ = enc
                    seen[sty] = seen.get(sty, 0) + 1
                    out_rows.append({
                        "labels": labels_t_cb,
                        "duration": real_dur,
                        "text_exact": txt,
                        "speaker": spk_anchor,
                        "mode": mapped_mode,
                        "post_gap_s": post_gap,
                    })
                del d
            gc.collect()
        log(f"[V5 Crisp Rasa {spk_anchor}] kept={len(out_rows)} (breakdown={seen})")
        return out_rows

    suresh_anchors = collect_v5_rasa_anchors(V4_RASA_MALE_SHARDS, "Male", "Suresh")
    anu_anchors = collect_v5_rasa_anchors(V4_RASA_FEMALE_SHARDS, "Female", "Anu")

    del dac, fe
    free_gpu()

    train_human = []
    eval_items = []
    kanglish_aug_count = 0
    dyn_mode_dist: dict[str, int] = {}

    for spk_name, rows in human_by_spk.items():
        random.Random(SEED).shuffle(rows)
        n_ev = max(4, min(6, len(rows) // 8))
        ev_part = rows[:n_ev]
        tr_part = rows[n_ev:]
        for c in ev_part:
            cap = build_v5_caption(spk_name, c["mode"])
            eval_items.append({
                "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
                "labels": c["labels"],
                "duration": c["duration"],
                "speaker": spk_name,
            })
        for c in tr_part:
            dyn_mode_dist[c["mode"]] = dyn_mode_dist.get(c["mode"], 0) + 1
            cap_mode = build_v5_caption(spk_name, c["mode"])
            rec = {
                "input_ids": torch.tensor(desc_tok(cap_mode).input_ids, dtype=torch.int32),
                "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
                "labels": c["labels"],
                "duration": c["duration"],
                "speaker": spk_name,
                "mode": c["mode"],
            }
            train_human.append(rec)

            # Also bind clean colloquial contraction spelling when CER==0 so both standard & spoken spellings articulate crisply
            if c.get("colloq_alt"):
                rec_col = dict(rec)
                rec_col["prompt_input_ids"] = torch.tensor(prompt_tok(c["colloq_alt"]).input_ids, dtype=torch.int32)
                train_human.append(rec_col)

            swapped = maybe_kanglish_augment(c["text_exact"])
            if swapped is not None:
                kg = dict(rec)
                kg["prompt_input_ids"] = torch.tensor(prompt_tok(swapped).input_ids, dtype=torch.int32)
                train_human.append(kg)
                kanglish_aug_count += 1

    studio_anchors = []
    for c in suresh_anchors + anu_anchors:
        cap = build_v5_caption(c["speaker"], c["mode"])
        studio_anchors.append({
            "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
            "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
            "labels": c["labels"],
            "duration": c["duration"],
            "speaker": c["speaker"],
            "mode": c["mode"],
        })

    all_human_flat = [x for rows in human_by_spk.values() for x in rows]
    max_post_gap = max((x["post_gap_s"] for x in all_human_flat), default=0.0)
    payload = {
        "train_human": train_human,
        "studio_anchors": studio_anchors,
        "eval_items": eval_items,
        "counts_by_speaker": {k: len(v) for k, v in human_by_spk.items()},
        "dynamic_mode_distribution": dyn_mode_dist,
        "studio_anchor_counts": {"Suresh": len(suresh_anchors), "Anu": len(anu_anchors)},
        "kanglish_aug_count": kanglish_aug_count,
        "hindi_dropped": hindi_dropped,
        "slur_or_cer_dropped": slur_or_cer_dropped,
        "trimmed_stall_seconds": round(total_trimmed_sec, 2),
        "max_post_compaction_gap_s": round(max_post_gap, 3),
        "human_clean_minutes": round(sum(x["duration"] for x in all_human_flat) / 60.0, 2),
    }
    torch.save(payload, cache_pt)
    log(
        f"Saved V5 Crisp-Dynamic dataset: train_human={len(train_human)} ({payload['counts_by_speaker']}), "
        f"modes={dyn_mode_dist}, studio_anchors={len(studio_anchors)}, eval={len(eval_items)}, "
        f"slur_dropped={slur_or_cer_dropped}"
    )
    return payload


def train_v5_human_fluent_and_save_merged(token: str, meta: dict, v5_data: dict):
    from peft import PeftModel

    torch.cuda.reset_peak_memory_stats(0)
    best_adapter_dir = CACHE_DIR / "best_lora_v5_human"
    has_existing_v5 = (best_adapter_dir / "adapter_config.json").exists()

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    model.audio_encoder = None
    free_gpu()
    model.text_encoder.requires_grad_(False)
    for p in model.parameters():
        p.requires_grad = False

    if has_existing_v5:
        log(f"[V5 In-Place Tune] Loading {best_adapter_dir} and restoring crisp Base phoneme heads (lm_heads & layers.22..23 -> frozen Base)...")
        model.decoder = PeftModel.from_pretrained(model.decoder, str(best_adapter_dir), is_trainable=True)
        restored_tensors = 0
        with torch.no_grad():
            for name, param in model.decoder.named_parameters():
                if "lora_" in name and ("lm_heads" in name or ".layers.22." in name or ".layers.23." in name):
                    if "lora_B" in name:
                        param.zero_()
                    param.requires_grad_(False)
                    restored_tensors += 1
        log(f"[V5 In-Place Tune] Restored & froze {restored_tensors} top phonetic LoRA tensors to 100% crisp Base articulation.")
    else:
        lora_cfg = LoraConfig(
            r=48,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            layers_to_transform=list(range(0, 22)),
            lora_dropout=0.05,
            bias="none",
        )
        model.decoder = get_peft_model(model.decoder, lora_cfg)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda:0")
    vram_report("v5_tune_start")

    eval_items = list(v5_data["eval_items"])
    prompt_tok_punct = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    punct_human = []
    for idx_h, item_h in enumerate(v5_data["train_human"]):
        punct_human.append(item_h)
        dec_txt = prompt_tok_punct.decode(item_h["prompt_input_ids"].tolist(), skip_special_tokens=True).strip()
        if dec_txt and dec_txt[-1] not in ".!?":
            end_mark = "?" if any(q in dec_txt for q in ("ಏನು", "ಎಷ್ಟು", "ಯಾವ", "ಹೇಗೆ", "ಇದ್ಯಾ", "ಇದೆಯಾ", "ಅಲ್ವಾ")) else "."
            rec_p = dict(item_h)
            rec_p["prompt_input_ids"] = torch.tensor(prompt_tok_punct(dec_txt + end_mark).input_ids, dtype=torch.int32)
            punct_human.append(rec_p)

    epoch_pool = punct_human + list(v5_data["studio_anchors"])

    grad_accum = 8
    start_ep = 1
    epochs = 1 if has_existing_v5 else 4
    total_steps = math.ceil(len(epoch_pool) / grad_accum) * epochs

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    init_lr = 6.0e-5 if has_existing_v5 else 2.0e-4
    optimizer = torch.optim.AdamW(trainable_params, lr=init_lr, betas=(0.9, 0.99), weight_decay=0.02)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(8, int(total_steps * 0.10)),
        num_training_steps=total_steps,
    )

    def eval_loss_fn():
        model.eval()
        losses = []
        with torch.no_grad():
            for rec in eval_items:
                inp_ids = rec["input_ids"].long().unsqueeze(0).to("cuda:0")
                attn = torch.ones_like(inp_ids)
                p_ids = rec["prompt_input_ids"].long().unsqueeze(0).to("cuda:0")
                p_attn = torch.ones_like(p_ids)
                labs = rec["labels"].long().unsqueeze(0).to("cuda:0")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        input_ids=inp_ids,
                        attention_mask=attn,
                        prompt_input_ids=p_ids,
                        prompt_attention_mask=p_attn,
                        labels=labs,
                        use_cache=False,
                    )
                losses.append(float(out.loss.detach().cpu()))
        model.train()
        return float(np.mean(losses))

    init_eval = eval_loss_fn()
    log(
        f"[V5 Crisp+Dynamic Polish] Initial Eval Loss (after lm_heads crisp restore): {init_eval:.4f} | "
        f"Epochs={epochs} | Epoch pool={len(epoch_pool)} | Steps={total_steps}"
    )

    best_eval = init_eval
    if has_existing_v5:
        model.decoder.save_pretrained(str(best_adapter_dir))
    history = [{"step": 0, "eval_loss": round(init_eval, 4)}]

    t_start = time.time()
    global_step = 0
    checked_grads = False
    optimizer.zero_grad(set_to_none=True)

    for ep in range(start_ep, epochs + 1):
        items = list(epoch_pool)
        random.Random(SEED + ep * 23).shuffle(items)
        running_loss = 0.0
        micro_count = 0

        for idx, rec in enumerate(items):
            inp_ids = rec["input_ids"].long().unsqueeze(0).to("cuda:0")
            attn = torch.ones_like(inp_ids)
            p_ids = rec["prompt_input_ids"].long().unsqueeze(0).to("cuda:0")
            p_attn = torch.ones_like(p_ids)
            labs = rec["labels"].long().unsqueeze(0).to("cuda:0")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    input_ids=inp_ids,
                    attention_mask=attn,
                    prompt_input_ids=p_ids,
                    prompt_attention_mask=p_attn,
                    labels=labs,
                    use_cache=False,
                )
                loss = out.loss / grad_accum

            loss.backward()
            if not checked_grads:
                nz = sum(1 for p in trainable_params if p.grad is not None and float(p.grad.abs().max()) > 0.0)
                log(f"[V5 Grad Check] {nz}/{len(trainable_params)} LoRA tensors received non-zero gradients on micro-step 1")
                if nz < len(trainable_params) // 2:
                    raise RuntimeError(f"Broken gradient flow in V5: {nz}/{len(trainable_params)}")
                checked_grads = True

            running_loss += float(out.loss.detach().cpu())
            micro_count += 1

            if micro_count == grad_accum or idx == len(items) - 1:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_loss = running_loss / micro_count
                running_loss = 0.0
                micro_count = 0

                if global_step % 25 == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = (time.time() - t_start) / 60.0
                    eta = (elapsed / global_step) * (total_steps - global_step)
                    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
                    log(
                        f"[V5 Ep {ep}/{epochs}] Step {global_step}/{total_steps} | "
                        f"train_loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"grad_norm={float(grad_norm):.3f} | peak_VRAM={peak_mb:.0f} MiB | ETA={eta:.1f}m"
                    )

        ep_eval = eval_loss_fn()
        log(f"=== End of V5 Epoch {ep}/{epochs}: eval_loss={ep_eval:.4f} (best={best_eval:.4f}) ===")
        history.append({"step": global_step, "epoch": ep, "eval_loss": round(ep_eval, 4)})
        if ep_eval <= best_eval + (0.015 if has_existing_v5 else 0.0):
            best_eval = min(best_eval, ep_eval)
            if best_adapter_dir.exists():
                shutil.rmtree(best_adapter_dir)
            model.decoder.save_pretrained(str(best_adapter_dir))
            log(f"Saved co-adapted V5 Crisp+Dynamic LoRA adapter (eval_loss={ep_eval:.4f}) to {best_adapter_dir}")

    train_minutes = (time.time() - t_start) / 60.0
    vram_report("v5_train_complete")
    del model, optimizer, scheduler
    free_gpu()

    log("Merging best V5 Fluent-Human LoRA adapter into standalone ParlerTTSForConditionalGeneration...")
    from peft import PeftModel

    full_model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    full_model.decoder = PeftModel.from_pretrained(full_model.decoder, str(best_adapter_dir)).merge_and_unload()

    if FINAL_MODEL_V5_DIR.exists():
        shutil.rmtree(FINAL_MODEL_V5_DIR)
    FINAL_MODEL_V5_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(FINAL_MODEL_V5_DIR))

    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    prompt_tok.save_pretrained(str(FINAL_MODEL_V5_DIR))
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    fe.save_pretrained(str(FINAL_MODEL_V5_DIR))
    gen_cfg = GenerationConfig.from_pretrained(BASE_MODEL_ID, token=token)
    gen_cfg.save_pretrained(str(FINAL_MODEL_V5_DIR))

    del full_model
    free_gpu()
    log(f"Standalone V5 Fluent-Human model saved to {FINAL_MODEL_V5_DIR}")
    return train_minutes, history
