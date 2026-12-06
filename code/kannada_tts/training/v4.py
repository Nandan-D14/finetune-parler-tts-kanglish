"""V4 pipeline: Strictly fluent prosody DAC caching and LoRA fine-tuning."""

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
    FINAL_MODEL_V4_DIR,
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
from .v3 import classify_v3_mode


V4_IV_SHARDS = [5, 7, 13, 42, 47, 48, 49, 51, 54, 58, 1, 10, 28, 35]
V4_RASA_FEMALE_SHARDS = ["Kannada/train-00004-of-00059.parquet", "Kannada/train-00005-of-00059.parquet"]
V4_RASA_MALE_SHARDS = [
    "Kannada/train-00030-of-00059.parquet",
    "Kannada/train-00031-of-00059.parquet",
    "Kannada/train-00032-of-00059.parquet",
    "Kannada/train-00033-of-00059.parquet",
]
V4_EXCLUDED_DISTRICTS = {"Bidar", "Kalaburagi", "Gulbarga", "Belagavi", "Belgaum"}
V4_HINDI_FILLERS = ("ಮತ್ಲಬ್", "ಅಚ್ಛಾ", "ಭೈಯಾ", "ಲೇಖಿನ್", "ಯಾನಿ", "ಅಸಲಿ", "ಅರೆ", "ನಹೀ", "ಕ್ಯಾ")
V4_MODE_CLAUSES = {
    "energetic_storyteller": "with lively, expressive intonation at a brisk conversational pace",
    "expressive_conversational": "with warm, natural everyday intonation at a moderate conversational pace",
    "casual_calm": "with gentle, reassuring warmth at a smooth moderate pace",
    "crisp_professional": "with clear, confident articulation at a steady moderate pace",
}


def build_v4_caption(subject_label: str, mode_key: str) -> str:
    clause = V4_MODE_CLAUSES.get(mode_key, V4_MODE_CLAUSES["expressive_conversational"])
    return (
        f"{subject_label}'s voice is clear, warm, and natural in a very close-sounding studio recording "
        f"with no background noise. {subject_label} speaks fluently {clause}."
    )


def waveform_max_internal_gap_sec(wav: np.ndarray, sr: int) -> float:
    hop = max(1, int(0.020 * sr))
    n_frames = len(wav) // hop
    if n_frames < 10:
        return 9.9
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    p75 = float(np.percentile(rms, 75))
    if p75 < 1e-5:
        return 9.9
    active = rms >= (0.095 * p75)
    idx = np.where(active)[0]
    if len(idx) < 5:
        return 9.9
    interior = active[int(idx[0]) : int(idx[-1]) + 1]
    max_sil = 0
    cur_sil = 0
    for is_act in interior:
        if not is_act:
            cur_sil += 1
        else:
            if cur_sil > max_sil:
                max_sil = cur_sil
            cur_sil = 0
    return round(max_sil * 0.020, 3)


def has_hindi_bleed_words(text: str) -> bool:
    for w in V4_HINDI_FILLERS:
        if re.search(rf"(?<![\u0C80-\u0CFF]){re.escape(w)}(?=[\s,?.!]|$)", text):
            return True
    return False


def prepare_v4_fluent_dac_dataset(token: str, meta: dict) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = CACHE_DIR / "dac_kn_v4_fluent_locked.pt"
    if cache_pt.exists():
        log(f"Loading precomputed V4 Strictly-Fluent DAC dataset from {cache_pt}")
        return torch.load(cache_pt, weights_only=False)

    desc_tok = AutoTokenizer.from_pretrained(meta["desc_tokenizer_name"], token=token)
    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)

    log(f"Loading frozen DAC codec ({meta['codec_name']}) onto RTX 3050 for V4 Strictly-Fluent extraction...")
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    dac = AutoModel.from_pretrained(meta["codec_name"], torch_dtype=torch.float32, token=token).to("cuda:0")
    dac.eval()
    target_sr = meta["sampling_rate"]

    def encode_fluent_wav(wav_bytes: bytes, max_allowed_gap: float = 0.18) -> tuple[torch.Tensor, float, float] | None:
        wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        gap_s = waveform_max_internal_gap_sec(wav, sr)
        if gap_s > max_allowed_gap:
            return None
        if sr != target_sr:
            g = math.gcd(target_sr, sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        else:
            wav = wav.astype(np.float32)
        dur = len(wav) / float(target_sr)
        if dur < 2.2 or dur > 11.2:
            return None
        inp = fe(wav, sampling_rate=target_sr, return_tensors="pt")
        with torch.no_grad():
            enc_out = dac.encode(inp["input_values"].to("cuda:0"))
            codes = enc_out.audio_codes
            if codes.ndim == 4:
                codes = codes.squeeze(0)
        return (
            encode_and_delay_labels(codes, meta["bos_token_id"], meta["eos_token_id"], meta["num_codebooks"]),
            dur,
            gap_s,
        )

    iv_male_raw, iv_female_raw = [], []
    iv_drop_stats = {"district_or_hindi": 0, "quality_or_cer": 0, "pause_gt_180ms": 0}
    iv_cols = [
        "gender", "district", "qualification", "verbatim", "text",
        "duration", "snr", "c50", "utterance_pitch_std", "speaking_rate", "cer", "audio",
    ]

    for idx_s, sh in enumerate(V4_IV_SHARDS, 1):
        rel_name = f"Kannada/train-{sh:05d}-of-00061.parquet"
        log(f"[V4 IV {idx_s}/{len(V4_IV_SHARDS)}] Scanning {rel_name} with <=180ms fluency gate...")
        local_p = None
        for att in range(5):
            try:
                local_p = hf_hub_download(
                    repo_id=EXTEMPORE_DATASET_ID, filename=rel_name, repo_type="dataset", token=token
                )
                break
            except Exception as exc:
                log(f"  Retry {att+1}/5 downloading {rel_name}: {exc}")
                time.sleep(3 * (att + 1))
        if local_p is None:
            raise RuntimeError(f"Failed downloading {rel_name}")

        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=24, columns=iv_cols):
            d = batch.to_pydict()
            for i in range(len(d["gender"])):
                dur_m = float(d["duration"][i] or 0.0)
                if dur_m < 2.2 or dur_m > 11.2:
                    continue
                dist = str(d["district"][i] or "").strip()
                qual = str(d["qualification"][i] or "").strip()
                verb = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["verbatim"][i] or "").strip()))
                norm_t = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                clean_txt = verb if len(verb) >= 6 else norm_t
                if dist in V4_EXCLUDED_DISTRICTS or has_hindi_bleed_words(clean_txt):
                    iv_drop_stats["district_or_hindi"] += 1
                    continue
                cer_v = parse_cer_value(d["cer"][i])
                snr_v = float(d["snr"][i] or 0.0)
                c50_v = float(d["c50"][i] or 0.0)
                cps = len(clean_txt) / max(dur_m, 0.1)
                if (
                    cer_v > 0.025
                    or snr_v < 45.0
                    or c50_v < 47.0
                    or qual == "No Schooling"
                    or cps < 10.5
                    or cps > 19.5
                ):
                    iv_drop_stats["quality_or_cer"] += 1
                    continue

                gender = str(d["gender"][i] or "Male").strip()
                if gender == "Male" and len(iv_male_raw) >= 175:
                    continue
                if gender == "Female" and len(iv_female_raw) >= 175:
                    continue

                enc = encode_fluent_wav(d["audio"][i]["bytes"], max_allowed_gap=0.18)
                if enc is None:
                    iv_drop_stats["pause_gt_180ms"] += 1
                    continue
                labels_t_cb, real_dur, gap_s = enc
                pstd_v = float(d["utterance_pitch_std"][i] or 20.0)
                sr_v = float(d["speaking_rate"][i] or 13.0)
                mode_key = classify_v3_mode(gender, pstd_v, sr_v)
                subj = "A female Kannada speaker" if gender == "Female" else "A male Kannada speaker"
                item = {
                    "labels": labels_t_cb,
                    "duration": real_dur,
                    "text_exact": clean_txt,
                    "subject": subj,
                    "mode": mode_key,
                    "max_gap_s": gap_s,
                }
                if gender == "Female":
                    iv_female_raw.append(item)
                else:
                    iv_male_raw.append(item)
            del d
        gc.collect()
        log(f"  Fluent IV kept -> Male={len(iv_male_raw)}, Female={len(iv_female_raw)} | dropped={iv_drop_stats}")
        if len(iv_male_raw) >= 170 and len(iv_female_raw) >= 170:
            break

    rasa_style_to_mode = {
        "HAPPY": "energetic_storyteller",
        "SURPRISE": "energetic_storyteller",
        "CONV": "expressive_conversational",
        "BOOK": "expressive_conversational",
        "ALEXA": "crisp_professional",
        "BB": "crisp_professional",
        "DIGI": "crisp_professional",
        "UMANG": "crisp_professional",
        "PROPER NOUN": "crisp_professional",
        "SAD": "casual_calm",
    }

    def collect_fluent_rasa(shard_rels: list[str], target_gender: str, spk_anchor: str, target_count: int) -> list[dict]:
        collected = []
        style_cap = {"PROPER NOUN": 38, "SAD": 20}
        style_seen: dict[str, int] = {}
        for rel_p in shard_rels:
            if len(collected) >= target_count:
                break
            log(f"[V4 Rasa {spk_anchor}] Scanning {rel_p} with <=180ms fluency gate...")
            local_p = hf_hub_download(repo_id=DATASET_ID, filename=rel_p, repo_type="dataset", token=token)
            pf = pq.ParquetFile(local_p)
            for batch in pf.iter_batches(batch_size=24, columns=["gender", "style", "duration", "text", "audio"]):
                d = batch.to_pydict()
                for i in range(len(d["gender"])):
                    if len(collected) >= target_count:
                        break
                    if str(d["gender"][i] or "").strip().lower() != target_gender.lower():
                        continue
                    sty = str(d["style"][i] or "").strip().upper()
                    if sty not in rasa_style_to_mode:
                        continue
                    if sty in style_cap and style_seen.get(sty, 0) >= style_cap[sty]:
                        continue
                    dur_m = float(d["duration"][i] or 0.0)
                    if dur_m < 2.2 or dur_m > 11.2:
                        continue
                    txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                    if len(txt) < 6 or has_hindi_bleed_words(txt):
                        continue
                    enc = encode_fluent_wav(d["audio"][i]["bytes"], max_allowed_gap=0.18)
                    if enc is None:
                        continue
                    labels_t_cb, real_dur, gap_s = enc
                    style_seen[sty] = style_seen.get(sty, 0) + 1
                    collected.append({
                        "labels": labels_t_cb,
                        "duration": real_dur,
                        "text_exact": txt,
                        "subject": spk_anchor,
                        "mode": rasa_style_to_mode[sty],
                        "max_gap_s": gap_s,
                    })
                del d
            gc.collect()
        log(f"  Fluent Rasa {spk_anchor} kept={len(collected)} (styles={style_seen})")
        return collected

    rasa_suresh_raw = collect_fluent_rasa(V4_RASA_MALE_SHARDS, "Male", "Suresh", 170)
    rasa_anu_raw = collect_fluent_rasa(V4_RASA_FEMALE_SHARDS, "Female", "Anu", 170)

    del dac, fe
    free_gpu()

    train_items, eval_items = [], []
    kanglish_aug_total = 0

    for pool_name, raw_list in (
        ("iv_male", iv_male_raw),
        ("iv_female", iv_female_raw),
        ("suresh", rasa_suresh_raw),
        ("anu", rasa_anu_raw),
    ):
        random.Random(SEED).shuffle(raw_list)
        n_ev = min(10, max(6, len(raw_list) // 14))
        ev_part = raw_list[:n_ev]
        tr_part = raw_list[n_ev:]
        for c in ev_part:
            cap = build_v4_caption(c["subject"], c["mode"])
            eval_items.append({
                "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
                "labels": c["labels"],
                "duration": c["duration"],
                "pool": pool_name,
            })
        for c in tr_part:
            cap = build_v4_caption(c["subject"], c["mode"])
            rec = {
                "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
                "labels": c["labels"],
                "duration": c["duration"],
                "pool": pool_name,
                "mode": c["mode"],
            }
            train_items.append(rec)
            swapped = maybe_kanglish_augment(c["text_exact"])
            if swapped is not None:
                kg = dict(rec)
                kg["prompt_input_ids"] = torch.tensor(prompt_tok(swapped).input_ids, dtype=torch.int32)
                train_items.append(kg)
                kanglish_aug_total += 1

    payload = {
        "train_items": train_items,
        "eval_items": eval_items,
        "raw_counts": {
            "iv_fluent_male": len(iv_male_raw),
            "iv_fluent_female": len(iv_female_raw),
            "rasa_fluent_suresh": len(rasa_suresh_raw),
            "rasa_fluent_anu": len(rasa_anu_raw),
        },
        "kanglish_aug_count": kanglish_aug_total,
        "iv_drop_stats": iv_drop_stats,
        "total_fluent_minutes": round(
            sum(x["duration"] for lst in (iv_male_raw, iv_female_raw, rasa_suresh_raw, rasa_anu_raw) for x in lst) / 60.0,
            2,
        ),
    }
    torch.save(payload, cache_pt)
    log(
        f"Saved V4 Strictly-Fluent dataset ({len(train_items)} train pairs, {len(eval_items)} eval, "
        f"raw={payload['raw_counts']}, kanglish_aug={kanglish_aug_total}, {payload['total_fluent_minutes']} min) to {cache_pt}"
    )
    return payload


def build_v4_prosody_lora_model(token: str, lora_r: int = 32, lora_alpha: int = 64):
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

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        exclude_modules=r".*encoder_attn.*",
        layers_to_transform=list(range(0, 21)),
        lora_dropout=0.05,
        bias="none",
    )
    model.decoder = get_peft_model(model.decoder, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda:0")

    leaked = [
        n for n, p in model.named_parameters()
        if p.requires_grad and ("encoder_attn" in n or "lm_heads" in n)
    ]
    if leaked:
        raise RuntimeError(f"Speaker-lock violation: trainable params leaked into {leaked[:3]}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    n_tensors = sum(1 for p in model.parameters() if p.requires_grad)
    log(
        f"[V4 Prosody-Only LoRA] Loaded bf16 model (encoder_attn & lm_heads & layers 21-23 FROZEN): "
        f"trainable={trainable:,}/{total:,} ({100*trainable/total:.2f}% across {n_tensors} LoRA tensors)"
    )
    return model


def train_v4_fluent_and_save_merged(token: str, meta: dict, v4_data: dict):
    torch.cuda.reset_peak_memory_stats(0)
    model = build_v4_prosody_lora_model(token, lora_r=32, lora_alpha=64)
    vram_report("v4_train_start")

    train_pool = list(v4_data["train_items"])
    eval_items = list(v4_data["eval_items"])

    grad_accum = 8
    epochs = 4
    total_steps = math.ceil(len(train_pool) / grad_accum) * epochs

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1.8e-4, betas=(0.9, 0.99), weight_decay=0.02)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(15, int(total_steps * 0.08)), num_training_steps=total_steps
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
    log(f"[V4] Initial Held-Out Fluent Eval Loss: {init_eval:.4f} | Train pairs={len(train_pool)} | Total steps={total_steps}")

    best_eval = init_eval
    best_adapter_dir = CACHE_DIR / "best_lora_v4_fluent"
    history = [{"step": 0, "eval_loss": round(init_eval, 4)}]

    t_start = time.time()
    global_step = 0
    checked_grads = False
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, epochs + 1):
        items = list(train_pool)
        random.Random(SEED + ep * 17).shuffle(items)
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
                log(f"[V4 Grad Check] {nz}/{len(trainable_params)} prosody LoRA tensors received non-zero gradients on micro-step 1")
                if nz < len(trainable_params) // 2:
                    raise RuntimeError(f"Broken gradient flow in V4: {nz}/{len(trainable_params)}")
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
                        f"[V4 Ep {ep}/{epochs}] Step {global_step}/{total_steps} | "
                        f"train_loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"grad_norm={float(grad_norm):.3f} | peak_VRAM={peak_mb:.0f} MiB | ETA={eta:.1f}m"
                    )

        ep_eval = eval_loss_fn()
        log(f"=== End of V4 Epoch {ep}/{epochs}: eval_loss={ep_eval:.4f} (best={best_eval:.4f}) ===")
        history.append({"step": global_step, "epoch": ep, "eval_loss": round(ep_eval, 4)})
        if ep_eval <= best_eval:
            best_eval = ep_eval
            if best_adapter_dir.exists():
                shutil.rmtree(best_adapter_dir)
            model.decoder.save_pretrained(str(best_adapter_dir))
            log(f"Saved new best V4 Prosody-Only LoRA adapter (eval_loss={best_eval:.4f}) to {best_adapter_dir}")

    train_minutes = (time.time() - t_start) / 60.0
    vram_report("v4_train_complete")
    del model, optimizer, scheduler
    free_gpu()

    log("Merging best V4 Prosody-Only LoRA adapter into standalone ParlerTTSForConditionalGeneration...")
    from peft import PeftModel

    full_model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    full_model.decoder = PeftModel.from_pretrained(full_model.decoder, str(best_adapter_dir)).merge_and_unload()

    if FINAL_MODEL_V4_DIR.exists():
        shutil.rmtree(FINAL_MODEL_V4_DIR)
    FINAL_MODEL_V4_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(FINAL_MODEL_V4_DIR))

    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    prompt_tok.save_pretrained(str(FINAL_MODEL_V4_DIR))
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    fe.save_pretrained(str(FINAL_MODEL_V4_DIR))
    gen_cfg = GenerationConfig.from_pretrained(BASE_MODEL_ID, token=token)
    gen_cfg.save_pretrained(str(FINAL_MODEL_V4_DIR))

    del full_model
    free_gpu()
    log(f"Standalone V4 Strictly-Fluent model saved to {FINAL_MODEL_V4_DIR}")
    return train_minutes, history
