"""V3 pipeline: Multi-voice DAC caching, LoRA training, and surgical LoRA weight merging."""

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
    EXTEMPORE_DATASET_ID,
    FINAL_MODEL_SURGICAL_DIR,
    FINAL_MODEL_V3_DIR,
    MAX_DUR_SEC,
    MIN_DUR_SEC,
    OUT_DIR,
    SEED,
    V3_NAMED_SPEAKERS,
    V3_SHARDS,
)
from .model import build_lora_model
from .utils import (
    encode_and_delay_labels,
    free_gpu,
    log,
    maybe_kanglish_augment,
    pace_bucket,
    parse_cer_value,
    vram_report,
)


def build_v3_mode_caption(spk_name: str, mode_key: str) -> str:
    mode_templates = {
        "energetic_storyteller": (
            f"{spk_name} speaks in an energetic, captivating storyteller style with dynamic pitch swings, "
            f"lively emphasis, and crisp clear pronunciation at an engaging brisk pace. "
            f"Very clear close-sounding audio with no background noise."
        ),
        "expressive_conversational": (
            f"{spk_name} speaks naturally like a real person in an expressive, warm everyday conversation "
            f"with lively human intonation and crisp clear pronunciation at a natural conversational pace. "
            f"Very clear close-sounding audio with no background noise."
        ),
        "casual_calm": (
            f"{spk_name} speaks in a calm, warm, reassuring human conversational tone with gentle natural "
            f"pauses and crisp clear pronunciation at a relaxed pace. "
            f"Very clear close-sounding audio with no background noise."
        ),
        "crisp_professional": (
            f"{spk_name} speaks in a clear, confident, natural professional tone with natural human flow "
            f"and sharp, accurate word pronunciation at a steady conversational pace. "
            f"Very clear close-sounding audio with no background noise."
        ),
    }
    return mode_templates[mode_key]


def classify_v3_mode(gender: str, pstd: float, sr_val: float) -> str:
    hi_thresh = 46.0 if gender.lower() == "female" else 31.0
    mid_thresh = 33.0 if gender.lower() == "female" else 19.5
    if pstd >= hi_thresh or (pstd >= mid_thresh and sr_val >= 14.8):
        return "energetic_storyteller"
    if pstd >= mid_thresh:
        return "expressive_conversational"
    if sr_val < 12.2:
        return "casual_calm"
    return "crisp_professional"


def prepare_v3_multivoice_dac_dataset(token: str, meta: dict) -> dict:
    from huggingface_hub import HfFileSystem

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = CACHE_DIR / "dac_kn_v3_multivoice_crisp.pt"
    if cache_pt.exists():
        log(f"Loading precomputed V3 Multi-Voice Crisp dataset from {cache_pt}")
        return torch.load(cache_pt, weights_only=False)

    desc_tok = AutoTokenizer.from_pretrained(meta["desc_tokenizer_name"], token=token)
    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)

    log(f"Loading frozen DAC codec ({meta['codec_name']}) onto RTX 3050 for V3 Multi-Voice Crisp extraction...")
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    dac = AutoModel.from_pretrained(meta["codec_name"], torch_dtype=torch.float32, token=token).to("cuda:0")
    dac.eval()
    target_sr = meta["sampling_rate"]
    fs = HfFileSystem(token=token)

    named_clips = {"Kavya": [], "Pranav": [], "Vikram": []}
    urban_foundation = []
    cols = [
        "speaker_id", "gender", "scenario", "area", "verbatim", "text",
        "duration", "snr", "c50", "utterance_pitch_std", "speaking_rate", "cer", "audio",
    ]

    def encode_wav(wav_bytes: bytes) -> tuple[torch.Tensor, float] | None:
        wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != target_sr:
            g = math.gcd(target_sr, sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        else:
            wav = wav.astype(np.float32)
        dur = len(wav) / float(target_sr)
        if dur < 2.2 or dur > MAX_DUR_SEC + 0.5:
            return None
        inp = fe(wav, sampling_rate=target_sr, return_tensors="pt")
        with torch.no_grad():
            enc_out = dac.encode(inp["input_values"].to("cuda:0"))
            codes = enc_out.audio_codes
            if codes.ndim == 4:
                codes = codes.squeeze(0)
        return encode_and_delay_labels(codes, meta["bos_token_id"], meta["eos_token_id"], meta["num_codebooks"]), dur

    for idx_s, sh in enumerate(V3_SHARDS, 1):
        rel_name = f"Kannada/train-{sh:05d}-of-00061.parquet"
        log(f"[V3 Crisp {idx_s}/{len(V3_SHARDS)}] Downloading & encoding {rel_name}...")
        local_p = None
        for att in range(5):
            try:
                local_p = hf_hub_download(
                    repo_id=EXTEMPORE_DATASET_ID,
                    filename=rel_name,
                    repo_type="dataset",
                    token=token,
                )
                break
            except Exception as exc:
                log(f"  Retry {att+1}/5 downloading {rel_name}: {exc}")
                time.sleep(3 * (att + 1))
        if local_p is None:
            raise RuntimeError(f"Failed downloading {rel_name}")

        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=24, columns=cols):
            rg_dict = batch.to_pydict()
            for i, sid in enumerate(rg_dict["speaker_id"]):
                if str(rg_dict["scenario"][i] or "").strip() != "Extempore":
                    continue
                dur_m = float(rg_dict["duration"][i] or 0.0)
                if dur_m < 2.2 or dur_m > MAX_DUR_SEC + 0.3:
                    continue
                cer_v = parse_cer_value(rg_dict["cer"][i])
                snr_v = float(rg_dict["snr"][i] or 0.0)
                c50_v = float(rg_dict["c50"][i] or 0.0)
                pstd_v = float(rg_dict["utterance_pitch_std"][i] or 20.0)
                sr_v = float(rg_dict["speaking_rate"][i] or 12.5)
                gender = str(rg_dict["gender"][i] or "Male")
                area = str(rg_dict["area"][i] or "")

                verb = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(rg_dict["verbatim"][i] or "").strip()))
                norm_t = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(rg_dict["text"][i] or "").strip()))
                clean_txt = verb if len(verb) >= 4 else norm_t
                if len(clean_txt) < 4:
                    continue

                if sid in V3_NAMED_SPEAKERS:
                    if cer_v > 0.048 or snr_v < 46.0 or c50_v < 48.0:
                        continue
                    spk_name, spk_gender = V3_NAMED_SPEAKERS[sid]
                    enc = encode_wav(rg_dict["audio"][i]["bytes"])
                    if enc is None:
                        continue
                    labels_t_cb, real_dur = enc
                    mode_key = classify_v3_mode(spk_gender, pstd_v, sr_v)
                    named_clips[spk_name].append({
                        "labels": labels_t_cb,
                        "duration": real_dur,
                        "text_exact": clean_txt,
                        "mode": mode_key,
                    })
                elif len(urban_foundation) < 220 and area == "Urban" and cer_v <= 0.025 and snr_v >= 50.0 and c50_v >= 52.0:
                    enc = encode_wav(rg_dict["audio"][i]["bytes"])
                    if enc is None:
                        continue
                    labels_t_cb, real_dur = enc
                    mode_key = classify_v3_mode(gender, pstd_v, sr_v)
                    alias = f"UrbanSpk_{str(sid)[-4:]}"
                    cap = build_v3_mode_caption(alias, mode_key)
                    urban_foundation.append({
                        "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                        "prompt_input_ids": torch.tensor(prompt_tok(clean_txt).input_ids, dtype=torch.int32),
                        "labels": labels_t_cb,
                        "duration": real_dur,
                        "speaker": alias,
                        "mode": mode_key,
                    })
            del rg_dict
        gc.collect()
        log(
            f"  Counts -> Kavya={len(named_clips['Kavya'])}, Pranav={len(named_clips['Pranav'])}, "
            f"Vikram={len(named_clips['Vikram'])}, UrbanFoundation={len(urban_foundation)}"
        )

    del dac, fe
    free_gpu()

    train_named = []
    eval_items = []
    for spk_name, rows in named_clips.items():
        random.Random(SEED).shuffle(rows)
        n_eval = max(5, min(8, len(rows) // 7))
        ev_slice = rows[:n_eval]
        tr_slice = rows[n_eval:]
        for c in ev_slice:
            cap = build_v3_mode_caption(spk_name, c["mode"])
            eval_items.append({
                "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
                "labels": c["labels"],
                "duration": c["duration"],
                "speaker": spk_name,
            })
        for c in tr_slice:
            cap = build_v3_mode_caption(spk_name, c["mode"])
            rec = {
                "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                "prompt_input_ids": torch.tensor(prompt_tok(c["text_exact"]).input_ids, dtype=torch.int32),
                "labels": c["labels"],
                "duration": c["duration"],
                "speaker": spk_name,
                "mode": c["mode"],
            }
            train_named.append(rec)
            swapped = maybe_kanglish_augment(c["text_exact"])
            if swapped is not None:
                kg = dict(rec)
                kg["prompt_input_ids"] = torch.tensor(prompt_tok(swapped).input_ids, dtype=torch.int32)
                train_named.append(kg)

    studio_anchors = []
    v1_cache = CACHE_DIR / "dac_kn_pranav_900.pt"
    if v1_cache.exists():
        v1_payload = torch.load(v1_cache, weights_only=False)
        style_to_mode = {
            "HAPPY": "energetic_storyteller",
            "SURPRISE": "energetic_storyteller",
            "CONV": "expressive_conversational",
            "BOOK": "expressive_conversational",
            "SAD": "casual_calm",
            "PROPER NOUN": "crisp_professional",
            "ALEXA": "crisp_professional",
            "NEWS": "crisp_professional",
        }
        cand_v1 = [x for x in v1_payload["train"] if x.get("style") in style_to_mode]
        random.Random(SEED).shuffle(cand_v1)
        for x in cand_v1[:180]:
            m_key = style_to_mode[x["style"]]
            cap_suresh = build_v3_mode_caption("Suresh", m_key)
            studio_anchors.append({
                "input_ids": torch.tensor(desc_tok(cap_suresh).input_ids, dtype=torch.int32),
                "prompt_input_ids": x["prompt_input_ids"],
                "labels": x["labels"],
                "duration": x["duration"],
                "speaker": "Suresh",
                "mode": m_key,
            })
        del v1_payload

    payload = {
        "train_named": train_named,
        "urban_foundation": urban_foundation,
        "studio_anchors": studio_anchors,
        "eval_items": eval_items,
        "counts_by_speaker": {k: len(v) for k, v in named_clips.items()},
    }
    torch.save(payload, cache_pt)
    log(
        f"Saved V3 Multi-Voice Crisp cache: named_pairs={len(train_named)} ({payload['counts_by_speaker']}), "
        f"urban_foundation={len(urban_foundation)}, studio_suresh_anchors={len(studio_anchors)}, eval={len(eval_items)}"
    )
    return payload


def train_v3_multivoice_and_save_merged(token: str, meta: dict, v3_data: dict):
    torch.cuda.reset_peak_memory_stats(0)
    model = build_lora_model(token, lora_r=48, lora_alpha=64)
    vram_report("v3_train_start")

    eval_items = list(v3_data["eval_items"])
    # Oversample Kavya, Pranav, Vikram 3x alongside Urban Extempore + Suresh Crisp Pronunciation Anchors
    epoch_pool = (
        list(v3_data["train_named"]) * 3
        + list(v3_data["urban_foundation"])
        + list(v3_data["studio_anchors"])
    )

    grad_accum = 8
    epochs = 4
    total_steps = math.ceil(len(epoch_pool) / grad_accum) * epochs

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=2.2e-4, betas=(0.9, 0.99), weight_decay=0.02)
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
    log(f"[V3] Initial Held-Out Multi-Voice (Kavya/Pranav/Vikram) Eval Loss: {init_eval:.4f} | Total steps: {total_steps}")

    best_eval = init_eval
    best_adapter_dir = CACHE_DIR / "best_lora_v3_multivoice"
    history = [{"step": 0, "eval_loss": round(init_eval, 4)}]

    t_start = time.time()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, epochs + 1):
        items = list(epoch_pool)
        random.Random(SEED + ep * 13).shuffle(items)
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
                        f"[V3 Ep {ep}/{epochs}] Step {global_step}/{total_steps} | "
                        f"train_loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"grad_norm={float(grad_norm):.3f} | peak_VRAM={peak_mb:.0f} MiB | ETA={eta:.1f}m"
                    )

        ep_eval = eval_loss_fn()
        log(f"=== End of V3 Epoch {ep}/{epochs}: eval_loss={ep_eval:.4f} (best={best_eval:.4f}) ===")
        history.append({"step": global_step, "epoch": ep, "eval_loss": round(ep_eval, 4)})
        if ep_eval <= best_eval:
            best_eval = ep_eval
            if best_adapter_dir.exists():
                shutil.rmtree(best_adapter_dir)
            model.decoder.save_pretrained(str(best_adapter_dir))
            log(f"Saved new best V3 Multi-Voice LoRA adapter (eval_loss={best_eval:.4f}) to {best_adapter_dir}")

    train_minutes = (time.time() - t_start) / 60.0
    vram_report("v3_train_complete")
    del model, optimizer, scheduler
    free_gpu()

    log("Merging best V3 Multi-Voice Crisp LoRA adapter into standalone ParlerTTSForConditionalGeneration...")
    from peft import PeftModel

    full_model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    full_model.decoder = PeftModel.from_pretrained(full_model.decoder, str(best_adapter_dir)).merge_and_unload()

    if FINAL_MODEL_V3_DIR.exists():
        shutil.rmtree(FINAL_MODEL_V3_DIR)
    FINAL_MODEL_V3_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(FINAL_MODEL_V3_DIR))

    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    prompt_tok.save_pretrained(str(FINAL_MODEL_V3_DIR))
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    fe.save_pretrained(str(FINAL_MODEL_V3_DIR))
    gen_cfg = GenerationConfig.from_pretrained(BASE_MODEL_ID, token=token)
    gen_cfg.save_pretrained(str(FINAL_MODEL_V3_DIR))

    del full_model
    free_gpu()
    log(f"Standalone V3 Multi-Voice Crisp model saved to {FINAL_MODEL_V3_DIR}")
    return train_minutes, history


def run_surgical_lora_merge(token: str, meta: dict) -> dict:
    from peft import PeftModel

    adapter_dir = CACHE_DIR / "best_lora_v3_multivoice"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Expected saved LoRA adapter at {adapter_dir}")

    log(f"=== RUNNING SUBMODULE-SELECTIVE LAYER-WISE WEIGHT SURGERY FROM {adapter_dir} ===")
    t0 = time.time()
    full_model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    full_model.decoder = PeftModel.from_pretrained(full_model.decoder, str(adapter_dir))

    bucket_counts = {
        "encoder_attn_zeroed_speaker_lock": 0,
        "lm_heads_zeroed_crisp_codebooks": 0,
        "early_layers_0_2_alignment": 0,
        "mid_layers_3_15_prosody_core": 0,
        "upper_mid_16_18_transition": 0,
        "late_layers_19_23_acoustic_smooth": 0,
        "unmatched": 0,
    }

    for mod_name, mod in full_model.decoder.named_modules():
        if not (hasattr(mod, "lora_B") and isinstance(mod.lora_B, torch.nn.ModuleDict) and "default" in mod.lora_B):
            continue
        w_b = mod.lora_B["default"].weight.data
        if ".encoder_attn." in mod_name:
            w_b.zero_()
            bucket_counts["encoder_attn_zeroed_speaker_lock"] += 1
            continue
        if "lm_heads" in mod_name:
            w_b.zero_()
            bucket_counts["lm_heads_zeroed_crisp_codebooks"] += 1
            continue

        m = re.search(r"\.layers\.(\d+)\.", mod_name)
        if not m:
            w_b.zero_()
            bucket_counts["unmatched"] += 1
            continue

        layer_idx = int(m.group(1))
        is_self_attn = ".self_attn." in mod_name
        if layer_idx <= 2:
            scale = 0.25 if is_self_attn else 0.15
            bucket_counts["early_layers_0_2_alignment"] += 1
        elif layer_idx <= 15:
            scale = 0.50 if is_self_attn else 0.32
            bucket_counts["mid_layers_3_15_prosody_core"] += 1
        elif layer_idx <= 18:
            scale = 0.22 if is_self_attn else 0.12
            bucket_counts["upper_mid_16_18_transition"] += 1
        else:
            scale = 0.05 if is_self_attn else 0.0
            bucket_counts["late_layers_19_23_acoustic_smooth"] += 1

        if scale == 0.0:
            w_b.zero_()
        else:
            w_b.copy_((w_b.float() * scale).to(w_b.dtype))

    log(f"Surgical LoRA module scaling summary: {bucket_counts}")
    full_model.decoder = full_model.decoder.merge_and_unload()

    if FINAL_MODEL_SURGICAL_DIR.exists():
        shutil.rmtree(FINAL_MODEL_SURGICAL_DIR)
    FINAL_MODEL_SURGICAL_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(FINAL_MODEL_SURGICAL_DIR))

    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    prompt_tok.save_pretrained(str(FINAL_MODEL_SURGICAL_DIR))
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    fe.save_pretrained(str(FINAL_MODEL_SURGICAL_DIR))
    gen_cfg = GenerationConfig.from_pretrained(BASE_MODEL_ID, token=token)
    gen_cfg.save_pretrained(str(FINAL_MODEL_SURGICAL_DIR))

    elapsed_sec = round(time.time() - t0, 2)
    del full_model
    free_gpu()

    report = {
        "method": "Submodule-selective layer-wise LoRA weight surgery onto ai4bharat/indic-parler-tts-pretrained",
        "source_adapter": str(adapter_dir),
        "output_model_dir": str(FINAL_MODEL_SURGICAL_DIR),
        "layer_schedule": {
            "encoder_attn_all_layers": 0.0,
            "lm_heads_9_codebooks": 0.0,
            "layers_0_2": {"self_attn": 0.25, "ffn": 0.15},
            "layers_3_15_prosody_core": {"self_attn": 0.50, "ffn": 0.32},
            "layers_16_18": {"self_attn": 0.22, "ffn": 0.12},
            "layers_19_23_acoustic": {"self_attn": 0.05, "ffn": 0.0},
        },
        "module_bucket_counts": bucket_counts,
        "merge_seconds": elapsed_sec,
        "recommended_kannada_voices": {
            "Male_1": "Suresh",
            "Female_1": "Anu",
            "Male_2": "Chetan",
            "Female_2": "Vidya",
        },
    }
    (OUT_DIR / "metrics_report_v3_surgical.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Saved surgical weight-merged model to {FINAL_MODEL_SURGICAL_DIR} in {elapsed_sec:.1f}s")
    return report
