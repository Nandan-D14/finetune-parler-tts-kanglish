"""V2 pipeline: IndicVoices_R extempore DAC caching and two-phase LoRA fine-tuning."""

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
    ANCHOR_EXTEMPORE_SPEAKER,
    BASE_MODEL_ID,
    CACHE_DIR,
    EXTEMPORE_DATASET_ID,
    FINAL_MODEL_V2_DIR,
    MAX_DUR_SEC,
    MIN_DUR_SEC,
    SEED,
    SPEAKER_NAME,
    V2_TARGET_RGS,
)
from .model import build_lora_model
from .utils import (
    encode_and_delay_labels,
    free_gpu,
    log,
    maybe_kanglish_augment,
    pace_bucket,
    vram_report,
)


def build_extempore_caption(spk_label: str, pstd: float, cps: float, snr: float) -> str:
    if pstd >= 24.0:
        expr = "very expressive and animated conversational intonation"
    elif pstd >= 14.0:
        expr = "expressive, natural conversational intonation"
    else:
        expr = "relaxed, casual everyday conversational flow"

    if cps < 9.5:
        pace = "unhurried conversational"
    elif cps < 15.0:
        pace = "natural conversational"
    else:
        pace = "lively conversational"

    clarity = "very clear close-sounding audio with no background noise" if snr >= 48.0 else "clear close-sounding audio"
    templates = [
        f"{spk_label} speaks naturally in a spontaneous, casual everyday conversation with {expr} at a {pace} pace. {clarity.capitalize()}.",
        f"{spk_label}'s voice sounds spontaneous and human, talking off-the-cuff with {expr} at a {pace} speed in {clarity}.",
    ]
    return templates[abs(hash(f"{spk_label}_{int(pstd)}_{int(cps*10)}")) % len(templates)]


def prepare_v2_extempore_dac_dataset(token: str, meta: dict, max_foundation_clips: int = 450) -> dict:
    from huggingface_hub import HfFileSystem

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = CACHE_DIR / "dac_kn_pranav_v2_extempore.pt"
    if cache_pt.exists():
        log(f"Loading precomputed V2 Extempore DAC dataset from {cache_pt}")
        return torch.load(cache_pt, weights_only=False)

    desc_tok = AutoTokenizer.from_pretrained(meta["desc_tokenizer_name"], token=token)
    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)

    log(f"Loading frozen DAC codec ({meta['codec_name']}) onto RTX 3050 for V2 Extempore audio extraction...")
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    dac = AutoModel.from_pretrained(meta["codec_name"], torch_dtype=torch.float32, token=token).to("cuda:0")
    dac.eval()
    vram_report("v2_dac_loaded")

    target_sr = meta["sampling_rate"]
    fs = HfFileSystem(token=token)

    by_shard = {}
    for sh, rg in V2_TARGET_RGS:
        by_shard.setdefault(sh, []).append(rg)

    anchor_raw_clips = []
    foundation_items = []
    cols = ["speaker_id", "gender", "scenario", "verbatim", "text", "duration", "snr", "c50", "utterance_pitch_std", "audio"]

    def encode_wav_bytes(wav_bytes: bytes) -> tuple[torch.Tensor, float] | None:
        wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != target_sr:
            g = math.gcd(target_sr, sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        else:
            wav = wav.astype(np.float32)
        dur = len(wav) / float(target_sr)
        if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC + 0.8:
            return None
        inp = fe(wav, sampling_rate=target_sr, return_tensors="pt")
        with torch.no_grad():
            enc_out = dac.encode(inp["input_values"].to("cuda:0"))
            codes = enc_out.audio_codes
            if codes.ndim == 4:
                codes = codes.squeeze(0)
        labels_t_cb = encode_and_delay_labels(codes, meta["bos_token_id"], meta["eos_token_id"], meta["num_codebooks"])
        return labels_t_cb, dur

    for sh_idx, (sh, rgs) in enumerate(by_shard.items(), 1):
        fp = f"datasets/{EXTEMPORE_DATASET_ID}/Kannada/train-{sh:05d}-of-00061.parquet"
        log(f"[V2 Extempore {sh_idx}/{len(by_shard)}] Streaming row groups {rgs} from train-{sh:05d}-of-00061.parquet...")
        for rg in rgs:
            rg_dict = None
            for attempt in range(5):
                try:
                    with fs.open(fp) as f:
                        pf = pq.ParquetFile(f)
                        rg_dict = pf.read_row_group(rg, columns=cols).to_pydict()
                    break
                except Exception as exc:
                    log(f"  Retry {attempt+1}/5 on shard {sh} rg {rg}: {exc}")
                    time.sleep(2 * (attempt + 1))
            if rg_dict is None:
                raise RuntimeError(f"Failed reading shard {sh} rg {rg} after 5 attempts")

            n = len(rg_dict["speaker_id"])
            for i in range(n):
                if str(rg_dict["scenario"][i] or "").strip().lower() != "extempore":
                    continue
                if str(rg_dict["gender"][i] or "").strip().lower() != "male":
                    continue
                dur_meta = float(rg_dict["duration"][i] or 0.0)
                if dur_meta < MIN_DUR_SEC or dur_meta > MAX_DUR_SEC + 0.5:
                    continue
                sid = str(rg_dict["speaker_id"][i] or "")
                snr_val = float(rg_dict["snr"][i] or 45.0)
                c50_val = float(rg_dict["c50"][i] or 45.0)
                pstd_val = float(rg_dict["utterance_pitch_std"][i] or 20.0)

                verb = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(rg_dict["verbatim"][i] or "").strip()))
                norm_txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(rg_dict["text"][i] or "").strip()))
                chosen_txt = verb if len(verb) >= 4 else norm_txt
                if len(chosen_txt) < 4:
                    continue

                if sid == ANCHOR_EXTEMPORE_SPEAKER:
                    enc = encode_wav_bytes(rg_dict["audio"][i]["bytes"])
                    if enc is None:
                        continue
                    labels_t_cb, real_dur = enc
                    anchor_raw_clips.append({
                        "labels": labels_t_cb,
                        "duration": real_dur,
                        "verbatim": chosen_txt,
                        "text": norm_txt,
                        "pstd": pstd_val,
                        "snr": snr_val,
                    })
                elif len(foundation_items) < max_foundation_clips and snr_val >= 42.0 and c50_val >= 45.0:
                    enc = encode_wav_bytes(rg_dict["audio"][i]["bytes"])
                    if enc is None:
                        continue
                    labels_t_cb, real_dur = enc
                    cps = len(chosen_txt) / max(real_dur, 0.1)
                    spk_alias = f"Speaker_{sid[-4:]}"
                    cap = build_extempore_caption(spk_alias, pstd_val, cps, snr_val)
                    foundation_items.append({
                        "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
                        "prompt_input_ids": torch.tensor(prompt_tok(chosen_txt).input_ids, dtype=torch.int32),
                        "labels": labels_t_cb,
                        "duration": real_dur,
                        "speaker": spk_alias,
                    })
            del rg_dict
            gc.collect()
        log(f"  Progress: anchor Pranav clips={len(anchor_raw_clips)}, foundation extempore clips={len(foundation_items)}")

    del dac, fe
    free_gpu()

    random.Random(SEED).shuffle(anchor_raw_clips)
    eval_raw = anchor_raw_clips[:14]
    train_raw = anchor_raw_clips[14:]

    eval_items = []
    for c in eval_raw:
        cps = len(c["verbatim"]) / max(c["duration"], 0.1)
        cap = build_extempore_caption(SPEAKER_NAME, c["pstd"], cps, c["snr"])
        eval_items.append({
            "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
            "prompt_input_ids": torch.tensor(prompt_tok(c["verbatim"]).input_ids, dtype=torch.int32),
            "labels": c["labels"],
            "duration": c["duration"],
        })

    pranav_train_items = []
    std_paired = 0
    kanglish_paired = 0
    for c in train_raw:
        cps = len(c["verbatim"]) / max(c["duration"], 0.1)
        cap = build_extempore_caption(SPEAKER_NAME, c["pstd"], cps, c["snr"])
        d_ids = torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32)
        base_rec = {
            "input_ids": d_ids,
            "prompt_input_ids": torch.tensor(prompt_tok(c["verbatim"]).input_ids, dtype=torch.int32),
            "labels": c["labels"],
            "duration": c["duration"],
        }
        pranav_train_items.append(base_rec)

        if len(c["text"]) >= 4 and c["text"] != c["verbatim"]:
            std_rec = dict(base_rec)
            std_rec["prompt_input_ids"] = torch.tensor(prompt_tok(c["text"]).input_ids, dtype=torch.int32)
            pranav_train_items.append(std_rec)
            std_paired += 1

        for cand_str in (c["verbatim"], c["text"]):
            swapped = maybe_kanglish_augment(cand_str)
            if swapped is not None:
                kg_rec = dict(base_rec)
                kg_rec["prompt_input_ids"] = torch.tensor(prompt_tok(swapped).input_ids, dtype=torch.int32)
                pranav_train_items.append(kg_rec)
                kanglish_paired += 1
                break

    payload = {
        "foundation_items": foundation_items,
        "pranav_train_items": pranav_train_items,
        "eval_items": eval_items,
        "anchor_raw_train_count": len(train_raw),
        "std_to_spoken_pairs": std_paired,
        "kanglish_pairs": kanglish_paired,
        "anchor_minutes": round(sum(c["duration"] for c in train_raw) / 60.0, 2),
        "foundation_minutes": round(sum(c["duration"] for c in foundation_items) / 60.0, 2),
    }
    torch.save(payload, cache_pt)
    log(
        f"Saved V2 Extempore cache: Pranav raw={len(train_raw)} ({payload['anchor_minutes']}m) -> "
        f"{len(pranav_train_items)} expanded pairs (std_to_spoken={std_paired}, kanglish={kanglish_paired}), "
        f"foundation={len(foundation_items)} ({payload['foundation_minutes']}m), eval={len(eval_items)}"
    )
    return payload


def train_v2_two_phase_and_save_merged(token: str, meta: dict, v2_data: dict):
    torch.cuda.reset_peak_memory_stats(0)
    model = build_lora_model(token, lora_r=64, lora_alpha=128)
    vram_report("v2_train_start")

    eval_items = list(v2_data["eval_items"])
    phase_a_pool = list(v2_data["foundation_items"]) + list(v2_data["pranav_train_items"]) * 2
    phase_b_pool = list(v2_data["pranav_train_items"])

    grad_accum = 8
    phase_a_epochs = 2
    phase_b_epochs = 5
    steps_a = math.ceil(len(phase_a_pool) / grad_accum) * phase_a_epochs
    steps_b = math.ceil(len(phase_b_pool) / grad_accum) * phase_b_epochs
    total_steps = steps_a + steps_b

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=3.2e-4, betas=(0.9, 0.99), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(15, int(total_steps * 0.07)), num_training_steps=total_steps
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
        f"[V2] Initial Pranav Extempore Eval Loss: {init_eval:.4f} | "
        f"Phase A={phase_a_epochs} ep ({steps_a} steps) + Phase B={phase_b_epochs} ep ({steps_b} steps) = {total_steps} steps"
    )

    best_eval = init_eval
    best_adapter_dir = CACHE_DIR / "best_lora_v2_extempore"
    history = [{"step": 0, "phase": "init", "eval_loss": round(init_eval, 4)}]

    t_start = time.time()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    schedule_phases = (
        [("PhaseA_Prosody", ep, phase_a_pool) for ep in range(1, phase_a_epochs + 1)]
        + [("PhaseB_Pranav", ep, phase_b_pool) for ep in range(1, phase_b_epochs + 1)]
    )

    for phase_name, ep_num, pool in schedule_phases:
        items = list(pool)
        random.Random(SEED + global_step + ep_num).shuffle(items)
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

                if global_step % 20 == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = (time.time() - t_start) / 60.0
                    eta = (elapsed / global_step) * (total_steps - global_step)
                    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
                    log(
                        f"[{phase_name} Ep {ep_num}] Step {global_step}/{total_steps} | "
                        f"train_loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"grad_norm={float(grad_norm):.3f} | peak_VRAM={peak_mb:.0f} MiB | ETA={eta:.1f}m"
                    )

        ep_eval = eval_loss_fn()
        log(f"=== End of {phase_name} Ep {ep_num}: Pranav_extempore_eval_loss={ep_eval:.4f} (best={best_eval:.4f}) ===")
        history.append({"step": global_step, "phase": f"{phase_name}_ep{ep_num}", "eval_loss": round(ep_eval, 4)})

        if ep_eval <= best_eval or phase_name == "PhaseB_Pranav":
            if ep_eval <= best_eval:
                best_eval = ep_eval
                if best_adapter_dir.exists():
                    shutil.rmtree(best_adapter_dir)
                model.decoder.save_pretrained(str(best_adapter_dir))
                log(f"Saved new best V2 Extempore LoRA adapter (eval_loss={best_eval:.4f}) to {best_adapter_dir}")

    last_adapter_dir = CACHE_DIR / "last_lora_v2_extempore"
    if last_adapter_dir.exists():
        shutil.rmtree(last_adapter_dir)
    model.decoder.save_pretrained(str(last_adapter_dir))

    train_minutes = (time.time() - t_start) / 60.0
    vram_report("v2_train_complete")
    del model, optimizer, scheduler
    free_gpu()

    log("Merging best V2 Extempore LoRA adapter into standalone ParlerTTSForConditionalGeneration...")
    from peft import PeftModel

    full_model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    adapter_to_load = best_adapter_dir if best_adapter_dir.exists() else last_adapter_dir
    full_model.decoder = PeftModel.from_pretrained(full_model.decoder, str(adapter_to_load))
    full_model.decoder = full_model.decoder.merge_and_unload()

    if FINAL_MODEL_V2_DIR.exists():
        shutil.rmtree(FINAL_MODEL_V2_DIR)
    FINAL_MODEL_V2_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(FINAL_MODEL_V2_DIR))

    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    prompt_tok.save_pretrained(str(FINAL_MODEL_V2_DIR))
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    fe.save_pretrained(str(FINAL_MODEL_V2_DIR))
    gen_cfg = GenerationConfig.from_pretrained(BASE_MODEL_ID, token=token)
    gen_cfg.save_pretrained(str(FINAL_MODEL_V2_DIR))

    del full_model
    free_gpu()
    log(f"Standalone V2 Extempore model saved to {FINAL_MODEL_V2_DIR}")
    return train_minutes, history
