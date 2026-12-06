"""V1 pipeline: Rasa single-speaker DAC caching and LoRA fine-tuning."""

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
    DATASET_ID,
    FINAL_MODEL_DIR,
    MAX_DUR_SEC,
    MIN_DUR_SEC,
    SEED,
    SPEAKER_NAME,
    STYLE_MAP,
    TEST_SENTENCES_FILE,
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


def build_caption(style: str, cps: float) -> str:
    tone_desc, _ = STYLE_MAP.get(style, ("natural, clear", 1.0))
    pace = pace_bucket(cps)
    templates = [
        f"{SPEAKER_NAME} speaks in a {tone_desc} tone at a {pace} pace with a balanced pitch in a very clear, close-sounding studio recording with almost no background noise.",
        f"{SPEAKER_NAME}'s voice is {tone_desc}, delivered at a {pace} pace in a very close-sounding recording with very clear audio and no background noise.",
        f"{SPEAKER_NAME} delivers speech in a {tone_desc} manner at a {pace} speed, captured clearly in a close studio environment with no background noise.",
    ]
    return templates[abs(hash(f"{style}_{pace}_{int(cps*10)}")) % len(templates)]


def prepare_cached_dac_dataset(token: str, meta: dict, max_train_clips: int, max_eval_clips: int) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_pt = CACHE_DIR / f"dac_kn_pranav_{max_train_clips}.pt"
    if cache_pt.exists():
        log(f"Loading precomputed DAC token dataset from {cache_pt}")
        return torch.load(cache_pt, weights_only=False)

    desc_tok = AutoTokenizer.from_pretrained(meta["desc_tokenizer_name"], token=token)
    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)

    test_sentences = json.loads(TEST_SENTENCES_FILE.read_text(encoding="utf-8"))
    for item in [test_sentences[0], test_sentences[8]]:
        ids = prompt_tok(item["text"]).input_ids
        unks = sum(1 for x in ids if x == prompt_tok.unk_token_id)
        log(f"Tokenizer check [{item['id']}]: {len(ids)} tokens, unks={unks}")
        if unks > len(ids) // 2:
            raise RuntimeError(f"Prompt tokenizer produced excessive <unk> ({unks}/{len(ids)})!")

    train_shards = [f"Kannada/train-{i:05d}-of-00059.parquet" for i in range(30, 33)]
    test_shards = ["Kannada/test-00004-of-00007.parquet"]

    def download_shards(shard_names, label: str):
        paths = []
        for idx, rel_path in enumerate(shard_names, 1):
            log(f"Downloading [{label} {idx}/{len(shard_names)}] {rel_path} from {DATASET_ID}...")
            local_p = hf_hub_download(
                repo_id=DATASET_ID,
                filename=rel_path,
                repo_type="dataset",
                token=token,
            )
            paths.append(local_p)
        return paths

    train_paths = download_shards(train_shards, "train")
    eval_paths = download_shards(test_shards, "eval")

    def select_indices(shard_paths, limit: int):
        scored = []
        stats = {"non_male": 0, "duration": 0, "cps": 0}
        for sp in shard_paths:
            meta_tbl = pq.read_table(sp, columns=["gender", "text", "style", "duration"]).to_pydict()
            n_rows = len(meta_tbl["text"])
            for r_idx in range(n_rows):
                if str(meta_tbl["gender"][r_idx] or "").strip().lower() != "male":
                    stats["non_male"] += 1
                    continue
                txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(meta_tbl["text"][r_idx] or "").strip()))
                if len(txt) < 4:
                    continue
                try:
                    dur = float(meta_tbl["duration"][r_idx] or 0.0)
                except Exception:
                    dur = 0.0
                if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC:
                    stats["duration"] += 1
                    continue
                cps = len(txt) / max(dur, 0.1)
                if cps < 3.0 or cps > 28.0:
                    stats["cps"] += 1
                    continue
                style = str(meta_tbl["style"][r_idx] or "INDIC").strip().upper()
                _, w = STYLE_MAP.get(style, ("natural, clear", 1.0))
                has_ottakshara = bool(re.search(r"[\u0CCD]", txt))
                prio = w * (1.15 if has_ottakshara else 1.0) * random.uniform(0.85, 1.15)
                scored.append((prio, (sp, r_idx, txt, style, dur, cps)))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [x[1] for x in scored[:limit]]
        log(f"  Selected {len(chosen)}/{len(scored)} valid Male clips (dropped={stats})")
        return chosen

    sel_train = select_indices(train_paths, max_train_clips)
    sel_eval = select_indices(eval_paths, max_eval_clips)
    free_gpu()

    log(f"Loading frozen DAC codec ({meta['codec_name']}) onto RTX 3050 for one-time audio token extraction...")
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    dac = AutoModel.from_pretrained(meta["codec_name"], torch_dtype=torch.float32, token=token).to("cuda:0")
    dac.eval()
    vram_report("dac_encoding_loaded")

    target_sr = meta["sampling_rate"]
    ref_wav_dir = CACHE_DIR / "ref_speaker_wavs"
    ref_wav_dir.mkdir(parents=True, exist_ok=True)
    ref_wav_paths = []

    def encode_split(selected_tuples, split_name: str, do_kanglish_aug: bool):
        by_shard = {}
        for sp, r_idx, txt, style, dur, cps in selected_tuples:
            by_shard.setdefault(sp, {})[r_idx] = (txt, style, dur, cps)

        encoded_items = []
        total_sec = 0.0
        aug_count = 0
        total_target = len(selected_tuples)

        for sp, wanted_map in by_shard.items():
            pf = pq.ParquetFile(sp)
            global_row = 0
            for batch in pf.iter_batches(batch_size=16, columns=["audio"]):
                audio_col = batch.to_pydict()["audio"]
                for local_i, audio_entry in enumerate(audio_col):
                    cur_idx = global_row + local_i
                    if cur_idx not in wanted_map:
                        continue
                    txt, style, _, cps = wanted_map[cur_idx]
                    wav, sr = sf.read(io.BytesIO(audio_entry["bytes"]), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=-1)
                    if sr != target_sr:
                        g = math.gcd(target_sr, sr)
                        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
                    else:
                        wav = wav.astype(np.float32)

                    dur = len(wav) / float(target_sr)
                    if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC + 0.5:
                        continue

                    if split_name == "eval" and len(ref_wav_paths) < 10:
                        rp = ref_wav_dir / f"ref_{len(ref_wav_paths):02d}.wav"
                        sf.write(str(rp), wav, target_sr)
                        ref_wav_paths.append(str(rp))

                    inp = fe(wav, sampling_rate=target_sr, return_tensors="pt")
                    input_values = inp["input_values"].to("cuda:0")
                    with torch.no_grad():
                        enc_out = dac.encode(input_values)
                        codes = enc_out.audio_codes
                        if codes.ndim == 4:
                            codes = codes.squeeze(0)

                    labels_t_cb = encode_and_delay_labels(
                        codes, meta["bos_token_id"], meta["eos_token_id"], meta["num_codebooks"]
                    )
                    caption = build_caption(style, cps)
                    desc_ids = torch.tensor(desc_tok(caption).input_ids, dtype=torch.int32)
                    prompt_ids = torch.tensor(prompt_tok(txt).input_ids, dtype=torch.int32)

                    rec = {
                        "input_ids": desc_ids,
                        "prompt_input_ids": prompt_ids,
                        "labels": labels_t_cb,
                        "style": style,
                        "duration": dur,
                    }
                    encoded_items.append(rec)
                    total_sec += dur

                    if do_kanglish_aug:
                        swapped = maybe_kanglish_augment(txt)
                        if swapped is not None and random.random() < 0.55 and aug_count < int(total_target * 0.15):
                            aug_rec = dict(rec)
                            aug_rec["prompt_input_ids"] = torch.tensor(prompt_tok(swapped).input_ids, dtype=torch.int32)
                            encoded_items.append(aug_rec)
                            aug_count += 1

                    done_n = len(encoded_items) - aug_count
                    if done_n % 150 == 0 or done_n == total_target:
                        log(f"  [{split_name}] Encoded {done_n}/{total_target} clips ({total_sec/3600:.2f}h, kanglish_aug={aug_count})")
                global_row += len(audio_col)

        return encoded_items, total_sec / 3600.0, aug_count

    train_items, train_hours, aug_cnt = encode_split(sel_train, "train", do_kanglish_aug=True)
    eval_items, eval_hours, _ = encode_split(sel_eval, "eval", do_kanglish_aug=False)

    del dac, fe
    free_gpu()

    payload = {
        "train": train_items,
        "eval": eval_items,
        "train_hours": round(train_hours, 3),
        "eval_hours": round(eval_hours, 3),
        "kanglish_aug_count": aug_cnt,
        "ref_wav_paths": ref_wav_paths,
        "desc_pad_id": desc_tok.pad_token_id,
        "prompt_pad_id": prompt_tok.pad_token_id,
    }
    torch.save(payload, cache_pt)
    log(f"Saved precomputed DAC dataset ({len(train_items)} train, {len(eval_items)} eval) to {cache_pt}")
    return payload


def train_lora_and_save_merged(token: str, meta: dict, dac_data: dict, epochs: int, grad_accum: int, lr: float):
    if (FINAL_MODEL_DIR / "model.safetensors").exists() or (FINAL_MODEL_DIR / "pytorch_model.bin").exists():
        log(f"Merged final model already exists at {FINAL_MODEL_DIR}; skipping training loop.")
        return 0.0, []

    torch.cuda.reset_peak_memory_stats(0)
    model = build_lora_model(token)
    vram_report("train_start")

    train_items = list(dac_data["train"])
    eval_items = list(dac_data["eval"])

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train_items) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(20, int(total_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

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

    init_eval_loss = eval_loss_fn()
    log(f"Initial Eval Loss before fine-tuning: {init_eval_loss:.4f} | Total optimizer steps: {total_steps}")
    vram_report("after_initial_eval")

    history = [{"step": 0, "eval_loss": round(init_eval_loss, 4)}]
    best_eval_loss = init_eval_loss
    best_adapter_dir = CACHE_DIR / "best_lora_adapter"

    t_start = time.time()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        random.Random(SEED + epoch).shuffle(train_items)
        running_loss = 0.0
        micro_count = 0

        for idx, rec in enumerate(train_items):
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

            is_step_boundary = (micro_count == grad_accum) or (idx == len(train_items) - 1)
            if is_step_boundary:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_step_loss = running_loss / micro_count
                running_loss = 0.0
                micro_count = 0

                if global_step % 15 == 0 or global_step == 1 or global_step == total_steps:
                    elapsed_min = (time.time() - t_start) / 60.0
                    eta_min = (elapsed_min / global_step) * (total_steps - global_step)
                    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
                    log(
                        f"Epoch {epoch}/{epochs} | Step {global_step}/{total_steps} | "
                        f"train_loss={avg_step_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"grad_norm={float(grad_norm):.3f} | peak_VRAM={peak_mb:.0f} MiB | ETA={eta_min:.1f}m"
                    )
                    history.append({
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": round(avg_step_loss, 4),
                        "lr": scheduler.get_last_lr()[0],
                        "peak_vram_mib": round(peak_mb, 1),
                    })

        ep_eval_loss = eval_loss_fn()
        log(f"=== End of Epoch {epoch}/{epochs}: eval_loss={ep_eval_loss:.4f} (best={best_eval_loss:.4f}) ===")
        history.append({"step": global_step, "epoch": epoch, "eval_loss": round(ep_eval_loss, 4)})

        ep_dir = CACHE_DIR / f"lora_epoch_{epoch}"
        model.decoder.save_pretrained(str(ep_dir))
        if ep_eval_loss <= best_eval_loss:
            best_eval_loss = ep_eval_loss
            if best_adapter_dir.exists():
                shutil.rmtree(best_adapter_dir)
            shutil.copytree(ep_dir, best_adapter_dir)
            log(f"Saved new best LoRA adapter checkpoint (eval_loss={best_eval_loss:.4f}) to {best_adapter_dir}")

    train_minutes = (time.time() - t_start) / 60.0
    vram_report("train_complete")

    del model, optimizer, scheduler
    free_gpu()

    log("Merging best LoRA adapter cleanly into full standalone ParlerTTSForConditionalGeneration on CPU...")
    from peft import PeftModel

    full_model = ParlerTTSForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    adapter_to_load = best_adapter_dir if best_adapter_dir.exists() else (CACHE_DIR / f"lora_epoch_{epochs}")
    full_model.decoder = PeftModel.from_pretrained(full_model.decoder, str(adapter_to_load))
    full_model.decoder = full_model.decoder.merge_and_unload()

    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(FINAL_MODEL_DIR))

    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    prompt_tok.save_pretrained(str(FINAL_MODEL_DIR))
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    fe.save_pretrained(str(FINAL_MODEL_DIR))
    gen_cfg = GenerationConfig.from_pretrained(BASE_MODEL_ID, token=token)
    gen_cfg.save_pretrained(str(FINAL_MODEL_DIR))

    del full_model
    free_gpu()
    log(f"Standalone merged model saved to {FINAL_MODEL_DIR}")
    return train_minutes, history
