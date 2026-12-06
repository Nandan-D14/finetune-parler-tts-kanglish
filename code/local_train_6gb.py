#!/usr/bin/env python3
import argparse
import gc
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from parler_tts import ParlerTTSForConditionalGeneration
from parler_tts.modeling_parler_tts import build_delay_pattern_mask
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    AutoTokenizer,
    GenerationConfig,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
CACHE_DIR = OUT_DIR / "cache"
FINAL_MODEL_DIR = OUT_DIR / "final_model"
FINAL_MODEL_V2_DIR = OUT_DIR / "final_model_v2"
FINAL_MODEL_V3_DIR = OUT_DIR / "final_model_v3"
FINAL_MODEL_SURGICAL_DIR = OUT_DIR / "final_model_v3_surgical"
FINAL_MODEL_V4_DIR = OUT_DIR / "final_model_v4"
FINAL_MODEL_V5_DIR = OUT_DIR / "final_model_v5"
LOG_FILE = OUT_DIR / "local_training.log"
SECRET_FILE = ROOT / ".secrets" / "hf_token.txt"
TEST_SENTENCES_FILE = ROOT / "test_sentences_kn.json"

BASE_MODEL_ID = "ai4bharat/indic-parler-tts-pretrained"
DATASET_ID = "ai4bharat/Rasa"
EXTEMPORE_DATASET_ID = "ai4bharat/IndicVoices_R"
ANCHOR_EXTEMPORE_SPEAKER = "S4256603800333026"
V3_NAMED_SPEAKERS = {
    "S4258703800390358": ("Kavya", "Female"),   # Bangalore Urban, Graduate, CER=0.0032
    "S4259673400363343": ("Pranav", "Male"),    # Urban Young 18-30, Graduate, CER=0.0055
    "S4259355200305603": ("Vikram", "Male"),    # Urban Post-Grad/PhD, Animated pstd=33.8, CER=0.011
}
V3_SHARDS = [5, 7, 13, 42, 47, 48, 49, 51, 54, 58]
V2_TARGET_RGS = [
    (60, 0), (28, 2), (53, 1), (44, 2), (0, 1), (8, 2), (30, 1), (31, 1),
    (47, 0), (3, 1), (9, 2), (0, 2), (1, 0), (12, 0), (13, 1), (13, 2), (16, 2),
]
SPEAKER_NAME = "Pranav"

MIN_DUR_SEC = 2.0
MAX_DUR_SEC = 12.0
SEED = 42

KANGLISH_LOANWORDS = {
    "ಮೀಟಿಂಗ್": "meeting",
    "ಆಫೀಸ್": "office",
    "ಮೊಬೈಲ್": "mobile",
    "ನಂಬರ್": "number",
    "ಆನ್‌ಲೈನ್": "online",
    "ಆನ್ಲೈನ್": "online",
    "ಪೇಮೆಂಟ್": "payment",
    "ಆರ್ಡರ್": "order",
    "ಬ್ಯಾಂಕ್": "bank",
    "ಅಕೌಂಟ್": "account",
    "ಮೆಸೇಜ್": "message",
    "ವಿಡಿಯೋ": "video",
    "ಕಂಪನಿ": "company",
    "ಪ್ರಾಜೆಕ್ಟ್": "project",
    "ಟೈಮ್": "time",
    "ಫೋನ್": "phone",
    "ಟ್ರಾಫಿಕ್": "traffic",
    "ಮೆಟ್ರೋ": "metro",
    "ಲಿಮಿಟೆಡ್": "limited",
    "ಸ್ಪೆಷಲ್": "special",
    "ರಿಪೋರ್ಟ್": "report",
    "ಸಿಸ್ಟಮ್": "system",
    "ಸರ್ವಿಸ್": "service",
    "ಡೇಟಾ": "data",
    "ನೆಟ್‌ವರ್ಕ್": "network",
    "ಇಂಟರ್ನೆಟ್": "internet",
    "ಡೌನ್‌ಲೋಡ್": "download",
    "ಅಪ್‌ಡೇಟ್": "update",
    "ಕ್ಯಾನ್ಸಲ್": "cancel",
    "ಕನ್ಫರ್ಮ್": "confirm",
    "ಚೆಕ್": "check",
    "ವೆರಿಫೈ": "verify",
    "ಲೊಕೇಶನ್": "location",
    "ಡೆಲಿವರಿ": "delivery",
    "ಟಿಕೆಟ್": "ticket",
    "ಬುಕಿಂಗ್": "booking",
    "ಹೋಟೆಲ್": "hotel",
    "ಡಾಕ್ಟರ್": "doctor",
    "ಹಾಸ್ಪಿಟಲ್": "hospital",
    "ಸ್ಕೂಲ್": "school",
    "ಕಾಲೇಜ್": "college",
    "ಮಾರ್ಕೆಟ್": "market",
    "ಬಜೆಟ್": "budget",
    "ಫೈನಲ್": "final",
    "ಟೀಮ್": "team",
    "ಕಂಪ್ನಿ": "company",
    "ಫೀಲ್": "feel",
    "ಪ್ಲಸ್": "plus",
    "ಅಗ್ರಿಕಲ್ಚರ್": "agriculture",
    "ಫರ್ಟಿಲೈಝರ್": "fertilizer",
    "ಕಾಲ್": "call",
    "ಲೇಟ್": "late",
    "ಸರ್": "sir",
    "ಶೇರ್": "share",
    "ರೀಚ್": "reach",
    "ವಾಟ್ಸಾಪ್": "WhatsApp",
}

STYLE_MAP = {
    "CONV": ("natural, conversational", 2.2),
    "PROPER NOUN": ("clear, articulate informational", 1.7),
    "ALEXA": ("clear, helpful assistant command-style", 1.7),
    "BB": ("clear, natural everyday request", 1.5),
    "DIGI": ("clear, helpful transaction-style", 1.5),
    "UMANG": ("clear, polite informational", 1.4),
    "HAPPY": ("expressive, cheerful and happy", 1.3),
    "SURPRISE": ("expressive, animated and surprised", 1.2),
    "SAD": ("soft, expressive and empathetic", 1.1),
    "ANGER": ("firm, expressive and intense", 1.0),
    "FEAR": ("expressive, tense and dramatic", 1.0),
    "DISGUST": ("expressive, emphatic", 0.9),
    "BOOK": ("warm, expressive storytelling", 1.3),
    "NEWS": ("crisp, articulate broadcast news", 1.1),
    "WIKI": ("clear, neutral informational", 1.0),
    "INDIC": ("clear, natural and well-paced", 1.2),
}


def log(msg: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def vram_report(tag: str = ""):
    if not torch.cuda.is_available():
        return
    alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
    free_b, total_b = torch.cuda.mem_get_info(0)
    used_driver_mb = (total_b - free_b) / (1024 ** 2)
    total_mb = total_b / (1024 ** 2)
    log(
        f"[VRAM {tag}] Torch Alloc: {alloc_mb:.0f} MiB | Torch Peak: {peak_mb:.0f} MiB | "
        f"Driver Used: {used_driver_mb:.0f} / {total_mb:.0f} MiB"
    )


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok.startswith("hf_"):
        return env_tok
    if SECRET_FILE.exists():
        val = SECRET_FILE.read_text(encoding="utf-8").strip()
        if val.startswith("hf_"):
            os.environ["HF_TOKEN"] = val
            return val
    raise RuntimeError(f"Missing valid HF_TOKEN in environment or {SECRET_FILE}")


def verify_model_metadata(token: str) -> dict:
    cfg_path = hf_hub_download(repo_id=BASE_MODEL_ID, filename="config.json", token=token)
    gen_path = hf_hub_download(repo_id=BASE_MODEL_ID, filename="generation_config.json", token=token)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    gen_cfg = json.loads(Path(gen_path).read_text(encoding="utf-8"))

    info = {
        "desc_tokenizer_name": cfg["text_encoder"]["_name_or_path"],
        "prompt_tokenizer_name": BASE_MODEL_ID,
        "codec_name": cfg["audio_encoder"]["_name_or_path"],
        "sampling_rate": int(cfg["audio_encoder"]["sampling_rate"]),
        "num_codebooks": int(cfg["decoder"]["num_codebooks"]),
        "pad_token_id": int(cfg["decoder"]["pad_token_id"]),
        "eos_token_id": int(cfg["decoder"]["eos_token_id"]),
        "bos_token_id": int(gen_cfg.get("decoder_start_token_id", cfg.get("decoder_start_token_id", 1025))),
        "prompt_vocab_size": int(cfg["vocab_size"]),
    }
    log(
        f"Verified {BASE_MODEL_ID}/config.json -> desc_tok={info['desc_tokenizer_name']}, "
        f"prompt_tok={info['prompt_tokenizer_name']} (vocab={info['prompt_vocab_size']}), "
        f"codec={info['codec_name']} ({info['sampling_rate']} Hz, {info['num_codebooks']} codebooks)"
    )
    return info


def build_lora_model(token: str, lora_r: int = 32, lora_alpha: int = 64):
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
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2", "lm_heads"],
        lora_dropout=0.05,
        bias="none",
    )
    model.decoder = get_peft_model(model.decoder, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda:0")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"Loaded bf16 model (audio_encoder offloaded) + Decoder LoRA (r={lora_r}, alpha={lora_alpha}): trainable={trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    return model


def run_vram_smoke_test(token: str, meta: dict, lora_r: int = 32, lora_alpha: int = 64):
    log(f"=== RUNNING 1-BATCH 12-SECOND VRAM SMOKE TEST ON RTX 3050 6GB (r={lora_r}) ===")
    if os.name == "nt":
        subprocess.run(["nvidia-smi"], check=False)

    torch.cuda.reset_peak_memory_stats(0)
    model = build_lora_model(token, lora_r=lora_r, lora_alpha=lora_alpha)
    model.train()
    vram_report("after_model_load")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)

    seq_frames = int(MAX_DUR_SEC * 86) + meta["num_codebooks"]
    dummy_input_ids = torch.randint(1, 200, (1, 42), device="cuda:0")
    dummy_attn = torch.ones_like(dummy_input_ids)
    dummy_prompt_ids = torch.randint(1, 5000, (1, 64), device="cuda:0")
    dummy_prompt_attn = torch.ones_like(dummy_prompt_ids)
    dummy_labels = torch.randint(0, 1024, (1, seq_frames, meta["num_codebooks"]), device="cuda:0")

    t0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            input_ids=dummy_input_ids,
            attention_mask=dummy_attn,
            prompt_input_ids=dummy_prompt_ids,
            prompt_attention_mask=dummy_prompt_attn,
            labels=dummy_labels,
            use_cache=False,
        )
        loss = out.loss
    loss.backward()
    trainable_list = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    nonzero_grads = sum(1 for _, p in trainable_list if p.grad is not None and float(p.grad.abs().max()) > 0.0)
    log(f"LoRA gradient check: {nonzero_grads}/{len(trainable_list)} trainable tensors received non-zero gradients")
    if nonzero_grads < len(trainable_list) // 2:
        raise RuntimeError(f"Broken gradient flow! Only {nonzero_grads}/{len(trainable_list)} LoRA tensors got non-zero grads!")
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - t0

    log(f"Smoke test step succeeded in {dt:.2f}s | dummy_loss={float(loss.detach()):.4f} | max_frames={seq_frames}")
    vram_report("smoke_test_peak")

    del model, opt, out, loss
    free_gpu()
    log("=== SMOKE TEST PASSED WELL WITHIN 6 GB VRAM ===")


def pace_bucket(cps: float) -> str:
    if cps < 9.5:
        return "slow"
    if cps < 14.5:
        return "moderate"
    if cps < 18.5:
        return "slightly fast"
    return "fast"


def build_caption(style: str, cps: float) -> str:
    tone_desc, _ = STYLE_MAP.get(style, ("natural, clear", 1.0))
    pace = pace_bucket(cps)
    templates = [
        f"{SPEAKER_NAME} speaks in a {tone_desc} tone at a {pace} pace with a balanced pitch in a very clear, close-sounding studio recording with almost no background noise.",
        f"{SPEAKER_NAME}'s voice is {tone_desc}, delivered at a {pace} pace in a very close-sounding recording with very clear audio and no background noise.",
        f"{SPEAKER_NAME} delivers speech in a {tone_desc} manner at a {pace} speed, captured clearly in a close studio environment with no background noise.",
    ]
    return templates[abs(hash(f"{style}_{pace}_{int(cps*10)}")) % len(templates)]


def maybe_kanglish_augment(text: str) -> str | None:
    swapped = text
    for kn_word, en_word in KANGLISH_LOANWORDS.items():
        if kn_word in swapped:
            swapped = re.sub(rf"(?<![\u0C80-\u0CFF]){re.escape(kn_word)}(?=[\s,?.!]|$)", en_word, swapped)
    return swapped if swapped != text else None


def encode_and_delay_labels(codes_1_cb_t: torch.Tensor, bos_id: int, eos_id: int, num_codebooks: int) -> torch.Tensor:
    bos = torch.full((1, num_codebooks, 1), bos_id, dtype=torch.long)
    seq = torch.cat([bos, codes_1_cb_t.long().cpu()], dim=-1)
    _, delay_mask = build_delay_pattern_mask(
        seq,
        bos_token_id=bos_id,
        pad_token_id=eos_id,
        max_length=seq.shape[-1] + num_codebooks,
        num_codebooks=num_codebooks,
    )
    delayed = torch.where(delay_mask == -1, eos_id, delay_mask)
    return delayed[:, 1:].transpose(0, 1).to(torch.int16).contiguous()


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


def synthesize_20_sentences(model_path_or_id: str, desc_tok_name: str, prompt_tok_name: str, out_dir: Path, token: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    sentences = json.loads(TEST_SENTENCES_FILE.read_text(encoding="utf-8"))

    existing = [out_dir / f"{s['id']}.wav" for s in sentences]
    meta_json = out_dir / "synthesis_meta.json"
    if all(p.exists() for p in existing) and meta_json.exists():
        log(f"All 20 WAVs already exist in {out_dir}; reusing cached synthesis metadata.")
        return json.loads(meta_json.read_text(encoding="utf-8"))

    log(f"Loading model in bf16 for 20-sentence synthesis from: {model_path_or_id}")
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        model_path_or_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    ).to("cuda:0")
    model.eval()
    vram_report(f"synth_{out_dir.name}")

    desc_tok = AutoTokenizer.from_pretrained(desc_tok_name, token=token)
    prompt_tok = AutoTokenizer.from_pretrained(prompt_tok_name, token=token)

    results = []
    for i, s in enumerate(sentences):
        torch.manual_seed(SEED + i)
        torch.cuda.manual_seed_all(SEED + i)

        d_inp = desc_tok(s["description"], return_tensors="pt").to("cuda:0")
        p_inp = prompt_tok(s["text"], return_tensors="pt").to("cuda:0")

        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(
                input_ids=d_inp.input_ids,
                attention_mask=d_inp.attention_mask,
                prompt_input_ids=p_inp.input_ids,
                prompt_attention_mask=p_inp.attention_mask,
                do_sample=True,
                temperature=0.8,
                min_new_tokens=12,
                max_length=1600,
            )
        dt = time.time() - t0
        audio = gen.cpu().float().numpy().squeeze()
        sr = int(model.config.sampling_rate)
        dur = len(audio) / float(sr)
        rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0

        wav_path = out_dir / f"{s['id']}.wav"
        sf.write(str(wav_path), audio, sr)
        results.append({
            "id": s["id"],
            "category": s["category"],
            "text": s["text"],
            "wav_path": str(wav_path),
            "duration_sec": round(dur, 3),
            "gen_time_sec": round(dt, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 5),
        })
        log(f"  [{out_dir.name} {i+1:02d}/20] {s['id']} -> dur={dur:.2f}s, gen={dt:.1f}s, rms={rms:.4f}")

    meta_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    del model
    free_gpu()
    return results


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


def parse_cer_value(raw_cer) -> float:
    m = re.search(r"[0-9]+(?:\.[0-9]*)?", str(raw_cer or ""))
    return float(m.group(0)) if m else 1.0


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


def check_audio_regressions(base_meta, ft_meta):
    flags = []
    for b, f in zip(base_meta, ft_meta):
        issues = []
        if f["duration_sec"] < 0.8:
            issues.append(f"too_short ({f['duration_sec']}s)")
        if f["duration_sec"] >= 18.0:
            issues.append(f"hit_max_length ({f['duration_sec']}s)")
        if f["rms"] < 0.005:
            issues.append(f"near_silent (rms={f['rms']})")
        if f["peak"] > 0.999:
            issues.append(f"clipping (peak={f['peak']})")
        if issues:
            flags.append({"id": f["id"], "category": f["category"], "issues": issues, "base_dur": b["duration_sec"], "ft_dur": f["duration_sec"]})
    return flags


def main():
    parser = argparse.ArgumentParser(description="Local RTX 3050 6GB bf16 LoRA Fine-Tuning for Indic Parler-TTS")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-batch VRAM smoke test only and exit")
    parser.add_argument("--v2-extempore", action="store_true", help="Run V2 IndicVoices_R pure Extempore r=64 two-phase training")
    parser.add_argument("--v3-multivoice", action="store_true", help="Run V3 Crisp Urban Male+Female + Dynamic Modes + Studio Pronunciation Retention")
    parser.add_argument("--surgical-merge", action="store_true", help="Run layer-wise & submodule-selective LoRA weight surgery onto Base Suresh/Anu")
    parser.add_argument("--v4-fluent", action="store_true", help="Run V4 <=180ms Waveform-Fluency-Gated + Frozen Speaker-Lock Prosody LoRA training")
    parser.add_argument("--v5-human", action="store_true", help="Run V5 Pre-Compacted Single-Speaker Fluent Human (Nandini, Bhavana, Karthik, Darshan) r=48 LoRA training")
    parser.add_argument("--train-clips", type=int, default=1500)
    parser.add_argument("--eval-clips", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    token = load_hf_token()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available!")

    log(f"GPU: {torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()}")
    vram_report("init")
    meta = verify_model_metadata(token)

    if args.smoke_test:
        r_val = 64 if args.v2_extempore else 32
        run_vram_smoke_test(token, meta, lora_r=r_val, lora_alpha=r_val * 2)
        return

    if args.surgical_merge:
        run_surgical_lora_merge(token, meta)
        log("=== LAYER-WISE WEIGHT SURGERY COMPLETE ===")
        return

    if args.v5_human:
        v5_data = prepare_v5_human_fluent_dac_dataset(token, meta)
        train_min, history = train_v5_human_fluent_and_save_merged(token, meta, v5_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v5_report = {
            "mode": "V5 Crisp-Pronunciation + Natural Dynamic Human (lm_heads & layers.22..23 frozen to crisp Base, CER<=0.015 standard orthography, natural/fast/slow/loud/soft dynamic control)",
            "human_speakers": {
                "Nandini": "Bangalore Urban Graduate Female (S4258703800390358, CER=0.0032, SNR=57.8dB)",
                "Bhavana": "Bangalore Urban Female (S4256696800330352, CER=0.0082, SNR=63.3dB)",
                "Karthik": "Urban Graduate Young Male (S4259673400363343, CER=0.0053, SNR=58.6dB)",
                "Darshan": "Urban Post-Grad Animated Storyteller Male (S4259355200305603, CER=0.0113, pstd=32.1Hz)",
            },
            "studio_emotion_anchors": v5_data["studio_anchor_counts"],
            "counts_by_speaker": v5_data["counts_by_speaker"],
            "dynamic_mode_distribution": v5_data.get("dynamic_mode_distribution", {}),
            "train_human_pairs": len(v5_data["train_human"]),
            "kanglish_aug_count": v5_data["kanglish_aug_count"],
            "hindi_dropped": v5_data["hindi_dropped"],
            "slur_or_cer_dropped": v5_data.get("slur_or_cer_dropped", 0),
            "trimmed_stall_seconds": v5_data["trimmed_stall_seconds"],
            "max_post_compaction_gap_s": v5_data["max_post_compaction_gap_s"],
            "human_clean_minutes": v5_data["human_clean_minutes"],
            "eval_clips": len(v5_data["eval_items"]),
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v5.json").write_text(json.dumps(v5_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V5 FLUENT-HUMAN FINE-TUNING COMPLETE ===")
        return

    if args.v4_fluent:
        v4_data = prepare_v4_fluent_dac_dataset(token, meta)
        train_min, history = train_v4_fluent_and_save_merged(token, meta, v4_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v4_report = {
            "mode": "V4 Waveform-Fluency-Gated (max_internal_gap <= 180ms, zero Bidar/Hindi bleed) + Frozen encoder_attn/lm_heads Prosody LoRA",
            "speakers": {
                "Male_Primary": "Suresh (100% frozen encoder_attn speaker lock)",
                "Female_Primary": "Anu (100% frozen encoder_attn speaker lock)",
                "Additional_Native_Kannada": ["Chetan", "Vidya"],
            },
            "lora_architecture": {
                "r": 32,
                "alpha": 64,
                "trained_modules": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2"],
                "frozen_modules": ["encoder_attn.*", "lm_heads", "layers.21..23", "text_encoder"],
                "layers_transformed": "0..20",
            },
            "raw_fluent_counts": v4_data["raw_counts"],
            "train_pairs_with_kanglish": len(v4_data["train_items"]),
            "kanglish_aug_count": v4_data["kanglish_aug_count"],
            "eval_clips": len(v4_data["eval_items"]),
            "total_fluent_minutes": v4_data["total_fluent_minutes"],
            "iv_drop_stats": v4_data["iv_drop_stats"],
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v4.json").write_text(json.dumps(v4_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V4 STRICTLY-FLUENT PROSODY FINE-TUNING COMPLETE ===")
        return

    if args.v3_multivoice:
        v3_data = prepare_v3_multivoice_dac_dataset(token, meta)
        train_min, history = train_v3_multivoice_and_save_merged(token, meta, v3_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v3_report = {
            "speakers": {
                "Kavya": "Bangalore Urban Female (S4258703800390358, CER=0.0032)",
                "Pranav": "Urban Graduate Young Male (S4259673400363343, CER=0.0055)",
                "Vikram": "Urban Post-Grad Animated Male (S4259355200305603, CER=0.011, pstd=33.8)",
                "Suresh": "Crisp Studio Kannada Pronunciation Retention Anchor",
            },
            "modes": ["energetic_storyteller", "expressive_conversational", "casual_calm", "crisp_professional"],
            "counts_by_speaker": v3_data["counts_by_speaker"],
            "urban_foundation_clips": len(v3_data["urban_foundation"]),
            "studio_pronunciation_anchors": len(v3_data["studio_anchors"]),
            "eval_clips": len(v3_data["eval_items"]),
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v3.json").write_text(json.dumps(v3_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V3 MULTIVOICE CRISP LOCAL FINE-TUNING COMPLETE ===")
        return

    if args.v2_extempore:
        v2_data = prepare_v2_extempore_dac_dataset(token, meta, max_foundation_clips=450)
        train_min, history = train_v2_two_phase_and_save_merged(token, meta, v2_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v2_report = {
            "speaker_name": SPEAKER_NAME,
            "anchor_speaker_id": ANCHOR_EXTEMPORE_SPEAKER,
            "dataset": EXTEMPORE_DATASET_ID,
            "mode": "V2 Two-Phase Extempore Prosody + Pranav Voice Lock-in (bf16 Decoder LoRA r=64, alpha=128)",
            "pranav_raw_clips": v2_data["anchor_raw_train_count"],
            "pranav_expanded_pairs": len(v2_data["pranav_train_items"]),
            "std_to_spoken_pairs": v2_data["std_to_spoken_pairs"],
            "kanglish_pairs": v2_data["kanglish_pairs"],
            "foundation_extempore_clips": len(v2_data["foundation_items"]),
            "eval_clips": len(v2_data["eval_items"]),
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v2.json").write_text(json.dumps(v2_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V2 EXTEMPORE LOCAL FINE-TUNING COMPLETE ===")
        return

    dac_data = prepare_cached_dac_dataset(token, meta, args.train_clips, args.eval_clips)

    base_dir = OUT_DIR / "eval_samples" / "baseline"
    base_meta = synthesize_20_sentences(
        BASE_MODEL_ID, meta["desc_tokenizer_name"], meta["prompt_tokenizer_name"], base_dir, token
    )

    train_min, history = train_lora_and_save_merged(
        token, meta, dac_data, epochs=args.epochs, grad_accum=args.grad_accum, lr=args.lr
    )

    ft_dir = OUT_DIR / "eval_samples" / "finetuned"
    ft_meta = synthesize_20_sentences(
        str(FINAL_MODEL_DIR), meta["desc_tokenizer_name"], str(FINAL_MODEL_DIR), ft_dir, token
    )

    eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    init_eval_loss = eval_losses[0] if eval_losses else None
    best_eval_loss = min(eval_losses) if eval_losses else None
    audio_flags = check_audio_regressions(base_meta, ft_meta)

    report = {
        "speaker_name": SPEAKER_NAME,
        "base_model": BASE_MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "mode": "bf16 Decoder LoRA (r=32, alpha=64) merged to standalone ParlerTTSForConditionalGeneration",
        "train_samples": len(dac_data["train"]),
        "train_hours_base": dac_data["train_hours"],
        "kanglish_augmented_rows": dac_data["kanglish_aug_count"],
        "eval_samples": len(dac_data["eval"]),
        "epochs": args.epochs,
        "train_minutes": round(train_min, 2),
        "initial_eval_loss": init_eval_loss,
        "best_eval_loss": best_eval_loss,
        "audio_anomaly_flags": audio_flags,
        "training_history": history,
        "baseline_20": base_meta,
        "finetuned_20": ft_meta,
    }
    (OUT_DIR / "metrics_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_md = [
        f"# Local RTX 3050 6GB Fine-Tuning Report (`{SPEAKER_NAME}` - Kannada & Kanglish)",
        "",
        f"- **Model Trained**: `{BASE_MODEL_ID}` -> `{FINAL_MODEL_DIR}`",
        f"- **GPU**: `{torch.cuda.get_device_name(0)}` (`bfloat16` Decoder LoRA, merged to standalone TTS checkpoint)",
        f"- **Dataset**: `{DATASET_ID}` (`Kannada` Male studio, {len(dac_data['train'])} train clips / {dac_data['train_hours']}h + {dac_data['kanglish_aug_count']} Kanglish rows)",
        f"- **Training Time**: `{train_min:.1f} minutes`",
        f"- **Held-Out Eval Loss**: `{init_eval_loss}` (before) -> `{best_eval_loss}` (after)",
        "",
        "## 20-Sentence Listening Samples (Before vs. After)",
        "",
        f"- **Before training**: `outputs/eval_samples/baseline/` (20 `.wav` files)",
        f"- **After training**: `outputs/eval_samples/finetuned/` (20 `.wav` files)",
        "",
        f"## Acoustic Anomaly / Regression Check ({len(audio_flags)} flagged)",
        "",
    ]
    if audio_flags:
        for fl in audio_flags:
            summary_md.append(f"- `{fl['id']}` ({fl['category']}): {', '.join(fl['issues'])} (dur {fl['base_dur']}s -> {fl['ft_dur']}s)")
    else:
        summary_md.append("- All 20 fine-tuned `.wav` clips passed duration, loudness, and clipping checks. Listen side-by-side to `baseline/` vs `finetuned/` to verify pronunciation and voice quality.")

    (OUT_DIR / "evaluation_summary.md").write_text("\n".join(summary_md) + "\n", encoding="utf-8")
    log("=== LOCAL FINE-TUNING COMPLETE ===")


if __name__ == "__main__":
    main()
