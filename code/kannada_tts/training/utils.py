"""Logging, VRAM utilities, Hugging Face token loading, and dataset/audio helpers."""

import gc
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from parler_tts.modeling_parler_tts import build_delay_pattern_mask

from .config import (
    BASE_MODEL_ID,
    KANGLISH_LOANWORDS,
    LOG_FILE,
    OUT_DIR,
    SECRET_FILE,
)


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


def pace_bucket(cps: float) -> str:
    if cps < 9.5:
        return "slow"
    if cps < 14.5:
        return "moderate"
    if cps < 18.5:
        return "slightly fast"
    return "fast"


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


def parse_cer_value(raw_cer) -> float:
    m = re.search(r"[0-9]+(?:\.[0-9]*)?", str(raw_cer or ""))
    return float(m.group(0)) if m else 1.0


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
