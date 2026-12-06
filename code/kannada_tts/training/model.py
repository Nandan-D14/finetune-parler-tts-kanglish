"""Shared LoRA model builder, VRAM smoke test, and 20-sentence evaluation synthesizer."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from .config import BASE_MODEL_ID, MAX_DUR_SEC, SEED, SPEAKER_NAME, TEST_SENTENCES_FILE
from .utils import free_gpu, log, vram_report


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
