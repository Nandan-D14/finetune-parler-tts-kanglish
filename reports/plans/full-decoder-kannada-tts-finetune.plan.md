---
name: "full decoder kannada tts finetune"
created: "2026-12-05T09:39:41.369Z"
status: pending
---

# Plan: Full-Decoder Kannada & Kanglish Fine-Tuning (Fixing V5's 49.2% Raw CER Regression)

## Root Causes Diagnosed in Current V5 (`outputs/final_model_v5`)

Objective weight-diff, log, and raw single-shot ASR analysis identified five concrete causes behind V5's `49.2%` raw CER (vs. `17.2%` for raw `ai4bharat/indic-parler-tts-pretrained`):

1. **Severe data starvation**: V5 trained on only **127 unique human clips (19.16 minutes)** across 4 speakers (`Karthik` had only **29 training clips**), plus 208 Rasa clips.
2. **Destructive post-training layer surgery (`local_train_6gb.py:2602-2613`)**: After training all 24 decoder layers + `lm_heads`, V5 zeroed out `lora_B` in `layers.22..23` and `lm_heads`, breaking feature alignment between adapted layers `0..21` and reset top layers. During the 1-epoch recovery run at `lr=6e-5`, `eval_loss` got *worse* (`4.4851 -> 4.4861`), leaving misaligned weights merged into `outputs/final_model_v5` (`0.1691%` net weight delta).
3. **Destructive waveform pause splicing (`compact_training_waveform`)**: Cutting internal silences (`trigger_s=0.28s`, `max_keep_s=0.18s`) out of training audio introduced abrupt acoustic jumps and taught the decoder to swallow words and emit early EOS on multi-sentence turns.
4. **Caption & prompt mismatch**: Novel verbose prefixes (`V5_SPEAKER_SIGNATURES`), synthetic punctuation duplication (`punct_human`), and unbalanced mode buckets (e.g., `soft` had 1 clip) conflicted with the base model's pretrained T5 caption space.
5. **No raw single-shot evaluation gate**: Evaluations previously ran through `inference.py`'s 6-retry + sentence-splitting + silence-compaction wrapper, masking the underlying model degradation.

---

## Target Architecture & Training Design

### 1. Dataset: Full 15.35h Multi-Speaker Kannada + Kanglish Corpus

Use the exact 21 shards already validated locally (and available directly on HF Hub from Kaggle):

- **`ai4bharat/IndicVoices_R` (14 shards — 3,897 clips / 9.66h)** `Kannada/train-{00001,00005,00007,00010,00013,00028,00035,00042,00047,00048,00049,00051,00054,00058}-of-00061.parquet`
- **`ai4bharat/Rasa` (6 train shards + 1 test shard — 3,271 clips / 5.69h)** Train: `Kannada/train-{00004,00005,00030,00031,00032,00033}-of-00059.parquet` (`2,327 Male`, `944 Female`) Held-out Eval: `Kannada/test-00004-of-00007.parquet` + stratified held-out `IndicVoices_R` speakers/clips (\~150–200 eval clips total).

**Cleaning & Audio Rules (No Destructive Splicing)**:

- Filter `IndicVoices_R` cleanly: duration `2.0s–14.0s`, `SNR >= 30 dB`, `CER <= 0.05`, drop Hindi-bleed/corrupt transcripts, and drop clips with severe internal dead-air stalls (`> 0.75s`) rather than splicing waveforms.
- Trim only leading/trailing silence (`> 150ms`) with smooth `20ms` cosine edge fades.
- Keep `Rasa` studio clips (`2.0s–14.0s`) across styles (`CONV`, `PROPER NOUN`, `BOOK`, `ALEXA`, `HAPPY`, `SAD`, `ANGER`, `SURPRISE`, `FEAR`, etc.).
- Apply clean **Kanglish code-switch augmentation** (\~20–25% of matching clips, replacing Kannada-script English loanwords with natural Latin-script loanwords like `meeting`, `office`, `client`, `bank`, `account`, `OTP`, `KYC`, `loan`, `payment`, `call`, `update`) so mixed-script Kanglish pronunciation is learned directly in the model weights.
- Remove synthetic punctuation duplication (`punct_human`).

### 2. Base-Aligned Speaker & Style Captions

- Keep captions concise and aligned with `ai4bharat/indic-parler-tts-pretrained`'s native distribution: `"{speaker_phrase} speaks in a {style} tone at a {pace} pace. Very clear, close-sounding recording with no background noise."`
- **Native anchors**: Map `Rasa` Male -> `Suresh` and `Rasa` Female -> `Anu` to strengthen the base model's best existing Kannada voices (`17.2%` raw CER baseline).
- **Urban multi-speaker diversity**: Map high-count clean `IndicVoices_R` speakers (`>= 40` clean clips) to consistent named voices (`Nandini`, `Bhavana`, `Karthik`, `Darshan`) and remaining clean urban speakers to gender-matched descriptive phrases (`"A natural urban Kannada male/female speaker"`).

### 3. Cloud Full-Decoder Fine-Tuning on Kaggle (`NvidiaTeslaT4` — 2x T4 16GB)

- Update `kaggle_job/train_pipeline.py` (pushed via existing `deploy_kaggle.py` to `nandan0d14/indic-parler-tts-kannada-pranav`):

  - **Starting weights**: Clean `ai4bharat/indic-parler-tts-pretrained` (zero legacy V5 adapter weights).
  - **Trainable parameters**: Unfreeze **100% of `model.decoder`** (all 24 layers `0..23`, `self_attn`, `encoder_attn`, `fc1`/`fc2`, AND all 9 `lm_heads` — `~580M` params) so every layer co-adapts cleanly end-to-end with zero layer zeroing.
  - **Frozen / offloaded modules**: Keep `model.text_encoder` (`flan-t5-large`) frozen; pre-encode DAC codes (`ylacombe/dac_44khz`) once to disk/RAM and free DAC VRAM before training.
  - **Precision & Memory**: T4 (`sm_75`) uses `fp16` autocast + `torch.cuda.amp.GradScaler` + gradient checkpointing + `AdamW` (or `bitsandbytes` `AdamW8bit` if present; \~10–11.5 GB VRAM fits cleanly on 16 GB T4, or DDP across 2x T4).
  - **Hyperparameters**: `lr = 2e-5`, 10% linear warmup + cosine decay, `weight_decay = 0.01`, `max_grad_norm = 1.0`, effective batch size `32` (`bs=2, grad_accum=16` on 1x T4 or `bs=2, grad_accum=8` across 2x T4), `3–4` epochs.
  - **Checkpointing**: Compute held-out `eval_loss` at step 0 and at the end of every epoch; save and push to private HF Hub **only** when `eval_loss` strictly improves over step 0 and previous best.

### 4. Strict Raw Single-Shot Verification Gate

Before promoting any checkpoint into `outputs/final_model_v5`:

1. Confirm held-out `eval_loss` drops materially below step-0 base `eval_loss`.

2. Run **raw single-shot `model.generate()`** (zero `inference.py` retries, splitting, or transliteration) on:

   - The 7-turn 1-minute loan call (`Suresh` & `Anu`) — target **raw CER meaningfully below raw base `17.2%`** (and drastically better than old V5's `49.2%`).
   - All 6 short demos (`01_local_spoken_kannada` through `06_standard_formal_kannada`, including mixed-script Kanglish and ottakshara twisters).

3. Compare raw base vs. new raw fine-tuned audio side-by-side by ear; only promote to `outputs/final_model_v5` once both quantitative metrics and human listening confirm clear improvement.

---

## Execution Steps

1. Refactor `kaggle_job/train_pipeline.py` with the 14 `IndicVoices_R` + 6 `Rasa` train shard loader, clean filtering (no pause splicing), Kanglish augmentation, and base-aligned captions.
2. Implement the end-to-end full-decoder training loop (`fp16` + `GradScaler` + gradient checkpointing + `lr=2e-5` cosine schedule + strict best-`eval_loss` saving + private HF Hub backup).
3. Run `deploy_kaggle.py preflight` and `deploy_kaggle.py push` to launch training on Kaggle `NvidiaTeslaT4`, then monitor via `deploy_kaggle.py watch`.
4. Pull logs, metrics, and trained checkpoint locally via `deploy_kaggle.py pull` / HF Hub.
5. Run the raw single-shot benchmark (`v5_raw_1min_demo.wav` + 6 short demos) and compute Whisper Kannada CER vs. raw base (`17.2%`).
6. Upon passing both metric and listening checks, replace `outputs/final_model_v5` in-place and refresh showcase demos.
