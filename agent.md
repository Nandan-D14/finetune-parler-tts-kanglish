# Agent Instructions: Indic Parler-TTS Single-Speaker Fine-Tuning

## Mission
Fine-tune `ai4bharat/indic-parler-tts` (starting from `ai4bharat/indic-parler-tts-pretrained` after verifying its model card and `config.json`) for a target Indic language and single-speaker voice using `huggingface/parler-tts` (`training/run_parler_tts_training.py` via `accelerate`).

---

## Hard Constraints & Gates

1. **Hardware Gate & 6 GB Local LoRA Mode**
   - Run `nvidia-smi` before installing heavy training dependencies or starting preprocessing.
   - Report GPU model, total VRAM, free VRAM, and `bf16` support (Ampere SM80+ supports `bf16`; older architectures like T4/P100/V100 require `fp16`).
   - **Full-Parameter Fine-Tuning** (`training/run_parler_tts_training.py`) requires **>= 16 GB VRAM**.
   - **Local 6 GB Ampere Override (`local_train_6gb.py` on RTX 3050 6GB)**: When explicitly requested to run locally on a 6 GB `bf16` GPU, never run full-parameter AdamW (which OOMs at >8.4 GB). Instead:
     1. Precompute 44.1 kHz DAC 9-codebook tokens offline first and unload `DacModel` from VRAM.
     2. Load `ParlerTTSForConditionalGeneration` in `torch.bfloat16` (`low_cpu_mem_usage=True`), drop `audio_encoder` during training, freeze `text_encoder`, enable `gradient_checkpointing` + `sdpa` + `dataloader_num_workers=0` (for low Windows RAM), and attach `peft` LoRA (`r=32, alpha=64`) to decoder linear layers (`q_proj, k_proj, v_proj, out_proj, fc1, fc2, lm_heads`).
     3. Run a 1-step VRAM smoke test (`--smoke-test`) and report exact peak MiB before starting multi-epoch training, then `merge_and_unload()` back into a standalone `ParlerTTSForConditionalGeneration` checkpoint.

2. **Dataset License & Quality Gate**
   - Verify dataset license (e.g., CC BY 4.0, CC0, or explicit voice-owner consent for custom recordings) before training. Watch for ShareAlike (`CC BY-SA`) or Non-Commercial (`CC BY-NC`) restrictions if commercial use is intended.
   - **STOP and ask** if the dataset license, speaker consent, sampling rate (<16 kHz upsampled artifacts), noise floor, or transcript alignment is unclear or degraded.

3. **Authentication & Security**
   - Both `ai4bharat/indic-parler-tts-pretrained` and `ai4bharat/indic-parler-tts` are gated (`Apache-2.0`, auto-gated on Hugging Face).
   - Read authentication strictly from the `HF_TOKEN` environment variable (`os.environ["HF_TOKEN"]`). Never hardcode, print, or commit tokens.

4. **Zero-Guessing Tokenizer & Codec Rule**
   - Indic Parler-TTS uses **two distinct tokenizers** (one for the English style description, one for the Indic/multilingual text prompt).
   - **NEVER guess tokenizer names.** Download/read `config.json` from the chosen base checkpoint first and extract:
     - `description_tokenizer_name`: `config["text_encoder"]["_name_or_path"]` (expected: `google/flan-t5-large`).
     - `prompt_tokenizer_name`: the checkpoint repository itself (`ai4bharat/indic-parler-tts-pretrained`), verified against `tokenizer_config.json` and `config["vocab_size"]` / decoder prompt embedding size.
     - `feature_extractor_name`: verify `config["audio_encoder"]["_name_or_path"]` (expected: `ylacombe/dac_44khz`, 44,100 Hz).
   - Known failure modes to prevent:
     - Passing only `--description_tokenizer_name` causes `run_parler_tts_training.py` to default `prompt_tokenizer_name` to `flan-t5-large`, collapsing Indic script characters into `<unk>` or causing vocab/embedding mismatches.
     - Passing `ai4bharat/indic-parler-tts-pretrained` as `--description_tokenizer_name` mismatches the frozen `flan-t5-large` text encoder.
     - `TypeError: DacModel.encode() got an unexpected keyword argument 'bandwidth'`: `ModelArguments` defaults `bandwidth=6` (for EnCodec), whereas `ylacombe/dac_44khz` does not take `bandwidth`. Ensure `run_parler_tts_training.py` guards `bandwidth` with `if "bandwidth" in encoder_signature:`.
     - `TypeError: 'NoneType' object is not subscriptable` or `ratio` / `max_length` crashes: caused by broken `id_column_name` joins between separate audio and metadata datasets, corrupt/empty audio arrays, wrong sampling rate, or clips exceeding `max_length` (2580 DAC tokens). Prevent this by building a single unified Hugging Face Dataset containing `audio`, `text`, and `text_description` on disk before training.

5. **Honest Evaluation Rule**
   - Never claim fine-tuning succeeded based solely on training loss.
   - Generate audio on a fixed ~20-sentence evaluation set **before** training (baseline checkpoint) and **after** training (fine-tuned checkpoint).
   - Report objective metrics (character/word error rate via an Indic-capable ASR model, duration/truncation checks, speaking-rate stability) alongside listening-test observations, explicitly calling out any regressions (e.g., metallic artifacts, prosody flatness, word skipping, trailing babble, or catastrophic forgetting).

---

## Required Project Inputs

Confirm these values before executing the pipeline:
- `TARGET_LANGUAGE`: Language name and ISO code (e.g., Hindi `hi`, Kannada `kn`, Tamil `ta`, Telugu `te`).
- `TARGET_SCRIPT`: Native script used in transcripts (e.g., Devanagari, Kannada, Tamil, Telugu). Confirm whether transcripts contain code-mixed Latin words or unexpanded digits.
- `SPEAKER_NAME`: A unique trigger name for captions. Avoid colliding with the 69 built-in Indic Parler-TTS speaker names (such as `Rohit`, `Divya`, `Suresh`, `Anu`, `Jaya`, `Prakash`, `Aditi`, etc.) unless intentionally overriding an existing voice.
- `DATA_SOURCE`: Local path or Hugging Face dataset ID, total duration (hours), original sampling rate, and license.

---

## Execution Workflow

### Step 1: Environment & Hardware Audit
1. Check GPU availability and VRAM via `nvidia-smi`.
2. Verify `HF_TOKEN` is set and has accepted access to `ai4bharat/indic-parler-tts-pretrained` (and `ai4bharat/indic-parler-tts` if used for baseline comparison).
3. Clone `https://github.com/huggingface/parler-tts.git` and install editable training dependencies (`pip install -e .[train]`).
4. Fetch and inspect `config.json` of `ai4bharat/indic-parler-tts-pretrained` via `huggingface_hub.hf_hub_download`. Log exact `text_encoder._name_or_path`, `audio_encoder._name_or_path`, `sampling_rate`, `num_codebooks`, and prompt tokenizer details.
5. Inspect `training/run_parler_tts_training.py` around `apply_audio_decoder` to confirm `bandwidth` is only passed when `"bandwidth" in encoder_signature`. Patch locally if missing and log the diff.

### Step 2: Dataset Validation, Cleaning & Resampling
1. Load raw audio + transcripts and audit:
   - Total clips, total hours, min/median/p95/max duration, sampling rate distribution, mono vs. stereo channels, peak clipping, leading/trailing silence, and DC offset.
2. Clean and normalize transcripts:
   - Drop rows with missing/empty audio or empty transcripts.
   - Normalize Unicode (`NFC`), expand digits/abbreviations into target script words where needed, strip unsupported control characters, and verify script consistency (flag unexpected scripts or untransliterated English if unintended).
   - Check character-per-second rate (`len(text) / duration_sec`) and drop outlier clips indicating misaligned or truncated transcripts.
3. Filter durations:
   - Drop clips `< 2.0s` (`min_duration_in_seconds=2.0`) and `> 20.0s` (`max_duration_in_seconds=20.0`) to avoid DAC `max_length=2580` overflow and VRAM spikes.
4. Resample and format audio:
   - Convert stereo to mono if needed.
   - Trim excessive dead silence (>0.5s) at clip boundaries while preserving natural breath pauses (~0.1–0.2s).
   - Resample cleanly to **44,100 Hz** (matching `ylacombe/dac_44khz`). If source audio is 16 kHz, warn the user that high-frequency energy above 8 kHz is absent.
5. Split deterministically:
   - Hold out a stratified `eval` split (e.g., 5% or 50–100 utterances, zero text overlap with `train`) + a fixed 20-sentence test prompt list covering short phrases, long sentences, numbers, questions, emotions/punctuation, and hard consonant clusters in `TARGET_SCRIPT`.

### Step 3: Caption (Description) Generation
Choose one approach depending on dataset acoustic variance:
- **Option A — `dataspeech` Acoustic Annotation (Preferred when pace, pitch, or room acoustics vary across clips)**:
  - Run the `huggingface/dataspeech` pipeline (`main.py` + pitch/SNR/speaking-rate tagging) to measure per-clip speaking rate, pitch, SNR, and reverberation, then map to natural-language English captions prefixed with `SPEAKER_NAME` (e.g., `"<SPEAKER_NAME>'s voice is clear and close-sounding, speaking at a moderate pace with a slightly high pitch and almost no background noise."`).
- **Option B — Controlled Single-Speaker Templates (Acceptable when studio acoustics and delivery are uniform)**:
  - Measure clip speaking rate (characters/syllables per second -> slow / moderate / fast) and combine with 3–5 natural English phrasings anchored to `SPEAKER_NAME` and true recording quality (e.g., `"very clear audio"` only if SNR is genuinely studio-clean; do not label noisy/16kHz audio as `"very clear audio"`).
- Merge `audio`, `text` (prompt in Indic script), and `text_description` (English caption) into a single Hugging Face `DatasetDict` (`train`, `eval`) so `--train_metadata_dataset_name` is unnecessary.
- Tokenize a sample batch with both tokenizers before training to verify zero `<unk>` collapse on Indic prompts and valid token lengths.

### Step 4: Baseline Sample Generation (Pre-Training)
Before updating any weights:
1. Run inference on the fixed ~20 test sentences using the base checkpoint (`ai4bharat/indic-parler-tts-pretrained`, and optionally `ai4bharat/indic-parler-tts` with a reference Indic speaker) to establish pre-training audio baselines in `outputs/eval_samples/baseline/`.

### Step 5: Fine-Tuning via `accelerate`
1. Precompute and cache DAC audio codes (`--temporary_save_to_disk` and `--save_to_disk`) so retries do not re-encode audio.
2. Configure hyperparameters matched to single-speaker fine-tuning (avoiding the high scratch-training LR `9.5e-4`):
   - `--model_name_or_path "ai4bharat/indic-parler-tts-pretrained"`
   - `--feature_extractor_name "ylacombe/dac_44khz"`
   - `--description_tokenizer_name "<exact value from config.json>"`
   - `--prompt_tokenizer_name "ai4bharat/indic-parler-tts-pretrained"`
   - `--freeze_text_encoder true` (keeps Flan-T5-Large frozen; saves VRAM and preserves English caption conditioning)
   - `--gradient_checkpointing true`
   - `--per_device_train_batch_size 2` (or `1` on 16 GB VRAM)
   - `--gradient_accumulation_steps 8` to `16` (effective batch size 16–32)
   - `--learning_rate 5e-5` to `1e-4` (single-speaker fine-tuning range; use `constant_with_warmup` or `cosine` with 5–10% warmup steps)
   - `--num_train_epochs`: scale to dataset size (~10–20 epochs for 1–3h; ~5–10 epochs for 5–15h; monitor eval loss to stop before overfitting/memorization)
   - `--dtype "bfloat16"` on Ampere+ GPUs, else `"float16"`
   - `--attn_implementation "sdpa"`
   - `--group_by_length true`
   - Note on in-loop ASR eval: `run_parler_tts_training.py` defaults `asr_model_name_or_path` to English-only `distil-whisper/distil-large-v2` and loads CLAP + Whisper onto GPU during `predict_with_generate`. On 16–24 GB GPUs or non-English targets, either set a multilingual Whisper checkpoint or disable in-loop generation (`--predict_with_generate false`) during training and run Indic ASR + listening evaluation per saved checkpoint offline.
3. Log training loss, eval loss, learning rate, grad norm, and peak GPU VRAM (`nvidia-smi` / PyTorch memory stats) to local logs and/or Weights & Biases (`--report_to "wandb"`).

### Step 6: Post-Training Evaluation & Regression Check
1. Generate the exact same ~20 test sentences from the fine-tuned checkpoint(s) into `outputs/eval_samples/finetuned/` using fixed seeds and matching caption prompts with `SPEAKER_NAME`.
2. Evaluate and compare pre vs. post:
   - **Intelligibility**: Transcribe generated clips with an Indic ASR model (e.g., AI4Bharat `IndicConformer` / `IndicWhisper` or `openai/whisper-large-v3`) and compute CER/WER against target prompts.
   - **Speaker Similarity**: Compute cosine similarity between generated audio and held-out ground-truth speaker clips using a speaker verification embedding model (e.g., `wavlm-base-plus-sv` / `ecapa-tdnn`).
   - **Acoustic Quality & Failure Modes**: Check for clipping, early cutoff, trailing hallucinations/silence, robotic/metallic buzzy DAC artifacts, or loss of punctuation pauses.
   - Report all metrics and honest failure cases side-by-side.

### Step 7: Packaging & Inference Script
1. Save the best verified model checkpoint, `config.json`, `generation_config.json`, and prompt tokenizer files cleanly to `outputs/final_model/`.
2. Write a minimal standalone `inference.py` script that:
   - Loads `ParlerTTSForConditionalGeneration` from `outputs/final_model/`.
   - Loads the prompt tokenizer from `outputs/final_model/` and description tokenizer dynamically via `model.config.text_encoder._name_or_path`.
   - Synthesizes speech at `model.config.sampling_rate` (44,100 Hz) with `SPEAKER_NAME` and writes `.wav` output.
