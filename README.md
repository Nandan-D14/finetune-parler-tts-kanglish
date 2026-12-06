# Kannada & Kanglish Parler-TTS Fine-Tuning (`kannada-parler-tts-v5`)

Fine-tuning, inference, ASR verification, and FastAPI Web Studio for **Kannada and code-mixed Kanglish** speech synthesis built on [`ai4bharat/indic-parler-tts-pretrained`](https://huggingface.co/ai4bharat/indic-parler-tts-pretrained).

> **Note:** Model weights (`*.safetensors`) are hosted separately on Hugging Face (`REXX-NEW/kannada-parler-tts-v5`) and are excluded from this repository.

---

## Key Features

- **Dual-Tokenizer Indic Parler-TTS Pipeline**:
  - **Prompt tokenizer** (`LlamaTokenizer`, 90,714 BPE tokens including 2,991 native Kannada-script tokens) for Kannada/Kanglish text.
  - **Description tokenizer** (`google/flan-t5-large`, 32,128 tokens) for English voice/style captions.
  - **Audio codec**: `ylacombe/dac_44khz` (9 codebooks, 44,100 Hz).
- **Local 6 GB VRAM LoRA Training (`v1`–`v5`)**: Precomputes DAC tokens offline, trains decoder LoRA in `bfloat16` with gradient checkpointing, and merges adapters into standalone checkpoints.
- **Dynamic Kannada & Kanglish Inference**:
  - Kanglish phonetic normalization (`KYC`, `OTP`, `meeting`, `update`, etc. → Kannada script).
  - Inline prosody & pause tags: `[normal]`, `[fast]`, `[slow]`, `[loud]`, `[soft]`, `[happy]`, `[sad]`, `[anger]`, `[surprise]`, `[fear]`, `[pause:0.4]`.
  - Multi-candidate retry scoring with **Whisper Kannada ASR** (`vasista22/whisper-kannada-small`) CER verification, silence compaction, and voice-fingerprint consistency.
- **FastAPI Web Studio & REST API**: Includes `/api/tts`, `/api/dialogue`, `/api/speakers`, `/api/health`, and interactive `/` (Studio) and `/simple` web UIs.
- **Kaggle GPU Automation**: Self-contained Kaggle training script and CLI deployment helper (`deploy_kaggle.py`).

---

## Repository Structure

```text
.
├── agent.md                       # Pipeline architecture, constraints & evaluation rules
├── config.json                    # Model architecture config (ParlerTTS + T5 + DAC 44.1 kHz)
├── tokenizer.json / .model        # 90,714-token Kannada/Indic prompt tokenizer
├── reports/                       # Evaluation metrics, ASR audits, and planning docs
└── code/
    ├── inference.py               # Backward-compatible CLI entrypoint for inference
    ├── local_train_6gb.py         # Backward-compatible CLI entrypoint for v1–v5 training
    ├── tts_server_v5.py           # Backward-compatible CLI entrypoint for FastAPI studio
    ├── check_audio_asr.py         # Whisper Kannada ASR verifier & CER computation
    ├── deploy_kaggle.py           # Kaggle kernel push/watch/pull helper
    ├── upload_to_hf.py            # Upload merged checkpoint + code to private HF repo
    ├── test_sentences_kn.json     # Fixed 20-sentence Kannada evaluation set
    ├── colab_speech_to_speech.ipynb
    ├── kaggle_job/
    │   ├── kernel-metadata.json
    │   └── train_pipeline.py      # Self-contained Kaggle DDP training & eval pipeline
    └── kannada_tts/               # Modular Python package
        ├── inference/             # presets, text, audio, synthesizer, showcases, cli
        ├── server/                # schemas, engine, app, templates (studio.html, simple.html)
        └── training/              # config, utils, model, v1..v5, cli
```

---

## Setup

### 1. Environment & Dependencies
Python 3.10+ with PyTorch (CUDA recommended for training and fast synthesis):

```bash
pip install torch transformers accelerate peft soundfile scipy pyarrow huggingface_hub fastapi uvicorn pydantic
pip install git+https://github.com/huggingface/parler-tts.git
```

### 2. Authentication
Set your Hugging Face token via environment variable (never commit `.env` or tokens):

```powershell
# PowerShell
$env:HF_TOKEN = "hf_your_token_here"
```

Or log in with the Hugging Face CLI:

```bash
hf auth login
```

### 3. Download Model Weights (Optional, for Local Inference)
```bash
hf download REXX-NEW/kannada-parler-tts-v5 --local-dir code/outputs/final_model_v5
```

---

## Usage

Run all commands from the `code/` directory:

```bash
cd code
```

### Inference CLI
Synthesize a single Kannada/Kanglish prompt:
```bash
python inference.py --speaker-name Bhavana --text "ನಮಸ್ಕಾರ, ಇವತ್ತು meeting ಎಷ್ಟು ಗಂಟೆಗೆ ಇದೆ?" --out out.wav
```

Use inline dynamic tags:
```bash
python inference.py --speaker-name Karthik --text "[normal] ನಮಸ್ಕಾರ! [fast] ಇವಾಗ್ಲೇ ಬರ್ತಿದ್ದೀನಿ. [pause:0.4] [slow] ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮಾತಾಡೋಣ." --out dynamic.wav
```

Run showcase presets (`--v5-showcase`, `--demo`, `--loan-call-1min`, `--emotion-showcase`):
```bash
python inference.py --v5-showcase
```

### FastAPI Web Studio
```bash
python tts_server_v5.py --model outputs/final_model_v5 --host 127.0.0.1 --port 8000
```
- Full Studio UI: `http://127.0.0.1:8000/`
- Simple UI: `http://127.0.0.1:8000/simple`
- API docs: `http://127.0.0.1:8000/docs`

### Local 6 GB VRAM Training
Run a 1-step VRAM smoke test before training:
```bash
python local_train_6gb.py --smoke-test
```

Run the V5 pipeline (or `--version v1|v2|v3|v4|v5`):
```bash
python local_train_6gb.py --version v5
```

### Kaggle GPU Training
Push and monitor the self-contained `kaggle_job/` pipeline:
```bash
python deploy_kaggle.py push
python deploy_kaggle.py watch --skip-weights
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
