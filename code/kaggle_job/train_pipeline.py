import difflib
import gc
import glob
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

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_datasets")
os.environ.setdefault("TORCH_HOME", "/tmp/torch_cache")
os.environ.setdefault("TMPDIR", "/tmp")
os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
TMP_ROOT = Path("/tmp/kannada_v7_fix_stage2")
LOG_FILE = WORK_DIR / "pipeline.log"

# Stage-2 direct refinement of your existing V7 model (preserving its human vocal style while fixing pronunciation, fluency & voice lock)
START_MODEL_ID = "REXX-NEW/indic-parler-tts-kannada-v7-dynamic"
RASA_DATASET_ID = "ai4bharat/Rasa"
IV_DATASET_ID = "ai4bharat/IndicVoices_R"
ASR_MODEL_ID = "vasista22/whisper-kannada-small"
SV_MODEL_ID = "microsoft/wavlm-base-plus-sv"
HUB_REPO_SUFFIX = "indic-parler-tts-kannada-v7-fixed"

# Scan all 61 IndicVoices_R shards ONLY for the 4 pure single-speaker IDs (ZERO mixed UrbanMale/UrbanFemale voice bleed!)
IV_ALL_SHARDS = list(range(61))
RASA_TRAIN_SHARDS = [0, 1, 2, 3, 4, 5, 6, 7, 30, 31, 32, 33]
RASA_TEST_SHARDS = ["Kannada/test-00004-of-00007.parquet"]

PRIMARY_HUMAN_SPEAKERS = {
    "S4258703800390358": ("Nandini", "Female"),
    "S4256696800330352": ("Bhavana", "Female"),
    "S4259673400363343": ("Karthik", "Male"),
    "S4259355200305603": ("Darshan", "Male"),
}

PRIMARY_UPSAMPLE = {
    "Karthik": 6,
    "Nandini": 6,
    "Bhavana": 3,
    "Darshan": 3,
}

# Crisp pronunciation + expressive Rasa anchors (ZERO monotone WIKI / NEWS!)
RASA_ANCHOR_CAPS = {
    "PROPER NOUN": ("crisp", 220),
    "CONV": ("natural", 240),
    "BOOK": ("story", 140),
    "ALEXA": ("crisp", 110),
    "HAPPY": ("HAPPY", 90),
    "SAD": ("SAD", 60),
    "SURPRISE": ("SURPRISE", 60),
    "ANGER": ("loud", 60),
}

MIN_DUR_SEC = 2.0
MAX_DUR_SEC = 13.5
MAX_PRIMARY_GAP_SEC = 0.32
MAX_ANCHOR_GAP_SEC = 0.30
MAX_KANGLISH_AUG_RATIO = 0.35
SEED = 42

V5_SLUR_RE = re.compile(r"(ವೆಕ್ತಿ|ತಷ್ಣ|ಯೋಳ್|ಸಂದರ್ಬ|ಪ್ರಾರಂಬ|ಸುಲ್ಬ|ಉಡುಕ್ತಾ)")

HINDI_BLEED_RE = re.compile(
    r"(ಮತ್ಲಬ್|ಅಚ್ಛಾ|ಭೈಯಾ|ಲೇಖಿನ್|ಯಾನಿ|ಅಸಲಿ|ಬಿಲ್ಕುಲ್|ಶಾಯದ್|ಜರೂರ್|ನಹೀಂ|"
    r"(?<![\u0C80-\u0CFF])ಕ್ಯಾ(?=[\s,?.!]|$)|(?<![\u0C80-\u0CFF])ಅರೆ(?=[\s,?.!]|$))"
)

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
    "ಲೋನ್": "loan",
    "ಕ್ಲೈಂಟ್": "client",
    "ಲ್ಯಾಪ್‌ಟಾಪ್": "laptop",
    "ಲ್ಯಾಪ್ಟಾಪ್": "laptop",
    "ಕಾಲ್": "call",
    "ಇಮೇಲ್": "email",
    "ಕಾರ್ಡ್": "card",
    "ಸ್ಟೇಟಸ್": "status",
    "ಪ್ರಾಬ್ಲಮ್": "problem",
    "ರೆಡಿ": "ready",
    "ಫ್ರೀ": "free",
    "ಪ್ಲಾನ್": "plan",
    "ಆಫರ್": "offer",
    "ರೇಟ್": "rate",
    "ಲಿಮಿಟ್": "limit",
    "ಅಮೌಂಟ್": "amount",
    "ಪ್ರೋಸೆಸ್": "process",
    "ಸೇವ್": "save",
    "ಫಾಲೋ": "follow",
    "ಪ್ಲಸ್": "plus",
    "ಸರ್": "sir",
    "ಮೇಡಂ": "madam",
    "ಬ್ರಾಂಚ್": "branch",
    "ಓಟಿಪಿ": "OTP",
    "ಒಟಿಪಿ": "OTP",
    "ಕೆವೈಸಿ": "KYC",
    "ಇಎಂಐ": "EMI",
    "ಯುಪಿಐ": "UPI",
    "ಆ್ಯಪ್": "app",
    "ಲಿಂಕ್": "link",
    "ಬಿಲ್": "bill",
    "ಚಾರ್ಜ್": "charge",
    "ರೀಫಂಡ್": "refund",
}

RAW_LOAN_TURNS_BASE = [
    "ನಮಸ್ಕಾರ ಸರ್, ನಾನು {NAME} ಮಾತಾಡ್ತಿರೋದು ಕರ್ನಾಟಕ ಫೈನಾನ್ಸ್ ಬ್ಯಾಂಕ್ ಕಡೆಯಿಂದ. ಇವಾಗ ಮಾತಾಡೋಕೆ ನಿಮಗೆ ಎರಡು ನಿಮಿಷ ಫ್ರೀ ಟೈಮ್ ಇದ್ಯಾ ಸರ್?",
    "ಥ್ಯಾಂಕ್ ಯು ಸರ್! ಆಕ್ಚುವಲಿ ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್ ಟ್ರಾನ್ಸಾಕ್ಷನ್ ಮತ್ತೆ ಕ್ರೆಡಿಟ್ ಪ್ರೊಫೈಲ್ ತುಂಬಾ ಚೆನ್ನಾಗಿರೋದ್ರಿಂದ, ನಿಮಗೆ ಒಂದು ಸ್ಪೆಷಲ್ ಪ್ರೀ ಅಪ್ರೂವ್ಡ್ ಪರ್ಸನಲ್ ಲೋನ್ ಆಫರ್ ಬಂದಿದೆ ಸರ್.",
    "ಸರ್ ನಿಮಗೆ ಅಂದಾಜು ಎಷ್ಟು ಅಮೌಂಟ್ ಅವಶ್ಯಕತೆ ಇರಬಹುದು ಅಂತ ಹೇಳ್ತೀರಾ? ಒಂದು ಐದು ಲಕ್ಷ ಸಾಕಾಗುತ್ತಾ ಅಥವಾ ಎಂಟರಿಂದ ಹತ್ತು ಲಕ್ಷದವರೆಗೂ ನೋಡ್ತಿದ್ದೀರಾ ಸರ್?",
    "ಸರಿ ಸರ್, ಏಳು ಲಕ್ಷ ಅಂದ್ರೆ ಆರಾಮಾಗಿ ಇವತ್ತೇ ಸ್ಯಾಂಕ್ಷನ್ ಮಾಡ್ಕೊಡ್ಬಹುದು ಸರ್, ನಿಮಗೆ ಎಲಿಜಿಬಿಲಿಟಿ ಕೂಡ ಫುಲ್ ಕ್ಲಿಯರ್ ಆಗಿದೆ.",
    "ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಬಗ್ಗೆ ಹೇಳ್ಬೇಕಂದ್ರೆ ಸರ್, ನಿಮಗೆ ವರ್ಷಕ್ಕೆ ಕೇವಲ ಹತ್ತು ಪಾಯಿಂಟ್ ಐದು ಪರ್ಸೆಂಟ್ ಇಂದ ಸ್ಟಾರ್ಟ್ ಆಗುತ್ತೆ, ಮಾರ್ಕೆಟ್‌ನಲ್ಲಿ ಇದು ತುಂಬಾ ಕಡಿಮೆ ರೇಟ್ ಸರ್.",
    "ಪರ್ಫೆಕ್ಟ್ ಸರ್! ಇದಕ್ಕೆ ಫಿಸಿಕಲ್ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಏನೂ ಕೊಡೋ ಬೇಕಾಗಿಲ್ಲ, ಬರೀ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ಮತ್ತೆ ಆಧಾರ್ ಒಟಿಪಿ ಮುಖಾಂತರ ಆನ್‌ಲೈನ್ ಕೆವೈಸಿ ಮಾಡಿದ್ರೆ ಸಾಕು, ಎರಡೇ ಗಂಟೇಲಿ ಅಮೌಂಟ್ ನಿಮ್ಮ ಅಕೌಂಟ್‌ಗೆ ಕ್ರೆಡಿಟ್ ಆಗುತ್ತೆ.",
    "ನಿಮಗೆ ಯಾವ ಟೈಮ್ ಓಕೆ ಅಂತ ಮೆಸೇಜ್ ಮಾಡಿದ್ರೆ ನಾನೇ ಕಾಲ್ ಬ್ಯಾಕ್ ಮಾಡಿ ಸ್ಟೆಪ್ ಬೈ ಸ್ಟೆಪ್ ಪ್ರೋಸೆಸ್ ಕಂಪ್ಲೀಟ್ ಮಾಡ್ಕೊಡ್ತೀನಿ ಸರ್. ನಿಮ್ಮ ಅಮೂಲ್ಯವಾದ ಸಮಯ ಕೊಟ್ಟಿದ್ದಕ್ಕೆ ತುಂಬಾ ಧನ್ಯವಾದಗಳು ಸರ್, ಒಳ್ಳೆ ದಿನ ಆಗ್ಲಿ, ನಮಸ್ಕಾರ!",
]

RAW_DEMO_SAMPLES = [
    ("01_local_spoken_kannada", "Karthik", "natural", "ಏನ್ ಮಚ್ಚಾ, ಇವತ್ತು ಸಂಜೆ ಫ್ರೀ ಇದ್ದೀಯಾ? ಬಾ ಕಾಫಿ ಕುಡ್ಕೊಂಡು ಸ್ವಲ್ಪ ಆರಾಮಾಗಿ ಮಾತಾಡೋಣ."),
    ("02_kanglish_mixed_script", "Nandini", "natural", "ಬ್ರೋ, ಇವತ್ತು client call ಸ್ವಲ್ಪ late ಆಗುತ್ತೆ, ನಾನು meeting ಮುಗಿಸಿ ಆಮೇಲೆ update ಮಾಡ್ತೀನಿ ಸರಿನಾ?"),
    ("03_kanglish_kannada_script", "Karthik", "crisp", "ಪ್ಲೀಸ್ ನನ್ನ ವಾಟ್ಸಾಪ್‌ಗೆ ಲೊಕೇಶನ್ ಶೇರ್ ಮಾಡು, ಇನ್ನ ಹತ್ತು ನಿಮಿಷದಲ್ಲಿ ಆಫೀಸ್ ರೀಚ್ ಆಗ್ತೀನಿ."),
    ("04_twisted_ottakshara_retroflex", "Nandini", "story", "ಸ್ವಚ್ಛಂದವಾಗಿ ಹಾರುವ ಹಕ್ಕಿಗಳ ಕಲರವ ಕೇಳಿ ಕೃಷ್ಣನ ಮನಸ್ಸಿಗೆ ಅತ್ಯಂತ ಉತ್ಸಾಹವಾಯಿತು, ಕಪ್ಪೆ ಕಪ್ಪು ಕುಪ್ಪಸ ಹಾಕಿ ಕುಪ್ಪಳಿಸಿತು."),
    ("05_expressive_happy_kannada", "Karthik", "HAPPY", "ವಾವ್ ಸೂಪರ್! ಕೊನೆಗೂ ನಮ್ಮ ಟೀಮ್ ಪ್ರಾಜೆಕ್ಟ್ ಸಕ್ಸಸ್ ಆಯ್ತು, ನಂಗೆ ತುಂಬಾನೇ ಖುಷಿ ಆಗ್ತಿದೆ ಕಣೋ!"),
    ("06_standard_formal_kannada", "Nandini", "crisp", "ಕರ್ನಾಟಕದಾದ್ಯಂತ ಇಂದು ತಂತ್ರಜ್ಞಾನ ಮತ್ತು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಕ್ಷೇತ್ರದಲ್ಲಿ ಹೊಸ ಸಂಶೋಧನೆಗಳು ವೇಗವಾಗಿ ನಡೆಯುತ್ತಿವೆ."),
]

DEMO_ASR_GT = {
    "02_kanglish_mixed_script": "ಬ್ರೋ, ಇವತ್ತು ಕ್ಲೈಂಟ್ ಕಾಲ್ ಸ್ವಲ್ಪ ಲೇಟ್ ಆಗುತ್ತೆ, ನಾನು ಮೀಟಿಂಗ್ ಮುಗಿಸಿ ಆಮೇಲೆ ಅಪ್‌ಡೇಟ್ ಮಾಡ್ತೀನಿ ಸರಿನಾ?",
}


def log(msg: str):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd, env=None, check=True):
    safe_parts = []
    skip_next = False
    for c in cmd:
        cs = str(c)
        if skip_next:
            safe_parts.append("***REDACTED***")
            skip_next = False
        elif cs in ("--token", "--hub_token"):
            safe_parts.append(cs)
            skip_next = True
        elif cs.startswith("hf_"):
            safe_parts.append("hf_***REDACTED***")
        else:
            safe_parts.append(cs)
    log("CMD: " + " ".join(safe_parts))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env or os.environ.copy(),
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        line_s = line.rstrip("\n")
        print(line_s, flush=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line_s + "\n")
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(safe_parts)}")
    return rc


def load_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok.startswith("hf_"):
        return env_tok
    for cand in glob.glob("/kaggle/input/**/hf_token.txt", recursive=True):
        val = Path(cand).read_text(encoding="utf-8").strip()
        if val.startswith("hf_"):
            os.environ["HF_TOKEN"] = val
            return val
    local_sec = Path(__file__).resolve().parent.parent / ".secrets" / "hf_token.txt"
    if local_sec.exists():
        val = local_sec.read_text(encoding="utf-8").strip()
        if val.startswith("hf_"):
            os.environ["HF_TOKEN"] = val
            return val
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret("HF_TOKEN").strip()
        if val.startswith("hf_"):
            os.environ["HF_TOKEN"] = val
            return val
    except Exception:
        pass
    raise RuntimeError("HF_TOKEN not found in env, /kaggle/input/**/hf_token.txt, or Kaggle Secrets.")


def run_nvidia_smi():
    os.environ["PATH"] = os.environ.get("PATH", "") + ":/usr/local/nvidia/bin:/opt/bin"
    smi = shutil.which("nvidia-smi")
    if smi:
        run_cmd([smi], check=False)
    else:
        log("nvidia-smi not found on PATH; verifying GPUs via torch.cuda.")


def bootstrap_environment():
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    log(f"=== STEP 0: Hardware & Runtime Check (Python {sys.version.split()[0]}) ===")
    run_nvidia_smi()

    import torch
    log(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | GPU count: {torch.cuda.device_count()}")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU attached to container!")
    for idx in range(torch.cuda.device_count()):
        free_b, total_b = torch.cuda.mem_get_info(idx)
        cap = torch.cuda.get_device_capability(idx)
        log(f"  GPU {idx}: {torch.cuda.get_device_name(idx)} (sm_{cap[0]}{cap[1]}) | Free: {free_b / (1024**3):.2f} GB / Total: {total_b / (1024**3):.2f} GB")

    parler_repo = TMP_ROOT / "parler-tts"
    if not parler_repo.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/huggingface/parler-tts.git", str(parler_repo)])

    log("=== Installing compatible dependencies without replacing CUDA PyTorch ===")
    py313_compat = ["audioop-lts", "standard-aifc", "standard-sunau"] if sys.version_info >= (3, 13) else []
    run_cmd([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.46.1",
        "huggingface_hub>=0.26.0,<1.0.0",
        "descript-audio-codec",
        "git+https://github.com/descriptinc/audiotools",
        "sentencepiece",
        "pyarrow",
        "soundfile",
        "scipy",
        "librosa",
        *py313_compat,
    ])
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(parler_repo)])
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "protobuf>=5.29.5"], check=False)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
    run_cmd([
        sys.executable, "-c",
        "from transformers import AutoModel, AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor, AutoModelForAudioXVector; "
        "from parler_tts import ParlerTTSForConditionalGeneration; "
        "print('V7FIX_IMPORTS_VERIFIED_OK')",
    ])


def parse_cer_value(raw_cer) -> float:
    if raw_cer is None:
        return 0.0
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(raw_cer))
    return float(m.group(1)) if m else 1.0


def pace_bucket(cps: float) -> str:
    if cps < 10.5:
        return "slow"
    if cps < 15.5:
        return "moderate"
    return "slightly fast"


def build_v7fix_caption(spk_name: str, mode_key: str, cps: float = 13.0) -> str:
    """Short, speaker-locked AI4Bharat-native caption (eliminates multi-speaker caption overlap & voice drift)."""
    pace = pace_bucket(cps)
    m = (mode_key or "natural").strip()
    if m == "HAPPY":
        return f"{spk_name} speaks cheerfully in a warm, lively and expressive happy tone at a {pace} pace. Very clear close-sounding audio with no background noise."
    if m == "SAD":
        return f"{spk_name} speaks softly in a gentle, calm and empathetic sad tone at a slow pace. Very clear close-sounding audio with no background noise."
    if m == "SURPRISE":
        return f"{spk_name} speaks in a lively, animated and surprised tone at a {pace} pace. Very clear close-sounding audio with no background noise."
    if m == "loud":
        return f"{spk_name} speaks in a firm, strong and emphatic voice at a {pace} pace with crisp pronunciation. Very clear close-sounding audio with no background noise."
    if m == "story":
        return f"{spk_name} speaks smoothly in a warm, expressive storytelling tone at a {pace} pace with clear pronunciation. Very clear close-sounding audio with no background noise."
    if m == "crisp":
        return f"{spk_name} speaks clearly in a natural, confident conversational tone at a {pace} pace with sharp pronunciation. Very clear close-sounding audio with no background noise."
    return f"{spk_name} speaks naturally in a warm, expressive and fluent conversational tone at a {pace} pace with crisp pronunciation. Very clear close-sounding audio with no background noise."


def maybe_kanglish_augment(text: str) -> str | None:
    swapped = text
    for kn_word, en_word in KANGLISH_LOANWORDS.items():
        if kn_word in swapped:
            swapped = re.sub(
                rf"(?<![\u0C80-\u0CFF]){re.escape(kn_word)}(?=[\s,?.!]|$)",
                en_word,
                swapped,
            )
    return swapped if swapped != text else None


def clean_fluent_audio(wav, sr: int, target_sr: int, max_gap_s: float):
    import numpy as np
    from scipy.signal import resample_poly

    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    if len(wav) < int(0.5 * sr):
        return None, 0.0

    hop = max(1, int(0.020 * sr))
    n_fr = len(wav) // hop
    if n_fr < 8:
        return None, 0.0

    frames = wav[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p88 = float(np.percentile(rms, 88))
    if p88 < 1e-4:
        return None, 0.0

    thr = max(0.003, p88 * 0.038)
    active = np.where(rms >= thr)[0]
    if len(active) < 6:
        return None, 0.0

    max_sil, cur_sil = 0, 0
    for k in range(int(active[0]), int(active[-1]) + 1):
        if rms[k] < thr:
            cur_sil += 1
            if cur_sil > max_sil:
                max_sil = cur_sil
        else:
            cur_sil = 0
    gap_s = max_sil * 0.020
    if gap_s > max_gap_s:
        return None, gap_s

    pad_samp = int(0.085 * sr)
    s_samp = max(0, int(active[0]) * hop - pad_samp)
    e_samp = min(len(wav), int(active[-1] + 1) * hop + pad_samp)
    trimmed = wav[s_samp:e_samp].copy()

    fade = min(int(0.020 * sr), len(trimmed) // 10)
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
        trimmed[:fade] *= ramp
        trimmed[-fade:] *= ramp[::-1]

    if sr != target_sr:
        g = math.gcd(target_sr, sr)
        trimmed = resample_poly(trimmed, target_sr // g, sr // g).astype(np.float32)

    dur = len(trimmed) / float(target_sr)
    if dur < MIN_DUR_SEC or dur > MAX_DUR_SEC:
        return None, gap_s
    return trimmed, gap_s


def encode_and_delay_labels(codes_1_cb_t, bos_id: int, eos_id: int, num_codebooks: int):
    import torch
    from parler_tts import build_delay_pattern_mask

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


def cleanup_hf_shard(local_p: str):
    try:
        p = Path(local_p)
        real_p = p.resolve()
        if p.exists() or p.is_symlink():
            p.unlink(missing_ok=True)
        if real_p.exists() and str(real_p).startswith("/tmp/hf_cache"):
            real_p.unlink(missing_ok=True)
    except Exception:
        pass


def prepare_v7fix_dac_dataset(token: str, meta: dict, cache_pt: Path) -> dict:
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

    if cache_pt.exists():
        log(f"Loading precomputed V7-Fix DAC dataset from {cache_pt}")
        return torch.load(cache_pt, weights_only=False)

    desc_tok = AutoTokenizer.from_pretrained(meta["desc_tokenizer_name"], token=token)
    prompt_tok = AutoTokenizer.from_pretrained(meta["prompt_tokenizer_name"], token=token)
    target_sr = meta["sampling_rate"]

    log(f"=== STEP 2: Building Pure Single-Speaker V7-Fix Dataset (61 IV Shards Pure IDs + Crisp Rasa Anchors, ZERO Urban Noise) ===")
    fe = AutoFeatureExtractor.from_pretrained(meta["codec_name"], token=token)
    dac = AutoModel.from_pretrained(meta["codec_name"], torch_dtype=torch.float32, token=token).to("cuda:0")
    dac.eval()

    def encode_wav_bytes(wav_bytes: bytes, max_gap_s: float):
        wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        cleaned, gap_s = clean_fluent_audio(wav, sr, target_sr, max_gap_s)
        if cleaned is None:
            return None, gap_s
        inp = fe(cleaned, sampling_rate=target_sr, return_tensors="pt")
        with torch.no_grad():
            enc_out = dac.encode(inp["input_values"].to("cuda:0"))
            codes = enc_out.audio_codes
            if codes.ndim == 4:
                codes = codes.squeeze(0)
        labels = encode_and_delay_labels(codes, meta["bos_token_id"], meta["eos_token_id"], meta["num_codebooks"])
        return (labels, len(cleaned) / float(target_sr)), gap_s

    # 1. Pure single-speaker clips ONLY for Karthik, Nandini, Bhavana, Darshan across all 61 shards
    primary_by_spk = {name: [] for name, _ in PRIMARY_HUMAN_SPEAKERS.values()}
    iv_cols = ["speaker_id", "verbatim", "text", "duration", "snr", "speaking_rate", "cer", "audio"]
    iv_dropped = {"quality": 0, "gap": 0}

    for idx_s, sh in enumerate(IV_ALL_SHARDS, 1):
        rel = f"Kannada/train-{sh:05d}-of-00061.parquet"
        local_p = hf_hub_download(repo_id=IV_DATASET_ID, filename=rel, repo_type="dataset", token=token)
        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=64, columns=iv_cols):
            d = batch.to_pydict()
            for i in range(len(d["speaker_id"])):
                sid = str(d["speaker_id"][i])
                if sid not in PRIMARY_HUMAN_SPEAKERS:
                    continue
                dur_m = float(d["duration"][i] or 0.0)
                if dur_m < MIN_DUR_SEC or dur_m > MAX_DUR_SEC:
                    continue
                cer_v = parse_cer_value(d["cer"][i])
                snr_v = float(d["snr"][i] or 0.0)
                verb = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["verbatim"][i] or "").strip()))
                norm_t = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                if len(norm_t) < 6:
                    continue
                ortho_sim = difflib.SequenceMatcher(None, verb, norm_t).ratio() if verb else 1.0
                if cer_v > 0.025 or snr_v < 35.0 or ortho_sim < 0.88 or V5_SLUR_RE.search(verb) or HINDI_BLEED_RE.search(norm_t):
                    iv_dropped["quality"] += 1
                    continue
                enc, _ = encode_wav_bytes(d["audio"][i]["bytes"], MAX_PRIMARY_GAP_SEC)
                if enc is None:
                    iv_dropped["gap"] += 1
                    continue
                labels, real_dur = enc
                cps = len(norm_t) / max(real_dur, 0.1)
                if cps < 3.5 or cps > 26.0:
                    continue
                spk_name, _ = PRIMARY_HUMAN_SPEAKERS[sid]
                mode_k = "crisp" if ortho_sim >= 0.96 else "natural"
                primary_by_spk[spk_name].append({
                    "labels": labels,
                    "duration": real_dur,
                    "text": norm_t,
                    "speaker": spk_name,
                    "mode": mode_k,
                    "cps": cps,
                    "source": "primary_human",
                })
            del d
        del pf
        cleanup_hf_shard(local_p)
        gc.collect()
        if idx_s % 15 == 0 or idx_s == len(IV_ALL_SHARDS):
            log(f"  [Pure IV {idx_s:02d}/61] counts={ {k: len(v) for k, v in primary_by_spk.items()} } | dropped={iv_dropped}")

    # 2. Crisp pronunciation & expressive Rasa anchors (Suresh & Anu — ZERO WIKI/NEWS!)
    rasa_train = []
    rasa_eval = {"Suresh": [], "Anu": []}
    rasa_seen = {"Suresh": {}, "Anu": {}}
    rasa_target = sum(cap for _, cap in RASA_ANCHOR_CAPS.values())

    for idx_r, sh in enumerate(RASA_TRAIN_SHARDS, 1):
        if sum(rasa_seen["Suresh"].values()) >= rasa_target and sum(rasa_seen["Anu"].values()) >= rasa_target:
            break
        rel = f"Kannada/train-{sh:05d}-of-00059.parquet"
        local_p = hf_hub_download(repo_id=RASA_DATASET_ID, filename=rel, repo_type="dataset", token=token)
        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=64, columns=["gender", "style", "duration", "text", "audio"]):
            d = batch.to_pydict()
            for i in range(len(d["gender"])):
                g = str(d["gender"][i] or "").strip().lower()
                if g not in ("male", "female"):
                    continue
                spk = "Suresh" if g == "male" else "Anu"
                sty = str(d["style"][i] or "").strip().upper()
                if sty not in RASA_ANCHOR_CAPS:
                    continue
                mapped_mode, cap = RASA_ANCHOR_CAPS[sty]
                if rasa_seen[spk].get(sty, 0) >= cap:
                    continue
                dur_m = float(d["duration"][i] or 0.0)
                txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                if dur_m < MIN_DUR_SEC or dur_m > MAX_DUR_SEC or len(txt) < 6 or HINDI_BLEED_RE.search(txt):
                    continue
                enc, _ = encode_wav_bytes(d["audio"][i]["bytes"], MAX_ANCHOR_GAP_SEC)
                if enc is None:
                    continue
                labels, real_dur = enc
                cps = len(txt) / max(real_dur, 0.1)
                if cps < 3.5 or cps > 26.0:
                    continue
                rasa_seen[spk][sty] = rasa_seen[spk].get(sty, 0) + 1
                rasa_train.append({
                    "labels": labels,
                    "duration": real_dur,
                    "text": txt,
                    "speaker": spk,
                    "mode": mapped_mode,
                    "cps": cps,
                    "source": "rasa_anchor",
                })
            del d
        del pf
        cleanup_hf_shard(local_p)
        gc.collect()
        if idx_r % 4 == 0 or idx_r == len(RASA_TRAIN_SHARDS):
            log(f"  [Rasa Anchors {idx_r:02d}/{len(RASA_TRAIN_SHARDS)}] Suresh={sum(rasa_seen['Suresh'].values())} | Anu={sum(rasa_seen['Anu'].values())}")

    for rel_e in RASA_TEST_SHARDS:
        local_p = hf_hub_download(repo_id=RASA_DATASET_ID, filename=rel_e, repo_type="dataset", token=token)
        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=64, columns=["gender", "style", "duration", "text", "audio"]):
            d = batch.to_pydict()
            for i in range(len(d["gender"])):
                g = str(d["gender"][i] or "").strip().lower()
                spk = "Suresh" if g == "male" else ("Anu" if g == "female" else None)
                if spk is None or len(rasa_eval[spk]) >= 30:
                    continue
                sty = str(d["style"][i] or "").strip().upper()
                if sty not in RASA_ANCHOR_CAPS:
                    continue
                txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(d["text"][i] or "").strip()))
                if len(txt) < 6:
                    continue
                enc, _ = encode_wav_bytes(d["audio"][i]["bytes"], 0.40)
                if enc is None:
                    continue
                labels, real_dur = enc
                cps = len(txt) / max(real_dur, 0.1)
                if cps < 3.5 or cps > 26.0:
                    continue
                rasa_eval[spk].append({
                    "labels": labels,
                    "duration": real_dur,
                    "text": txt,
                    "speaker": spk,
                    "mode": RASA_ANCHOR_CAPS[sty][0],
                    "cps": cps,
                    "source": "rasa_eval",
                })
            del d
        del pf
        cleanup_hf_shard(local_p)
        gc.collect()

    del dac, fe
    torch.cuda.empty_cache()
    gc.collect()

    rng = random.Random(SEED)
    eval_base = rasa_eval["Suresh"] + rasa_eval["Anu"]
    primary_train_unique = []
    for spk_name, rows in primary_by_spk.items():
        rng.shuffle(rows)
        n_ev = min(8, max(3, len(rows) // 10))
        eval_base.extend(rows[:n_ev])
        primary_train_unique.extend(rows[n_ev:])

    def tokenize_rec(rec: dict, override_text: str | None = None) -> dict:
        txt_use = override_text if override_text is not None else rec["text"]
        cap = build_v7fix_caption(rec["speaker"], rec["mode"], rec["cps"])
        return {
            "input_ids": torch.tensor(desc_tok(cap).input_ids, dtype=torch.int32),
            "prompt_input_ids": torch.tensor(prompt_tok(txt_use).input_ids, dtype=torch.int32),
            "labels": rec["labels"],
            "duration": rec["duration"],
            "speaker": rec["speaker"],
            "mode": rec["mode"],
            "source": rec["source"],
        }

    train_items = []
    for rec in primary_train_unique:
        tok_r = tokenize_rec(rec)
        for _ in range(PRIMARY_UPSAMPLE.get(rec["speaker"], 3)):
            train_items.append(tok_r)
    for rec in rasa_train:
        train_items.append(tokenize_rec(rec))

    # 35% Kanglish dual-script augmentation (extra weight on Karthik/Nandini)
    unique_all = primary_train_unique + rasa_train
    kg_cands = []
    for rec in unique_all:
        sw = maybe_kanglish_augment(rec["text"])
        if sw is not None:
            kg_cands.append((rec, sw))
    rng.shuffle(kg_cands)
    kg_kept = kg_cands[: int(len(unique_all) * MAX_KANGLISH_AUG_RATIO)]
    for rec, sw in kg_kept:
        tok_k = tokenize_rec(rec, override_text=sw)
        reps = 3 if rec["source"] == "primary_human" else 1
        for _ in range(reps):
            train_items.append(tok_k)

    eval_items = [tokenize_rec(r) for r in eval_base]

    stats = {
        "start_model": START_MODEL_ID,
        "pure_primary_counts_61shards": {k: len(v) for k, v in primary_by_spk.items()},
        "primary_train_unique": len(primary_train_unique),
        "primary_upsample": PRIMARY_UPSAMPLE,
        "rasa_anchor_train": len(rasa_train),
        "rasa_style_counts": rasa_seen,
        "kanglish_aug_unique": len(kg_kept),
        "total_train_examples_per_epoch": len(train_items),
        "eval_clips": len(eval_items),
        "unique_train_hours": round(sum(r["duration"] for r in unique_all) / 3600.0, 2),
    }
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train_items": train_items, "eval_items": eval_items, "stats": stats}, cache_pt)
    log(f"Saved V7-Fix Stage-2 DAC dataset: {stats}")
    return {"train_items": train_items, "eval_items": eval_items, "stats": stats}


class nullcontext_mgr:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False


def run_ddp_train(cache_pt: Path, best_state_pt: Path, train_summary_json: Path, token: str):
    import numpy as np
    import torch
    import torch.distributed as dist
    from parler_tts import ParlerTTSForConditionalGeneration
    from torch.nn.parallel import DistributedDataParallel as DDP

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)
    torch.cuda.manual_seed_all(SEED + rank)

    payload = torch.load(cache_pt, weights_only=False)
    train_items = payload["train_items"]
    eval_items = payload["eval_items"]

    cap = torch.cuda.get_device_capability(local_rank)
    use_bf16 = bool(torch.cuda.is_bf16_supported() and cap[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if is_main:
        log(f"=== STEP 3: Stage-2 V7-Fix Surgical Full-Decoder Polish from {START_MODEL_ID} ({world_size}x GPU, lr=1.5e-5, 3 epochs) ===")

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        START_MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    )
    model.audio_encoder = None
    gc.collect()

    model.text_encoder.requires_grad_(False)
    _orig_te_fwd = model.text_encoder.forward

    def _fp32_te_fwd(*args, **kwargs):
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            return _orig_te_fwd(*args, **kwargs)

    model.text_encoder.forward = _fp32_te_fwd
    model.decoder.requires_grad_(True)
    if hasattr(model, "embed_prompts") and model.embed_prompts is not None:
        model.embed_prompts.requires_grad_(True)
    if hasattr(model, "enc_to_dec_proj") and model.enc_to_dec_proj is not None:
        model.enc_to_dec_proj.requires_grad_(True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)

    base_lr = 1.5e-5
    min_lr = 1.0e-6
    opt_name = "AdamW"
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=base_lr, betas=(0.9, 0.99), weight_decay=0.01)
        opt_name = "AdamW8bit"
    except Exception as e:
        if is_main:
            log(f"bitsandbytes unavailable ({e}); using torch.optim.AdamW.")
        optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, betas=(0.9, 0.99), weight_decay=0.01)

    train_model = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if is_ddp
        else model
    )

    if is_main:
        alloc_gb = torch.cuda.memory_allocated(local_rank) / (1024 ** 3)
        log(f"Loaded V7 checkpoint: trainable={trainable_count:,}/{total_params:,} ({100.0*trainable_count/total_params:.1f}%) | opt={opt_name} | init_VRAM={alloc_gb:.2f} GB")

    eff_batch = 32
    grad_accum = max(1, eff_batch // world_size)
    num_epochs = 3

    per_rank_n = len(train_items) // world_size
    steps_per_epoch = math.ceil(per_rank_n / grad_accum)
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = max(20, int(total_steps * 0.10))

    def set_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            lr = base_lr * float(step_idx + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    def evaluate_loss() -> float:
        model.eval()
        local_sum, local_cnt = 0.0, 0
        with torch.no_grad():
            for idx_e in range(rank, len(eval_items), world_size):
                rec = eval_items[idx_e]
                inp_ids = rec["input_ids"].long().unsqueeze(0).to(device)
                attn = torch.ones_like(inp_ids)
                p_ids = rec["prompt_input_ids"].long().unsqueeze(0).to(device)
                p_attn = torch.ones_like(p_ids)
                labs = rec["labels"].long().unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(
                        input_ids=inp_ids,
                        attention_mask=attn,
                        prompt_input_ids=p_ids,
                        prompt_attention_mask=p_attn,
                        labels=labs,
                        use_cache=False,
                    )
                local_sum += float(out.loss.detach().cpu())
                local_cnt += 1
        t = torch.tensor([local_sum, float(local_cnt)], device=device, dtype=torch.float64)
        if is_ddp:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        model.train()
        return float(t[0].item() / max(1.0, t[1].item()))

    def save_trainable_checkpoint(val_loss: float, step_i: int):
        if not is_main:
            return
        state = {
            "decoder": {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.decoder.state_dict().items()},
            "embed_prompts": {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.embed_prompts.state_dict().items()} if hasattr(model, "embed_prompts") and model.embed_prompts is not None else None,
            "enc_to_dec_proj": {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.enc_to_dec_proj.state_dict().items()} if hasattr(model, "enc_to_dec_proj") and model.enc_to_dec_proj is not None else None,
            "eval_loss": val_loss,
            "step": step_i,
        }
        torch.save(state, best_state_pt)
        log(f"  [SAVED BEST] eval_loss={val_loss:.4f} at step {step_i} -> {best_state_pt}")

    init_eval = evaluate_loss()
    best_eval = init_eval
    best_step = 0
    history = [{"step": 0, "epoch": 0.0, "eval_loss": round(init_eval, 4)}]
    if is_main:
        log(f"Step 0 V7 Eval Loss (before Stage-2 fix): {init_eval:.4f} | per_rank_train={per_rank_n} | steps/epoch={steps_per_epoch} | total_steps={total_steps}")

    t0 = time.time()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, num_epochs + 1):
        idxs = list(range(len(train_items)))
        random.Random(SEED + ep * 61).shuffle(idxs)
        my_idxs = idxs[rank * per_rank_n : (rank + 1) * per_rank_n]

        running_loss, micro = 0.0, 0
        mid_eval_done = False

        for i_local, sample_idx in enumerate(my_idxs):
            rec = train_items[sample_idx]
            inp_ids = rec["input_ids"].long().unsqueeze(0).to(device)
            attn = torch.ones_like(inp_ids)
            p_ids = rec["prompt_input_ids"].long().unsqueeze(0).to(device)
            p_attn = torch.ones_like(p_ids)
            labs = rec["labels"].long().unsqueeze(0).to(device)

            is_last_micro = ((i_local + 1) % grad_accum == 0) or (i_local + 1 == len(my_idxs))
            sync_ctx = train_model.no_sync() if (is_ddp and not is_last_micro) else nullcontext_mgr()

            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = train_model(
                        input_ids=inp_ids,
                        attention_mask=attn,
                        prompt_input_ids=p_ids,
                        prompt_attention_mask=p_attn,
                        labels=labs,
                        use_cache=False,
                    )
                    loss = out.loss / float(grad_accum)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            running_loss += float(out.loss.detach().cpu())
            micro += 1

            if is_last_micro:
                lr_now = set_lr(global_step)
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).cpu())
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).cpu())
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main and (global_step == 1 or global_step % 25 == 0 or global_step == total_steps):
                    avg_tr = running_loss / max(1, micro)
                    peak_gb = torch.cuda.max_memory_allocated(local_rank) / (1024 ** 3)
                    elapsed_m = (time.time() - t0) / 60.0
                    eta_m = elapsed_m * (total_steps - global_step) / max(1, global_step)
                    log(
                        f"Ep {ep}/{num_epochs} | Step {global_step}/{total_steps} | "
                        f"train_loss={avg_tr:.4f} | lr={lr_now:.2e} | grad_norm={grad_norm:.3f} | "
                        f"peak_VRAM={peak_gb:.2f}GB | elapsed={elapsed_m:.1f}m | ETA={eta_m:.1f}m"
                    )
                    running_loss, micro = 0.0, 0

                if ep >= 2 and (not mid_eval_done) and (i_local + 1 >= len(my_idxs) // 2):
                    mid_eval_done = True
                    ev_mid = evaluate_loss()
                    history.append({"step": global_step, "epoch": round(ep - 0.5, 2), "eval_loss": round(ev_mid, 4)})
                    if is_main:
                        log(f"--- Mid-Epoch {ep - 0.5:.1f} Eval Loss: {ev_mid:.4f} (best={best_eval:.4f}) ---")
                    if ev_mid < best_eval:
                        best_eval = ev_mid
                        best_step = global_step
                        save_trainable_checkpoint(best_eval, best_step)

        ev_end = evaluate_loss()
        history.append({"step": global_step, "epoch": float(ep), "eval_loss": round(ev_end, 4)})
        if is_main:
            log(f"=== End of Epoch {ep}/{num_epochs} Eval Loss: {ev_end:.4f} (best={best_eval:.4f}) ===")
        if ev_end < best_eval:
            best_eval = ev_end
            best_step = global_step
            save_trainable_checkpoint(best_eval, best_step)

    train_min = (time.time() - t0) / 60.0
    if is_main:
        summary = {
            "start_model": START_MODEL_ID,
            "init_eval_loss": round(init_eval, 4),
            "best_eval_loss": round(best_eval, 4),
            "eval_loss_delta": round(best_eval - init_eval, 4),
            "best_step": best_step,
            "total_steps": total_steps,
            "epochs": num_epochs,
            "base_lr": base_lr,
            "optimizer": opt_name,
            "world_size": world_size,
            "trainable_params": trainable_count,
            "train_minutes": round(train_min, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(local_rank) / (1024 ** 3), 2),
            "history": history,
        }
        train_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"V7-Fix Stage-2 finished in {train_min:.1f} min | eval_loss {init_eval:.4f} -> {best_eval:.4f} (delta={best_eval - init_eval:+.4f})")

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


def assemble_standalone_v7fix(best_state_pt: Path, final_model_dir: Path, token: str) -> float:
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    log("=== STEP 4: Assembling Standalone V7-Fix Checkpoint ===")
    if not best_state_pt.exists():
        raise RuntimeError("No improved Stage-2 checkpoint was saved!")

    best_state = torch.load(best_state_pt, weights_only=False)
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        START_MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        token=token,
    )

    sq_diff, sq_base = 0.0, 0.0
    for k, base_t in model.decoder.state_dict().items():
        if k in best_state["decoder"] and base_t.is_floating_point():
            b_f = base_t.float()
            n_f = best_state["decoder"][k].float()
            sq_diff += float(((n_f - b_f) ** 2).sum().item())
            sq_base += float((b_f ** 2).sum().item())
    rel_l2_pct = 100.0 * math.sqrt(sq_diff / max(sq_base, 1e-12))
    log(f"Stage-2 Decoder Relative L2 Delta vs V7: {rel_l2_pct:.4f}%")

    model.decoder.load_state_dict(best_state["decoder"], strict=True)
    if best_state.get("embed_prompts") is not None:
        model.embed_prompts.load_state_dict(best_state["embed_prompts"], strict=True)
    if best_state.get("enc_to_dec_proj") is not None and hasattr(model, "enc_to_dec_proj") and model.enc_to_dec_proj is not None:
        model.enc_to_dec_proj.load_state_dict(best_state["enc_to_dec_proj"], strict=True)

    if final_model_dir.exists():
        shutil.rmtree(final_model_dir)
    final_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_model_dir))
    AutoTokenizer.from_pretrained(START_MODEL_ID, token=token).save_pretrained(str(final_model_dir))

    del model, best_state
    gc.collect()
    return round(rel_l2_pct, 4)


def measure_internal_gap_sec(wav, sr: int) -> float:
    import numpy as np
    hop = max(1, int(0.020 * sr))
    n_fr = len(wav) // hop
    if n_fr < 8:
        return 0.0
    frames = wav[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p85 = float(np.percentile(rms, 85))
    if p85 < 1e-4:
        return 0.0
    thr = max(0.003, p85 * 0.04)
    active = np.where(rms >= thr)[0]
    if len(active) < 6:
        return 0.0
    max_sil, cur_sil = 0, 0
    for k in range(int(active[0]), int(active[-1]) + 1):
        if rms[k] < thr:
            cur_sil += 1
            if cur_sil > max_sil:
                max_sil = cur_sil
        else:
            cur_sil = 0
    return round(max_sil * 0.020, 3)


def run_v7fix_synthesis(model_path: str, desc_tok_name: str, out_dir: Path, tag: str, temp: float, top_p: float | None, token: str):
    import numpy as np
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if (torch.cuda.is_bf16_supported() and cap[0] >= 8) else torch.float32
    log(f"=== Single-Shot Synthesis [{tag}] (temp={temp}, top_p={top_p}) ===")

    model = ParlerTTSForConditionalGeneration.from_pretrained(model_path, torch_dtype=dtype, token=token).to(device)
    model.eval()
    sr = int(model.config.sampling_rate)
    desc_tok = AutoTokenizer.from_pretrained(desc_tok_name, token=token)
    prompt_tok = AutoTokenizer.from_pretrained(START_MODEL_ID, token=token)

    def gen_one(text_str: str, spk_name: str, mode_key: str, seed_val: int):
        caption = build_v7fix_caption(spk_name, mode_key, cps=13.0)
        d_in = desc_tok(caption, return_tensors="pt").to(device)
        p_in = prompt_tok(text_str.strip(), return_tensors="pt").to(device)
        torch.manual_seed(seed_val)
        torch.cuda.manual_seed_all(seed_val)
        gen_kwargs = {
            "input_ids": d_in.input_ids,
            "attention_mask": d_in.attention_mask,
            "prompt_input_ids": p_in.input_ids,
            "prompt_attention_mask": p_in.attention_mask,
            "do_sample": True,
            "temperature": temp,
        }
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
        with torch.no_grad():
            gen = model.generate(**gen_kwargs)
        wav = gen.cpu().float().numpy().squeeze()
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        return wav.astype(np.float32)

    items = []
    gap = np.zeros(int(0.22 * sr), dtype=np.float32)
    turn_modes = ["natural", "HAPPY", "natural", "crisp", "natural", "crisp", "natural"]

    for spk_en, spk_kn, seed_base, call_fname in [
        ("Karthik", "ಕಾರ್ತಿಕ್", SEED + 200, f"01_Karthik_Male_{tag}_Call_1min.wav"),
        ("Nandini", "ನಂದಿನಿ", SEED, f"02_Nandini_Female_{tag}_Call_1min.wav"),
        ("Suresh", "ಸುರೇಶ್", SEED + 200, f"03_Suresh_Male_{tag}_Call_1min.wav"),
    ]:
        chunks = []
        for idx_t, (tmpl, m_key) in enumerate(zip(RAW_LOAN_TURNS_BASE, turn_modes), 1):
            txt = tmpl.replace("{NAME}", spk_kn)
            wav = gen_one(txt, spk_en, m_key, seed_base + idx_t * 17)
            dur = len(wav) / float(sr)
            max_gap = measure_internal_gap_sec(wav, sr)
            turn_wav = out_dir / f"{tag.lower()}_{spk_en.lower()}_turn_{idx_t:02d}.wav"
            sf.write(str(turn_wav), wav, sr)
            items.append({
                "group": f"{tag.lower()}_{spk_en.lower()}_call",
                "id": f"{tag.lower()}_{spk_en.lower()}_turn_{idx_t:02d}",
                "speaker": spk_en,
                "mode": m_key,
                "text": txt,
                "gt_text": txt,
                "wav_path": str(turn_wav),
                "duration_sec": round(dur, 2),
                "max_internal_gap_s": max_gap,
            })
            chunks.append(wav)
            if idx_t < len(RAW_LOAN_TURNS_BASE):
                chunks.append(gap)
        full_call = np.concatenate(chunks, axis=0)
        sf.write(str(out_dir / call_fname), full_call, sr)
        log(f"  [{tag}] Saved {call_fname} ({len(full_call)/float(sr):.1f}s)")

    for idx_d, (demo_id, spk_en, m_key, txt) in enumerate(RAW_DEMO_SAMPLES):
        wav = gen_one(txt, spk_en, m_key, SEED + idx_d)
        dur = len(wav) / float(sr)
        max_gap = measure_internal_gap_sec(wav, sr)
        demo_wav = out_dir / f"{demo_id}__{spk_en}_{tag}.wav"
        sf.write(str(demo_wav), wav, sr)
        items.append({
            "group": f"{tag.lower()}_short_demos",
            "id": demo_id,
            "speaker": spk_en,
            "mode": m_key,
            "text": txt,
            "gt_text": DEMO_ASR_GT.get(demo_id, txt),
            "wav_path": str(demo_wav),
            "duration_sec": round(dur, 2),
            "max_internal_gap_s": max_gap,
        })

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return items


def split_on_vad_breaths_16k(wav16, min_sil_s: float = 0.18, max_seg_s: float = 12.0):
    import numpy as np
    sr = 16000
    hop, win = 160, 400
    if len(wav16) < int(0.8 * sr):
        return [wav16]
    n_fr = max(1, (len(wav16) - win) // hop + 1)
    rms = np.array([float(np.sqrt(np.mean(wav16[k * hop : k * hop + win] ** 2) + 1e-12)) for k in range(n_fr)])
    p85 = float(np.percentile(rms, 85))
    if p85 < 1e-4:
        return [wav16]
    sil = rms < max(0.004, p85 * 0.08)
    min_sil_fr = int(round(min_sil_s / 0.010))
    cuts = [0]
    i = 0
    while i < n_fr:
        if sil[i]:
            j = i
            while j < n_fr and sil[j]:
                j += 1
            if (j - i) >= min_sil_fr:
                mid = ((i + j) // 2) * hop
                if (mid - cuts[-1]) >= int(1.4 * sr) and (len(wav16) - mid) >= int(0.8 * sr):
                    cuts.append(mid)
            i = j
        else:
            i += 1
    cuts.append(len(wav16))
    segs = []
    max_len = int(max_seg_s * sr)
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = wav16[a:b]
        if len(seg) <= max_len:
            segs.append(seg)
        else:
            for pos in range(0, len(seg), max_len):
                if len(seg[pos : pos + max_len]) >= 1600:
                    segs.append(seg[pos : pos + max_len])
    return segs or [wav16]


def score_cer_and_voice_consistency(items: list, token: str):
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import (
        AutoFeatureExtractor,
        AutoModelForAudioXVector,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    log(f"=== STEP 5: VAD-Chunked Whisper CER ({ASR_MODEL_ID}) + WavLM Voice Consistency ({SV_MODEL_ID}) on Kaggle GPU ===")
    device = "cuda:0"
    processor = WhisperProcessor.from_pretrained(ASR_MODEL_ID, token=token)
    asr_model = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL_ID, torch_dtype=torch.float32, token=token).to(device)
    asr_model.eval()
    asr_model.generation_config.suppress_tokens = None
    asr_model.generation_config.begin_suppress_tokens = None
    asr_model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="kn", task="transcribe")

    sv_fe = AutoFeatureExtractor.from_pretrained(SV_MODEL_ID, token=token)
    sv_model = AutoModelForAudioXVector.from_pretrained(SV_MODEL_ID, token=token).to(device)
    sv_model.eval()

    def clean_kn(s: str) -> str:
        s = unicodedata.normalize("NFC", s).replace("\u200c", "").replace("\u200d", "")
        s = re.sub(r"[^\u0C80-\u0CFF0-9a-zA-Z\s]", "", s)
        return re.sub(r"\s+", " ", s).strip().lower()

    def calc_cer(ref: str, hyp: str) -> float:
        r, h = clean_kn(ref), clean_kn(hyp)
        if not r:
            return 0.0
        dp = list(range(len(h) + 1))
        for i, rc in enumerate(r, 1):
            prev = dp[0]
            dp[0] = i
            for j, hc in enumerate(h, 1):
                cur = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if rc == hc else 1))
                prev = cur
        return round(100.0 * dp[-1] / float(len(r)), 2)

    scored = []
    embs_by_group = {}
    for it in items:
        wav, sr = sf.read(it["wav_path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            g = math.gcd(16000, sr)
            wav16 = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
        else:
            wav16 = wav

        parts = []
        for seg in split_on_vad_breaths_16k(wav16):
            if len(seg) < 1600:
                continue
            inp = processor(seg, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                pred_ids = asr_model.generate(inp.input_features.to(device), max_new_tokens=224, no_repeat_ngram_size=5)
            t_seg = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            if t_seg:
                parts.append(t_seg)
        hyp = " ".join(parts).strip()
        cer_pct = calc_cer(it["gt_text"], hyp)

        sv_in = sv_fe(wav16[: 16000 * 12], sampling_rate=16000, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = sv_model(**sv_in).embeddings
            emb = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy().squeeze()
        embs_by_group.setdefault(it["group"], []).append(emb)

        row = dict(it)
        row["asr_transcript"] = hyp
        row["cer_pct"] = cer_pct
        scored.append(row)
        log(f"  [EVAL] {it['id']:36s} | CER={cer_pct:5.2f}% | dur={it['duration_sec']:4.1f}s | gap={it['max_internal_gap_s']:.2f}s")

    consistency_by_group = {}
    for grp, emb_list in embs_by_group.items():
        if len(emb_list) >= 2:
            sims = [float(np.dot(emb_list[a], emb_list[b])) for a in range(len(emb_list)) for b in range(a + 1, len(emb_list))]
            consistency_by_group[grp] = round(float(np.mean(sims)), 4)

    del asr_model, processor, sv_model, sv_fe
    torch.cuda.empty_cache()
    gc.collect()
    return scored, consistency_by_group


def run_orchestrator():
    import numpy as np
    import torch
    from huggingface_hub import HfApi, hf_hub_download, login

    token = load_hf_token()
    login(token=token, add_to_git_credential=False)
    api = HfApi(token=token)
    hf_user = api.whoami().get("name", "unknown")
    num_gpus = torch.cuda.device_count()
    log(f"Authenticated HF user={hf_user} | Detected {num_gpus}x {torch.cuda.get_device_name(0)} | Stage-2 Start={START_MODEL_ID}")

    cfg_path = hf_hub_download(repo_id=START_MODEL_ID, filename="config.json", token=token)
    model_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    meta = {
        "desc_tokenizer_name": model_cfg["text_encoder"]["_name_or_path"],
        "prompt_tokenizer_name": START_MODEL_ID,
        "codec_name": model_cfg["audio_encoder"]["_name_or_path"],
        "sampling_rate": int(model_cfg["audio_encoder"]["sampling_rate"]),
        "num_codebooks": int(model_cfg["decoder"]["num_codebooks"]),
        "bos_token_id": int(model_cfg["decoder"]["bos_token_id"]),
        "eos_token_id": int(model_cfg["decoder"]["eos_token_id"]),
    }

    cache_pt = TMP_ROOT / "dac_v7fix.pt"
    best_state_pt = TMP_ROOT / "best_v7fix_state.pt"
    train_summary_json = TMP_ROOT / "train_summary_v7fix.json"
    final_model_dir = TMP_ROOT / "final_model_v7_fixed"

    ds_payload = prepare_v7fix_dac_dataset(token, meta, cache_pt)
    ds_stats = ds_payload["stats"]
    del ds_payload
    gc.collect()

    if num_gpus >= 2:
        train_cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone",
            "--nproc_per_node", str(num_gpus),
            __file__, "--ddp-train",
            "--cache-pt", str(cache_pt),
            "--best-state-pt", str(best_state_pt),
            "--train-summary-json", str(train_summary_json),
        ]
        run_cmd(train_cmd)
    else:
        run_ddp_train(cache_pt, best_state_pt, train_summary_json, token)

    train_summary = json.loads(train_summary_json.read_text(encoding="utf-8"))
    rel_l2_pct = assemble_standalone_v7fix(best_state_pt, final_model_dir, token)

    hub_repo_id = f"{hf_user}/{HUB_REPO_SUFFIX}"
    pushed_hub = False
    try:
        api.create_repo(repo_id=hub_repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=hub_repo_id,
            folder_path=str(final_model_dir),
            repo_type="model",
            commit_message=f"V7-Fix Stage-2 polish (eval_loss {train_summary['init_eval_loss']} -> {train_summary['best_eval_loss']}, L2 {rel_l2_pct}%)",
        )
        pushed_hub = True
        log(f"Uploaded standalone V7-Fix checkpoint to private HF Hub: {hub_repo_id}")
    except Exception as e:
        log(f"WARNING: HF Hub upload failed: {e}")

    eval_root = WORK_DIR / "v7_fixed_benchmark"
    raw_items = run_v7fix_synthesis(
        str(final_model_dir), meta["desc_tokenizer_name"], eval_root / "raw_temp10", "V7FIX_RAW", temp=1.0, top_p=None, token=token
    )
    clean_items = run_v7fix_synthesis(
        str(final_model_dir), meta["desc_tokenizer_name"], eval_root / "clean_temp065", "V7FIX_CLEAN", temp=0.65, top_p=0.90, token=token
    )

    all_scored, voice_consistency = score_cer_and_voice_consistency(raw_items + clean_items, token)

    def grp_stats(grp):
        sub = [r for r in all_scored if r["group"] == grp]
        if not sub:
            return {"cer_pct": 0.0, "max_gap_s": 0.0, "voice_consistency": 0.0}
        return {
            "cer_pct": round(float(np.mean([r["cer_pct"] for r in sub])), 2),
            "max_gap_s": round(float(max(r["max_internal_gap_s"] for r in sub)), 3),
            "voice_consistency": voice_consistency.get(grp, 0.0),
        }

    group_summary = {
        "v7fix_raw_karthik": grp_stats("v7fix_raw_karthik_call"),
        "v7fix_raw_nandini": grp_stats("v7fix_raw_nandini_call"),
        "v7fix_raw_suresh": grp_stats("v7fix_raw_suresh_call"),
        "v7fix_raw_demos": grp_stats("v7fix_raw_short_demos"),
        "v7fix_clean_karthik": grp_stats("v7fix_clean_karthik_call"),
        "v7fix_clean_nandini": grp_stats("v7fix_clean_nandini_call"),
        "v7fix_clean_suresh": grp_stats("v7fix_clean_suresh_call"),
        "v7fix_clean_demos": grp_stats("v7fix_clean_short_demos"),
    }

    report = {
        "start_model": START_MODEL_ID,
        "hub_repo_id": hub_repo_id if pushed_hub else None,
        "stage2_decoder_rel_l2_pct": rel_l2_pct,
        "dataset_stats": ds_stats,
        "training_summary": train_summary,
        "group_summary": group_summary,
        "samples": all_scored,
    }
    (WORK_DIR / "metrics_report_v7fix.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# V7-Fix Stage-2 Refinement Report (Pronunciation + Fluency + Voice Lock)",
        "",
        f"- **Started From**: `{START_MODEL_ID}`",
        f"- **Private HF Checkpoint**: `{hub_repo_id if pushed_hub else 'Upload failed'}`",
        f"- **Stage-2 Pure Data (ZERO Urban Multi-Speaker Noise)**: `{ds_stats['pure_primary_counts_61shards']}` + `{ds_stats['rasa_anchor_train']}` Rasa crisp anchors + `{ds_stats['kanglish_aug_unique']}` Kanglish = `{ds_stats['total_train_examples_per_epoch']}` examples/epoch",
        f"- **Held-Out Eval Loss**: `{train_summary['init_eval_loss']}` -> **`{train_summary['best_eval_loss']}`** (`{train_summary['eval_loss_delta']:+.4f}`)",
        "",
        "## V7-Fix Single-Shot Pronunciation (VAD Whisper CER), Fluency & Voice Consistency",
        "",
        "| Suite | Old V7 CER | V7-Fix Raw (temp=1.0) | V7-Fix Clean (temp=0.65, top_p=0.90) | Voice Consistency (Clean) | Max Pause Gap |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| **Karthik 1-Min Call** | `46.46%` | `{group_summary['v7fix_raw_karthik']['cer_pct']}%` | **`{group_summary['v7fix_clean_karthik']['cer_pct']}%`** | **`{group_summary['v7fix_clean_karthik']['voice_consistency']}`** | `{group_summary['v7fix_clean_karthik']['max_gap_s']}s` |",
        f"| **Nandini 1-Min Call** | `41.00%` | `{group_summary['v7fix_raw_nandini']['cer_pct']}%` | **`{group_summary['v7fix_clean_nandini']['cer_pct']}%`** | **`{group_summary['v7fix_clean_nandini']['voice_consistency']}`** | `{group_summary['v7fix_clean_nandini']['max_gap_s']}s` |",
        f"| **Suresh 1-Min Call** | — | `{group_summary['v7fix_raw_suresh']['cer_pct']}%` | **`{group_summary['v7fix_clean_suresh']['cer_pct']}%`** | **`{group_summary['v7fix_clean_suresh']['voice_consistency']}`** | `{group_summary['v7fix_clean_suresh']['max_gap_s']}s` |",
        f"| **6 Short Demos** | `30.85%` | `{group_summary['v7fix_raw_demos']['cer_pct']}%` | **`{group_summary['v7fix_clean_demos']['cer_pct']}%`** | — | `{group_summary['v7fix_clean_demos']['max_gap_s']}s` |",
        "",
    ]
    summary_txt = "\n".join(md) + "\n"
    (WORK_DIR / "evaluation_summary_v7fix.md").write_text(summary_txt, encoding="utf-8")
    (WORK_DIR / "evaluation_summary.md").write_text(summary_txt, encoding="utf-8")
    log("=== V7-FIX STAGE-2 PIPELINE COMPLETE ===")
    log(json.dumps(group_summary))


if __name__ == "__main__":
    if "--ddp-train" in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--ddp-train", action="store_true")
        ap.add_argument("--cache-pt", required=True)
        ap.add_argument("--best-state-pt", required=True)
        ap.add_argument("--train-summary-json", required=True)
        ns = ap.parse_args()
        run_ddp_train(Path(ns.cache_pt), Path(ns.best_state_pt), Path(ns.train_summary_json), load_hf_token())
    elif "--worker" in sys.argv:
        run_orchestrator()
    else:
        bootstrap_environment()
        rc = subprocess.call([sys.executable, __file__, "--worker"])
        sys.exit(rc)
