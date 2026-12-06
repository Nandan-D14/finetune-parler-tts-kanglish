"""Shared environment defaults, paths, and dataset/speaker constants for local 6GB training."""

import os
from pathlib import Path

os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

ROOT = Path(__file__).resolve().parents[2]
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
