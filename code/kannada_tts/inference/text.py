"""Kannada/Kanglish text normalization, caption building, and dynamic tag parsing."""

import os
import re
import unicodedata
from pathlib import Path

from .presets import (
    EMOTION_TEMPLATES,
    LOCKED_MODE_CLAUSES,
    V5_MODE_CLAUSES,
    V5_SPEAKER_SIGNATURES,
)

CODE_ROOT = Path(__file__).resolve().parents[2]

KANGLISH_PHONETIC_MAP = [
    (r"\bKYC\b", "ಕೆವೈಸಿ"),
    (r"\bOTP\b", "ಒಟಿಪಿ"),
    (r"\bEMI\b", "ಇಎಂಐ"),
    (r"\bPAN\b", "ಪ್ಯಾನ್"),
    (r"\bUPI\b", "ಯುಪಿಐ"),
    (r"\bGST\b", "ಜಿಎಸ್‌ಟಿ"),
    (r"\bPDF\b", "ಪಿಡಿಎಫ್"),
    (r"\bSMS\b", "ಎಸ್ಎಂಎಸ್"),
    (r"\bATM\b", "ಎಟಿಎಂ"),
    (r"\bAI\b", "ಎಐ"),
    (r"\bWhatsApp\b", "ವಾಟ್ಸಾಪ್"),
    (r"\bmorning\b", "ಮಾರ್ನಿಂಗ್"),
    (r"\bmeeting\b", "ಮೀಟಿಂಗ್"),
    (r"\bclient\b", "ಕ್ಲೈಂಟ್"),
    (r"\bcall\b", "ಕಾಲ್"),
    (r"\blate\b", "ಲೇಟ್"),
    (r"\bupdate\b", "ಅಪ್‌ಡೇಟ್"),
    (r"\boffice\b", "ಆಫೀಸ್"),
    (r"\bpayment\b", "ಪೇಮೆಂಟ್"),
    (r"\bonline\b", "ಆನ್‌ಲೈನ್"),
    (r"\bbank\b", "ಬ್ಯಾಂಕ್"),
    (r"\baccount\b", "ಅಕೌಂಟ್"),
    (r"\bloan\b", "ಲೋನ್"),
    (r"\btime\b", "ಟೈಮ್"),
    (r"\bfree\b", "ಫ್ರೀ"),
    (r"\boffer\b", "ಆಫರ್"),
    (r"\bdetails\b", "ಡೀಟೇಲ್ಸ್"),
    (r"\bproject\b", "ಪ್ರಾಜೆಕ್ಟ್"),
    (r"\bteam\b", "ಟೀಮ್"),
    (r"\bsuccess\b", "ಸಕ್ಸಸ್"),
    (r"\bresponse\b", "ರೆಸ್ಪಾನ್ಸ್"),
    (r"\bmessage\b", "ಮೆಸೇಜ್"),
    (r"\bcheck\b", "ಚೆಕ್"),
    (r"\bconfirm\b", "ಕನ್ಫರ್ಮ್"),
    (r"\bplease\b", "ಪ್ಲೀಸ್"),
    (r"\bsorry\b", "ಸಾರಿ"),
    (r"\bokay\b", "ಓಕೆ"),
    (r"\bsuper\b", "ಸೂಪರ್"),
    (r"\bactually\b", "ಆಕ್ಚುವಲಿ"),
    (r"\bstatus\b", "ಸ್ಟೇಟಸ್"),
    (r"\blink\b", "ಲಿಂಕ್"),
    (r"\bamount\b", "ಅಮೌಂಟ್"),
    (r"\bdocuments\b", "ಡಾಕ್ಯುಮೆಂಟ್ಸ್"),
    (r"\bbranch\b", "ಬ್ರಾಂಚ್"),
    (r"%", " ಪರ್ಸೆಂಟ್"),
]

DYNAMIC_TAG_RE = re.compile(
    r"\[(normal|natural|fast|slow|loud|shout|soft|happy|sad|anger|surprise|fear|disgust|pause\s*:\s*[0-9]+(?:\.[0-9]+)?)\]",
    flags=re.IGNORECASE,
)


def normalize_kannada_pronunciation(text: str) -> str:
    out = unicodedata.normalize("NFC", text.strip())
    for pat, repl in KANGLISH_PHONETIC_MAP:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    out = out.replace("\u200c", "").replace("\u200d", "")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def build_locked_caption(spk_name: str, style_key: str) -> str:
    if spk_name in V5_SPEAKER_SIGNATURES:
        sig = V5_SPEAKER_SIGNATURES[spk_name]
        if style_key in EMOTION_TEMPLATES:
            return f"{sig} " + EMOTION_TEMPLATES[style_key].format(spk=spk_name)
        v5_clause = V5_MODE_CLAUSES.get(style_key, V5_MODE_CLAUSES["expressive_conversational"])
        return (
            f"{sig} {spk_name} speaks natural Kannada smoothly {v5_clause}. "
            f"Very clear close-sounding audio with no background noise."
        )
    if style_key in EMOTION_TEMPLATES:
        return EMOTION_TEMPLATES[style_key].format(spk=spk_name)
    clause = LOCKED_MODE_CLAUSES.get(style_key, LOCKED_MODE_CLAUSES["expressive_conversational"])
    return (
        f"{spk_name}'s voice is clear, warm, and natural in a very close-sounding studio recording "
        f"with no background noise. {spk_name} speaks fluently {clause}."
    )


STYLE_PRESETS = {
    k: build_locked_caption("Karthik", k)
    for k in list(
        dict.fromkeys(
            list(LOCKED_MODE_CLAUSES.keys())
            + list(V5_MODE_CLAUSES.keys())
            + list(EMOTION_TEMPLATES.keys())
        )
    )
}


def parse_inline_dynamic_segments(raw_text: str) -> list[tuple[str | None, str, float]]:
    parts = []
    cur_mode: str | None = None
    pending_pause = 0.18
    pos = 0
    for m in DYNAMIC_TAG_RE.finditer(raw_text):
        chunk = raw_text[pos : m.start()].strip()
        if chunk:
            parts.append((cur_mode, chunk, pending_pause))
            pending_pause = 0.18
        tag_val = m.group(1).strip().lower()
        if tag_val.startswith("pause"):
            p_sec = float(tag_val.split(":")[1].strip())
            if parts:
                prev_m, prev_c, _ = parts[-1]
                parts[-1] = (prev_m, prev_c, max(0.08, min(2.0, p_sec)))
            else:
                pending_pause = max(0.08, min(2.0, p_sec))
        else:
            cur_mode = "natural" if tag_val == "normal" else ("loud" if tag_val == "shout" else tag_val)
        pos = m.end()
    tail = raw_text[pos:].strip()
    if tail:
        parts.append((cur_mode, tail, pending_pause))

    expanded: list[tuple[str | None, str, float]] = []
    for mode_tag, chunk_txt, end_p in parts:
        sents = [s.strip() for s in re.split(r"(?<=[\.!\?।])\s+", chunk_txt) if s.strip()]
        merged_sents: list[str] = []
        for s in sents:
            if merged_sents and len(merged_sents[-1]) < 18:
                opener = re.sub(r"[\.!\?]+$", ",", merged_sents[-1])
                merged_sents[-1] = opener + " " + s
            else:
                merged_sents.append(s)
        for sj, sent_str in enumerate(merged_sents):
            p_use = end_p if sj == len(merged_sents) - 1 else 0.17
            expanded.append((mode_tag, sent_str, p_use))
    return expanded


def detect_dynamic_beat(text_line: str) -> tuple[str, float, float]:
    """Conservative, natural human beat detector: ~75% stays 'natural', shifting only when text genuinely warrants it."""
    t = text_line.strip()
    loud_cues = ("ನಿಲ್ಲಿಸಿ", "ಹೇಯ್", "ಏಯ್", "ಎಚ್ಚರಿಕೆ", "ಬೇಗ ಬನ್ನಿ", "ಇಲ್ಲೇ ನೋಡಿ")
    slow_cues = ("ಪಾಯಿಂಟ್", "ಪರ್ಸೆಂಟ್", "ನೆನಪಿಟ್ಟುಕೊಳ್ಳಿ", "ಮುಖ್ಯವಾದ", "ಜೀರೋ ಫೋರ್‌ಕ್ಲೋಶರ್", "...")
    soft_cues = ("ಅಯ್ಯೋ", "ಚಿಂತೆ ಮಾಡ್ಬೇಡಿ", "ಚಿಂತೆ ಬೇಡ", "ಸಮಾಧಾನ", "ಕ್ಷಮಿಸಿ")
    fast_cues = ("ವಾವ್ ಸೂಪರ್", "ಓ ಹೌದಾ!", "ಪರ್ಫೆಕ್ಟ್ ಸರ್!", "ಇವಾಗ್ಲೇ ಕಳಿಸ್ತೀನಿ")

    if "!!" in t or any(w in t for w in loud_cues):
        return "loud", 0.24, 0.75
    if any(w in t for w in soft_cues):
        return "soft", 0.26, 0.72
    if any(w in t for w in slow_cues):
        return "slow", 0.24, 0.71
    if any(w in t for w in fast_cues) or ("!" in t and len(t) <= 68):
        return "fast", 0.18, 0.74
    if "?" in t:
        return "natural", 0.25, 0.73
    return "natural", 0.20, 0.73


def load_local_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    secret_file = CODE_ROOT / ".secrets" / "hf_token.txt"
    if secret_file.exists():
        val = secret_file.read_text(encoding="utf-8").strip()
        if val.startswith("hf_"):
            return val
    return None
