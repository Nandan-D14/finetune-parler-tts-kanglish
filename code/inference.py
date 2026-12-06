#!/usr/bin/env python3
import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

LOCKED_MODE_CLAUSES = {
    "energetic_storyteller": "with lively, expressive intonation at a brisk conversational pace",
    "expressive_conversational": "with warm, natural everyday intonation at a moderate conversational pace",
    "casual_calm": "with gentle, reassuring warmth at a smooth moderate pace",
    "crisp_professional": "with clear, confident articulation at a steady moderate pace",
    "conversational": "with warm, natural everyday intonation at a moderate conversational pace",
    "narration": "with gentle, reassuring warmth at a smooth moderate pace",
    "command": "with clear, confident articulation at a steady moderate pace",
    "news": "with clear, confident articulation at a steady moderate pace",
}

EMOTION_TEMPLATES = {
    "happy": (
        "{spk} speaks in a bright, cheerful, and joyful happy tone full of warmth, excitement, "
        "and lively animated pitch at an upbeat pace. Very clear close-sounding studio audio with no background noise."
    ),
    "sad": (
        "{spk} speaks slowly in a soft, low-pitched, deeply sorrowful and heartbroken sad tone, "
        "heavy with grief and quiet emotion. Very clear close-sounding studio audio with no background noise."
    ),
    "anger": (
        "{spk} speaks in a sharp, firm, intense, and frustrated angry tone with strong emphasis "
        "and forceful delivery. Very clear close-sounding studio audio with no background noise."
    ),
    "surprise": (
        "{spk} speaks in a highly animated, higher-pitched, astonished, and amazed surprised tone "
        "with wide pitch swings. Very clear close-sounding studio audio with no background noise."
    ),
    "fear": (
        "{spk} speaks in a tense, anxious, urgent, and fearful tone with worried emotional depth "
        "at a slightly hurried pace. Very clear close-sounding studio audio with no background noise."
    ),
    "disgust": (
        "{spk} speaks in an emphatic, displeased, and strongly dissatisfied tone with clear expressive inflection. "
        "Very clear close-sounding studio audio with no background noise."
    ),
}

EMOTION_SHOWCASE_SAMPLES = [
    (
        "01_Happy_Joyful",
        "happy",
        "ವಾವ್ ಸೂಪರ್! ಕೊನೆಗೂ ನಮ್ಮ ಇಡೀ ಟೀಮ್ ಕಷ್ಟಪಟ್ಟು ಮಾಡಿದ ಪ್ರಾಜೆಕ್ಟ್ ಗ್ರ್ಯಾಂಡ್ ಸಕ್ಸಸ್ ಆಯ್ತು, ನಂಗೆ ಇವತ್ತು ಎಷ್ಟು ಖುಷಿ ಆಗ್ತಿದೆ ಗೊತ್ತಾ!",
    ),
    (
        "02_Sad_Heartbroken",
        "sad",
        "ಅಯ್ಯೋ... ಎಷ್ಟು ದಿನದಿಂದ ಕಾದಿದ್ದೆ ಗೊತ್ತಾ, ಆದ್ರೆ ಕೊನೆ ಕ್ಷಣದಲ್ಲಿ ಎಲ್ಲಾನೂ ಕೈ ತಪ್ಪಿ ಹೋಯ್ತು ಅನ್ನೋವಾಗ ಮನಸ್ಸಿಗೆ ತುಂಬಾ ನೋವಾಗುತ್ತೆ.",
    ),
    (
        "03_Angry_Frustrated",
        "anger",
        "ಎಷ್ಟು ಸಲ ಹೇಳ್ಬೇಕು ನಿಮಗೆ ಇದೇ ಮಾತನ್ನ! ಬೆಳಿಗ್ಗೆಯಿಂದ ಮೂರು ಸಲ ಕಾಲ್ ಮಾಡಿದ್ರೂ ಯಾರೂ ಸರಿಯಾಗಿ ರೆಸ್ಪಾನ್ಸ್ ಮಾಡ್ತಿಲ್ಲ ಅಂದ್ರೆ ಏನರ್ಥ ಇದು!",
    ),
    (
        "04_Surprised_Amazed",
        "surprise",
        "ಏನು! ನಿಜವಾಗ್ಲೂ ಹೇಳ್ತಿದ್ದೀರಾ? ರಾತ್ರೋರಾತ್ರಿ ಇಷ್ಟು ದೊಡ್ಡ ಬದಲಾವಣೆ ಹೆಂಗೆ ಆಯ್ತು ಅಂತ ನನ್ನ ಕಣ್ಣನ್ನೇ ನಂಬೋಕೆ ಆಗ್ತಿಲ್ಲ!",
    ),
    (
        "05_Fearful_Anxious",
        "fear",
        "ದಯವಿಟ್ಟು ಬೇಗ ಬನ್ನಿ, ಹೊರಗಡೆ ಜೋರು ಮಳೆ ಗಾಳಿ ಶುರುವಾಗಿದೆ ಮತ್ತೆ ಕರೆಂಟ್ ಕೂಡ ಹೋಯ್ತು, ನಂಗೆ ಇಲ್ಲಿ ಒಬ್ಬಳೇ ಇರೋಕೆ ತುಂಬಾ ಭಯ ಆಗ್ತಿದೆ!",
    ),
]


V5_SPEAKER_SIGNATURES = {
    "Nandini": "Nandini, a lively young Bangalore woman with a bright warm natural female voice:",
    "Bhavana": "Bhavana, a calm articulate Bangalore woman with a gentle clear natural female voice:",
    "Karthik": "Karthik, a young urban Kannada man with a crisp warm natural male baritone voice:",
    "Darshan": "Darshan, an animated expressive Kannada man with an engaging resonant male voice:",
}

V5_MODE_CLAUSES = {
    "natural": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "normal": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "expressive_conversational": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "conversational": "in a warm, natural everyday human conversation with crisp clear word pronunciation at a comfortable natural pace",
    "fast": "at a slightly brisk, quickened lively conversational pace with sharp crisp word pronunciation",
    "energetic_storyteller": "at a slightly brisk, quickened lively storyteller pace with dynamic pitch and sharp crisp pronunciation",
    "slow": "at a slightly slower, unhurried, deliberate conversational pace with clear careful pronunciation",
    "casual_calm": "in a relaxed, calm, reassuring human conversational style with crisp pronunciation at an unhurried pace",
    "narration": "in a relaxed, calm, reassuring human conversational style with crisp pronunciation at an unhurried pace",
    "loud": "in a loud, raised, projected emphatic voice calling out clearly with strong energy and crisp pronunciation",
    "shout": "in a loud, raised, projected emphatic voice calling out clearly with strong energy and crisp pronunciation",
    "soft": "in a soft, gentle, quiet reassuring voice with clear pronunciation at a calm pace",
    "crisp_professional": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
    "command": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
    "news": "in a confident, natural everyday professional style with smooth human flow and razor-sharp pronunciation at a steady pace",
}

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
    for k in list(dict.fromkeys(list(LOCKED_MODE_CLAUSES.keys()) + list(V5_MODE_CLAUSES.keys()) + list(EMOTION_TEMPLATES.keys())))
}

TWO_SPEAKER_LOAN_CALL = [
    ("Suresh", "ನಮಸ್ಕಾರ ಮೇಡಂ, ನಾನು ಸುರೇಶ್ ಮಾತಾಡ್ತಿದ್ದೀನಿ ಕರ್ನಾಟಕ ಫೈನಾನ್ಸ್ ಬ್ಯಾಂಕ್ ಕಡೆಯಿಂದ. ಇವಾಗ ಮಾತಾಡೋಕೆ ಎರಡು ನಿಮಿಷ ಫ್ರೀ ಟೈಮ್ ಇದೆಯಾ ಮೇಡಂ?"),
    ("Anu", "ನಮಸ್ಕಾರ ಸುರೇಶ್ ಅವರೇ, ಹೌದು ಹೇಳಿ, ಏನು ವಿಷಯ ಅಂತ ತಿಳ್ಕೊಬಹುದಾ?"),
    ("Suresh", "ಮೇಡಂ ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್ ಟ್ರಾನ್ಸಾಕ್ಷನ್ ಮತ್ತೆ ಕ್ರೆಡಿಟ್ ಸ್ಕೋರ್ ತುಂಬಾ ಚೆನ್ನಾಗಿರೋದ್ರಿಂದ ನಿಮಗೆ ಎಂಟು ಲಕ್ಷ ರೂಪಾಯಿವರೆಗೂ ಪ್ರೀ ಅಪ್ರೂವ್ಡ್ ಪರ್ಸನಲ್ ಲೋನ್ ಆಫರ್ ಬಂದಿದೆ."),
    ("Anu", "ಓ ಹೌದಾ! ಆಕ್ಚುವಲಿ ನಾನು ಮನೆ ಇಂಟೀರಿಯರ್ ಕೆಲಸಕ್ಕೆ ಒಂದು ಐದು ಲಕ್ಷ ಲೋನ್ ನೋಡ್ತಾ ಇದ್ದೆ. ಇದಕ್ಕೆ ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಮತ್ತೆ ಪ್ರೊಸೆಸಿಂಗ್ ಚಾರ್ಜಸ್ ಎಷ್ಟಾಗುತ್ತೆ?"),
    ("Suresh", "ಸೂಪರ್ ಮೇಡಂ! ನಿಮಗೆ ವರ್ಷಕ್ಕೆ ಕೇವಲ ಹತ್ತು ಪಾಯಿಂಟ್ ಐದು ಪರ್ಸೆಂಟ್ ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಸಿಗುತ್ತೆ, ಮತ್ತೆ ಆರು ತಿಂಗಳ ನಂತರ ಲೋನ್ ಕ್ಲೋಸ್ ಮಾಡಿದ್ರೆ ಜೀರೋ ಫೋರ್‌ಕ್ಲೋಶರ್ ಚಾರ್ಜಸ್ ಇರುತ್ತೆ."),
    ("Anu", "ಇದು ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ! ಹಾಗಾದ್ರೆ ಇದಕ್ಕೆ ಏನೆಲ್ಲಾ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಬೇಕಾಗುತ್ತೆ, ಬ್ಯಾಂಕ್ ಬ್ರಾಂಚ್‌ಗೆ ಬರಬೇಕಾ?"),
    ("Suresh", "ಬ್ರಾಂಚ್‌ಗೆ ಬರೋ ಅವಶ್ಯಕತೇನೇ ಇಲ್ಲ ಮೇಡಂ! ಬರೀ ನಿಮ್ಮ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ಮತ್ತೆ ಆಧಾರ್ ಒಟಿಪಿ ಮುಖಾಂತರ ಆನ್‌ಲೈನ್ ಕೆವೈಸಿ ಮಾಡಿದ್ರೆ ಸಾಕು, ಎರಡೇ ಗಂಟೆಯಲ್ಲಿ ಅಮೌಂಟ್ ನಿಮ್ಮ ಅಕೌಂಟ್‌ಗೆ ಜಮಾ ಆಗುತ್ತೆ."),
    ("Anu", "ಸರಿ ಸುರೇಶ್ ಅವರೇ, ನನ್ನ ವಾಟ್ಸಾಪ್ ನಂಬರ್‌ಗೆ ನಾಲ್ಕು ವರ್ಷದ ಇಎಂಐ ಡೀಟೇಲ್ಸ್ ಕಳಿಸಿ, ನಾನು ಇವತ್ತು ಸಂಜೆ ಚೆಕ್ ಮಾಡಿ ನಿಮಗೆ ಕನ್ಫರ್ಮ್ ಮಾಡ್ತೀನಿ."),
    ("Suresh", "ಖಂಡಿತ ಮೇಡಂ, ಇವಾಗ್ಲೇ ಕಳಿಸ್ತೀನಿ! ನಿಮ್ಮ ಅಮೂಲ್ಯವಾದ ಸಮಯ ಕೊಟ್ಟಿದ್ದಕ್ಕೆ ತುಂಬಾ ಧನ್ಯವಾದಗಳು ಮೇಡಂ, ಒಳ್ಳೆ ದಿನ ಆಗ್ಲಿ, ನಮಸ್ಕಾರ!"),
]

DYNAMIC_INFOTAINMENT_STORY = [
    "ನಿಮಗೆ ಗೊತ್ತಾ ಸ್ನೇಹಿತರೆ, ಇವತ್ತು ನಮ್ಮ ಬೆಂಗಳೂರಿನಲ್ಲಿ ನಡೆಯುತ್ತಿರುವ ಒಂದು ಹೊಸ ಟೆಕ್ನಾಲಜಿ ಬದಲಾವಣೆ ಇಡೀ ದೇಶದ ಗಮನ ಸೆಳೆಯುತ್ತಿದೆ! ನಾವು ದಿನಾ ಫೋನ್‌ನಲ್ಲಿ ಮಾತಾಡೋ ಭಾಷೆನೇ ಈಗ ಕಂಪ್ಯೂಟರ್ ಕೂಡ ಅಷ್ಟೇ ಸಹಜವಾಗಿ ಅರ್ಥ ಮಾಡಿಕೊಳ್ಳುತ್ತಿದೆ.",
    "ಆದರೆ ಇದರ ಹಿಂದೆ ಇರೋ ನಿಜವಾದ ಕಥೆ ಏನು ಗೊತ್ತಾ? ಮೊದಲೆಲ್ಲಾ ವಾಯ್ಸ್ ಟೆಕ್ನಾಲಜಿ ಅಂದ್ರೆ ಬರೀ ರೋಬೋಟ್ ತರಹ ಒಂದೇ ಸಮನೆ ಓದುತ್ತಿತ್ತು, ಅದರಲ್ಲಿ ಮನುಷ್ಯರ ಭಾವನೆ ಆಗಲಿ ಏರಿಳಿತ ಆಗಲಿ ಇರುತ್ತಿರಲಿಲ್ಲ.",
    "ಇಲ್ಲೇ ನೋಡಿ ನಿಜವಾದ ಟ್ವಿಸ್ಟ್ ಇರೋದು! ಇವಾಗ ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಎಷ್ಟು ಮುಂದುವರಿದಿದೆ ಅಂದ್ರೆ, ಎಲ್ಲಿ ನಿಲ್ಲಿಸಬೇಕು, ಎಲ್ಲಿ ಜೋರಾಗಿ ಹೇಳಬೇಕು ಮತ್ತೆ ಎಲ್ಲಿ ಸಮಾಧಾನವಾಗಿ ವಿವರಿಸಬೇಕು ಅನ್ನೋದನ್ನ ತಾನಾಗಿಯೇ ಗುರುತಿಸುತ್ತೆ!",
    "ಇದರಿಂದ ಮುಂದಿನ ದಿನಗಳಲ್ಲಿ ನಮ್ಮ ಹಳ್ಳಿಯಿಂದ ಹಿಡಿದು ಸಿಟಿಯವರೆಗೂ ಪ್ರತಿಯೊಬ್ಬರಿಗೂ ತಮ್ಮದೇ ಕನ್ನಡ ಭಾಷೆಯಲ್ಲಿ ಬ್ಯಾಂಕಿಂಗ್, ಶಿಕ್ಷಣ ಮತ್ತು ಆರೋಗ್ಯ ಸೇವೆಗಳು ಇನ್ನೂ ಸುಲಭವಾಗಿ ಸಿಗಲಿವೆ. ಮುಂದಿನ ವಿಶೇಷ ಸಂಚಿಕೆಯಲ್ಲಿ ಮತ್ತೆ ಸಿಗೋಣ, ನಮಸ್ಕಾರ!",
]


DYNAMIC_TAG_RE = re.compile(
    r"\[(normal|natural|fast|slow|loud|shout|soft|happy|sad|anger|surprise|fear|disgust|pause\s*:\s*[0-9]+(?:\.[0-9]+)?)\]",
    flags=re.IGNORECASE,
)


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

    # Split multi-sentence chunks at . ! ? so mid-prompt ! or ? never triggers premature EOS
    expanded: list[tuple[str | None, str, float]] = []
    for mode_tag, chunk_txt, end_p in parts:
        sents = [s.strip() for s in re.split(r"(?<=[\.!\?।])\s+", chunk_txt) if s.strip()]
        merged_sents: list[str] = []
        for s in sents:
            if merged_sents and len(merged_sents[-1]) < 18:
                # Replace mid-exclamation/question before merging short opener like "ಓ ಹೌದಾ!" or "ಥ್ಯಾಂಕ್ ಯು ಸರ್!"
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


def apply_dynamic_projection(wav: np.ndarray, mode_key: str) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 1e-4:
        return wav
    target_rms = 0.085
    gain = np.clip(target_rms / rms, 0.65, 1.55)
    scaled = wav * float(gain)
    if mode_key in ("loud", "shout", "anger"):
        scaled = np.tanh(scaled * 1.32) * 0.96
    elif mode_key in ("soft", "sad"):
        scaled = scaled * 0.82
    else:
        scaled = np.clip(scaled, -0.97, 0.97)
    return scaled.astype(np.float32)

DEMO_SAMPLES = [
    (
        "01_local_spoken_kannada.wav",
        "conversational",
        "ಏನ್ ಮಚ್ಚಾ, ಇವತ್ತು ಸಂಜೆ ಫ್ರೀ ಇದ್ದೀಯಾ? ಬಾ ಕಾಫಿ ಕುಡ್ಕೊಂಡು ಸ್ವಲ್ಪ ಆರಾಮಾಗಿ ಮಾತಾಡೋಣ.",
    ),
    (
        "02_kanglish_mixed_script.wav",
        "conversational",
        "ಬ್ರೋ, ಇವತ್ತು client call ಸ್ವಲ್ಪ late ಆಗುತ್ತೆ, ನಾನು meeting ಮುಗಿಸಿ ಆಮೇಲೆ update ಮಾಡ್ತೀನಿ ಸರಿನಾ?",
    ),
    (
        "03_kanglish_kannada_script.wav",
        "command",
        "ಪ್ಲೀಸ್ ನನ್ನ ವಾಟ್ಸಾಪ್‌ಗೆ ಲೊಕೇಶನ್ ಶೇರ್ ಮಾಡು, ಇನ್ನ ಹತ್ತು ನಿಮಿಷದಲ್ಲಿ ಆಫೀಸ್ ರೀಚ್ ಆಗ್ತೀನಿ.",
    ),
    (
        "04_twisted_ottakshara_retroflex.wav",
        "narration",
        "ಸ್ವಚ್ಛಂದವಾಗಿ ಹಾರುವ ಹಕ್ಕಿಗಳ ಕಲರವ ಕೇಳಿ ಕೃಷ್ಣನ ಮನಸ್ಸಿಗೆ ಅತ್ಯಂತ ಉತ್ಸಾಹವಾಯಿತು, ಕಪ್ಪೆ ಕಪ್ಪು ಕುಪ್ಪಸ ಹಾಕಿ ಕುಪ್ಪಳಿಸಿತು.",
    ),
    (
        "05_expressive_happy_kannada.wav",
        "happy",
        "ವಾವ್ ಸೂಪರ್! ಕೊನೆಗೂ ನಮ್ಮ ಟೀಮ್ ಪ್ರಾಜೆಕ್ಟ್ ಸಕ್ಸಸ್ ಆಯ್ತು, ನಂಗೆ ತುಂಬಾನೇ ಖುಷಿ ಆಗ್ತಿದೆ ಕಣೋ!",
    ),
    (
        "06_standard_formal_kannada.wav",
        "news",
        "ಕರ್ನಾಟಕದಾದ್ಯಂತ ಇಂದು ತಂತ್ರಜ್ಞಾನ ಮತ್ತು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಕ್ಷೇತ್ರದಲ್ಲಿ ಹೊಸ ಸಂಶೋಧನೆಗಳು ವೇಗವಾಗಿ ನಡೆಯುತ್ತಿವೆ.",
    ),
]

LOAN_CALL_SCRIPT = [
    ("conversational", 1.15, "ನಮಸ್ಕಾರ ಸರ್, ನಾನು ಪ್ರಣವ್ ಮಾತಾಡ್ತಿರೋದು ಕರ್ನಾಟಕ ಫೈನಾನ್ಸ್ ಬ್ಯಾಂಕ್ ಕಡೆಯಿಂದ. ಇವಾಗ ಮಾತಾಡೋಕೆ ನಿಮಗೆ ಎರಡು ನಿಮಿಷ ಫ್ರೀ ಟೈಮ್ ಇದ್ಯಾ ಸರ್?"),
    ("happy", 0.45, "ಥ್ಯಾಂಕ್ ಯು ಸರ್! ಆಕ್ಚುವಲಿ ನಿಮ್ಮ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್ ಟ್ರಾನ್ಸಾಕ್ಷನ್ ಮತ್ತೆ ಕ್ರೆಡಿಟ್ ಪ್ರೊಫೈಲ್ ತುಂಬಾ ಚೆನ್ನಾಗಿರೋದ್ರಿಂದ, ನಿಮಗೆ ಒಂದು ಸ್ಪೆಷಲ್ ಪ್ರೀ ಅಪ್ರೂವ್ಡ್ ಪರ್ಸನಲ್ ಲೋನ್ ಆಫರ್ ಬಂದಿದೆ ಸರ್."),
    ("conversational", 1.10, "ಸರ್ ನೀವು ಸದ್ಯಕ್ಕೆ ಮನೆ ರಿನೋವೇಶನ್ ಆಗಿರಬಹುದು, ಬಿಸಿನೆಸ್ ನೀಡ್ಸ್ ಅಥವಾ ಏನಾದ್ರೂ ಪರ್ಸನಲ್ ಪ್ಲಾನ್ಸ್‌ಗೆ ಲೋನ್ ತಗೊಳ್ಳೋ ಯೋಚನೆ ಮಾಡ್ತಿದ್ದೀರಾ ಸರ್?"),
    ("conversational", 0.45, "ಓ ಸೂಪರ್ ಸರ್, ಖಂಡಿತವಾಗ್ಲೂ ಇದು ನಿಮಗೆ ಒಳ್ಳೆ ಟೈಮ್‌ನಲ್ಲಿ ಸಿಗ್ತಾ ಇರೋ ಆಫರ್ ಅಂತಾನೇ ಹೇಳಬಹುದು."),
    ("conversational", 0.50, "ಇದರಲ್ಲಿ ನಿಮಗೆ ಹತ್ತು ಲಕ್ಷ ರೂಪಾಯಿವರೆಗೂ ಯಾವುದೇ ಸೆಕ್ಯೂರಿಟಿ ಅಥವಾ ಕೊಲ್ಯಾಟರಲ್ ಇಲ್ದೇನೆ ಇನ್‌ಸ್ಟಂಟ್ ಆಗಿ ಲೋನ್ ಸಿಗುತ್ತೆ ಸರ್."),
    ("conversational", 1.15, "ಸರ್ ನಿಮಗೆ ಅಂದಾಜು ಎಷ್ಟು ಅಮೌಂಟ್ ಅವಶ್ಯಕತೆ ಇರಬಹುದು ಅಂತ ಹೇಳ್ತೀರಾ? ಒಂದು ಐದು ಲಕ್ಷ ಸಾಕಾಗುತ್ತಾ ಅಥವಾ ಎಂಟರಿಂದ ಹತ್ತು ಲಕ್ಷದವರೆಗೂ ನೋಡ್ತಿದ್ದೀರಾ ಸರ್?"),
    ("happy", 0.45, "ಸರಿ ಸರ್, ಏಳು ಲಕ್ಷ ಅಂದ್ರೆ ಆರಾಮಾಗಿ ಇವತ್ತೇ ಸ್ಯಾಂಕ್ಷನ್ ಮಾಡ್ಕೊಡ್ಬಹುದು ಸರ್, ನಿಮಗೆ ಎಲಿಜಿಬಿಲಿಟಿ ಕೂಡ ಫುಲ್ ಕ್ಲಿಯರ್ ಆಗಿದೆ."),
    ("conversational", 0.50, "ಇಂಟರೆಸ್ಟ್ ರೇಟ್ ಬಗ್ಗೆ ಹೇಳ್ಬೇಕಂದ್ರೆ ಸರ್, ನಿಮಗೆ ವರ್ಷಕ್ಕೆ ಕೇವಲ ಹತ್ತು ಪಾಯಿಂಟ್ ಐದು ಪರ್ಸೆಂಟ್ ಇಂದ ಸ್ಟಾರ್ಟ್ ಆಗುತ್ತೆ, ಮಾರ್ಕೆಟ್‌ನಲ್ಲಿ ಇದು ತುಂಬಾ ಕಡಿಮೆ ರೇಟ್ ಸರ್."),
    ("conversational", 1.15, "ಮತ್ತೆ ಇಎಂಐ ಕಟ್ಟೋಕೆ ನಿಮಗೆ ಎಷ್ಟು ವರ್ಷದ ಟೆನ್ಯೂರ್ ಕಂಫರ್ಟಬಲ್ ಆಗುತ್ತೆ ಸರ್? ಮೂರು ವರ್ಷ ಇಟ್ಕೊಳ್ಳೋಣವಾ ಅಥವಾ ಐದು ವರ್ಷದ ಪ್ಲಾನ್ ನೋಡೋಣವಾ?"),
    ("conversational", 0.45, "ಹೌದು ಸರ್, ನಾಲ್ಕು ವರ್ಷ ಇಟ್ಕೊಂಡ್ರೆ ನಿಮಗೆ ಮಂತ್ಲಿ ಇಎಂಐ ಕೂಡ ತುಂಬಾನೇ ಕಡಿಮೆ ಬರುತ್ತೆ, ಸ್ಯಾಲರಿ ಮ್ಯಾನೇಜ್ ಮಾಡೋಕೂ ಈಸಿ ಆಗುತ್ತೆ."),
    ("conversational", 1.10, "ಆಮೇಲೆ ನೀವು ಕೇಳಿದ್ರಲ್ಲ ಸರ್ ಹಿಡನ್ ಚಾರ್ಜಸ್ ಏನಾದ್ರೂ ಇರುತ್ತಾ ಅಂತ? ಇಲ್ಲ ಸರ್, ಇದರಲ್ಲಿ ಜೀರೋ ಫೋರ್‌ಕ್ಲೋಶರ್ ಚಾರ್ಜಸ್ ಇರುತ್ತೆ."),
    ("conversational", 0.50, "ನೀವು ಆರು ತಿಂಗಳ ನಂತರ ಯಾವಾಗ ಬೇಕಾದ್ರೂ ಎಕ್ಸ್ಟ್ರಾ ಅಮೌಂಟ್ ಕಟ್ಟಿ ಲೋನ್ ಕ್ಲೋಸ್ ಮಾಡಿದ್ರೆ ಒಂದು ರೂಪಾಯಿ ಕೂಡ ಪೆನಾಲ್ಟಿ ಬೀಳಲ್ಲ ಸರ್, ಮತ್ತೆ ಪ್ರೊಸೆಸಿಂಗ್ ಫೀಸ್‌ನಲ್ಲೂ ಐವತ್ತು ಪರ್ಸೆಂಟ್ ಡಿಸ್ಕೌಂಟ್ ಕೊಡ್ತಿದ್ದೀವಿ."),
    ("conversational", 1.15, "ಸರ್ ವೆರಿಫಿಕೇಶನ್‌ಗೋಸ್ಕರ ಒಂದು ಸಣ್ಣ ಪ್ರಶ್ನೆ, ನಿಮ್ಮ ಮಂತ್ಲಿ ಸ್ಯಾಲರಿ ಇವಾಗ ಯಾವ ಬ್ಯಾಂಕ್ ಅಕೌಂಟ್‌ಗೆ ಕ್ರೆಡಿಟ್ ಆಗ್ತಿದೆ ಮತ್ತೆ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ರೆಡಿ ಇದ್ಯಾ ಸರ್?"),
    ("happy", 0.45, "ಪರ್ಫೆಕ್ಟ್ ಸರ್! ಇದಕ್ಕೆ ಫಿಸಿಕಲ್ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಏನೂ ಕೊಡೋ ಬೇಕಾಗಿಲ್ಲ, ಬರೀ ಪ್ಯಾನ್ ಕಾರ್ಡ್ ಮತ್ತೆ ಆಧಾರ್ ಒಟಿಪಿ ಮುಖಾಂತರ ಆನ್‌ಲೈನ್ ಕೆವೈಸಿ ಮಾಡಿದ್ರೆ ಸಾಕು, ಎರಡೇ ಗಂಟೇಲಿ ಅಮೌಂಟ್ ನಿಮ್ಮ ಅಕೌಂಟ್‌ಗೆ ಕ್ರೆಡಿಟ್ ಆಗುತ್ತೆ."),
    ("conversational", 0.45, "ನಾನು ಇವಾಗ್ಲೇ ನಿಮ್ಮ ವಾಟ್ಸಾಪ್ ನಂಬರ್‌ಗೆ ಕಂಪ್ಲೀಟ್ ಇಎಂಐ ಚಾರ್ಟ್ ಮತ್ತೆ ಅಫೀಷಿಯಲ್ ಅಪ್ಲಿಕೇಶನ್ ಲಿಂಕ್ ಕಳಿಸ್ತಾ ಇದ್ದೀನಿ ಸರ್, ನೀವು ಒಂದು ಸಲ ಚೆಕ್ ಮಾಡ್ಕೊಳ್ಳಿ."),
    ("happy", 0.30, "ನಿಮಗೆ ಯಾವ ಟೈಮ್ ಓಕೆ ಅಂತ ಮೆಸೇಜ್ ಮಾಡಿದ್ರೆ ನಾನೇ ಕಾಲ್ ಬ್ಯಾಕ್ ಮಾಡಿ ಸ್ಟೆಪ್ ಬೈ ಸ್ಟೆಪ್ ಪ್ರೋಸೆಸ್ ಕಂಪ್ಲೀಟ್ ಮಾಡ್ಕೊಡ್ತೀನಿ ಸರ್. ನಿಮ್ಮ ಅಮೂಲ್ಯವಾದ ಸಮಯ ಕೊಟ್ಟಿದ್ದಕ್ಕೆ ತುಂಬಾ ಧನ್ಯವಾದಗಳು ಸರ್, ಒಳ್ಳೆ ದಿನ ಆಗ್ಲಿ, ನಮಸ್ಕಾರ!"),
]


def measure_internal_pauses(wav: np.ndarray, sr: int) -> tuple[int, float]:
    hop = max(1, int(0.025 * sr))
    n_frames = len(wav) // hop
    if n_frames < 8:
        return 0, 0.0
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    ref_lvl = float(np.percentile(f_rms, 75))
    if ref_lvl < 1e-5:
        return 0, 0.0
    active = f_rms >= (0.095 * ref_lvl)
    act_idx = np.where(active)[0]
    if len(act_idx) < 4:
        return 0, 0.0
    interior = active[int(act_idx[0]) : int(act_idx[-1]) + 1]
    stalls = 0
    max_gap_s = 0.0
    cur_sil = 0
    for is_act in interior:
        if not is_act:
            cur_sil += 1
        else:
            if cur_sil > 0:
                gap_s = cur_sil * 0.025
                if gap_s > max_gap_s:
                    max_gap_s = gap_s
                if gap_s >= 0.36:
                    stalls += 1
                cur_sil = 0
    return stalls, round(max_gap_s, 3)


def extract_voice_fingerprint(wav: np.ndarray, sr: int) -> np.ndarray | None:
    n_fft = 2048
    hop = 1024
    if len(wav) < n_fft * 2:
        return None
    n_frames = 1 + (len(wav) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(n_fft).astype(np.float32)
    frames = wav[idx] * win[None, :]
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    keep = f_rms >= np.percentile(f_rms, 45)
    if int(np.sum(keep)) < 2:
        keep = np.ones(n_frames, dtype=bool)
    spec = np.abs(np.fft.rfft(frames[keep], axis=1)) + 1e-7
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    edges = np.geomspace(75.0, 4200.0, 29)
    bands = []
    for b_lo, b_hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= b_lo) & (freqs < b_hi)
        if np.any(mask):
            bands.append(float(np.mean(np.log(spec[:, mask]))))
    vec = np.array(bands, dtype=np.float32)
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def comfort_pause(pause_sec: float, sr: int, seed_val: int) -> np.ndarray:
    n = max(1, int(pause_sec * sr))
    rng = np.random.default_rng(seed_val)
    room = rng.normal(0.0, 0.00035, size=n).astype(np.float32)
    fade = min(int(0.015 * sr), n // 3)
    if fade > 0:
        room[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        room[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return room


def compact_excess_silences(wav: np.ndarray, sr: int, max_keep_s: float = 0.22, trigger_s: float = 0.35) -> np.ndarray:
    hop = max(1, int(0.020 * sr))
    n_frames = len(wav) // hop
    if n_frames < 12:
        return wav
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    p75 = float(np.percentile(f_rms, 75))
    if p75 < 1e-5:
        return wav
    # Consonant-safe low threshold + 40 ms guard around speech islands
    raw_sil = f_rms < max(0.0035, 0.038 * p75)
    is_silent = raw_sil.copy()
    act_idx = np.where(~raw_sil)[0]
    if len(act_idx) < 4:
        return wav
    for a_i in act_idx:
        is_silent[max(0, int(a_i) - 2) : min(n_frames, int(a_i) + 3)] = False
    first_f, last_f = int(act_idx[0]), int(act_idx[-1])

    trig_frames = int(round(trigger_s / 0.020))
    keep_frames = max(2, int(round(max_keep_s / 0.020)))
    xfade = min(hop // 2, int(0.012 * sr))

    pieces = []
    f_ptr = 0
    while f_ptr < n_frames:
        if first_f < f_ptr < last_f and is_silent[f_ptr]:
            run_end = f_ptr
            while run_end < last_f and is_silent[run_end]:
                run_end += 1
            run_len = run_end - f_ptr
            if run_len >= trig_frames:
                half_k = keep_frames // 2
                left_slice = wav[f_ptr * hop : (f_ptr + half_k) * hop].copy()
                right_slice = wav[(run_end - (keep_frames - half_k)) * hop : run_end * hop].copy()
                if xfade > 0 and len(left_slice) > xfade and len(right_slice) > xfade:
                    w = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                    blend = left_slice[-xfade:] * (1.0 - w) + right_slice[:xfade] * w
                    pieces.append(left_slice[:-xfade])
                    pieces.append(blend)
                    pieces.append(right_slice[xfade:])
                else:
                    pieces.append(left_slice)
                    pieces.append(right_slice)
                f_ptr = run_end
                continue
        next_ptr = f_ptr + 1
        pieces.append(wav[f_ptr * hop : next_ptr * hop])
        f_ptr = next_ptr

    if n_frames * hop < len(wav):
        pieces.append(wav[n_frames * hop :])
    return np.concatenate(pieces, axis=0).astype(np.float32)


def load_local_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    secret_file = Path(__file__).resolve().parent / ".secrets" / "hf_token.txt"
    if secret_file.exists():
        val = secret_file.read_text(encoding="utf-8").strip()
        if val.startswith("hf_"):
            return val
    return None


def main():
    parser = argparse.ArgumentParser(description="Synthesize fluent Kannada & Kanglish speech with Indic Parler-TTS.")
    root_out = Path(__file__).resolve().parent / "outputs"
    default_model_dir = str(
        next(
            (
                p
                for p in (
                    root_out / "final_model_v5",
                    root_out / "final_model_v4",
                    root_out / "final_model_v3_surgical",
                    root_out / "final_model_v3",
                    root_out / "final_model_v2",
                    root_out / "final_model",
                )
                if p.exists()
            ),
            root_out / "final_model_v3_surgical",
        )
    )
    parser.add_argument(
        "--model",
        default=default_model_dir,
        help="Local checkpoint folder (outputs/final_model_v3_surgical) or HF Hub ID",
    )
    parser.add_argument(
        "--text",
        default="ಏನ್ ಗುರು, ನಾಳೆ morning ಹತ್ತು ಗಂಟೆಗೆ meeting ಇದ್ಯಾ ಅಥವಾ ಮನೇಲೇ ಇರ್ತೀಯಾ?",
        help="Kannada or Kanglish text prompt to synthesize",
    )
    parser.add_argument(
        "--style",
        choices=list(STYLE_PRESETS.keys()),
        default="conversational",
        help="Preset style caption",
    )
    parser.add_argument("--description", default=None, help="Custom English caption overriding --style")
    parser.add_argument("--speaker-name", default="Karthik", help="Kannada speaker (Karthik, Nandini, Darshan, Bhavana, Suresh, Anu)")
    parser.add_argument("--out", default="suresh_out.wav", help="Output WAV path")
    parser.add_argument("--demo", action="store_true", help="Generate 6 showcase WAVs")
    parser.add_argument("--loan-call", action="store_true", help="Generate 1.5-2 min Kannada/Kanglish loan call-center recording")
    parser.add_argument("--loan-call-1min", action="store_true", help="Generate ~1 min (7-turn) Kannada/Kanglish loan call-center recording")
    parser.add_argument("--dynamic", action="store_true", help="Split text into sentences and dynamically switch modes/pauses per beat")
    parser.add_argument("--v3-showcase", action="store_true", help="Generate V3 showcase WAVs into outputs/v3_showcase/")
    parser.add_argument("--surgical-showcase", action="store_true", help="Generate Voice-Locked Fluent Male/Female/2-Speaker/Storyteller WAVs into outputs/v3_surgical_showcase/")
    parser.add_argument("--v4-showcase", action="store_true", help="Generate V4 Strictly-Fluent & 100%-Invariant-Voice WAVs into outputs/v4_showcase/")
    parser.add_argument("--v5-showcase", action="store_true", help="Generate V5 Fluent-Human (Nandini, Karthik, Darshan, Bhavana) WAVs into outputs/v5_showcase/")
    parser.add_argument("--base-v5-showcase", action="store_true", help="Generate base-model mirrors of v5_showcase + demos/ (Anu, Suresh) into outputs/base_v5_showcase/")
    parser.add_argument("--base-raw-v5-showcase", action="store_true", help="Generate raw single-shot base-model mirrors (no retries/post-processing) into outputs/base_raw_v5_showcase/")
    parser.add_argument("--emotion-showcase", action="store_true", help="Generate Happy/Sad/Anger/Surprise/Fear Kannada WAVs for Anu & Suresh into outputs/v4_emotion_showcase/")
    parser.add_argument("--demo-dir", default=None, help="Custom directory for --demo outputs")
    parser.add_argument("--demo-suffix", default="", help="Optional filename suffix before .wav (e.g. __A_BASE)")
    parser.add_argument("--temperature", type=float, default=0.72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-asr-check", action="store_true", help="Disable Whisper Kannada ASR pronunciation verification")
    args = parser.parse_args()

    token = load_local_token()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    model = ParlerTTSForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
        token=token,
    ).to(device)
    model.eval()

    prompt_tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
    desc_tokenizer_name = model.config.text_encoder._name_or_path
    description_tokenizer = AutoTokenizer.from_pretrained(desc_tokenizer_name, token=token)

    asr_verifier = None
    compute_cer_fn = None
    if not args.no_asr_check:
        from check_audio_asr import KannadaASRVerifier, compute_cer as _compute_cer

        asr_verifier = KannadaASRVerifier(device=device)
        compute_cer_fn = _compute_cer

    def synth_one(text_str: str, caption_str: str, out_path: Path, seed_val: int):
        wav_arr, sr_out, diag = generate_turn_array(text_str, caption_str, seed_val)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav_arr, sr_out)
        dur = len(wav_arr) / float(sr_out)
        cer_str = f" | CER={diag['cer']*100:.1f}% | ASR={diag['asr_text'][:55]}" if diag.get("cer") is not None else ""
        print(f"Saved {out_path} ({dur:.2f}s @ {sr_out} Hz{cer_str})")

    def generate_turn_array(
        text_str: str,
        caption_str: str,
        seed_val: int,
        temp_override: float | None = None,
        ref_voice_fp: np.ndarray | None = None,
        mode_hint: str = "natural",
    ) -> tuple[np.ndarray, int, dict]:
        prompt_text = normalize_kannada_pronunciation(text_str)
        desc_ids = description_tokenizer(caption_str.strip(), return_tensors="pt").to(device)
        prompt_ids = prompt_tokenizer(prompt_text, return_tensors="pt").to(device)
        sr = int(model.config.sampling_rate)
        temp_use = temp_override if temp_override is not None else args.temperature

        expected_min = max(1.1, len(prompt_text) * 0.048)
        expected_max = min(17.5, max(4.2, len(prompt_text) * 0.135))
        target_dur = max(1.6, len(prompt_text) * 0.078)
        best_wav = None
        best_score = 1e9
        best_diag = {"stalls": 0, "max_gap_s": 0.0, "voice_sim": 1.0, "fp": None, "cer": None, "asr_text": ""}

        max_tries = 6 if (ref_voice_fp is not None or asr_verifier is not None) else 3
        for retry in range(max_tries):
            torch.manual_seed(seed_val + retry * 97)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val + retry * 97)
            temp_try = max(0.66, temp_use - 0.02 * max(0, retry - 2))
            with torch.no_grad():
                generation = model.generate(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_ids.attention_mask,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_ids.attention_mask,
                    do_sample=True,
                    temperature=temp_try,
                    min_new_tokens=max(16, int(expected_min * 75)),
                    max_length=1650,
                )
            wav = generation.cpu().float().numpy().squeeze()
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            thr = max(0.007, float(np.max(np.abs(wav))) * 0.032)
            idx_nz = np.where(np.abs(wav) > thr)[0]
            if len(idx_nz) > 100:
                pad = int(0.045 * sr)
                s_i = max(0, int(idx_nz[0]) - pad)
                e_i = min(len(wav), int(idx_nz[-1]) + pad)
                wav = wav[s_i:e_i]
            wav = compact_excess_silences(wav, sr, max_keep_s=0.22, trigger_s=0.35)
            dur = len(wav) / float(sr)
            stalls, max_gap_s = measure_internal_pauses(wav, sr)
            fp = extract_voice_fingerprint(wav, sr)
            voice_sim = float(np.dot(ref_voice_fp, fp)) if (ref_voice_fp is not None and fp is not None) else 1.0

            cer_val = None
            asr_txt = ""
            cer_pen = 0.0
            if asr_verifier is not None and compute_cer_fn is not None:
                asr_txt = asr_verifier.transcribe_array(wav, sr)
                cer_val = compute_cer_fn(prompt_text, asr_txt)
                cer_pen = cer_val * 32.0

            voice_drift_pen = max(0.0, 1.0 - voice_sim) * 32.0
            stall_pen = stalls * 2.6 + max(0.0, max_gap_s - 0.30) * 4.5
            dur_pen = abs(dur - target_dur) * 0.55 + (6.0 if (dur < expected_min or dur > expected_max) else 0.0)
            total_pen = dur_pen + stall_pen + voice_drift_pen + cer_pen

            if total_pen < best_score:
                best_score = total_pen
                best_wav = wav
                best_diag = {
                    "stalls": stalls,
                    "max_gap_s": max_gap_s,
                    "voice_sim": round(voice_sim, 4),
                    "fp": fp,
                    "cer": cer_val,
                    "asr_text": asr_txt,
                    "retry_chosen": retry,
                }
            cer_ok = (cer_val is None) or (cer_val <= 0.14)
            if expected_min <= dur <= expected_max and stalls == 0 and voice_sim >= 0.958 and cer_ok:
                break

        wav = best_wav.copy()
        fade = min(int(0.03 * sr), len(wav) // 8)
        if fade > 0:
            edge = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
            wav[:fade] *= edge
            wav[-fade:] *= edge[::-1]
        wav = apply_dynamic_projection(wav, mode_hint)
        peak = float(np.max(np.abs(wav)))
        if peak > 0.95:
            wav = wav * (0.95 / peak)
        return wav.astype(np.float32), sr, best_diag

    kn_name_map = {
        "Pranav": "ಪ್ರಣವ್",
        "Kavya": "ಕಾವ್ಯ",
        "Vikram": "ವಿಕ್ರಮ್",
        "Suresh": "ಸುರೇಶ್",
        "Anu": "ಅನು",
        "Chetan": "ಚೇತನ್",
        "Vidya": "ವಿದ್ಯಾ",
        "Nandini": "ನಂದಿನಿ",
        "Bhavana": "ಭಾವನಾ",
        "Karthik": "ಕಾರ್ತಿಕ್",
        "Darshan": "ದರ್ಶನ್",
    }
    kn_spk = kn_name_map.get(args.speaker_name, "ಸುರೇಶ್")

    def style_for_speaker(style_key: str, spk_override: str | None = None) -> str:
        target_spk = spk_override or args.speaker_name
        return build_locked_caption(target_spk, style_key)

    def render_dynamic_sequence(
        turns: list[tuple[str, str]],
        out_file: Path,
        seed_base: int,
        invariant_speaker_mode: str | None = None,
    ) -> dict:
        chunks = []
        sr_out = int(model.config.sampling_rate)
        speaker_fp_bank: dict[str, np.ndarray] = {}
        turn_metrics = []
        prev_spk = None

        for idx_t, (spk_label, raw_line_txt) in enumerate(turns, 1):
            sub_segs = parse_inline_dynamic_segments(raw_line_txt)
            if not sub_segs:
                continue
            for seg_j, (explicit_tag, line_txt, seg_pause) in enumerate(sub_segs):
                det_mode, auto_pause, beat_temp = detect_dynamic_beat(line_txt)
                if explicit_tag is not None:
                    mode_key = explicit_tag
                    pause_s = seg_pause
                elif invariant_speaker_mode is not None:
                    mode_key = invariant_speaker_mode
                    pause_s = auto_pause
                    beat_temp = 0.74
                else:
                    mode_key = det_mode
                    pause_s = auto_pause

                if prev_spk is not None and prev_spk != spk_label and seg_j == 0:
                    pause_s = max(pause_s, 0.28)

                cap_str = style_for_speaker(mode_key, spk_override=spk_label)
                ref_fp = speaker_fp_bank.get(spk_label)
                wav_seg, sr_out, diag = generate_turn_array(
                    line_txt,
                    cap_str,
                    seed_base + idx_t * 17 + seg_j * 5,
                    temp_override=beat_temp,
                    ref_voice_fp=ref_fp,
                    mode_hint=mode_key,
                )
                if diag["fp"] is not None:
                    if spk_label not in speaker_fp_bank:
                        speaker_fp_bank[spk_label] = diag["fp"]
                    elif mode_key in ("natural", "expressive_conversational"):
                        blended = 0.88 * speaker_fp_bank[spk_label] + 0.12 * diag["fp"]
                        speaker_fp_bank[spk_label] = blended / (float(np.linalg.norm(blended)) + 1e-8)

                dur_s = len(wav_seg) / float(sr_out)
                cer_disp = f" | CER={diag['cer']*100:4.1f}%" if diag.get("cer") is not None else ""
                print(
                    f"  [{spk_label} | {mode_key:8s} | dur={dur_s:.2f}s | stalls={diag['stalls']}"
                    f"{cer_disp} | voice_sim={diag['voice_sim']:.3f}] {line_txt[:42]}..."
                )
                turn_metrics.append({
                    "turn": idx_t,
                    "speaker": spk_label,
                    "mode": mode_key,
                    "duration_s": round(dur_s, 2),
                    "stalls": diag["stalls"],
                    "max_internal_gap_s": diag["max_gap_s"],
                    "voice_cosine_sim": diag["voice_sim"],
                    "asr_cer": diag.get("cer"),
                    "asr_text": diag.get("asr_text", ""),
                })
                chunks.append(wav_seg)
                if idx_t < len(turns) or seg_j < len(sub_segs) - 1:
                    chunks.append(comfort_pause(pause_s, sr_out, seed_base + idx_t + seg_j))
                prev_spk = spk_label

        arr = np.concatenate(chunks, axis=0)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_file), arr, sr_out)
        total_dur = round(len(arr) / float(sr_out), 2)
        print(f"Saved {out_file} ({total_dur:.1f}s @ {sr_out} Hz)\n")
        return {"file": str(out_file), "duration_s": total_dur, "turns": turn_metrics}

    if args.emotion_showcase:
        emo_dir = root_out / "v4_emotion_showcase"
        emo_dir.mkdir(parents=True, exist_ok=True)
        emo_report = []
        for spk_name in ("Anu", "Suresh"):
            for tag, emo_key, kn_line in EMOTION_SHOWCASE_SAMPLES:
                adj_line = kn_line.replace("ಒಬ್ಬಳೇ", "ಒಬ್ಬನೇ") if spk_name == "Suresh" else kn_line
                cap_str = style_for_speaker(emo_key, spk_override=spk_name)
                wav_seg, sr_out, diag = generate_turn_array(
                    adj_line, cap_str, args.seed + abs(hash(f"{spk_name}_{emo_key}")) % 500, temp_override=0.76
                )
                out_p = emo_dir / f"{tag}__{spk_name}.wav"
                sf.write(str(out_p), wav_seg, sr_out)
                dur_s = round(len(wav_seg) / float(sr_out), 2)
                print(f"  [{spk_name} | {emo_key:8s} | {dur_s:.2f}s | stalls={diag['stalls']} | max_gap={diag['max_gap_s']:.2f}s] -> {out_p.name}")
                emo_report.append({
                    "file": str(out_p),
                    "speaker": spk_name,
                    "emotion": emo_key,
                    "duration_s": dur_s,
                    "stalls": diag["stalls"],
                    "max_internal_gap_s": diag["max_gap_s"],
                })
        (emo_dir / "emotion_metrics.json").write_text(json.dumps(emo_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.base_raw_v5_showcase:
        sc_dir = root_out / "base_raw_v5_showcase"
        sr_out = int(model.config.sampling_rate)

        def raw_generate(text_str: str, spk_name: str, seed_val: int) -> np.ndarray:
            caption = f"{spk_name} speaks clearly in a very close-sounding recording with no background noise."
            desc_ids = description_tokenizer(caption, return_tensors="pt").to(device)
            prompt_ids = prompt_tokenizer(text_str.strip(), return_tensors="pt").to(device)
            torch.manual_seed(seed_val)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val)
            with torch.no_grad():
                generation = model.generate(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_ids.attention_mask,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_ids.attention_mask,
                )
            wav = generation.cpu().float().numpy().squeeze()
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            return wav.astype(np.float32)

        def render_raw_sequence(turns: list[tuple[str, str]], out_file: Path, seed_base: int):
            chunks = []
            gap = np.zeros(int(0.25 * sr_out), dtype=np.float32)
            for idx_t, (spk_label, raw_line_txt) in enumerate(turns, 1):
                wav_seg = raw_generate(raw_line_txt, spk_label, seed_base + idx_t * 17)
                dur_s = len(wav_seg) / float(sr_out)
                print(f"  [RAW {spk_label} | turn {idx_t}/{len(turns)} | dur={dur_s:.2f}s] {raw_line_txt[:42]}...")
                chunks.append(wav_seg)
                if idx_t < len(turns):
                    chunks.append(gap)
            arr = np.concatenate(chunks, axis=0)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_file), arr, sr_out)
            print(f"Saved {out_file} ({len(arr)/float(sr_out):.1f}s @ {sr_out} Hz)\n")

        short_idxs = (0, 1, 5, 6, 7, 13, 15)
        anu_turns = [("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು")) for i in short_idxs]
        suresh_turns = [("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್")) for i in short_idxs]
        suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]
        anu_calm_turns = [
            ("Anu", LOAN_CALL_SCRIPT[0][2].replace("ಪ್ರಣವ್", "ಅನು")),
            ("Anu", LOAN_CALL_SCRIPT[5][2]),
            ("Anu", LOAN_CALL_SCRIPT[15][2]),
        ]

        render_raw_sequence(anu_turns, sc_dir / "01_Anu_Female_BASE_RAW_Call_1min.wav", args.seed)
        render_raw_sequence(suresh_turns, sc_dir / "02_Suresh_Male_BASE_RAW_Call_1min.wav", args.seed + 200)
        render_raw_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_BASE_RAW_PhoneCall_Suresh_and_Anu.wav", args.seed + 400)
        render_raw_sequence(suresh_story, sc_dir / "04_Suresh_BASE_RAW_Storyteller_1min.wav", args.seed + 600)
        render_raw_sequence(anu_calm_turns, sc_dir / "05_Anu_Female_BASE_RAW_Calm_Sample.wav", args.seed + 800)

        demo_dir = sc_dir / "demos"
        demo_dir.mkdir(parents=True, exist_ok=True)
        for idx, (fname, _style_key, txt) in enumerate(DEMO_SAMPLES):
            spk_use = "Anu" if idx % 2 == 1 else "Suresh"
            out_p = demo_dir / f"{Path(fname).stem}__{spk_use}_BASE_RAW.wav"
            wav_arr = raw_generate(txt, spk_use, args.seed + idx)
            sf.write(str(out_p), wav_arr, sr_out)
            print(f"Saved {out_p} ({len(wav_arr)/float(sr_out):.2f}s @ {sr_out} Hz)")
        return

    if args.base_v5_showcase:
        sc_dir = root_out / "base_v5_showcase"
        short_idxs = (0, 1, 5, 6, 7, 13, 15)
        anu_turns = [
            ("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು"))
            for i in short_idxs
        ]
        suresh_turns = [
            ("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್"))
            for i in short_idxs
        ]
        suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]
        anu_calm_turns = [
            ("Anu", LOAN_CALL_SCRIPT[0][2].replace("ಪ್ರಣವ್", "ಅನು")),
            ("Anu", LOAN_CALL_SCRIPT[5][2]),
            ("Anu", LOAN_CALL_SCRIPT[15][2]),
        ]

        summary = [
            render_dynamic_sequence(
                anu_turns,
                sc_dir / "01_Anu_Female_BASE_Fluent_Call_1min.wav",
                args.seed,
                invariant_speaker_mode="expressive_conversational",
            ),
            render_dynamic_sequence(
                suresh_turns,
                sc_dir / "02_Suresh_Male_BASE_Fluent_Call_1min.wav",
                args.seed + 200,
                invariant_speaker_mode="expressive_conversational",
            ),
            render_dynamic_sequence(
                TWO_SPEAKER_LOAN_CALL,
                sc_dir / "03_Two_Speaker_BASE_PhoneCall_Suresh_and_Anu.wav",
                args.seed + 400,
                invariant_speaker_mode="expressive_conversational",
            ),
            render_dynamic_sequence(
                suresh_story,
                sc_dir / "04_Suresh_BASE_Storyteller_1min.wav",
                args.seed + 600,
                invariant_speaker_mode="energetic_storyteller",
            ),
            render_dynamic_sequence(
                anu_calm_turns,
                sc_dir / "05_Anu_Female_BASE_Calm_Sample.wav",
                args.seed + 800,
                invariant_speaker_mode="casual_calm",
            ),
        ]
        demo_dir = sc_dir / "demos"
        for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
            spk_use = "Anu" if idx % 2 == 1 else "Suresh"
            stem = f"{Path(fname).stem}__{spk_use}_BASE.wav"
            synth_one(txt, style_for_speaker(style_key, spk_override=spk_use), demo_dir / stem, args.seed + idx)
        (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.v5_showcase:
        sc_dir = root_out / "v5_showcase"
        short_idxs = (0, 1, 5, 6, 7, 13, 15)
        nandini_turns = [
            ("Nandini", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ನಂದಿನಿ"))
            for i in short_idxs
        ]
        karthik_turns = [
            ("Karthik", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಕಾರ್ತಿಕ್"))
            for i in short_idxs
        ]
        two_spk_v5 = [
            (
                "Karthik" if spk == "Suresh" else "Nandini",
                txt.replace("ಸುರೇಶ್", "ಕಾರ್ತಿಕ್"),
            )
            for spk, txt in TWO_SPEAKER_LOAN_CALL
        ]
        darshan_story = [("Darshan", line) for line in DYNAMIC_INFOTAINMENT_STORY]
        bhavana_sample_turns = [
            ("Bhavana", LOAN_CALL_SCRIPT[0][2].replace("ಪ್ರಣವ್", "ಭಾವನಾ")),
            ("Bhavana", LOAN_CALL_SCRIPT[5][2]),
            ("Bhavana", LOAN_CALL_SCRIPT[15][2]),
        ]

        dynamic_stage_demo = [
            (
                "Karthik",
                "[normal] ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ, ಇವತ್ತು ನಾವು ಬೆಂಗಳೂರಿನ ಟ್ರಾಫಿಕ್ ಮತ್ತೆ ನಮ್ಮ ದಿನನಿತ್ಯದ ಕೆಲಸದ ಬಗ್ಗೆ ಸಹಜವಾಗಿ ಮಾತಾಡೋಣ. "
                "[fast] ಆಕ್ಚುವಲಿ ಬೆಳಿಗ್ಗೆ ಆಫೀಸ್‌ಗೆ ಲೇಟ್ ಆಗುತ್ತೆ ಅಂತ ಗೊತ್ತಾದ್ರೆ ಎಷ್ಟೊಂದು ಗಡಿಬಿಡಿ ಆಗುತ್ತೆ ಅಲ್ವಾ! "
                "[loud] ಏಯ್ ರಾಜು, ನಿಲ್ಲಿಸು ಗಾಡಿನ, ಮುಂದೆ ಸಿಗ್ನಲ್ ರೆಡ್ ಆಗಿದೆ ನೋಡು!! "
                "[pause:0.45] [slow] ಅದಕ್ಕೇ ಹೇಳೋದು, ಎಷ್ಟೇ ಅರ್ಜೆಂಟ್ ಕೆಲಸ ಇದ್ರೂ ರಸ್ತೆಯಲ್ಲಿ ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮತ್ತು ಜಾಗ್ರತೆಯಿಂದ ಹೋಗೋದು ತುಂಬಾ ಮುಖ್ಯ. "
                "[normal] ಆಮೇಲೆ ಆಫೀಸ್ ತಲುಪಿದ ಮೇಲೆ ಆರಾಮಾಗಿ ಒಂದು ಬಿಸಿ ಕಾಫಿ ಕುಡಿದ್ರೆ ಎಲ್ಲಾ ಟೆನ್ಷನ್ ಕಡಿಮೆ ಆಗುತ್ತೆ.",
            ),
            (
                "Nandini",
                "[normal] ಹೌದು ಕಾರ್ತಿಕ್ ಅವರೇ, ನೀವು ಹೇಳಿದ್ದು ನೂರಕ್ಕೆ ನೂರು ಸತ್ಯ. "
                "[soft] ಕೆಲವೊಮ್ಮೆ ತುಂಬಾ ಒತ್ತಡ ಆದಾಗ ಸ್ವಲ್ಪ ಸಮಾಧಾನ ಮಾಡ್ಕೊಂಡು ಮಾತಾಡಿದ್ರೆ ಮನಸ್ಸಿಗೂ ನೆಮ್ಮದಿ ಸಿಗುತ್ತೆ. "
                "[fast] ಅಂದಹಾಗೆ ನಮ್ಮ ಹೊಸ ಪ್ರಾಜೆಕ್ಟ್ ಕ್ಲೈಂಟ್ ಮೀಟಿಂಗ್ ಇವತ್ತು ಸಂಜೆ ನಾಲ್ಕು ಗಂಟೆಗೆ ಫಿಕ್ಸ್ ಆಗಿದೆ! "
                "[normal] ಎಲ್ಲಾ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಮತ್ತೆ ಪ್ರೆಸೆಂಟೇಶನ್ ರೆಡಿ ಇಟ್ಕೊಂಡು ಸರಿಯಾದ ಸಮಯಕ್ಕೆ ಸೇರಿಕೊಳ್ಳೋಣ.",
            ),
        ]

        summary = [
            render_dynamic_sequence(
                nandini_turns,
                sc_dir / "01_Nandini_Female_V5_Human_Fluent_Call_1min.wav",
                args.seed,
                invariant_speaker_mode=None,
            ),
            render_dynamic_sequence(
                karthik_turns,
                sc_dir / "02_Karthik_Male_V5_Human_Fluent_Call_1min.wav",
                args.seed + 200,
                invariant_speaker_mode=None,
            ),
            render_dynamic_sequence(
                two_spk_v5,
                sc_dir / "03_Two_Speaker_V5_Human_PhoneCall_Karthik_and_Nandini.wav",
                args.seed + 400,
                invariant_speaker_mode=None,
            ),
            render_dynamic_sequence(
                darshan_story,
                sc_dir / "04_Darshan_V5_Human_Storyteller_1min.wav",
                args.seed + 600,
                invariant_speaker_mode=None,
            ),
            render_dynamic_sequence(
                bhavana_sample_turns,
                sc_dir / "05_Bhavana_Female_V5_Calm_Human_Sample.wav",
                args.seed + 800,
                invariant_speaker_mode="natural",
            ),
            render_dynamic_sequence(
                dynamic_stage_demo,
                sc_dir / "06_Dynamic_Natural_Pace_and_Shout_Showcase.wav",
                args.seed + 1000,
                invariant_speaker_mode=None,
            ),
        ]
        demo_dir = sc_dir / "demos"
        for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
            spk_use = "Nandini" if idx % 2 == 1 else "Karthik"
            stem = f"{Path(fname).stem}__{spk_use}_V5.wav"
            synth_one(txt, style_for_speaker(style_key, spk_override=spk_use), demo_dir / stem, args.seed + idx)
        (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.v4_showcase:
        sc_dir = root_out / "v4_showcase"
        short_idxs = (0, 1, 5, 6, 7, 13, 15)
        anu_turns = [
            ("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು"))
            for i in short_idxs
        ]
        suresh_turns = [
            ("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್"))
            for i in short_idxs
        ]
        suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]

        summary = [
            render_dynamic_sequence(
                anu_turns,
                sc_dir / "01_Anu_Female_V4_Fluent_Call_1min.wav",
                args.seed,
                invariant_speaker_mode="expressive_conversational",
            ),
            render_dynamic_sequence(
                suresh_turns,
                sc_dir / "02_Suresh_Male_V4_Fluent_Call_1min.wav",
                args.seed + 200,
                invariant_speaker_mode="expressive_conversational",
            ),
            render_dynamic_sequence(
                TWO_SPEAKER_LOAN_CALL,
                sc_dir / "03_Two_Speaker_V4_PhoneCall_Suresh_and_Anu.wav",
                args.seed + 400,
                invariant_speaker_mode="expressive_conversational",
            ),
            render_dynamic_sequence(
                suresh_story,
                sc_dir / "04_Suresh_V4_Dynamic_Storyteller_1min.wav",
                args.seed + 600,
                invariant_speaker_mode="energetic_storyteller",
            ),
        ]
        demo_dir = sc_dir / "demos"
        for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
            spk_use = "Anu" if idx % 2 == 1 else "Suresh"
            stem = f"{Path(fname).stem}__{spk_use}_V4.wav"
            synth_one(txt, style_for_speaker(style_key, spk_override=spk_use), demo_dir / stem, args.seed + idx)
        (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.surgical_showcase:
        sc_dir = root_out / "v3_surgical_showcase"
        short_idxs = (0, 1, 5, 6, 7, 13, 15)
        anu_turns = [
            ("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು"))
            for i in short_idxs
        ]
        suresh_turns = [
            ("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್"))
            for i in short_idxs
        ]
        suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]

        summary = [
            render_dynamic_sequence(anu_turns, sc_dir / "01_Anu_Female_Fluent_LockedVoice_Call_1min.wav", args.seed),
            render_dynamic_sequence(suresh_turns, sc_dir / "02_Suresh_Male_Fluent_LockedVoice_Call_1min.wav", args.seed + 200),
            render_dynamic_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_PhoneCall_Suresh_and_Anu.wav", args.seed + 400),
            render_dynamic_sequence(suresh_story, sc_dir / "04_Suresh_Dynamic_Storyteller_Fluent_1min.wav", args.seed + 600),
        ]
        (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if args.v3_showcase:
        sc_dir = root_out / "v3_showcase"
        short_idxs = (0, 1, 5, 6, 7, 13, 15)
        kavya_turns = [
            ("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು"))
            for i in short_idxs
        ]
        pranav_turns = [
            ("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್"))
            for i in short_idxs
        ]
        vikram_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]

        render_dynamic_sequence(kavya_turns, sc_dir / "01_Anu_Female_Dynamic_Call_1min.wav", args.seed)
        render_dynamic_sequence(pranav_turns, sc_dir / "02_Suresh_Male_Crisp_Dynamic_Call_1min.wav", args.seed + 200)
        render_dynamic_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_PhoneCall_Suresh_and_Anu.wav", args.seed + 400)
        render_dynamic_sequence(vikram_story, sc_dir / "04_Suresh_Dynamic_YouTuber_Storyteller_1min.wav", args.seed + 600)
        return

    if args.dynamic and not (args.loan_call or args.loan_call_1min):
        raw_parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", args.text.strip()) if p.strip()]
        turns = [(args.speaker_name, p) for p in (raw_parts or [args.text.strip()])]
        render_dynamic_sequence(turns, Path(args.out), args.seed)
        return

    if args.loan_call or args.loan_call_1min:
        selected_script = (
            [LOAN_CALL_SCRIPT[i] for i in (0, 1, 5, 6, 7, 13, 15)]
            if args.loan_call_1min
            else LOAN_CALL_SCRIPT
        )
        if args.dynamic:
            dyn_turns = [(args.speaker_name, row[2].replace("ಪ್ರಣವ್", kn_spk)) for row in selected_script]
            render_dynamic_sequence(dyn_turns, Path(args.out), args.seed)
            return
        chunks = []
        sr_out = int(model.config.sampling_rate)
        total_speech = 0.0
        ref_fp = None
        for turn_idx, (style_key, pause_sec, line_txt) in enumerate(selected_script, 1):
            adj_txt = line_txt.replace("ಪ್ರಣವ್", kn_spk)
            wav_seg, sr_out, diag = generate_turn_array(
                adj_txt, style_for_speaker(style_key), args.seed + turn_idx * 7, ref_voice_fp=ref_fp
            )
            if ref_fp is None and diag["fp"] is not None:
                ref_fp = diag["fp"]
            seg_dur = len(wav_seg) / float(sr_out)
            total_speech += seg_dur
            print(f"  [{args.speaker_name} Turn {turn_idx:02d}/{len(selected_script)}] {seg_dur:.2f}s (+{pause_sec:.2f}s pause) | {adj_txt[:50]}...")
            chunks.append(wav_seg)
            if turn_idx < len(selected_script):
                chunks.append(comfort_pause(pause_sec, sr_out, args.seed + turn_idx))

        full_audio = np.concatenate(chunks, axis=0)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), full_audio, sr_out)
        full_dur = len(full_audio) / float(sr_out)
        print(f"Saved loan call recording: {out_path} ({full_dur:.1f}s / {full_dur/60.0:.2f} min @ {sr_out} Hz, speech={total_speech:.1f}s)")
        return

    if args.demo:
        listen_dir = Path(args.demo_dir) if args.demo_dir else (Path(__file__).resolve().parent / "outputs" / "listen_now")
        for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
            stem = Path(fname).stem + args.demo_suffix + ".wav"
            synth_one(txt, style_for_speaker(style_key), listen_dir / stem, args.seed + idx)
        return

    if DYNAMIC_TAG_RE.search(args.text):
        render_dynamic_sequence([(args.speaker_name, args.text)], Path(args.out), args.seed)
        return

    caption = (args.description or style_for_speaker(args.style)).strip()
    synth_one(args.text, caption, Path(args.out), args.seed)


if __name__ == "__main__":
    main()
