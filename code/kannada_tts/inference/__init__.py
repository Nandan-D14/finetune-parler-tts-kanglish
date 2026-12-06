"""Modular Kannada & Kanglish Parler-TTS inference subpackage."""

from .audio import (
    apply_dynamic_projection,
    comfort_pause,
    compact_excess_silences,
    extract_voice_fingerprint,
    measure_internal_pauses,
)
from .presets import (
    DEMO_SAMPLES,
    DYNAMIC_INFOTAINMENT_STORY,
    EMOTION_SHOWCASE_SAMPLES,
    EMOTION_TEMPLATES,
    KN_NAME_MAP,
    LOAN_CALL_SCRIPT,
    LOCKED_MODE_CLAUSES,
    TWO_SPEAKER_LOAN_CALL,
    V5_MODE_CLAUSES,
    V5_SPEAKER_SIGNATURES,
)
from .text import (
    DYNAMIC_TAG_RE,
    KANGLISH_PHONETIC_MAP,
    STYLE_PRESETS,
    build_locked_caption,
    detect_dynamic_beat,
    load_local_token,
    normalize_kannada_pronunciation,
    parse_inline_dynamic_segments,
)

__all__ = [
    "DEMO_SAMPLES",
    "DYNAMIC_INFOTAINMENT_STORY",
    "DYNAMIC_TAG_RE",
    "EMOTION_SHOWCASE_SAMPLES",
    "EMOTION_TEMPLATES",
    "InferenceSynthesizer",
    "KANGLISH_PHONETIC_MAP",
    "KN_NAME_MAP",
    "LOAN_CALL_SCRIPT",
    "LOCKED_MODE_CLAUSES",
    "STYLE_PRESETS",
    "TWO_SPEAKER_LOAN_CALL",
    "V5_MODE_CLAUSES",
    "V5_SPEAKER_SIGNATURES",
    "apply_dynamic_projection",
    "build_locked_caption",
    "build_parser",
    "comfort_pause",
    "compact_excess_silences",
    "detect_dynamic_beat",
    "extract_voice_fingerprint",
    "load_local_token",
    "main",
    "measure_internal_pauses",
    "normalize_kannada_pronunciation",
    "parse_inline_dynamic_segments",
]


def __getattr__(name: str):
    if name == "InferenceSynthesizer":
        from .synthesizer import InferenceSynthesizer

        return InferenceSynthesizer
    if name in ("build_parser", "main"):
        from . import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
