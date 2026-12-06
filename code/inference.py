#!/usr/bin/env python3
"""Backward-compatible CLI entrypoint & re-exports for Kannada Parler-TTS inference."""

from kannada_tts.inference import (
    DEMO_SAMPLES,
    DYNAMIC_INFOTAINMENT_STORY,
    DYNAMIC_TAG_RE,
    EMOTION_SHOWCASE_SAMPLES,
    EMOTION_TEMPLATES,
    KANGLISH_PHONETIC_MAP,
    LOAN_CALL_SCRIPT,
    LOCKED_MODE_CLAUSES,
    STYLE_PRESETS,
    TWO_SPEAKER_LOAN_CALL,
    V5_MODE_CLAUSES,
    V5_SPEAKER_SIGNATURES,
    InferenceSynthesizer,
    apply_dynamic_projection,
    build_locked_caption,
    comfort_pause,
    compact_excess_silences,
    detect_dynamic_beat,
    extract_voice_fingerprint,
    load_local_token,
    main,
    measure_internal_pauses,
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
    "LOAN_CALL_SCRIPT",
    "LOCKED_MODE_CLAUSES",
    "STYLE_PRESETS",
    "TWO_SPEAKER_LOAN_CALL",
    "V5_MODE_CLAUSES",
    "V5_SPEAKER_SIGNATURES",
    "apply_dynamic_projection",
    "build_locked_caption",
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

if __name__ == "__main__":
    main()
