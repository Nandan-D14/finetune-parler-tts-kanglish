#!/usr/bin/env python3
"""Backward-compatible entrypoint for the V5 Kannada Parler-TTS FastAPI server."""

from kannada_tts.server import (
    AUDIO_OUT_DIR,
    DEFAULT_MODEL_PATH,
    SPEAKER_CATALOG,
    VALID_SPEAKERS,
    VALID_STYLES,
    DialogueRequest,
    DialogueTurn,
    TTSRequest,
    V5KannadaTTSEngine,
    app,
    main,
)

__all__ = [
    "AUDIO_OUT_DIR",
    "DEFAULT_MODEL_PATH",
    "DialogueRequest",
    "DialogueTurn",
    "SPEAKER_CATALOG",
    "TTSRequest",
    "V5KannadaTTSEngine",
    "VALID_SPEAKERS",
    "VALID_STYLES",
    "app",
    "main",
]

if __name__ == "__main__":
    main()
