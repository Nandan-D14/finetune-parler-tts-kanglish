"""FastAPI server and web studio for V5 Kannada Parler-TTS."""

from .schemas import (
    AUDIO_OUT_DIR,
    DEFAULT_MODEL_PATH,
    SPEAKER_CATALOG,
    VALID_SPEAKERS,
    VALID_STYLES,
    DialogueRequest,
    DialogueTurn,
    TTSRequest,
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


def __getattr__(name: str):
    if name == "V5KannadaTTSEngine":
        from .engine import V5KannadaTTSEngine

        return V5KannadaTTSEngine
    if name in ("app", "main"):
        from . import app as app_mod

        return getattr(app_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
