"""Speaker catalog, style lists, and Pydantic request schemas for the TTS server."""

from pathlib import Path
from pydantic import BaseModel, Field

from kannada_tts.inference.presets import EMOTION_TEMPLATES, V5_MODE_CLAUSES

CODE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = CODE_ROOT / "outputs" / "final_model_v5"
AUDIO_OUT_DIR = CODE_ROOT / "outputs" / "ui_generations"
AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)

SPEAKER_CATALOG = [
    {
        "id": "Bhavana",
        "gender": "Female",
        "group": "V5 Real Human (Bangalore Urban)",
        "summary": "Calm, crystal-clear articulate Bangalore female voice (63.3 dB SNR, highest pronunciation accuracy).",
    },
    {
        "id": "Nandini",
        "gender": "Female",
        "group": "V5 Real Human (Bangalore Urban)",
        "summary": "Lively, warm, conversational young Bangalore female voice.",
    },
    {
        "id": "Karthik",
        "gender": "Male",
        "group": "V5 Real Human (Urban Kannada)",
        "summary": "Crisp, warm everyday urban Kannada male baritone.",
    },
    {
        "id": "Darshan",
        "gender": "Male",
        "group": "V5 Real Human (Urban Kannada)",
        "summary": "Animated, expressive Kannada male voice suited for storytelling & energetic dialogue.",
    },
    {
        "id": "Anu",
        "gender": "Female",
        "group": "Studio Reference",
        "summary": "Clean studio Kannada female voice.",
    },
    {
        "id": "Suresh",
        "gender": "Male",
        "group": "Studio Reference",
        "summary": "Clean studio Kannada male voice.",
    },
]

VALID_SPEAKERS = {s["id"] for s in SPEAKER_CATALOG}
VALID_STYLES = list(
    dict.fromkeys(
        ["auto_dynamic", "natural", "fast", "slow", "loud", "soft"]
        + list(EMOTION_TEMPLATES.keys())
        + list(V5_MODE_CLAUSES.keys())
    )
)


class TTSRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2500,
        description="Kannada or Kanglish text (supports inline tags like [fast], [slow], [loud], [soft], [pause:0.4])",
    )
    speaker: str = Field(
        default="Bhavana",
        description="Speaker ID: Bhavana, Nandini, Karthik, Darshan, Anu, Suresh",
    )
    style: str = Field(
        default="auto_dynamic",
        description="auto_dynamic or fixed mode (natural, fast, slow, loud, soft, happy, sad, anger, surprise, fear)",
    )
    temperature: float = Field(default=0.72, ge=0.50, le=1.05)
    seed: int = Field(default=42, ge=0, le=999999)
    asr_verify: bool = Field(
        default=True,
        description="Score candidates with Whisper Kannada ASR and pick crispest pronunciation",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Max candidate seeds per clause when asr_verify is enabled",
    )
    return_wav: bool = Field(
        default=False,
        description="If true, return raw audio/wav bytes directly instead of JSON",
    )


class DialogueTurn(BaseModel):
    speaker: str = Field(default="Karthik")
    text: str = Field(..., min_length=1, max_length=1500)


class DialogueRequest(BaseModel):
    turns: list[DialogueTurn] = Field(..., min_length=1, max_length=30)
    temperature: float = Field(default=0.72, ge=0.50, le=1.05)
    seed: int = Field(default=42, ge=0, le=999999)
    asr_verify: bool = Field(default=True)
    max_retries: int = Field(default=3, ge=1, le=6)
