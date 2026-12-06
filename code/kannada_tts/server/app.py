"""FastAPI routes, web template serving, and CLI launcher for V5 Kannada TTS."""

import argparse
import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response

from .engine import V5KannadaTTSEngine
from .schemas import (
    AUDIO_OUT_DIR,
    DEFAULT_MODEL_PATH,
    SPEAKER_CATALOG,
    VALID_SPEAKERS,
    VALID_STYLES,
    DialogueRequest,
    TTSRequest,
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STUDIO_HTML = (TEMPLATES_DIR / "studio.html").read_text(encoding="utf-8")
SIMPLE_HTML = (TEMPLATES_DIR / "simple.html").read_text(encoding="utf-8")

ENGINE: V5KannadaTTSEngine | None = None
MODEL_PATH_ARG: Path = DEFAULT_MODEL_PATH


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global ENGINE
    ENGINE = V5KannadaTTSEngine(MODEL_PATH_ARG)
    yield


app = FastAPI(
    title="Indic Parler-TTS V5 Kannada Studio & API",
    version="5.0.0",
    description="Local V5 Kannada & Kanglish Human TTS with Dynamic Speaking Tags and Whisper Kannada ASR Verification",
    lifespan=lifespan,
)


@app.get("/api/health")
async def api_health():
    vram_alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    vram_total = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "status": "ready" if ENGINE is not None else "loading",
        "model_path": str(MODEL_PATH_ARG),
        "device": gpu_name,
        "vram_allocated_mib": vram_alloc,
        "vram_total_mib": vram_total,
        "asr_verifier": "vasista22/whisper-kannada-small",
        "sampling_rate": ENGINE.sr if ENGINE else 44100,
    }


@app.get("/api/speakers")
async def api_speakers():
    return {
        "speakers": SPEAKER_CATALOG,
        "styles": VALID_STYLES,
        "inline_tags": [
            "[normal]",
            "[fast]",
            "[slow]",
            "[loud]",
            "[soft]",
            "[happy]",
            "[sad]",
            "[anger]",
            "[surprise]",
            "[fear]",
            "[pause:0.4]",
        ],
    }


@app.post("/api/tts")
async def api_tts(req: TTSRequest):
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="Model engine is still initializing.")
    if req.speaker not in VALID_SPEAKERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown speaker '{req.speaker}'. Valid: {sorted(VALID_SPEAKERS)}",
        )
    if req.style not in VALID_STYLES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown style '{req.style}'. Valid: {VALID_STYLES}",
        )

    loop = asyncio.get_running_loop()
    async with ENGINE.gpu_lock:
        result = await loop.run_in_executor(
            None,
            ENGINE.synthesize_turns_sync,
            [(req.speaker, req.text)],
            req.style,
            req.temperature,
            req.seed,
            req.asr_verify,
            req.max_retries,
        )

    if req.return_wav:
        wav_bytes = Path(result["file_path"]).read_bytes()
        headers = {
            "X-Duration-Seconds": str(result["duration_s"]),
            "X-ASR-Mean-CER": str(result["mean_cer"]),
            "X-Audio-File": Path(result["file_path"]).name,
        }
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
    return result


@app.post("/api/dialogue")
async def api_dialogue(req: DialogueRequest):
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="Model engine is still initializing.")
    turns = [(t.speaker, t.text) for t in req.turns if t.text.strip()]
    if not turns:
        raise HTTPException(status_code=400, detail="Dialogue turns cannot be empty.")

    loop = asyncio.get_running_loop()
    async with ENGINE.gpu_lock:
        result = await loop.run_in_executor(
            None,
            ENGINE.synthesize_turns_sync,
            turns,
            "auto_dynamic",
            req.temperature,
            req.seed,
            req.asr_verify,
            req.max_retries,
        )
    return result


@app.get("/audio/{filename}")
async def serve_audio(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+\.wav", filename):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    fpath = AUDIO_OUT_DIR / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(str(fpath), media_type="audio/wav", filename=filename)


@app.get("/", response_class=HTMLResponse)
async def studio_index():
    return HTMLResponse(content=STUDIO_HTML)


@app.get("/simple", response_class=HTMLResponse)
async def simple_index():
    return HTMLResponse(content=SIMPLE_HTML)


def main():
    global MODEL_PATH_ARG
    parser = argparse.ArgumentParser(
        description="Run Local Indic Parler-TTS V5 Kannada Web Studio & FastAPI Server"
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to outputs/final_model_v5",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    MODEL_PATH_ARG = Path(args.model).resolve()
    if not MODEL_PATH_ARG.exists():
        raise FileNotFoundError(f"Model directory not found: {MODEL_PATH_ARG}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
