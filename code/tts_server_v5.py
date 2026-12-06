import argparse
import asyncio
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from parler_tts import ParlerTTSForConditionalGeneration
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from check_audio_asr import KannadaASRVerifier, compute_cer
from inference import (
    EMOTION_TEMPLATES,
    V5_MODE_CLAUSES,
    V5_SPEAKER_SIGNATURES,
    apply_dynamic_projection,
    build_locked_caption,
    comfort_pause,
    compact_excess_silences,
    detect_dynamic_beat,
    extract_voice_fingerprint,
    load_local_token,
    measure_internal_pauses,
    normalize_kannada_pronunciation,
    parse_inline_dynamic_segments,
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT_DIR / "outputs" / "final_model_v5"
AUDIO_OUT_DIR = ROOT_DIR / "outputs" / "ui_generations"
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
    text: str = Field(..., min_length=1, max_length=2500, description="Kannada or Kanglish text (supports inline tags like [fast], [slow], [loud], [soft], [pause:0.4])")
    speaker: str = Field(default="Bhavana", description="Speaker ID: Bhavana, Nandini, Karthik, Darshan, Anu, Suresh")
    style: str = Field(default="auto_dynamic", description="auto_dynamic or fixed mode (natural, fast, slow, loud, soft, happy, sad, anger, surprise, fear)")
    temperature: float = Field(default=0.72, ge=0.50, le=1.05)
    seed: int = Field(default=42, ge=0, le=999999)
    asr_verify: bool = Field(default=True, description="Score candidates with Whisper Kannada ASR and pick crispest pronunciation")
    max_retries: int = Field(default=3, ge=1, le=6, description="Max candidate seeds per clause when asr_verify is enabled")
    return_wav: bool = Field(default=False, description="If true, return raw audio/wav bytes directly instead of JSON")


class DialogueTurn(BaseModel):
    speaker: str = Field(default="Karthik")
    text: str = Field(..., min_length=1, max_length=1500)


class DialogueRequest(BaseModel):
    turns: list[DialogueTurn] = Field(..., min_length=1, max_length=30)
    temperature: float = Field(default=0.72, ge=0.50, le=1.05)
    seed: int = Field(default=42, ge=0, le=999999)
    asr_verify: bool = Field(default=True)
    max_retries: int = Field(default=3, ge=1, le=6)


class V5KannadaTTSEngine:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.token = load_local_token()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        print(f"[V5 TTS Engine] Loading Parler-TTS from {self.model_path} on {self.device} ({self.dtype})...")
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            str(self.model_path),
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
            token=self.token,
        ).to(self.device)
        self.model.eval()
        self.sr = int(self.model.config.sampling_rate)

        self.prompt_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), token=self.token)
        desc_tok_name = self.model.config.text_encoder._name_or_path
        self.description_tokenizer = AutoTokenizer.from_pretrained(desc_tok_name, token=self.token)

        print("[V5 TTS Engine] Loading Kannada Whisper ASR pronunciation verifier (vasista22/whisper-kannada-small)...")
        self.asr = KannadaASRVerifier(device=self.device)
        self.gpu_lock = asyncio.Lock()
        vram_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        print(f"[V5 TTS Engine] Ready! Sampling rate={self.sr} Hz | Active VRAM={vram_mb} MiB")

    def _generate_clause(
        self,
        raw_clause: str,
        speaker: str,
        mode_key: str,
        temperature: float,
        seed_val: int,
        asr_verify: bool,
        max_retries: int,
        ref_fp: np.ndarray | None,
    ) -> tuple[np.ndarray, dict]:
        prompt_text = normalize_kannada_pronunciation(raw_clause)
        caption = build_locked_caption(speaker, mode_key)
        desc_ids = self.description_tokenizer(caption.strip(), return_tensors="pt").to(self.device)
        prompt_ids = self.prompt_tokenizer(prompt_text, return_tensors="pt").to(self.device)

        expected_min = max(1.0, len(prompt_text) * 0.046)
        expected_max = min(17.5, max(4.2, len(prompt_text) * 0.14))
        target_dur = max(1.5, len(prompt_text) * 0.078)

        tries = max_retries if asr_verify else 1
        best_wav = None
        best_score = 1e9
        best_meta: dict = {}

        for retry in range(tries):
            cur_seed = int(seed_val + retry * 97)
            torch.manual_seed(cur_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cur_seed)
            temp_try = max(0.65, temperature - 0.02 * max(0, retry - 1))

            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_ids.attention_mask,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_ids.attention_mask,
                    do_sample=True,
                    temperature=temp_try,
                    min_new_tokens=max(14, int(expected_min * 72)),
                    max_length=1650,
                )
            wav = gen.cpu().float().numpy().squeeze()
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)

            thr = max(0.007, float(np.max(np.abs(wav))) * 0.032)
            idx_nz = np.where(np.abs(wav) > thr)[0]
            if len(idx_nz) > 100:
                pad = int(0.045 * self.sr)
                s_i = max(0, int(idx_nz[0]) - pad)
                e_i = min(len(wav), int(idx_nz[-1]) + pad)
                wav = wav[s_i:e_i]
            wav = compact_excess_silences(wav, self.sr, max_keep_s=0.22, trigger_s=0.34)

            dur = len(wav) / float(self.sr)
            stalls, max_gap_s = measure_internal_pauses(wav, self.sr)
            fp = extract_voice_fingerprint(wav, self.sr)
            voice_sim = float(np.dot(ref_fp, fp)) if (ref_fp is not None and fp is not None) else 1.0

            cer_val = None
            asr_txt = ""
            cer_pen = 0.0
            if asr_verify:
                asr_txt = self.asr.transcribe_array(wav, self.sr)
                cer_val = float(compute_cer(prompt_text, asr_txt))
                cer_pen = cer_val * 32.0

            voice_pen = max(0.0, 1.0 - voice_sim) * 30.0
            stall_pen = stalls * 2.5 + max(0.0, max_gap_s - 0.30) * 4.5
            dur_pen = abs(dur - target_dur) * 0.55 + (6.0 if (dur < expected_min or dur > expected_max) else 0.0)
            total_pen = dur_pen + stall_pen + voice_pen + cer_pen

            if total_pen < best_score:
                best_score = total_pen
                best_wav = wav
                best_meta = {
                    "speaker": speaker,
                    "mode": mode_key,
                    "raw_text": raw_clause,
                    "normalized_text": prompt_text,
                    "asr_transcript": asr_txt,
                    "cer": round(cer_val, 4) if cer_val is not None else None,
                    "accuracy_pct": round(max(0.0, (1.0 - cer_val) * 100.0), 1) if cer_val is not None else None,
                    "duration_s": round(dur, 2),
                    "stalls": int(stalls),
                    "max_gap_s": round(float(max_gap_s), 3),
                    "voice_sim": round(float(voice_sim), 4),
                    "seed_used": cur_seed,
                    "try_index": retry + 1,
                    "tries_run": retry + 1,
                    "_fp": fp,
                }
            else:
                best_meta["tries_run"] = retry + 1

            cer_ok = (cer_val is None) or (cer_val <= 0.13)
            min_vsim = 0.93 if mode_key in ("natural", "normal") else 0.85
            if expected_min <= dur <= expected_max and stalls == 0 and voice_sim >= min_vsim and cer_ok:
                break

        wav_out = best_wav.copy()
        fade = min(int(0.03 * self.sr), len(wav_out) // 8)
        if fade > 0:
            edge = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
            wav_out[:fade] *= edge
            wav_out[-fade:] *= edge[::-1]
        wav_out = apply_dynamic_projection(wav_out, mode_key)
        peak = float(np.max(np.abs(wav_out)))
        if peak > 0.95:
            wav_out = wav_out * (0.95 / peak)
        return wav_out.astype(np.float32), best_meta

    def synthesize_turns_sync(
        self,
        turns: list[tuple[str, str]],
        fixed_style: str,
        temperature: float,
        seed: int,
        asr_verify: bool,
        max_retries: int,
    ) -> dict:
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        fp_bank: dict[str, np.ndarray] = {}
        segments_report: list[dict] = []
        prev_spk = None

        for turn_i, (spk_raw, line_raw) in enumerate(turns, 1):
            spk = spk_raw if spk_raw in VALID_SPEAKERS else "Bhavana"
            sub_segs = parse_inline_dynamic_segments(line_raw)
            if not sub_segs:
                continue

            for seg_j, (explicit_tag, seg_txt, seg_pause) in enumerate(sub_segs):
                det_mode, auto_pause, beat_temp = detect_dynamic_beat(seg_txt)
                if explicit_tag is not None:
                    mode_use = explicit_tag
                    pause_s = seg_pause
                    temp_use = temperature
                elif fixed_style != "auto_dynamic":
                    mode_use = fixed_style
                    pause_s = auto_pause
                    temp_use = temperature
                else:
                    mode_use = det_mode
                    pause_s = auto_pause
                    temp_use = min(1.0, max(0.55, (temperature + beat_temp) * 0.5))

                if prev_spk is not None and prev_spk != spk and seg_j == 0:
                    pause_s = max(pause_s, 0.28)

                wav_seg, meta = self._generate_clause(
                    raw_clause=seg_txt,
                    speaker=spk,
                    mode_key=mode_use,
                    temperature=temp_use,
                    seed_val=seed + turn_i * 19 + seg_j * 7,
                    asr_verify=asr_verify,
                    max_retries=max_retries,
                    ref_fp=fp_bank.get(spk),
                )
                fp = meta.pop("_fp", None)
                if fp is not None:
                    if spk not in fp_bank:
                        fp_bank[spk] = fp
                    elif mode_use in ("natural", "normal"):
                        blended = 0.88 * fp_bank[spk] + 0.12 * fp
                        fp_bank[spk] = blended / (float(np.linalg.norm(blended)) + 1e-8)

                meta["turn"] = turn_i
                segments_report.append(meta)
                chunks.append(wav_seg)
                if turn_i < len(turns) or seg_j < len(sub_segs) - 1:
                    chunks.append(comfort_pause(pause_s, self.sr, seed + turn_i + seg_j))
                prev_spk = spk

        if not chunks:
            raise ValueError("No valid Kannada/Kanglish speech text found after parsing.")

        full_wav = np.concatenate(chunks, axis=0)
        fname = f"v5_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        out_path = AUDIO_OUT_DIR / fname
        sf.write(str(out_path), full_wav, self.sr)

        elapsed_s = round(time.perf_counter() - t0, 2)
        total_dur_s = round(len(full_wav) / float(self.sr), 2)
        cers = [s["cer"] for s in segments_report if s.get("cer") is not None]
        mean_cer = round(float(np.mean(cers)), 4) if cers else None
        mean_acc = round(max(0.0, (1.0 - mean_cer) * 100.0), 1) if mean_cer is not None else None

        return {
            "audio_url": f"/audio/{fname}",
            "file_path": str(out_path),
            "sampling_rate": self.sr,
            "duration_s": total_dur_s,
            "generation_time_s": elapsed_s,
            "mean_cer": mean_cer,
            "mean_accuracy_pct": mean_acc,
            "total_stalls": int(sum(s["stalls"] for s in segments_report)),
            "segments": segments_report,
        }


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
    vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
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
        raise HTTPException(status_code=400, detail=f"Unknown speaker '{req.speaker}'. Valid: {sorted(VALID_SPEAKERS)}")
    if req.style not in VALID_STYLES:
        raise HTTPException(status_code=400, detail=f"Unknown style '{req.style}'. Valid: {VALID_STYLES}")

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


STUDIO_HTML = """<!DOCTYPE html>
<html lang="kn">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kannada Parler-TTS V5 — Human &amp; Dynamic Voice Studio</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #0b1324;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #0ea5e9;
    --ok: #22c55e;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans Kannada", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 20px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  h1 { font-size: 1.35rem; margin: 0; }
  .sub { color: var(--muted); font-size: 0.88rem; margin-top: 2px; }
  .pill {
    background: var(--panel); border: 1px solid var(--border); border-radius: 999px;
    padding: 6px 12px; font-size: 0.8rem; color: var(--muted);
  }
  .grid { display: grid; grid-template-columns: 1.25fr 0.95fr; gap: 18px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px;
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab-btn {
    background: var(--panel-alt); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem;
  }
  .tab-btn.active { background: var(--accent); color: #082f49; border-color: var(--accent); }
  label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 5px; font-weight: 600; }
  select, input[type="number"], textarea {
    width: 100%; background: var(--panel-alt); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 0.95rem;
  }
  textarea { min-height: 145px; resize: vertical; font-family: inherit; line-height: 1.6; }
  .row { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 12px; }
  .row3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px; }
  .chip {
    background: #172554; color: #bae6fd; border: 1px solid #1d4ed8;
    border-radius: 6px; padding: 4px 9px; font-size: 0.78rem; cursor: pointer;
  }
  .chip:hover { background: #1e3a8a; }
  .preset-chip {
    background: var(--panel-alt); color: var(--muted); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 9px; font-size: 0.78rem; cursor: pointer;
  }
  .preset-chip:hover { color: var(--text); border-color: var(--accent); }
  .primary-btn {
    width: 100%; margin-top: 14px; padding: 12px; border: none; border-radius: 9px;
    background: var(--accent); color: #082f49; font-weight: 700; font-size: 0.98rem; cursor: pointer;
  }
  .primary-btn:hover { background: var(--accent-hover); }
  .primary-btn:disabled { opacity: 0.55; cursor: wait; }
  .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 12px 0; }
  .kpi {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px; padding: 10px;
  }
  .kpi .v { font-size: 1.15rem; font-weight: 700; }
  .kpi .k { font-size: 0.75rem; color: var(--muted); }
  audio { width: 100%; margin-top: 6px; }
  .seg-list { display: flex; flex-direction: column; gap: 10px; margin-top: 12px; max-height: 410px; overflow-y: auto; }
  .seg {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font-size: 0.85rem;
  }
  .seg-top { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 5px; font-size: 0.78rem; color: var(--muted); }
  .badge { padding: 2px 7px; border-radius: 4px; font-weight: 700; background: #1e3a8a; color: #bfdbfe; }
  .cer-good { color: var(--ok); font-weight: 700; }
  .cer-mid { color: var(--warn); font-weight: 700; }
  .check-row { display: flex; align-items: center; gap: 8px; margin-top: 10px; font-size: 0.86rem; }
  .check-row input { width: auto; }
  pre {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; overflow-x: auto; font-size: 0.78rem; color: #cbd5e1;
  }
  .dl-link {
    display: inline-block; margin-top: 8px; color: var(--accent); font-size: 0.85rem; text-decoration: none;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Indic Parler-TTS V5 — Kannada &amp; Kanglish Human Voice Studio</h1>
      <div class="sub">Real Bangalore Human Voices • Dynamic Pace &amp; Projection Tags • Live Whisper Kannada ASR Pronunciation Gate</div>
    </div>
    <div id="healthPill" class="pill">Checking GPU &amp; model...</div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="tabs">
        <button id="tabSingle" class="tab-btn active" type="button">Single Voice + Dynamic Tags</button>
        <button id="tabDialogue" class="tab-btn" type="button">Multi-Speaker Conversation</button>
      </div>

      <div id="singlePane">
        <div class="row">
          <div>
            <label for="speakerSel">Speaker Voice</label>
            <select id="speakerSel">
              <option value="Bhavana">Bhavana — Calm Crisp Bangalore Female (Best CER)</option>
              <option value="Nandini">Nandini — Lively Young Bangalore Female</option>
              <option value="Karthik">Karthik — Warm Urban Kannada Male</option>
              <option value="Darshan">Darshan — Expressive Male Storyteller</option>
              <option value="Anu">Anu — Studio Female</option>
              <option value="Suresh">Suresh — Studio Male</option>
            </select>
          </div>
          <div>
            <label for="styleSel">Speaking Mode</label>
            <select id="styleSel">
              <option value="auto_dynamic">Auto Dynamic (~75% Natural + Context Shifts)</option>
              <option value="natural">Natural Everyday Conversation</option>
              <option value="fast">Slightly Fast / Brisk Pace</option>
              <option value="slow">Slightly Slow / Deliberate Pace</option>
              <option value="loud">Loud / Calling Out Projection</option>
              <option value="soft">Soft / Gentle Calm Voice</option>
              <option value="happy">Happy / Cheerful</option>
              <option value="sad">Sad / Emotional</option>
              <option value="anger">Anger / Firm Frustration</option>
              <option value="surprise">Surprise / Amazed</option>
              <option value="fear">Fear / Urgent</option>
            </select>
          </div>
        </div>

        <label>1-Click Presets</label>
        <div class="chips" id="presetBar"></div>

        <label for="ttsText">Kannada / Kanglish Prompt (click tag chips below to insert at cursor)</label>
        <div class="chips" id="tagBar"></div>
        <textarea id="ttsText">[normal] ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ, ಇವತ್ತು ಬೆಂಗಳೂರಿನ ಟ್ರಾಫಿಕ್ ಮತ್ತೆ ನಮ್ಮ ಕೆಲಸದ ಬಗ್ಗೆ ಸಹಜವಾಗಿ ಮಾತಾಡೋಣ. [fast] ಆಫೀಸ್‌ಗೆ late ಆಗುತ್ತೆ ಅಂತ ಗೊತ್ತಾದ್ರೆ ಎಷ್ಟೊಂದು ಗಡಿಬಿಡಿ ಆಗುತ್ತೆ ಅಲ್ವಾ! [loud] ಏಯ್ ರಾಜು, ನಿಲ್ಲಿಸು ಗಾಡಿನ, ಮುಂದೆ ಸಿಗ್ನಲ್ ರೆಡ್ ಆಗಿದೆ!! [pause:0.4] [slow] ಅದಕ್ಕೇ ಹೇಳೋದು, ರಸ್ತೆಯಲ್ಲಿ ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮತ್ತು ಜಾಗ್ರತೆಯಿಂದ ಹೋಗೋದು ತುಂಬಾ ಮುಖ್ಯ.</textarea>
      </div>

      <div id="dialoguePane" style="display:none;">
        <label for="dialogueText">Multi-Speaker Script (one turn per line as <code>Speaker: Kannada/Kanglish text</code>)</label>
        <textarea id="dialogueText" style="min-height:220px;">Karthik: [normal] ನಮಸ್ಕಾರ ಮೇಡಂ, ನಾನು ಕಾರ್ತಿಕ್ ಮಾತಾಡ್ತಿದ್ದೀನಿ ಕರ್ನಾಟಕ ಫೈನಾನ್ಸ್ ಬ್ಯಾಂಕ್ ಕಡೆಯಿಂದ. ಇವಾಗ ಮಾತಾಡೋಕೆ ಎರಡು ನಿಮಿಷ free time ಇದೆಯಾ ಮೇಡಂ?
Bhavana: [normal] ನಮಸ್ಕಾರ ಕಾರ್ತಿಕ್ ಅವರೇ, ಹೌದು ಹೇಳಿ, ಏನು ವಿಷಯ ಅಂತ ತಿಳ್ಕೊಬಹುದಾ?
Karthik: [fast] ಸೂಪರ್ ಮೇಡಂ! ನಿಮಗೆ ವರ್ಷಕ್ಕೆ ಕೇವಲ ಹತ್ತು ಪಾಯಿಂಟ್ ಐದು ಪರ್ಸೆಂಟ್ ಇಂಟರೆಸ್ಟ್ ರೇಟ್‌ನಲ್ಲಿ ಪ್ರೀ ಅಪ್ರೂವ್ಡ್ ಲೋನ್ ಆಫರ್ ಬಂದಿದೆ.
Bhavana: [happy] ಓ ಹೌದಾ! ನನ್ನ WhatsApp ನಂಬರ್‌ಗೆ ನಾಲ್ಕು ವರ್ಷದ EMI details ಕಳಿಸಿ, ಇವತ್ತು ಸಂಜೆ ಚೆಕ್ ಮಾಡಿ ತಿಳಿಸ್ತೀನಿ.</textarea>
      </div>

      <div class="row3">
        <div>
          <label for="tempInp">Temperature</label>
          <input id="tempInp" type="number" step="0.02" min="0.55" max="1.0" value="0.72">
        </div>
        <div>
          <label for="retriesInp">ASR Best-of-N Tries</label>
          <input id="retriesInp" type="number" step="1" min="1" max="6" value="3">
        </div>
        <div>
          <label for="seedInp">Random Seed</label>
          <input id="seedInp" type="number" step="1" min="0" max="999999" value="42">
        </div>
      </div>

      <label class="check-row">
        <input id="asrCheck" type="checkbox" checked>
        <span>Verify word pronunciation with <b>Whisper Kannada ASR</b> (auto-retries mumbled seeds)</span>
      </label>

      <button id="genBtn" class="primary-btn" type="button">Synthesize V5 Speech</button>
    </div>

    <div class="card">
      <label>Generated Audio &amp; Whisper Kannada ASR Verification</label>
      <audio id="audioPlayer" controls></audio>
      <div><a id="dlLink" class="dl-link" href="#" style="display:none;" download>Download WAV (44.1 kHz)</a></div>

      <div class="kpis">
        <div class="kpi">
          <div id="kpiAcc" class="v">—</div>
          <div class="k">ASR Word Clarity (100 - CER)</div>
        </div>
        <div class="kpi">
          <div id="kpiDur" class="v">—</div>
          <div class="k">Audio Duration</div>
        </div>
        <div class="kpi">
          <div id="kpiLat" class="v">—</div>
          <div class="k">Synthesis Time</div>
        </div>
      </div>

      <label>Clause-by-Clause Pronunciation &amp; Dynamic Mode Audit</label>
      <div id="segList" class="seg-list">
        <div class="seg" style="color:var(--muted);">Click <b>Synthesize V5 Speech</b> to generate audio and inspect the live Kannada ASR transcript for each clause.</div>
      </div>

      <label style="margin-top:14px;">REST API Example (<a href="/docs" target="_blank" style="color:var(--accent);">Open /docs Swagger UI</a>)</label>
      <pre>POST http://127.0.0.1:8000/api/tts
{
  "speaker": "Bhavana",
  "style": "auto_dynamic",
  "asr_verify": true,
  "max_retries": 3,
  "text": "[normal] ನಮಸ್ಕಾರ! [fast] ನಾಳೆ morning meeting ಇದ್ಯಾ?"
}</pre>
    </div>
  </div>
</div>

<script>
(function() {
  const tags = ["[normal]", "[fast]", "[slow]", "[loud]", "[soft]", "[happy]", "[sad]", "[anger]", "[surprise]", "[fear]", "[pause:0.4]"];
  const presets = [
    {
      label: "Dynamic Pace + Shout",
      speaker: "Karthik",
      text: "[normal] ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ, ಇವತ್ತು ಬೆಂಗಳೂರಿನ ಟ್ರಾಫಿಕ್ ಬಗ್ಗೆ ಸಹಜವಾಗಿ ಮಾತಾಡೋಣ. [fast] ಬೆಳಿಗ್ಗೆ ಆಫೀಸ್‌ಗೆ late ಆದ್ರೆ ಎಷ್ಟೊಂದು ಗಡಿಬಿಡಿ ಆಗುತ್ತೆ ಅಲ್ವಾ! [loud] ಏಯ್ ರಾಜು, ನಿಲ್ಲಿಸು ಗಾಡಿನ, ಮುಂದೆ ಸಿಗ್ನಲ್ ರೆಡ್ ಆಗಿದೆ!! [pause:0.4] [slow] ರಸ್ತೆಯಲ್ಲಿ ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮತ್ತು ಜಾಗ್ರತೆಯಿಂದ ಹೋಗೋದು ತುಂಬಾ ಮುಖ್ಯ."
    },
    {
      label: "Spoken Colloquial",
      speaker: "Darshan",
      text: "ಏನ್ ಮಚ್ಚಾ, ಇವತ್ತು ಸಂಜೆ ಫ್ರೀ ಇದ್ದೀಯಾ? ಬಾ ಕಾಫಿ ಕುಡ್ಕೊಂಡು ಸ್ವಲ್ಪ ಆರಾಮಾಗಿ ಮಾತಾಡೋಣ."
    },
    {
      label: "Kanglish Office",
      speaker: "Bhavana",
      text: "ಬ್ರೋ, ಇವತ್ತು client call ಸ್ವಲ್ಪ late ಆಗುತ್ತೆ, ನಾನು meeting ಮುಗಿಸಿ ಆಮೇಲೆ WhatsApp ನಲ್ಲಿ update ಮಾಡ್ತೀನಿ ಸರಿನಾ?"
    },
    {
      label: "Ottaksharas & Retroflex",
      speaker: "Bhavana",
      text: "ಸ್ವಚ್ಛಂದವಾಗಿ ಹಾರುವ ಹಕ್ಕಿಗಳ ಕಲರವ ಕೇಳಿ ಕೃಷ್ಣನ ಮನಸ್ಸಿಗೆ ಅತ್ಯಂತ ಉತ್ಸಾಹವಾಯಿತು, ಕಪ್ಪೆ ಕಪ್ಪು ಕುಪ್ಪಸ ಹಾಕಿ ಕುಪ್ಪಳಿಸಿತು."
    },
    {
      label: "Formal Kannada",
      speaker: "Nandini",
      text: "ಕರ್ನಾಟಕದಾದ್ಯಂತ ಇಂದು ತಂತ್ರಜ್ಞಾನ ಮತ್ತು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಕ್ಷೇತ್ರದಲ್ಲಿ ಹೊಸ ಸಂಶೋಧನೆಗಳು ವೇಗವಾಗಿ ನಡೆಯುತ್ತಿವೆ."
    }
  ];

  let mode = "single";
  const tabSingle = document.getElementById("tabSingle");
  const tabDialogue = document.getElementById("tabDialogue");
  const singlePane = document.getElementById("singlePane");
  const dialoguePane = document.getElementById("dialoguePane");
  const ttsText = document.getElementById("ttsText");
  const dialogueText = document.getElementById("dialogueText");
  const speakerSel = document.getElementById("speakerSel");
  const styleSel = document.getElementById("styleSel");
  const genBtn = document.getElementById("genBtn");
  const segList = document.getElementById("segList");

  tabSingle.addEventListener("click", () => {
    mode = "single";
    tabSingle.classList.add("active");
    tabDialogue.classList.remove("active");
    singlePane.style.display = "";
    dialoguePane.style.display = "none";
  });
  tabDialogue.addEventListener("click", () => {
    mode = "dialogue";
    tabDialogue.classList.add("active");
    tabSingle.classList.remove("active");
    dialoguePane.style.display = "";
    singlePane.style.display = "none";
  });

  const tagBar = document.getElementById("tagBar");
  tags.forEach((tg) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = tg;
    b.addEventListener("click", () => {
      const s = ttsText.selectionStart || 0;
      const e = ttsText.selectionEnd || 0;
      const v = ttsText.value;
      ttsText.value = v.slice(0, s) + tg + " " + v.slice(e);
      ttsText.focus();
      ttsText.selectionStart = ttsText.selectionEnd = s + tg.length + 1;
    });
    tagBar.appendChild(b);
  });

  const presetBar = document.getElementById("presetBar");
  presets.forEach((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-chip";
    b.textContent = p.label;
    b.addEventListener("click", () => {
      speakerSel.value = p.speaker;
      styleSel.value = "auto_dynamic";
      ttsText.value = p.text;
    });
    presetBar.appendChild(b);
  });

  async function refreshHealth() {
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      const pill = document.getElementById("healthPill");
      pill.textContent = d.status === "ready"
        ? (d.device + " • VRAM " + d.vram_allocated_mib + "/" + d.vram_total_mib + " MiB • V5 Ready")
        : "Loading model...";
    } catch (_e) {
      document.getElementById("healthPill").textContent = "Server offline";
    }
  }
  refreshHealth();

  function renderSegments(segments) {
    segList.replaceChildren();
    segments.forEach((s, idx) => {
      const box = document.createElement("div");
      box.className = "seg";

      const top = document.createElement("div");
      top.className = "seg-top";

      const left = document.createElement("span");
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = s.speaker + " • " + s.mode;
      left.appendChild(badge);
      left.appendChild(document.createTextNode("  #" + (idx + 1) + " (" + s.duration_s + "s, try " + s.try_index + "/" + s.tries_run + ", voice_sim=" + s.voice_sim + ")"));

      const right = document.createElement("span");
      if (s.cer !== null && s.cer !== undefined) {
        right.className = s.cer <= 0.14 ? "cer-good" : "cer-mid";
        right.textContent = "CER " + (s.cer * 100).toFixed(1) + "% (" + s.accuracy_pct + "% clear)";
      } else {
        right.textContent = "ASR skipped";
      }
      top.appendChild(left);
      top.appendChild(right);

      const expLine = document.createElement("div");
      const expStrong = document.createElement("strong");
      expStrong.textContent = "Prompt: ";
      expLine.appendChild(expStrong);
      expLine.appendChild(document.createTextNode(s.normalized_text));

      box.appendChild(top);
      box.appendChild(expLine);

      if (s.asr_transcript) {
        const asrLine = document.createElement("div");
        asrLine.style.color = "#cbd5e1";
        asrLine.style.marginTop = "3px";
        const asrStrong = document.createElement("strong");
        asrStrong.textContent = "ASR Heard: ";
        asrLine.appendChild(asrStrong);
        asrLine.appendChild(document.createTextNode(s.asr_transcript));
        box.appendChild(asrLine);
      }
      segList.appendChild(box);
    });
  }

  genBtn.addEventListener("click", async () => {
    genBtn.disabled = true;
    genBtn.textContent = "Synthesizing & Verifying Pronunciation on GPU...";
    try {
      const temperature = parseFloat(document.getElementById("tempInp").value || "0.72");
      const max_retries = parseInt(document.getElementById("retriesInp").value || "3", 10);
      const seed = parseInt(document.getElementById("seedInp").value || "42", 10);
      const asr_verify = document.getElementById("asrCheck").checked;

      let url = "/api/tts";
      let payload = null;
      if (mode === "single") {
        payload = {
          text: ttsText.value,
          speaker: speakerSel.value,
          style: styleSel.value,
          temperature,
          seed,
          asr_verify,
          max_retries
        };
      } else {
        url = "/api/dialogue";
        const lines = dialogueText.value.split(/\\r?\\n/).map(l => l.trim()).filter(Boolean);
        const turns = lines.map((line) => {
          const idx = line.indexOf(":");
          if (idx > 0 && idx < 20) {
            return { speaker: line.slice(0, idx).trim(), text: line.slice(idx + 1).trim() };
          }
          return { speaker: "Bhavana", text: line };
        });
        payload = { turns, temperature, seed, asr_verify, max_retries };
      }

      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Synthesis failed");
      }
      const data = await resp.json();
      const player = document.getElementById("audioPlayer");
      player.src = data.audio_url + "?t=" + Date.now();
      player.play().catch(() => {});

      const dl = document.getElementById("dlLink");
      dl.href = data.audio_url;
      dl.style.display = "inline-block";

      document.getElementById("kpiAcc").textContent = data.mean_accuracy_pct !== null
        ? (data.mean_accuracy_pct + "% (CER " + (data.mean_cer * 100).toFixed(1) + "%)")
        : "Unchecked";
      document.getElementById("kpiDur").textContent = data.duration_s + " s";
      document.getElementById("kpiLat").textContent = data.generation_time_s + " s";

      renderSegments(data.segments || []);
      refreshHealth();
    } catch (err) {
      alert("Error: " + err.message);
    } finally {
      genBtn.disabled = false;
      genBtn.textContent = "Synthesize V5 Speech";
    }
  });
})();
</script>
</body>
</html>
"""


SIMPLE_HTML = """<!DOCTYPE html>
<html lang="kn">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Kannada Voice — Speak</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans Kannada", sans-serif;
    background: #0f172a; color: #f8fafc; padding: 20px;
  }
  .card {
    width: 100%; max-width: 560px; background: #1e293b; border: 1px solid #334155;
    border-radius: 16px; padding: 24px;
  }
  h1 { font-size: 1.3rem; margin: 0 0 4px; }
  .sub { color: #94a3b8; font-size: 0.85rem; margin-bottom: 18px; }
  label { display: block; font-size: 0.82rem; color: #94a3b8; margin: 12px 0 6px; font-weight: 600; }
  select, textarea {
    width: 100%; background: #0b1324; color: #f8fafc; border: 1px solid #334155;
    border-radius: 10px; padding: 10px 12px; font-size: 1rem; font-family: inherit;
  }
  textarea { min-height: 130px; resize: vertical; line-height: 1.6; }
  button {
    width: 100%; margin-top: 16px; padding: 14px; border: none; border-radius: 10px;
    background: #38bdf8; color: #082f49; font-weight: 700; font-size: 1.05rem; cursor: pointer;
  }
  button:hover { background: #0ea5e9; }
  button:disabled { opacity: 0.55; cursor: wait; }
  audio { width: 100%; margin-top: 16px; }
  .status { margin-top: 10px; font-size: 0.85rem; color: #94a3b8; min-height: 1.2em; }
  .status.err { color: #f87171; }
  .foot { margin-top: 14px; font-size: 0.78rem; color: #64748b; }
  .foot a { color: #38bdf8; }
</style>
</head>
<body>
<div class="card">
  <h1>Kannada &amp; Kanglish Voice</h1>
  <div class="sub">Type something, choose a voice, and press Speak.</div>

  <label for="voice">Voice</label>
  <select id="voice"></select>

  <label for="text">Text</label>
  <textarea id="text" maxlength="2500">ನಮಸ್ಕಾರ! ಇವತ್ತು ಹೇಗಿದ್ದೀರಾ? ನಾಳೆ morning meeting ಇದೆ, ಮರೀಬೇಡಿ.</textarea>

  <button id="speak" type="button">Speak</button>
  <audio id="player" controls></audio>
  <div id="status" class="status"></div>
  <div class="foot">Need speaking tags, dialogue or ASR details? Open the <a href="/">full studio</a>.</div>
</div>

<script>
(function() {
  const voiceSel = document.getElementById("voice");
  const textEl = document.getElementById("text");
  const btn = document.getElementById("speak");
  const player = document.getElementById("player");
  const statusEl = document.getElementById("status");

  function setStatus(msg, isErr) {
    statusEl.textContent = msg;
    statusEl.className = isErr ? "status err" : "status";
  }

  fetch("/api/speakers")
    .then((r) => r.json())
    .then((d) => {
      d.speakers.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = s.id + " (" + s.gender + ")";
        voiceSel.appendChild(opt);
      });
    })
    .catch(() => setStatus("Could not reach the TTS server.", true));

  btn.addEventListener("click", async () => {
    const text = textEl.value.trim();
    if (!text) { setStatus("Please type some text first.", true); return; }
    btn.disabled = true;
    btn.textContent = "Speaking...";
    setStatus("Generating audio on GPU...", false);
    try {
      const resp = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, speaker: voiceSel.value || "Bhavana", style: "auto_dynamic" })
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(typeof err.detail === "string" ? err.detail : "Synthesis failed");
      }
      const data = await resp.json();
      player.src = data.audio_url + "?t=" + Date.now();
      player.play().catch(() => {});
      const acc = data.mean_accuracy_pct !== null ? " • clarity " + data.mean_accuracy_pct + "%" : "";
      setStatus(data.duration_s + " s audio in " + data.generation_time_s + " s" + acc, false);
    } catch (e) {
      setStatus("Error: " + e.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Speak";
    }
  });
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def studio_index():
    return HTMLResponse(content=STUDIO_HTML)


@app.get("/simple", response_class=HTMLResponse)
async def simple_index():
    return HTMLResponse(content=SIMPLE_HTML)


def main():
    global MODEL_PATH_ARG
    parser = argparse.ArgumentParser(description="Run Local Indic Parler-TTS V5 Kannada Web Studio & FastAPI Server")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to outputs/final_model_v5")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    MODEL_PATH_ARG = Path(args.model).resolve()
    if not MODEL_PATH_ARG.exists():
        raise FileNotFoundError(f"Model directory not found: {MODEL_PATH_ARG}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
