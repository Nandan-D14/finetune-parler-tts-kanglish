"""CLI entrypoint for Kannada & Kanglish Parler-TTS inference."""

import argparse
import re
from pathlib import Path

from .showcases import (
    run_base_raw_v5_showcase,
    run_base_v5_showcase,
    run_demo,
    run_emotion_showcase,
    run_loan_call,
    run_surgical_showcase,
    run_v3_showcase,
    run_v4_showcase,
    run_v5_showcase,
)
from .synthesizer import InferenceSynthesizer
from .text import CODE_ROOT, DYNAMIC_TAG_RE, STYLE_PRESETS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize fluent Kannada & Kanglish speech with Indic Parler-TTS."
    )
    root_out = CODE_ROOT / "outputs"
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
    parser.add_argument(
        "--speaker-name",
        default="Karthik",
        help="Kannada speaker (Karthik, Nandini, Darshan, Bhavana, Suresh, Anu)",
    )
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
    return parser


def main():
    args = build_parser().parse_args()
    root_out = CODE_ROOT / "outputs"
    synth = InferenceSynthesizer(
        model_id_or_path=args.model,
        speaker_name=args.speaker_name,
        temperature=args.temperature,
        no_asr_check=args.no_asr_check,
    )

    if args.emotion_showcase:
        run_emotion_showcase(synth, root_out, args.seed)
        return
    if args.base_raw_v5_showcase:
        run_base_raw_v5_showcase(synth, root_out, args.seed)
        return
    if args.base_v5_showcase:
        run_base_v5_showcase(synth, root_out, args.seed)
        return
    if args.v5_showcase:
        run_v5_showcase(synth, root_out, args.seed)
        return
    if args.v4_showcase:
        run_v4_showcase(synth, root_out, args.seed)
        return
    if args.surgical_showcase:
        run_surgical_showcase(synth, root_out, args.seed)
        return
    if args.v3_showcase:
        run_v3_showcase(synth, root_out, args.seed)
        return

    if args.dynamic and not (args.loan_call or args.loan_call_1min):
        raw_parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", args.text.strip()) if p.strip()]
        turns = [(args.speaker_name, p) for p in (raw_parts or [args.text.strip()])]
        synth.render_dynamic_sequence(turns, Path(args.out), args.seed)
        return

    if args.loan_call or args.loan_call_1min:
        run_loan_call(synth, Path(args.out), args.seed, short=args.loan_call_1min, dynamic=args.dynamic)
        return

    if args.demo:
        listen_dir = Path(args.demo_dir) if args.demo_dir else (root_out / "listen_now")
        run_demo(synth, listen_dir, args.demo_suffix, args.seed)
        return

    if DYNAMIC_TAG_RE.search(args.text):
        synth.render_dynamic_sequence([(args.speaker_name, args.text)], Path(args.out), args.seed)
        return

    caption = (args.description or synth.style_for_speaker(args.style)).strip()
    synth.synth_one(args.text, caption, Path(args.out), args.seed)
