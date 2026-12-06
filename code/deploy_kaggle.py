#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
KAGGLE_EXE = ROOT / ".venv" / "Scripts" / "kaggle.exe"
JOB_DIR = ROOT / "kaggle_job"
OUT_DIR = ROOT / "kaggle_output"
SECRET_FILE = ROOT / ".secrets" / "hf_token.txt"
KERNEL_ID = "nandan0d14/indic-parler-tts-kannada-pranav"


def preflight_verify():
    if not SECRET_FILE.exists():
        raise RuntimeError(f"Missing {SECRET_FILE}")
    tok = SECRET_FILE.read_text(encoding="utf-8").strip()
    if not tok.startswith("hf_"):
        raise RuntimeError("Invalid HF token format in .secrets/hf_token.txt")

    checks = [
        ("ai4bharat/indic-parler-tts-pretrained", "model", "config.json"),
        ("ai4bharat/Rasa", "dataset", "README.md"),
    ]
    for repo_id, rtype, fname in checks:
        hf_hub_download(repo_id=repo_id, filename=fname, repo_type=rtype, token=tok)
        print(f"[PREFLIGHT OK] {rtype}:{repo_id}/{fname}")


def run_kaggle(args_list):
    cmd = [str(KAGGLE_EXE)] + args_list
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"kaggle command failed ({res.returncode}): {' '.join(args_list)}")
    return res.stdout.strip()


def get_status() -> str:
    return run_kaggle(["kernels", "status", KERNEL_ID])


def push_job():
    preflight_verify()
    print(f"Pushing {KERNEL_ID} to Kaggle with NvidiaTeslaT4 (2x T4 GPUs)...")
    run_kaggle(["kernels", "push", "-p", str(JOB_DIR), "--accelerator", "NvidiaTeslaT4"])


def pull_outputs(skip_weights: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading logs, metrics, and 20 pre/post WAV samples first...")
    run_kaggle(["kernels", "output", KERNEL_ID, "-p", str(OUT_DIR), "-o", "--file-pattern", r".*\.(wav|json|md|log)$"])
    summary = OUT_DIR / "evaluation_summary.md"
    if summary.exists():
        print("\n" + summary.read_text(encoding="utf-8"))
    if not skip_weights:
        print("Downloading final_model checkpoint artifacts...")
        run_kaggle(["kernels", "output", KERNEL_ID, "-p", str(OUT_DIR), "-o"])


def watch_and_pull(poll_sec: int = 60, skip_weights: bool = False):
    while True:
        try:
            out = get_status()
        except Exception as e:
            print(f"Transient status error ({e}); retrying in {poll_sec}s...", flush=True)
            time.sleep(poll_sec)
            continue
        low = out.lower()
        if "complete" in low:
            print("Kernel finished! Pulling outputs...")
            pull_outputs(skip_weights=skip_weights)
            break
        if "error" in low or "cancel" in low:
            print("Kernel stopped with error/cancel! Pulling logs...")
            pull_outputs(skip_weights=True)
            sys.exit(1)
        time.sleep(poll_sec)


def main():
    parser = argparse.ArgumentParser(description="Automate Kaggle Indic Parler-TTS Fine-Tuning Job")
    parser.add_argument("action", choices=["preflight", "push", "status", "watch", "pull"])
    parser.add_argument("--skip-weights", action="store_true", help="Download WAVs/metrics/logs only (weights are also backed up to private HF Hub)")
    parser.add_argument("--poll-sec", type=int, default=60)
    args = parser.parse_args()

    if args.action == "preflight":
        preflight_verify()
    elif args.action == "push":
        push_job()
    elif args.action == "status":
        get_status()
    elif args.action == "watch":
        watch_and_pull(poll_sec=args.poll_sec, skip_weights=args.skip_weights)
    elif args.action == "pull":
        pull_outputs(skip_weights=args.skip_weights)


if __name__ == "__main__":
    main()
