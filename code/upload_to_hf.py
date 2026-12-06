#!/usr/bin/env python3
"""Upload the fine-tuned V5 model + engine code to a PRIVATE Hugging Face repo for Colab use.

Model files go to the repo root (resumable `upload_large_folder`); engine code goes to `code/`.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "outputs" / "final_model_v5"
CODE_FILES = ["inference.py", "check_audio_asr.py", "tts_server_v5.py"]
SECRET_FILE = ROOT / ".secrets" / "hf_token.txt"


def main():
    parser = argparse.ArgumentParser(description="Push outputs/final_model_v5 and engine code to a private HF model repo.")
    parser.add_argument("--repo-name", default="kannada-parler-tts-v5")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip() or SECRET_FILE.read_text(encoding="utf-8").strip()
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    for fname in CODE_FILES:
        api.upload_file(path_or_fileobj=str(ROOT / fname), path_in_repo=f"code/{fname}", repo_id=repo_id)
        print(f"[HF] Uploaded code/{fname}")

    # Resumable + self-retrying; safe to re-run after a network drop (progress is cached in MODEL_DIR/.cache).
    print(f"[HF] Uploading {MODEL_DIR} -> {repo_id} (private, ~1.9 GB, resumable)...")
    api.upload_large_folder(repo_id=repo_id, folder_path=str(MODEL_DIR), repo_type="model", private=True, num_workers=2)
    print(f"[HF] Done. Use HF_REPO = \"{repo_id}\" in the Colab notebook.")


if __name__ == "__main__":
    main()
