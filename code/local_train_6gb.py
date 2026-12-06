#!/usr/bin/env python3
"""Backward-compatible CLI entrypoint for local 6GB LoRA fine-tuning (v1–v5)."""

from kannada_tts.training import *  # noqa: F401,F403
from kannada_tts.training.cli import main

if __name__ == "__main__":
    main()
