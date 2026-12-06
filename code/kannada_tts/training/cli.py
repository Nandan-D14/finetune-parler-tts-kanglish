"""CLI entrypoint for local 6GB LoRA fine-tuning across pipelines v1–v5."""

import argparse
import json
import random

import numpy as np
import torch

from .config import (
    ANCHOR_EXTEMPORE_SPEAKER,
    BASE_MODEL_ID,
    DATASET_ID,
    EXTEMPORE_DATASET_ID,
    FINAL_MODEL_DIR,
    FINAL_MODEL_SURGICAL_DIR,
    FINAL_MODEL_V2_DIR,
    FINAL_MODEL_V3_DIR,
    FINAL_MODEL_V4_DIR,
    FINAL_MODEL_V5_DIR,
    OUT_DIR,
    SEED,
    SPEAKER_NAME,
)
from .model import run_vram_smoke_test, synthesize_20_sentences
from .utils import (
    check_audio_regressions,
    load_hf_token,
    log,
    verify_model_metadata,
    vram_report,
)
from .v1 import prepare_cached_dac_dataset, train_lora_and_save_merged
from .v2 import prepare_v2_extempore_dac_dataset, train_v2_two_phase_and_save_merged
from .v3 import (
    prepare_v3_multivoice_dac_dataset,
    run_surgical_lora_merge,
    train_v3_multivoice_and_save_merged,
)
from .v4 import prepare_v4_fluent_dac_dataset, train_v4_fluent_and_save_merged
from .v5 import prepare_v5_human_fluent_dac_dataset, train_v5_human_fluent_and_save_merged


def main():
    parser = argparse.ArgumentParser(description="Local RTX 3050 6GB bf16 LoRA Fine-Tuning for Indic Parler-TTS")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-batch VRAM smoke test only and exit")
    parser.add_argument("--v2-extempore", action="store_true", help="Run V2 IndicVoices_R pure Extempore r=64 two-phase training")
    parser.add_argument("--v3-multivoice", action="store_true", help="Run V3 Crisp Urban Male+Female + Dynamic Modes + Studio Pronunciation Retention")
    parser.add_argument("--surgical-merge", action="store_true", help="Run layer-wise & submodule-selective LoRA weight surgery onto Base Suresh/Anu")
    parser.add_argument("--v4-fluent", action="store_true", help="Run V4 <=180ms Waveform-Fluency-Gated + Frozen Speaker-Lock Prosody LoRA training")
    parser.add_argument("--v5-human", action="store_true", help="Run V5 Pre-Compacted Single-Speaker Fluent Human (Nandini, Bhavana, Karthik, Darshan) r=48 LoRA training")
    parser.add_argument("--train-clips", type=int, default=1500)
    parser.add_argument("--eval-clips", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    token = load_hf_token()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available!")

    log(f"GPU: {torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()}")
    vram_report("init")
    meta = verify_model_metadata(token)

    if args.smoke_test:
        r_val = 64 if args.v2_extempore else 32
        run_vram_smoke_test(token, meta, lora_r=r_val, lora_alpha=r_val * 2)
        return

    if args.surgical_merge:
        run_surgical_lora_merge(token, meta)
        log("=== LAYER-WISE WEIGHT SURGERY COMPLETE ===")
        return

    if args.v5_human:
        v5_data = prepare_v5_human_fluent_dac_dataset(token, meta)
        train_min, history = train_v5_human_fluent_and_save_merged(token, meta, v5_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v5_report = {
            "mode": "V5 Crisp-Pronunciation + Natural Dynamic Human (lm_heads & layers.22..23 frozen to crisp Base, CER<=0.015 standard orthography, natural/fast/slow/loud/soft dynamic control)",
            "human_speakers": {
                "Nandini": "Bangalore Urban Graduate Female (S4258703800390358, CER=0.0032, SNR=57.8dB)",
                "Bhavana": "Bangalore Urban Female (S4256696800330352, CER=0.0082, SNR=63.3dB)",
                "Karthik": "Urban Graduate Young Male (S4259673400363343, CER=0.0053, SNR=58.6dB)",
                "Darshan": "Urban Post-Grad Animated Storyteller Male (S4259355200305603, CER=0.0113, pstd=32.1Hz)",
            },
            "studio_emotion_anchors": v5_data["studio_anchor_counts"],
            "counts_by_speaker": v5_data["counts_by_speaker"],
            "dynamic_mode_distribution": v5_data.get("dynamic_mode_distribution", {}),
            "train_human_pairs": len(v5_data["train_human"]),
            "kanglish_aug_count": v5_data["kanglish_aug_count"],
            "hindi_dropped": v5_data["hindi_dropped"],
            "slur_or_cer_dropped": v5_data.get("slur_or_cer_dropped", 0),
            "trimmed_stall_seconds": v5_data["trimmed_stall_seconds"],
            "max_post_compaction_gap_s": v5_data["max_post_compaction_gap_s"],
            "human_clean_minutes": v5_data["human_clean_minutes"],
            "eval_clips": len(v5_data["eval_items"]),
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v5.json").write_text(json.dumps(v5_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V5 FLUENT-HUMAN FINE-TUNING COMPLETE ===")
        return

    if args.v4_fluent:
        v4_data = prepare_v4_fluent_dac_dataset(token, meta)
        train_min, history = train_v4_fluent_and_save_merged(token, meta, v4_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v4_report = {
            "mode": "V4 Waveform-Fluency-Gated (max_internal_gap <= 180ms, zero Bidar/Hindi bleed) + Frozen encoder_attn/lm_heads Prosody LoRA",
            "speakers": {
                "Male_Primary": "Suresh (100% frozen encoder_attn speaker lock)",
                "Female_Primary": "Anu (100% frozen encoder_attn speaker lock)",
                "Additional_Native_Kannada": ["Chetan", "Vidya"],
            },
            "lora_architecture": {
                "r": 32,
                "alpha": 64,
                "trained_modules": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2"],
                "frozen_modules": ["encoder_attn.*", "lm_heads", "layers.21..23", "text_encoder"],
                "layers_transformed": "0..20",
            },
            "raw_fluent_counts": v4_data["raw_counts"],
            "train_pairs_with_kanglish": len(v4_data["train_items"]),
            "kanglish_aug_count": v4_data["kanglish_aug_count"],
            "eval_clips": len(v4_data["eval_items"]),
            "total_fluent_minutes": v4_data["total_fluent_minutes"],
            "iv_drop_stats": v4_data["iv_drop_stats"],
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v4.json").write_text(json.dumps(v4_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V4 STRICTLY-FLUENT PROSODY FINE-TUNING COMPLETE ===")
        return

    if args.v3_multivoice:
        v3_data = prepare_v3_multivoice_dac_dataset(token, meta)
        train_min, history = train_v3_multivoice_and_save_merged(token, meta, v3_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v3_report = {
            "speakers": {
                "Kavya": "Bangalore Urban Female (S4258703800390358, CER=0.0032)",
                "Pranav": "Urban Graduate Young Male (S4259673400363343, CER=0.0055)",
                "Vikram": "Urban Post-Grad Animated Male (S4259355200305603, CER=0.011, pstd=33.8)",
                "Suresh": "Crisp Studio Kannada Pronunciation Retention Anchor",
            },
            "modes": ["energetic_storyteller", "expressive_conversational", "casual_calm", "crisp_professional"],
            "counts_by_speaker": v3_data["counts_by_speaker"],
            "urban_foundation_clips": len(v3_data["urban_foundation"]),
            "studio_pronunciation_anchors": len(v3_data["studio_anchors"]),
            "eval_clips": len(v3_data["eval_items"]),
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v3.json").write_text(json.dumps(v3_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V3 MULTIVOICE CRISP LOCAL FINE-TUNING COMPLETE ===")
        return

    if args.v2_extempore:
        v2_data = prepare_v2_extempore_dac_dataset(token, meta, max_foundation_clips=450)
        train_min, history = train_v2_two_phase_and_save_merged(token, meta, v2_data)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        v2_report = {
            "speaker_name": SPEAKER_NAME,
            "anchor_speaker_id": ANCHOR_EXTEMPORE_SPEAKER,
            "dataset": EXTEMPORE_DATASET_ID,
            "mode": "V2 Two-Phase Extempore Prosody + Pranav Voice Lock-in (bf16 Decoder LoRA r=64, alpha=128)",
            "pranav_raw_clips": v2_data["anchor_raw_train_count"],
            "pranav_expanded_pairs": len(v2_data["pranav_train_items"]),
            "std_to_spoken_pairs": v2_data["std_to_spoken_pairs"],
            "kanglish_pairs": v2_data["kanglish_pairs"],
            "foundation_extempore_clips": len(v2_data["foundation_items"]),
            "eval_clips": len(v2_data["eval_items"]),
            "train_minutes": round(train_min, 2),
            "initial_eval_loss": eval_losses[0] if eval_losses else None,
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "history": history,
        }
        (OUT_DIR / "metrics_report_v2.json").write_text(json.dumps(v2_report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("=== V2 EXTEMPORE LOCAL FINE-TUNING COMPLETE ===")
        return

    dac_data = prepare_cached_dac_dataset(token, meta, args.train_clips, args.eval_clips)

    base_dir = OUT_DIR / "eval_samples" / "baseline"
    base_meta = synthesize_20_sentences(
        BASE_MODEL_ID, meta["desc_tokenizer_name"], meta["prompt_tokenizer_name"], base_dir, token
    )

    train_min, history = train_lora_and_save_merged(
        token, meta, dac_data, epochs=args.epochs, grad_accum=args.grad_accum, lr=args.lr
    )

    ft_dir = OUT_DIR / "eval_samples" / "finetuned"
    ft_meta = synthesize_20_sentences(
        str(FINAL_MODEL_DIR), meta["desc_tokenizer_name"], str(FINAL_MODEL_DIR), ft_dir, token
    )

    eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    init_eval_loss = eval_losses[0] if eval_losses else None
    best_eval_loss = min(eval_losses) if eval_losses else None
    audio_flags = check_audio_regressions(base_meta, ft_meta)

    report = {
        "speaker_name": SPEAKER_NAME,
        "base_model": BASE_MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "mode": "bf16 Decoder LoRA (r=32, alpha=64) merged to standalone ParlerTTSForConditionalGeneration",
        "train_samples": len(dac_data["train"]),
        "train_hours_base": dac_data["train_hours"],
        "kanglish_augmented_rows": dac_data["kanglish_aug_count"],
        "eval_samples": len(dac_data["eval"]),
        "epochs": args.epochs,
        "train_minutes": round(train_min, 2),
        "initial_eval_loss": init_eval_loss,
        "best_eval_loss": best_eval_loss,
        "audio_anomaly_flags": audio_flags,
        "training_history": history,
        "baseline_20": base_meta,
        "finetuned_20": ft_meta,
    }
    (OUT_DIR / "metrics_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_md = [
        f"# Local RTX 3050 6GB Fine-Tuning Report (`{SPEAKER_NAME}` - Kannada & Kanglish)",
        "",
        f"- **Model Trained**: `{BASE_MODEL_ID}` -> `{FINAL_MODEL_DIR}`",
        f"- **GPU**: `{torch.cuda.get_device_name(0)}` (`bfloat16` Decoder LoRA, merged to standalone TTS checkpoint)",
        f"- **Dataset**: `{DATASET_ID}` (`Kannada` Male studio, {len(dac_data['train'])} train clips / {dac_data['train_hours']}h + {dac_data['kanglish_aug_count']} Kanglish rows)",
        f"- **Training Time**: `{train_min:.1f} minutes`",
        f"- **Held-Out Eval Loss**: `{init_eval_loss}` (before) -> `{best_eval_loss}` (after)",
        "",
        "## 20-Sentence Listening Samples (Before vs. After)",
        "",
        f"- **Before training**: `outputs/eval_samples/baseline/` (20 `.wav` files)",
        f"- **After training**: `outputs/eval_samples/finetuned/` (20 `.wav` files)",
        "",
        f"## Acoustic Anomaly / Regression Check ({len(audio_flags)} flagged)",
        "",
    ]
    if audio_flags:
        for fl in audio_flags:
            summary_md.append(f"- `{fl['id']}` ({fl['category']}): {', '.join(fl['issues'])} (dur {fl['base_dur']}s -> {fl['ft_dur']}s)")
    else:
        summary_md.append("- All 20 fine-tuned `.wav` clips passed duration, loudness, and clipping checks. Listen side-by-side to `baseline/` vs `finetuned/` to verify pronunciation and voice quality.")

    (OUT_DIR / "evaluation_summary.md").write_text("\n".join(summary_md) + "\n", encoding="utf-8")
    log("=== LOCAL FINE-TUNING COMPLETE ===")
