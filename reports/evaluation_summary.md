# Local RTX 3050 6GB Fine-Tuning Report (`Pranav` - Kannada & Kanglish)

- **Model Trained**: `ai4bharat/indic-parler-tts-pretrained` -> `C:\Users\jayanthachar\OneDrive\Desktop\tts fine\outputs\final_model`
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`bfloat16` Decoder LoRA, merged to standalone TTS checkpoint)
- **Dataset**: `ai4bharat/Rasa` (`Kannada` Male studio, 938 train clips / 1.475h + 38 Kanglish rows)
- **Training Time**: `32.8 minutes`
- **Held-Out Eval Loss**: `4.1106` (before) -> `3.5279` (after)

## 20-Sentence Listening Samples (Before vs. After)

- **Before training**: `outputs/eval_samples/baseline/` (20 `.wav` files)
- **After training**: `outputs/eval_samples/finetuned/` (20 `.wav` files)

## Acoustic Anomaly / Regression Check (0 flagged)

- All 20 fine-tuned `.wav` clips passed duration, loudness, and clipping checks. Listen side-by-side to `baseline/` vs `finetuned/` to verify pronunciation and voice quality.
