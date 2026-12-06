# Plan: V7 Crisp + Dynamic Real-Human Kannada & Kanglish TTS

## Why V5 Sounded Human (But Slurred Words) & Why V6 Sounded Flat

| Model | Voice & Style Feel | Word Pronunciation (Raw CER) | Root Cause |
| --- | --- | --- | --- |
| **Old V5** (`final_model_v5`) | **Real, spontaneous, dynamic human** (`Karthik`, `Nandini`, `Darshan`, `Bhavana` with `natural`/`fast`/`slow`/`loud`/`soft` modes) | **Poor (`49.2%` raw CER)** — slurred consonants, skipped words | 1) Scanned only **14 of 61** `IndicVoices_R` shards (`Karthik` had just 29 clips / 3.5m).<br>2) Kept slurred `colloq_alt` transcripts (`ortho_sim 0.87`).<br>3) Spliced mid-utterance pauses (`compact_training_waveform`).<br>4) **Zeroed out `layers.22..23` + `lm_heads` after training**, breaking phoneme readout. |
| **V6** (`final_model_v6_full`) | **Flat studio script-reader** (`Suresh`/`Anu`, `98%` identical to Base) | **Good (`13.37%` Suresh raw CER)** | Trained at low `lr=2e-5` (`0.28%` weight delta) dominated by studio `Rasa` + generic speaker tags; `Karthik`/`Nandini` were `<1%` of data (`46–56` clips) with no dynamic mode captions. |

---

## V7 Architecture: Doing Both Together (New 61-Shard Human Data + Dynamic Style + Crisp Pronunciation)

### 1. Upgrade Starting Checkpoint to `ai4bharat/indic-parler-tts` (`88.17%` Kannada NSS)
- Start from AI4Bharat's official fine-tuned **`ai4bharat/indic-parler-tts`** (verified accessible with your HF token), which raises baseline Kannada Native Speaker Score from `77.97%` (`-pretrained`) to **`88.17%`** right out of the box.

### 2. Mine All 61 Kannada Shards of `ai4bharat/IndicVoices_R` (~42 Hours Scanned, 4.3x More Shards than V5)
- Scan all 61 shards (`Kannada/train-00000-of-00061.parquet` .. `train-00060-of-00061.parquet`) on Kaggle:
  - **Primary real-human voices**: `Karthik` (`S4259673400363343`), `Nandini` (`S4258703800390358`), `Darshan` (`S4259355200305603`), `Bhavana` (`S4256696800330352`).
  - **Timbre-matched crisp urban Southern Karnataka spontaneous speakers**: Augment each of the 4 voices with pitch- and dialect-matched high-clarity spontaneous speakers across all 61 shards (`S4257379400337625`, `S4257311400338371`, `S4259407700384841`, `S4257293300302132`, plus any urban Southern KA speaker with `>=25` crisp clips matched by gender and median pitch/speaking-rate profile) so `Karthik`, `Nandini`, `Darshan`, and `Bhavana` are backed by **1,500–2,500+ syllable-accurate spontaneous human clips** instead of 127 total clips.
- **Strict Syllable-Accuracy & Natural-Fluency Gate (No Splicing)**:
  - Require `CER <= 0.015`, `SNR >= 38.0 dB`, and `SequenceMatcher(None, verbatim, text).ratio() >= 0.92` so **only clips where the human pronounced every written syllable crisply** are kept.
  - Drop `colloq_alt` slurred spelling duplicates and `V5_SLUR_RE` consonant drops.
  - **No `compact_training_waveform` splicing**: keep natural speech untouched inside the utterance and filter out clips with internal stalls `> 0.35s` so fluency is learned naturally without chopped consonants.

### 3. Full V5 Dynamic Prosody & Style Conditioning + Crisp Pronunciation Anchors
- **Dynamic human style modes**: Classify each human clip into V5's exact dynamic modes (`natural`, `expressive_conversational`, `fast`, `slow`, `loud`, `soft`, `crisp_professional`) from `utterance_pitch_std`, `speaking_rate`, and `p88_rms`, using `V5_SPEAKER_SIGNATURES` + `build_v5_caption(spk, mode)` so `inference.py --v5-showcase` works seamlessly.
- **Crisp pronunciation & emotion anchors (~25% of training mix)**: Include `ai4bharat/Rasa` studio clips (`PROPER NOUN`, `CONV`, `BOOK`, `ALEXA`, `HAPPY`, `SAD`, `ANGER`, `SURPRISE`, `FEAR`) so ottaksharas, formal vocabulary, and emotional extremes stay anchored.
- **Kanglish dual-script augmentation (~30% of matching clips)**: Pair clean spontaneous human audio with both Kannada-script loanwords (`ಬ್ಯಾಂಕ್`, `ಲೋನ್`, `ಮೀಟಿಂಗ್`, `ಆಫೀಸ್`, `ಒಟಿಪಿ`, `ಕೆವೈಸಿ`) and Latin-script Kanglish (`bank`, `loan`, `meeting`, `office`, `OTP`, `KYC`, `client`, `call`, `update`).

### 4. End-to-End Full-Decoder Co-Training on Kaggle 2x T4 (Zero Layer Wiping)
- Unfreeze **100% of `model.decoder` (`layers 0..23` + all 9 `lm_heads`) + `model.embed_prompts` + `model.enc_to_dec_proj`** (`~520M` params) with `flan-t5-large` frozen in `fp32`.
- **Stronger adaptation**: Use `lr = 5.0e-5` (2.5x higher than V6's `2e-5`) for `4` epochs with `AdamW8bit` + cosine schedule on 2x T4 so weights move meaningfully (`~1.5–3.0%` relative L2 delta) into the `Karthik`/`Nandini`/`Darshan`/`Bhavana` voice and dynamic-style space, while **never zeroing out `layers.22..23` or `lm_heads`**.

### 5. Dual Verification Gate: Raw Pronunciation CER + Dynamic Human Showcase
1. **Raw Single-Shot `Karthik` & `Nandini` 1-Min Call Benchmark**: Generate raw single-shot audio (no `inference.py` retries) for `Karthik` and `Nandini` on the 7-turn 1-minute loan call + 6 short demos, verifying raw Whisper Kannada CER drops dramatically from V5's `49.2%` (target `<18%` raw CER on `Karthik`).
2. **Full Dynamic Human Showcase (`outputs/v7_dynamic_showcase/`)**: Run the dynamic multi-mode showcase (`01_Nandini_Female`, `02_Karthik_Male`, `03_Two_Speaker_PhoneCall_Karthik_and_Nandini`, `04_Darshan_Storyteller`, `05_Bhavana_Calm`, `06_Dynamic_Natural_Pace_and_Shout_Showcase`, + 6 short demos) so you can listen side-by-side against `outputs/v5_showcase/`.
