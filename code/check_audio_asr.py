import argparse
import glob
import json
import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ASR_MODEL_ID = "vasista22/whisper-kannada-small"

DEMO_GROUND_TRUTH = {
    "01_local_spoken_kannada": "ಏನ್ ಮಚ್ಚಾ, ಇವತ್ತು ಸಂಜೆ ಫ್ರೀ ಇದ್ದೀಯಾ? ಬಾ ಕಾಫಿ ಕುಡ್ಕೊಂಡು ಸ್ವಲ್ಪ ಆರಾಮಾಗಿ ಮಾತಾಡೋಣ.",
    "02_kanglish_mixed_script": "ಬ್ರೋ, ಇವತ್ತು ಕ್ಲೈಂಟ್ ಕಾಲ್ ಸ್ವಲ್ಪ ಲೇಟ್ ಆಗುತ್ತೆ, ನಾನು ಮೀಟಿಂಗ್ ಮುಗಿಸಿ ಆಮೇಲೆ ಅಪ್‌ಡೇಟ್ ಮಾಡ್ತೀನಿ ಸರಿನಾ?",
    "03_kanglish_kannada_script": "ಪ್ಲೀಸ್ ನನ್ನ ವಾಟ್ಸಾಪ್‌ಗೆ ಲೊಕೇಶನ್ ಶೇರ್ ಮಾಡು, ಇನ್ನ ಹತ್ತು ನಿಮಿಷದಲ್ಲಿ ಆಫೀಸ್ ರೀಚ್ ಆಗ್ತೀನಿ.",
    "04_twisted_ottakshara_retroflex": "ಸ್ವಚ್ಛಂದವಾಗಿ ಹಾರುವ ಹಕ್ಕಿಗಳ ಕಲರವ ಕೇಳಿ ಕೃಷ್ಣನ ಮನಸ್ಸಿಗೆ ಅತ್ಯಂತ ಉತ್ಸಾಹವಾಯಿತು, ಕಪ್ಪೆ ಕಪ್ಪು ಕುಪ್ಪಸ ಹಾಕಿ ಕುಪ್ಪಳಿಸಿತು.",
    "05_expressive_happy_kannada": "ವಾವ್ ಸೂಪರ್! ಕೊನೆಗೂ ನಮ್ಮ ಟೀಮ್ ಪ್ರಾಜೆಕ್ಟ್ ಸಕ್ಸಸ್ ಆಯ್ತು, ನಂಗೆ ತುಂಬಾನೇ ಖುಷಿ ಆಗ್ತಿದೆ ಕಣೋ!",
    "06_standard_formal_kannada": "ಕರ್ನಾಟಕದಾದ್ಯಂತ ಇಂದು ತಂತ್ರಜ್ಞಾನ ಮತ್ತು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಕ್ಷೇತ್ರದಲ್ಲಿ ಹೊಸ ಸಂಶೋಧನೆಗಳು ವೇಗವಾಗಿ ನಡೆಯುತ್ತಿವೆ.",
}


def clean_kn_for_cer(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u200c", "").replace("\u200d", "")
    s = re.sub(r"[^\u0C80-\u0CFF0-9a-zA-Z\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def compute_cer(ref: str, hyp: str) -> float:
    r = clean_kn_for_cer(ref)
    h = clean_kn_for_cer(hyp)
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rc == hc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / float(len(r)), 4)


def split_on_silences_16k(wav16: np.ndarray, max_chunk_s: float = 24.0) -> list[np.ndarray]:
    sr = 16000
    max_len = int(max_chunk_s * sr)
    if len(wav16) <= max_len:
        return [wav16]
    chunks = []
    pos = 0
    hop = 320  # 20ms
    while pos < len(wav16):
        end = min(len(wav16), pos + max_len)
        if end < len(wav16):
            # Look back 6s for lowest-RMS silence window to split cleanly between words
            search_lo = max(pos + int(8.0 * sr), end - int(6.0 * sr))
            best_split = end
            best_e = 1e9
            for s in range(search_lo, end - hop, hop):
                e = float(np.mean(wav16[s : s + hop * 6] ** 2))
                if e < best_e:
                    best_e = e
                    best_split = s + hop * 3
            end = best_split
        chunks.append(wav16[pos:end])
        pos = end
    return chunks


def split_on_vad_breaths_16k(wav16: np.ndarray, min_sil_s: float = 0.20, max_seg_s: float = 12.0) -> list[np.ndarray]:
    sr = 16000
    hop = 160   # 10ms
    win = 400   # 25ms
    if len(wav16) < int(0.8 * sr):
        return [wav16]
    n_fr = max(1, (len(wav16) - win) // hop + 1)
    rms = np.array([float(np.sqrt(np.mean(wav16[k * hop : k * hop + win] ** 2) + 1e-12)) for k in range(n_fr)])
    p85 = float(np.percentile(rms, 85))
    if p85 < 1e-4:
        return [wav16]
    sil = rms < max(0.004, p85 * 0.08)
    min_sil_fr = int(round(min_sil_s / 0.010))

    # Find midpoint of every internal silence >= min_sil_s when accumulated segment >= 1.4s
    cuts = [0]
    i = 0
    while i < n_fr:
        if sil[i]:
            j = i
            while j < n_fr and sil[j]:
                j += 1
            if (j - i) >= min_sil_fr:
                mid_samp = ((i + j) // 2) * hop
                if (mid_samp - cuts[-1]) >= int(1.4 * sr) and (len(wav16) - mid_samp) >= int(0.9 * sr):
                    cuts.append(mid_samp)
            i = j
        else:
            i += 1
    cuts.append(len(wav16))

    final_segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = wav16[a:b]
        for sub in split_on_silences_16k(seg, max_chunk_s=max_seg_s):
            if len(sub) >= 1600:
                final_segs.append(sub)
    return final_segs or [wav16]


class KannadaASRVerifier:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
        self.processor = WhisperProcessor.from_pretrained(ASR_MODEL_ID)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            ASR_MODEL_ID, torch_dtype=self.dtype, low_cpu_mem_usage=True
        ).to(self.device)
        self.model.eval()
        self.model.generation_config.suppress_tokens = None
        self.model.generation_config.begin_suppress_tokens = None
        self.model.generation_config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language="kn", task="transcribe"
        )

    def transcribe_array(self, wav: np.ndarray, sr: int) -> str:
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            g = math.gcd(16000, sr)
            wav16 = resample_poly(wav.astype(np.float32), 16000 // g, sr // g).astype(np.float32)
        else:
            wav16 = wav.astype(np.float32)

        parts = []
        for seg in split_on_vad_breaths_16k(wav16, min_sil_s=0.18, max_seg_s=12.0):
            if len(seg) < 1600:
                continue
            inp = self.processor(seg, sampling_rate=16000, return_tensors="pt")
            feats = inp.input_features.to(self.device, dtype=self.dtype)
            with torch.no_grad():
                pred_ids = self.model.generate(
                    feats,
                    max_new_tokens=224,
                    no_repeat_ngram_size=5,
                )
            txt = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            if txt:
                parts.append(txt)
        return " ".join(parts).strip()

    def transcribe_file(self, path: str | Path) -> str:
        wav, sr = sf.read(str(path), dtype="float32")
        return self.transcribe_array(wav, sr)


def run_v5_pronunciation_verification():
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    from inference import DEMO_SAMPLES, KANGLISH_PHONETIC_MAP, build_locked_caption

    root = Path(__file__).resolve().parent
    mpath = root / "outputs" / "final_model_v5"
    out_dir = root / "outputs" / "v5_asr_verified_demos"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        str(mpath),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation={"decoder": "sdpa", "text_encoder": "eager"},
    ).to(device)
    model.eval()
    ptok = AutoTokenizer.from_pretrained(str(mpath))
    dtok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    sr = int(model.config.sampling_rate)

    def norm_prompt(txt: str) -> str:
        t = unicodedata.normalize("NFC", txt.strip())
        for pat, repl in KANGLISH_PHONETIC_MAP:
            t = re.sub(pat, repl, t, flags=re.IGNORECASE)
        # Strip invisible ZWNJ/ZWJ tokens while preserving punctuation!
        t = t.replace("\u200c", "").replace("\u200d", "")
        return re.sub(r"\s+", " ", t).strip()

    asr = KannadaASRVerifier()
    for spk in ("Nandini", "Bhavana", "Karthik", "Darshan"):
        cap = build_locked_caption(spk, "natural")
        d_ids = dtok(cap, return_tensors="pt").to(device)
        cers_single = []
        cers_best3 = []
        print(f"\n================ SPEAKER: {spk} (Tuned V5) ================")
        for idx, (fname, _style_key, raw_txt) in enumerate(DEMO_SAMPLES):
            key = Path(fname).stem
            ref = DEMO_GROUND_TRUTH[key]
            p_str = norm_prompt(raw_txt)
            p_ids = ptok(p_str, return_tensors="pt").to(device)

            best_cer = 9.9
            best_hyp = ""
            best_wav = None
            first_cer = 9.9
            for r in range(3):
                torch.manual_seed(42 + idx * 17 + r * 97)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(42 + idx * 17 + r * 97)
                with torch.no_grad():
                    g = model.generate(
                        input_ids=d_ids.input_ids,
                        attention_mask=d_ids.attention_mask,
                        prompt_input_ids=p_ids.input_ids,
                        prompt_attention_mask=p_ids.attention_mask,
                        do_sample=True,
                        temperature=0.72,
                        min_new_tokens=16,
                        max_length=1600,
                    )
                w = g.cpu().float().numpy().squeeze()
                hyp = asr.transcribe_array(w, sr)
                cer = compute_cer(ref, hyp)
                if r == 0:
                    first_cer = cer
                if cer < best_cer:
                    best_cer = cer
                    best_hyp = hyp
                    best_wav = w
            cers_single.append(first_cer)
            cers_best3.append(best_cer)
            sf.write(str(out_dir / f"{key}__{spk}_V5.wav"), best_wav, sr)
            print(f"  [{key}] try0_CER={first_cer*100:5.1f}% -> best3_CER={best_cer*100:5.1f}% | ASR: {best_hyp[:72]}")
        print(f">>> {spk} MEAN CER: single={np.mean(cers_single)*100:.2f}% | ASR-verified(best-of-3)={np.mean(cers_best3)*100:.2f}% <<<")


def main():
    parser = argparse.ArgumentParser(description="Kannada ASR Pronunciation & Intelligibility Verifier")
    parser.add_argument("--dirs", nargs="*", default=[], help="Directories or WAV files to transcribe")
    parser.add_argument("--verify-v5", action="store_true", help="Synthesize & ASR-verify tuned V5 demos")
    parser.add_argument("--out-json", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    if args.verify_v5:
        run_v5_pronunciation_verification()
        return

    asr = KannadaASRVerifier()
    report = []

    for item in args.dirs:
        p = Path(item)
        wavs = sorted(p.glob("*.wav")) if p.is_dir() else ([p] if p.exists() else sorted(Path().glob(item)))
        print(f"\n================ {item} ({len(wavs)} WAVs) ================")
        cers = []
        for wpath in wavs:
            hyp = asr.transcribe_file(wpath)
            ref = None
            for k, gt in DEMO_GROUND_TRUTH.items():
                if wpath.name.startswith(k):
                    ref = gt
                    break
            cer = compute_cer(ref, hyp) if ref else None
            if cer is not None:
                cers.append(cer)
                print(f"[{wpath.name}] CER={cer*100:5.1f}%")
                print(f"  EXP: {ref}")
                print(f"  ASR: {hyp}")
            else:
                print(f"[{wpath.name}]")
                print(f"  ASR: {hyp}")
            report.append({"file": str(wpath), "expected": ref, "asr_heard": hyp, "cer": cer})
        if cers:
            print(f">>> MEAN CER for {item}: {np.mean(cers)*100:.2f}% <<<")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
