"""Showcase and batch demo runners for Kannada Parler-TTS inference."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import comfort_pause
from .presets import (
    DEMO_SAMPLES,
    DYNAMIC_INFOTAINMENT_STORY,
    EMOTION_SHOWCASE_SAMPLES,
    KN_NAME_MAP,
    LOAN_CALL_SCRIPT,
    TWO_SPEAKER_LOAN_CALL,
)
from .synthesizer import InferenceSynthesizer

SHORT_CALL_IDXS = (0, 1, 5, 6, 7, 13, 15)


def run_emotion_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    emo_dir = root_out / "v4_emotion_showcase"
    emo_dir.mkdir(parents=True, exist_ok=True)
    emo_report = []
    for spk_name in ("Anu", "Suresh"):
        for tag, emo_key, kn_line in EMOTION_SHOWCASE_SAMPLES:
            adj_line = kn_line.replace("ಒಬ್ಬಳೇ", "ಒಬ್ಬನೇ") if spk_name == "Suresh" else kn_line
            cap_str = synth.style_for_speaker(emo_key, spk_override=spk_name)
            wav_seg, sr_out, diag = synth.generate_turn_array(
                adj_line, cap_str, seed + abs(hash(f"{spk_name}_{emo_key}")) % 500, temp_override=0.76
            )
            out_p = emo_dir / f"{tag}__{spk_name}.wav"
            sf.write(str(out_p), wav_seg, sr_out)
            dur_s = round(len(wav_seg) / float(sr_out), 2)
            print(f"  [{spk_name} | {emo_key:8s} | {dur_s:.2f}s | stalls={diag['stalls']} | max_gap={diag['max_gap_s']:.2f}s] -> {out_p.name}")
            emo_report.append({
                "file": str(out_p),
                "speaker": spk_name,
                "emotion": emo_key,
                "duration_s": dur_s,
                "stalls": diag["stalls"],
                "max_internal_gap_s": diag["max_gap_s"],
            })
    (emo_dir / "emotion_metrics.json").write_text(json.dumps(emo_report, ensure_ascii=False, indent=2), encoding="utf-8")


def run_base_raw_v5_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    sc_dir = root_out / "base_raw_v5_showcase"
    sr_out = synth.sampling_rate
    anu_turns = [("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು")) for i in SHORT_CALL_IDXS]
    suresh_turns = [("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್")) for i in SHORT_CALL_IDXS]
    suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]
    anu_calm_turns = [
        ("Anu", LOAN_CALL_SCRIPT[0][2].replace("ಪ್ರಣವ್", "ಅನು")),
        ("Anu", LOAN_CALL_SCRIPT[5][2]),
        ("Anu", LOAN_CALL_SCRIPT[15][2]),
    ]

    synth.render_raw_sequence(anu_turns, sc_dir / "01_Anu_Female_BASE_RAW_Call_1min.wav", seed)
    synth.render_raw_sequence(suresh_turns, sc_dir / "02_Suresh_Male_BASE_RAW_Call_1min.wav", seed + 200)
    synth.render_raw_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_BASE_RAW_PhoneCall_Suresh_and_Anu.wav", seed + 400)
    synth.render_raw_sequence(suresh_story, sc_dir / "04_Suresh_BASE_RAW_Storyteller_1min.wav", seed + 600)
    synth.render_raw_sequence(anu_calm_turns, sc_dir / "05_Anu_Female_BASE_RAW_Calm_Sample.wav", seed + 800)

    demo_dir = sc_dir / "demos"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for idx, (fname, _style_key, txt) in enumerate(DEMO_SAMPLES):
        spk_use = "Anu" if idx % 2 == 1 else "Suresh"
        out_p = demo_dir / f"{Path(fname).stem}__{spk_use}_BASE_RAW.wav"
        wav_arr = synth.raw_generate(txt, spk_use, seed + idx)
        sf.write(str(out_p), wav_arr, sr_out)
        print(f"Saved {out_p} ({len(wav_arr)/float(sr_out):.2f}s @ {sr_out} Hz)")


def run_base_v5_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    sc_dir = root_out / "base_v5_showcase"
    anu_turns = [("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು")) for i in SHORT_CALL_IDXS]
    suresh_turns = [("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್")) for i in SHORT_CALL_IDXS]
    suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]
    anu_calm_turns = [
        ("Anu", LOAN_CALL_SCRIPT[0][2].replace("ಪ್ರಣವ್", "ಅನು")),
        ("Anu", LOAN_CALL_SCRIPT[5][2]),
        ("Anu", LOAN_CALL_SCRIPT[15][2]),
    ]

    summary = [
        synth.render_dynamic_sequence(anu_turns, sc_dir / "01_Anu_Female_BASE_Fluent_Call_1min.wav", seed, invariant_speaker_mode="expressive_conversational"),
        synth.render_dynamic_sequence(suresh_turns, sc_dir / "02_Suresh_Male_BASE_Fluent_Call_1min.wav", seed + 200, invariant_speaker_mode="expressive_conversational"),
        synth.render_dynamic_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_BASE_PhoneCall_Suresh_and_Anu.wav", seed + 400, invariant_speaker_mode="expressive_conversational"),
        synth.render_dynamic_sequence(suresh_story, sc_dir / "04_Suresh_BASE_Storyteller_1min.wav", seed + 600, invariant_speaker_mode="energetic_storyteller"),
        synth.render_dynamic_sequence(anu_calm_turns, sc_dir / "05_Anu_Female_BASE_Calm_Sample.wav", seed + 800, invariant_speaker_mode="casual_calm"),
    ]
    demo_dir = sc_dir / "demos"
    for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
        spk_use = "Anu" if idx % 2 == 1 else "Suresh"
        stem = f"{Path(fname).stem}__{spk_use}_BASE.wav"
        synth.synth_one(txt, synth.style_for_speaker(style_key, spk_override=spk_use), demo_dir / stem, seed + idx)
    (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run_v5_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    sc_dir = root_out / "v5_showcase"
    nandini_turns = [("Nandini", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ನಂದಿನಿ")) for i in SHORT_CALL_IDXS]
    karthik_turns = [("Karthik", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಕಾರ್ತಿಕ್")) for i in SHORT_CALL_IDXS]
    two_spk_v5 = [
        ("Karthik" if spk == "Suresh" else "Nandini", txt.replace("ಸುರೇಶ್", "ಕಾರ್ತಿಕ್"))
        for spk, txt in TWO_SPEAKER_LOAN_CALL
    ]
    darshan_story = [("Darshan", line) for line in DYNAMIC_INFOTAINMENT_STORY]
    bhavana_sample_turns = [
        ("Bhavana", LOAN_CALL_SCRIPT[0][2].replace("ಪ್ರಣವ್", "ಭಾವನಾ")),
        ("Bhavana", LOAN_CALL_SCRIPT[5][2]),
        ("Bhavana", LOAN_CALL_SCRIPT[15][2]),
    ]
    dynamic_stage_demo = [
        (
            "Karthik",
            "[normal] ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ, ಇವತ್ತು ನಾವು ಬೆಂಗಳೂರಿನ ಟ್ರಾಫಿಕ್ ಮತ್ತೆ ನಮ್ಮ ದಿನನಿತ್ಯದ ಕೆಲಸದ ಬಗ್ಗೆ ಸಹಜವಾಗಿ ಮಾತಾಡೋಣ. "
            "[fast] ಆಕ್ಚುವಲಿ ಬೆಳಿಗ್ಗೆ ಆಫೀಸ್‌ಗೆ ಲೇಟ್ ಆಗುತ್ತೆ ಅಂತ ಗೊತ್ತಾದ್ರೆ ಎಷ್ಟೊಂದು ಗಡಿಬಿಡಿ ಆಗುತ್ತೆ ಅಲ್ವಾ! "
            "[loud] ಏಯ್ ರಾಜು, ನಿಲ್ಲಿಸು ಗಾಡಿನ, ಮುಂದೆ ಸಿಗ್ನಲ್ ರೆಡ್ ಆಗಿದೆ ನೋಡು!! "
            "[pause:0.45] [slow] ಅದಕ್ಕೇ ಹೇಳೋದು, ಎಷ್ಟೇ ಅರ್ಜೆಂಟ್ ಕೆಲಸ ಇದ್ರೂ ರಸ್ತೆಯಲ್ಲಿ ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮತ್ತು ಜಾಗ್ರತೆಯಿಂದ ಹೋಗೋದು ತುಂಬಾ ಮುಖ್ಯ. "
            "[normal] ಆಮೇಲೆ ಆಫೀಸ್ ತಲುಪಿದ ಮೇಲೆ ಆರಾಮಾಗಿ ಒಂದು ಬಿಸಿ ಕಾಫಿ ಕುಡಿದ್ರೆ ಎಲ್ಲಾ ಟೆನ್ಷನ್ ಕಡಿಮೆ ಆಗುತ್ತೆ.",
        ),
        (
            "Nandini",
            "[normal] ಹೌದು ಕಾರ್ತಿಕ್ ಅವರೇ, ನೀವು ಹೇಳಿದ್ದು ನೂರಕ್ಕೆ ನೂರು ಸತ್ಯ. "
            "[soft] ಕೆಲವೊಮ್ಮೆ ತುಂಬಾ ಒತ್ತಡ ಆದಾಗ ಸ್ವಲ್ಪ ಸಮಾಧಾನ ಮಾಡ್ಕೊಂಡು ಮಾತಾಡಿದ್ರೆ ಮನಸ್ಸಿಗೂ ನೆಮ್ಮದಿ ಸಿಗುತ್ತೆ. "
            "[fast] ಅಂದಹಾಗೆ ನಮ್ಮ ಹೊಸ ಪ್ರಾಜೆಕ್ಟ್ ಕ್ಲೈಂಟ್ ಮೀಟಿಂಗ್ ಇವತ್ತು ಸಂಜೆ ನಾಲ್ಕು ಗಂಟೆಗೆ ಫಿಕ್ಸ್ ಆಗಿದೆ! "
            "[normal] ಎಲ್ಲಾ ಡಾಕ್ಯುಮೆಂಟ್ಸ್ ಮತ್ತೆ ಪ್ರೆಸೆಂಟೇಶನ್ ರೆಡಿ ಇಟ್ಕೊಂಡು ಸರಿಯಾದ ಸಮಯಕ್ಕೆ ಸೇರಿಕೊಳ್ಳೋಣ.",
        ),
    ]

    summary = [
        synth.render_dynamic_sequence(nandini_turns, sc_dir / "01_Nandini_Female_V5_Human_Fluent_Call_1min.wav", seed, invariant_speaker_mode=None),
        synth.render_dynamic_sequence(karthik_turns, sc_dir / "02_Karthik_Male_V5_Human_Fluent_Call_1min.wav", seed + 200, invariant_speaker_mode=None),
        synth.render_dynamic_sequence(two_spk_v5, sc_dir / "03_Two_Speaker_V5_Human_PhoneCall_Karthik_and_Nandini.wav", seed + 400, invariant_speaker_mode=None),
        synth.render_dynamic_sequence(darshan_story, sc_dir / "04_Darshan_V5_Human_Storyteller_1min.wav", seed + 600, invariant_speaker_mode=None),
        synth.render_dynamic_sequence(bhavana_sample_turns, sc_dir / "05_Bhavana_Female_V5_Calm_Human_Sample.wav", seed + 800, invariant_speaker_mode="natural"),
        synth.render_dynamic_sequence(dynamic_stage_demo, sc_dir / "06_Dynamic_Natural_Pace_and_Shout_Showcase.wav", seed + 1000, invariant_speaker_mode=None),
    ]
    demo_dir = sc_dir / "demos"
    for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
        spk_use = "Nandini" if idx % 2 == 1 else "Karthik"
        stem = f"{Path(fname).stem}__{spk_use}_V5.wav"
        synth.synth_one(txt, synth.style_for_speaker(style_key, spk_override=spk_use), demo_dir / stem, seed + idx)
    (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run_v4_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    sc_dir = root_out / "v4_showcase"
    anu_turns = [("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು")) for i in SHORT_CALL_IDXS]
    suresh_turns = [("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್")) for i in SHORT_CALL_IDXS]
    suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]

    summary = [
        synth.render_dynamic_sequence(anu_turns, sc_dir / "01_Anu_Female_V4_Fluent_Call_1min.wav", seed, invariant_speaker_mode="expressive_conversational"),
        synth.render_dynamic_sequence(suresh_turns, sc_dir / "02_Suresh_Male_V4_Fluent_Call_1min.wav", seed + 200, invariant_speaker_mode="expressive_conversational"),
        synth.render_dynamic_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_V4_PhoneCall_Suresh_and_Anu.wav", seed + 400, invariant_speaker_mode="expressive_conversational"),
        synth.render_dynamic_sequence(suresh_story, sc_dir / "04_Suresh_V4_Dynamic_Storyteller_1min.wav", seed + 600, invariant_speaker_mode="energetic_storyteller"),
    ]
    demo_dir = sc_dir / "demos"
    for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
        spk_use = "Anu" if idx % 2 == 1 else "Suresh"
        stem = f"{Path(fname).stem}__{spk_use}_V4.wav"
        synth.synth_one(txt, synth.style_for_speaker(style_key, spk_override=spk_use), demo_dir / stem, seed + idx)
    (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run_surgical_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    sc_dir = root_out / "v3_surgical_showcase"
    anu_turns = [("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು")) for i in SHORT_CALL_IDXS]
    suresh_turns = [("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್")) for i in SHORT_CALL_IDXS]
    suresh_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]

    summary = [
        synth.render_dynamic_sequence(anu_turns, sc_dir / "01_Anu_Female_Fluent_LockedVoice_Call_1min.wav", seed),
        synth.render_dynamic_sequence(suresh_turns, sc_dir / "02_Suresh_Male_Fluent_LockedVoice_Call_1min.wav", seed + 200),
        synth.render_dynamic_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_PhoneCall_Suresh_and_Anu.wav", seed + 400),
        synth.render_dynamic_sequence(suresh_story, sc_dir / "04_Suresh_Dynamic_Storyteller_Fluent_1min.wav", seed + 600),
    ]
    (sc_dir / "fluency_voice_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run_v3_showcase(synth: InferenceSynthesizer, root_out: Path, seed: int):
    sc_dir = root_out / "v3_showcase"
    kavya_turns = [("Anu", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಅನು")) for i in SHORT_CALL_IDXS]
    pranav_turns = [("Suresh", LOAN_CALL_SCRIPT[i][2].replace("ಪ್ರಣವ್", "ಸುರೇಶ್")) for i in SHORT_CALL_IDXS]
    vikram_story = [("Suresh", line) for line in DYNAMIC_INFOTAINMENT_STORY]

    synth.render_dynamic_sequence(kavya_turns, sc_dir / "01_Anu_Female_Dynamic_Call_1min.wav", seed)
    synth.render_dynamic_sequence(pranav_turns, sc_dir / "02_Suresh_Male_Crisp_Dynamic_Call_1min.wav", seed + 200)
    synth.render_dynamic_sequence(TWO_SPEAKER_LOAN_CALL, sc_dir / "03_Two_Speaker_PhoneCall_Suresh_and_Anu.wav", seed + 400)
    synth.render_dynamic_sequence(vikram_story, sc_dir / "04_Suresh_Dynamic_YouTuber_Storyteller_1min.wav", seed + 600)


def run_loan_call(
    synth: InferenceSynthesizer,
    out_path: Path,
    seed: int,
    short: bool = False,
    dynamic: bool = False,
):
    kn_spk = KN_NAME_MAP.get(synth.speaker_name, "ಸುರೇಶ್")
    selected_script = [LOAN_CALL_SCRIPT[i] for i in SHORT_CALL_IDXS] if short else LOAN_CALL_SCRIPT
    if dynamic:
        dyn_turns = [(synth.speaker_name, row[2].replace("ಪ್ರಣವ್", kn_spk)) for row in selected_script]
        synth.render_dynamic_sequence(dyn_turns, out_path, seed)
        return

    chunks = []
    sr_out = synth.sampling_rate
    total_speech = 0.0
    ref_fp = None
    for turn_idx, (style_key, pause_sec, line_txt) in enumerate(selected_script, 1):
        adj_txt = line_txt.replace("ಪ್ರಣವ್", kn_spk)
        wav_seg, sr_out, diag = synth.generate_turn_array(
            adj_txt, synth.style_for_speaker(style_key), seed + turn_idx * 7, ref_voice_fp=ref_fp
        )
        if ref_fp is None and diag["fp"] is not None:
            ref_fp = diag["fp"]
        seg_dur = len(wav_seg) / float(sr_out)
        total_speech += seg_dur
        print(f"  [{synth.speaker_name} Turn {turn_idx:02d}/{len(selected_script)}] {seg_dur:.2f}s (+{pause_sec:.2f}s pause) | {adj_txt[:50]}...")
        chunks.append(wav_seg)
        if turn_idx < len(selected_script):
            chunks.append(comfort_pause(pause_sec, sr_out, seed + turn_idx))

    full_audio = np.concatenate(chunks, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), full_audio, sr_out)
    full_dur = len(full_audio) / float(sr_out)
    print(f"Saved loan call recording: {out_path} ({full_dur:.1f}s / {full_dur/60.0:.2f} min @ {sr_out} Hz, speech={total_speech:.1f}s)")


def run_demo(synth: InferenceSynthesizer, listen_dir: Path, suffix: str, seed: int):
    for idx, (fname, style_key, txt) in enumerate(DEMO_SAMPLES):
        stem = Path(fname).stem + suffix + ".wav"
        synth.synth_one(txt, synth.style_for_speaker(style_key), listen_dir / stem, seed + idx)
