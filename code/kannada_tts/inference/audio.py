"""Audio post-processing, pause measurement, silence compaction, and voice fingerprinting."""

import numpy as np


def apply_dynamic_projection(wav: np.ndarray, mode_key: str) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 1e-4:
        return wav
    target_rms = 0.085
    gain = np.clip(target_rms / rms, 0.65, 1.55)
    scaled = wav * float(gain)
    if mode_key in ("loud", "shout", "anger"):
        scaled = np.tanh(scaled * 1.32) * 0.96
    elif mode_key in ("soft", "sad"):
        scaled = scaled * 0.82
    else:
        scaled = np.clip(scaled, -0.97, 0.97)
    return scaled.astype(np.float32)


def measure_internal_pauses(wav: np.ndarray, sr: int) -> tuple[int, float]:
    hop = max(1, int(0.025 * sr))
    n_frames = len(wav) // hop
    if n_frames < 8:
        return 0, 0.0
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    ref_lvl = float(np.percentile(f_rms, 75))
    if ref_lvl < 1e-5:
        return 0, 0.0
    active = f_rms >= (0.095 * ref_lvl)
    act_idx = np.where(active)[0]
    if len(act_idx) < 4:
        return 0, 0.0
    interior = active[int(act_idx[0]) : int(act_idx[-1]) + 1]
    stalls = 0
    max_gap_s = 0.0
    cur_sil = 0
    for is_act in interior:
        if not is_act:
            cur_sil += 1
        else:
            if cur_sil > 0:
                gap_s = cur_sil * 0.025
                if gap_s > max_gap_s:
                    max_gap_s = gap_s
                if gap_s >= 0.36:
                    stalls += 1
                cur_sil = 0
    return stalls, round(max_gap_s, 3)


def extract_voice_fingerprint(wav: np.ndarray, sr: int) -> np.ndarray | None:
    n_fft = 2048
    hop = 1024
    if len(wav) < n_fft * 2:
        return None
    n_frames = 1 + (len(wav) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(n_fft).astype(np.float32)
    frames = wav[idx] * win[None, :]
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    keep = f_rms >= np.percentile(f_rms, 45)
    if int(np.sum(keep)) < 2:
        keep = np.ones(n_frames, dtype=bool)
    spec = np.abs(np.fft.rfft(frames[keep], axis=1)) + 1e-7
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    edges = np.geomspace(75.0, 4200.0, 29)
    bands = []
    for b_lo, b_hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= b_lo) & (freqs < b_hi)
        if np.any(mask):
            bands.append(float(np.mean(np.log(spec[:, mask]))))
    vec = np.array(bands, dtype=np.float32)
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def comfort_pause(pause_sec: float, sr: int, seed_val: int) -> np.ndarray:
    n = max(1, int(pause_sec * sr))
    rng = np.random.default_rng(seed_val)
    room = rng.normal(0.0, 0.00035, size=n).astype(np.float32)
    fade = min(int(0.015 * sr), n // 3)
    if fade > 0:
        room[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        room[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return room


def compact_excess_silences(
    wav: np.ndarray,
    sr: int,
    max_keep_s: float = 0.22,
    trigger_s: float = 0.35,
) -> np.ndarray:
    hop = max(1, int(0.020 * sr))
    n_frames = len(wav) // hop
    if n_frames < 12:
        return wav
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    p75 = float(np.percentile(f_rms, 75))
    if p75 < 1e-5:
        return wav
    raw_sil = f_rms < max(0.0035, 0.038 * p75)
    is_silent = raw_sil.copy()
    act_idx = np.where(~raw_sil)[0]
    if len(act_idx) < 4:
        return wav
    for a_i in act_idx:
        is_silent[max(0, int(a_i) - 2) : min(n_frames, int(a_i) + 3)] = False
    first_f, last_f = int(act_idx[0]), int(act_idx[-1])

    trig_frames = int(round(trigger_s / 0.020))
    keep_frames = max(2, int(round(max_keep_s / 0.020)))
    xfade = min(hop // 2, int(0.012 * sr))

    pieces = []
    f_ptr = 0
    while f_ptr < n_frames:
        if first_f < f_ptr < last_f and is_silent[f_ptr]:
            run_end = f_ptr
            while run_end < last_f and is_silent[run_end]:
                run_end += 1
            run_len = run_end - f_ptr
            if run_len >= trig_frames:
                half_k = keep_frames // 2
                left_slice = wav[f_ptr * hop : (f_ptr + half_k) * hop].copy()
                right_slice = wav[(run_end - (keep_frames - half_k)) * hop : run_end * hop].copy()
                if xfade > 0 and len(left_slice) > xfade and len(right_slice) > xfade:
                    w = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                    blend = left_slice[-xfade:] * (1.0 - w) + right_slice[:xfade] * w
                    pieces.append(left_slice[:-xfade])
                    pieces.append(blend)
                    pieces.append(right_slice[xfade:])
                else:
                    pieces.append(left_slice)
                    pieces.append(right_slice)
                f_ptr = run_end
                continue
        next_ptr = f_ptr + 1
        pieces.append(wav[f_ptr * hop : next_ptr * hop])
        f_ptr = next_ptr

    if n_frames * hop < len(wav):
        pieces.append(wav[n_frames * hop :])
    return np.concatenate(pieces, axis=0).astype(np.float32)
