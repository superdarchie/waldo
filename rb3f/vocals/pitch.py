"""F0 tracking with FCPE (default), SwiftF0, RMVPE or a three-way vote.

`track(x16)` -> dict of 10 ms frame arrays: `f0` (Hz, 0 = unvoiced), `midi` (float, nan when
unvoiced), `db` (frame RMS dBFS). Frames sit at k * 10 ms of the padded audio.
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import HOP, SR16, frame_db, log, release_gpu, torch_device

F0_MIN, F0_MAX = 65.0, 1100.0
TRACKERS = {"fcpe": "torchfcpe 0.0.4 (bundled FCPE weights)", "swift": "SwiftF0 (ONNX)",
            "rmvpe": "RMVPE (rmvpe-lite ONNX v1.0)", "consensus": "FCPE + SwiftF0 + RMVPE"}


def hz_to_midi(f):
    f = np.asarray(f, dtype=np.float64)
    out = np.full(f.shape, np.nan)
    m = f > 0
    out[m] = 69.0 + 12.0 * np.log2(f[m] / 440.0)
    return out


def fcpe_f0(x16: np.ndarray, device: str | None = None, chunk_s: float = 30.0, threshold: float = 0.006) -> np.ndarray:
    import torch
    from torchfcpe import spawn_bundled_infer_model

    dev = device or torch_device(800)
    model = spawn_bundled_infer_model(dev)
    hop = int(SR16 * HOP)
    n_frames = int(np.ceil(len(x16) / hop))
    out = np.zeros(n_frames, np.float32)
    ch = int(chunk_s * SR16)
    ov = int(1.0 * SR16)               # 1 s context on each side
    pos = 0
    with torch.no_grad():
        while pos < len(x16):
            a0, a1 = max(0, pos - ov), min(len(x16), pos + ch + ov)
            seg = x16[a0:a1]
            nf = int(np.ceil(len(seg) / hop))
            t = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(-1).to(dev)
            f = model.infer(t, sr=SR16, decoder_mode="local_argmax", threshold=threshold,
                            f0_min=F0_MIN, f0_max=F0_MAX, interp_uv=False,
                            output_interp_target_length=nf)
            f = f.squeeze().float().cpu().numpy()
            k0 = (pos - a0) // hop
            k1 = min(nf, k0 + ch // hop)
            g0 = pos // hop
            n = min(k1 - k0, n_frames - g0)
            out[g0:g0 + n] = f[k0:k0 + n]
            pos += ch
    del model
    release_gpu()
    return out


def _swift_frames(result, n: int) -> np.ndarray:
    """Nearest frame on the 10 ms grid. Never interpolate through an unvoiced frame."""
    times = result.timestamps
    if not len(times):
        return np.zeros(n, np.float32)
    grid = np.arange(n) * HOP
    idx = np.searchsorted((times[:-1] + times[1:]) / 2, grid)
    hz = result.pitch_hz[idx]
    # SwiftF0's native hop is 16 ms. Don't extend the end or bridge missing data.
    valid = ((np.abs(times[idx] - grid) <= 0.008001) & (result.confidence[idx] >= 0.5)
             & (hz >= F0_MIN) & (hz <= F0_MAX))
    return np.where(valid, hz, 0.0).astype(np.float32)


def swift_f0(x16: np.ndarray) -> np.ndarray:
    try:
        from swift_f0 import SwiftF0
    except ImportError as exc:
        raise RuntimeError("SwiftF0 requires the optional swift-f0==0.3.0 package and onnxruntime") from exc
    n = int(np.ceil(len(x16) / int(SR16 * HOP)))
    if not n:
        return np.zeros(0, np.float32)
    result = SwiftF0().detect(x16, SR16, fmin=F0_MIN, fmax=F0_MAX)
    return _swift_frames(result, n)


def rmvpe_f0(x16: np.ndarray) -> np.ndarray:
    """RMVPE frame salience decoded around its peak. Discard chunk context after inference."""
    import librosa
    from rb3f.vocals.model_files import require, session

    model = session(require("rmvpe") / "rmvpe.onnx")
    bank = librosa.filters.mel(sr=SR16, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
    hop = int(SR16 * HOP)
    n = (len(x16) + hop - 1) // hop
    result = np.zeros(n, np.float32)
    for i in range(0, n, 2400):
        start, end = max(0, i - 100), min(n, i + 2500)
        wave = x16[start * hop:end * hop].astype(np.float32, copy=False)
        if len(wave) < 1024:
            wave = np.pad(wave, (0, 1024 - len(wave)))
        mag = np.abs(librosa.stft(wave, n_fft=1024, hop_length=hop, pad_mode="reflect"))
        mel = np.log(np.maximum(bank @ mag, 1e-5))
        mel = np.pad(mel, ((0, 0), (0, -mel.shape[1] % 32)))
        prediction = model.run(["hidden"], {"mel": mel[None]})[0]
        size = min(n - i, 2400)
        scores = prediction[0, i - start:i - start + size]
        bins = scores.argmax(axis=1)[:, None] + np.arange(-4, 5)
        weights = np.take_along_axis(np.pad(scores, ((0, 0), (4, 4))), bins + 4, axis=1)
        center = (bins * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
        hz = 10 * np.exp2((1997.379408437619 + center * 20) / 1200)
        valid = (scores.max(axis=1) >= 0.03) & (hz >= F0_MIN) & (hz <= F0_MAX)
        result[i:i + size] = np.where(valid, hz, 0.)
    return result


def consensus(primary: np.ndarray, swift: np.ndarray, rmvpe: np.ndarray) -> tuple[np.ndarray, dict]:
    """Replace an outlier or dropout only when both other trackers agree in absolute register."""
    if not (len(primary) == len(swift) == len(rmvpe)):
        raise ValueError("Pitch trackers must use the same 10 ms grid")
    a, b, c = (hz_to_midi(x) for x in (primary, swift, rmvpe))
    agreed = np.abs(b - c) <= 0.75
    rescue = agreed & ~np.isfinite(a)
    replace = agreed & (np.abs(a - b) > 0.75) & (np.abs(a - c) > 0.75)
    result = np.where(rescue | replace, np.sqrt(swift * rmvpe), primary)
    return result, {"changed_s": round(float(replace.sum()) * HOP, 2),
                    "recovered_s": round(float(rescue.sum()) * HOP, 2)}


def track(x16: np.ndarray, device: str | None = None, gate_db: float = -38.0, tracker: str = "fcpe") -> dict:
    """F0 + energy of one stem. Frames quieter than (stem p95 level + gate_db) are unvoiced."""
    vote = None
    if tracker == "consensus":
        f0, vote = consensus(fcpe_f0(x16, device), swift_f0(x16), rmvpe_f0(x16))
    elif tracker == "rmvpe":
        f0 = rmvpe_f0(x16)
    elif tracker == "swift":
        f0 = swift_f0(x16)
    elif tracker == "fcpe":
        f0 = fcpe_f0(x16, device)
    else:
        raise ValueError(f"unknown pitch tracker {tracker!r}")
    db = frame_db(x16)
    n = min(len(f0), len(db))
    f0, db = f0[:n], db[:n]
    active = db[db > -70]
    ref = float(np.percentile(active, 95)) if len(active) else -20.0
    f0 = np.where(db < ref + gate_db, 0.0, f0).astype(np.float32)
    midi = hz_to_midi(f0)
    log(f"f0 ({tracker}): {n} frames, voiced {np.mean(f0 > 0) * 100:.1f}%, level p95 {ref:.1f} dBFS")
    return {"f0": f0, "midi": midi, "db": db, "ref_db": ref, "tracker": tracker, "vote": vote}


def smooth_midi(midi: np.ndarray, win: int = 9) -> np.ndarray:
    """Median filter that ignores unvoiced (nan) frames; keeps nan where unvoiced."""
    from scipy.ndimage import median_filter

    v = ~np.isnan(midi)
    filled = np.where(v, midi, 0.0)
    # median over voiced neighbours: fill gaps by nearest voiced value first
    if v.any():
        idx = np.where(v, np.arange(len(midi)), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = midi[idx]
        filled = np.where(np.isnan(filled), np.nanmedian(midi), filled)
    sm = median_filter(filled, size=win, mode="nearest")
    return np.where(v, sm, np.nan)
