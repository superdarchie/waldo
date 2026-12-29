"""Workaround for sparse stem-onset lists in notes_<part>.json.

The audio stage computes onsets with a *median*-aggregated spectral flux, which almost never
fires on a bass stem (Mess: 17 onsets for 251 notes, You're Welcome: 3). Without onsets the
monophonic pYIN notes are never split at re-attacks, so repeated eighth notes on one pitch
come out as one long note. When the JSON list is sparse this module recomputes onsets from the
routed stem itself (mean-aggregated flux, per-song normalisation) and splits held notes at
strong re-attacks. Results are cached in memory per stem path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_CACHE: dict = {}
SR = 22050
HOP = 256


def stem_onsets(path: Path, delta: float = 0.05) -> list[dict]:
    key = (str(path), delta)
    if key in _CACHE:
        return _CACHE[key]
    import librosa
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    ref = float(np.percentile(env, 99.5)) or 1.0
    envn = env / ref
    pk = librosa.onset.onset_detect(onset_envelope=envn, sr=SR, hop_length=HOP, units="frames", backtrack=False,
                                    delta=delta, wait=4, pre_max=3, post_max=3, pre_avg=10, post_avg=10)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-9)
    gate = float(np.percentile(db[db > -90], 20)) if np.any(db > -90) else -60.0
    out = []
    for f in pk:
        if db[min(f, len(db) - 1)] < max(-55.0, gate):
            continue
        out.append({"t": round(float(librosa.frames_to_time(f, sr=SR, hop_length=HOP)), 4),
                    "strength": round(float(min(1.0, envn[f])), 3)})
    _CACHE[key] = out
    return out


def repair(nj: dict, song_dir: Path, report: dict, min_split_strength: float = 0.25) -> dict:
    """Return notes json with a usable onset list and held notes split at re-attacks."""
    notes = nj.get("notes", [])
    ons = nj.get("onsets", [])
    if len(ons) >= max(20, 0.25 * len(notes)):
        return nj
    stem_file = nj.get("stem_file")
    path = song_dir / stem_file if stem_file else None
    if path is None or not path.exists():
        report.setdefault("fallbacks", []).append("sparse onsets and no stem file to recompute them")
        return nj
    try:
        new_on = stem_onsets(path)
    except Exception as ex:  # pragma: no cover - audio libs missing
        report.setdefault("fallbacks", []).append(f"onset recompute failed: {ex}")
        return nj
    ot = np.array([o["t"] for o in new_on])
    os_ = np.array([o["strength"] for o in new_on])
    split = []
    n_split = 0
    for n in notes:
        t0, d = float(n["t"]), float(n["dur"])
        a, b = np.searchsorted(ot, t0 + 0.08), np.searchsorted(ot, t0 + d - 0.06)
        cuts = [float(ot[k]) for k in range(a, b) if os_[k] >= min_split_strength]
        starts = [t0] + cuts
        for k, s in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else t0 + d
            m = dict(n, t=round(s, 4), dur=round(max(0.03, e - s), 4))
            split.append(m)
        n_split += len(cuts)
    report.setdefault("fallbacks", []).append(
        f"onset list sparse ({len(ons)} for {len(notes)} notes): recomputed {len(new_on)} onsets from "
        f"{stem_file}, split {n_split} held notes at re-attacks")
    return dict(nj, notes=split, onsets=new_on)
