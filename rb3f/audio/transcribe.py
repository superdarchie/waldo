"""Pitched transcription for notes_<part>.json (guitar, bass, keys).

* polyphonic (guitar, keys): basic-pitch 0.4.0, ONNX model (CPU onnxruntime), on the routed stem
* monophonic (bass): pYIN f0 on the bass stem (11.025 kHz, 11.6 ms hop) + onset-aware segmentation
* onsets: librosa spectral-flux onset envelope of the routed stem, strength normalised 0-1 per song
Raw (not quantised) - the charter snaps to the beat grid.
"""
from __future__ import annotations

import logging

import numpy as np

from rb3f.audio import frame_rms_db, read_audio

ONSET_SR = 22050
ONSET_HOP = 256


def onsets(y: np.ndarray, sr: int, active_db: float = -50.0, delta: float = 0.07) -> list[dict]:
    """Onset times + strength (0-1, relative to this stem's 99th-percentile flux)."""
    import librosa

    if sr != ONSET_SR:
        import soxr

        y = soxr.resample(y, sr, ONSET_SR)
    # mean over bands (a median is ~0 for band-limited stems such as bass)
    env = librosa.onset.onset_strength(y=y, sr=ONSET_SR, hop_length=ONSET_HOP)
    ref = np.percentile(env, 99.5) or 1.0
    envn = env / ref
    pk = librosa.onset.onset_detect(onset_envelope=envn, sr=ONSET_SR, hop_length=ONSET_HOP, units="frames",
                                    backtrack=False, delta=delta, wait=4, pre_max=3, post_max=3,
                                    pre_avg=10, post_avg=10)
    t = librosa.frames_to_time(pk, sr=ONSET_SR, hop_length=ONSET_HOP)
    # gate on stem loudness (avoid bleed onsets in silent stretches)
    ft, db = frame_rms_db(y, ONSET_SR, hop_s=0.02, win_s=0.06)
    loud = np.interp(t, ft, db)
    out = []
    for ti, fi, l in zip(t, pk, loud):
        if l < active_db:
            continue
        out.append({"t": round(float(ti), 4), "strength": round(float(min(1.0, envn[fi])), 3)})
    return out


def poly_notes(path, fmin: float | None = None, fmax: float | None = None, onset_threshold: float = 0.5,
               frame_threshold: float = 0.3, min_note_ms: float = 80.0) -> list[dict]:
    logging.getLogger().setLevel(logging.ERROR)
    import contextlib
    import io

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    from pathlib import Path

    onnx = Path(str(ICASSP_2022_MODEL_PATH))
    if onnx.suffix != ".onnx":
        onnx = onnx.parent / "nmp.onnx"
    onnx = str(onnx)
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, events = predict(str(path), onnx, onset_threshold=onset_threshold, frame_threshold=frame_threshold,
                               minimum_note_length=min_note_ms, minimum_frequency=fmin, maximum_frequency=fmax,
                               melodia_trick=True)
    notes = [{"t": round(float(s), 4), "dur": round(float(e - s), 4), "pitch": int(p), "vel": round(float(a), 3)}
             for s, e, p, a, _ in events]
    notes.sort(key=lambda n: (n["t"], n["pitch"]))
    return notes


def bass_notes(path, onset_list: list[dict] | None = None) -> list[dict]:
    """Monophonic bass line: pYIN f0 -> semitone segments, split at stem onsets."""
    import librosa

    y, sr = read_audio(path, mono=True, sr=11025)
    hop, frame = 128, 1024
    f0, voiced, vprob = librosa.pyin(y, fmin=30.0, fmax=360.0, sr=sr, frame_length=frame, hop_length=hop,
                                     fill_na=np.nan, center=True)
    t = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    ft, db = frame_rms_db(y, sr, hop_s=hop / sr, win_s=frame / sr)
    loud = np.interp(t, ft, db)
    midi = librosa.hz_to_midi(np.where(voiced & (loud > -48), f0, np.nan))
    rms_lin = 10 ** (loud / 20)
    ons = np.array([o["t"] for o in (onset_list or []) if o["strength"] > 0.1])
    onset_frames = set(np.round(ons * sr / hop).astype(int).tolist()) if len(ons) else set()
    notes, cur = [], None
    dt = hop / sr

    def close(c, end_i):
        if c is None:
            return
        seg = midi[c["i0"]:end_i]
        seg = seg[~np.isnan(seg)]
        if len(seg) == 0:
            return
        dur = (end_i - c["i0"]) * dt
        if dur < 0.06:
            return
        notes.append({"t": round(float(t[c["i0"]]), 4), "dur": round(float(dur), 4),
                      "pitch": int(round(float(np.median(seg)))),
                      "vel": float(np.max(rms_lin[c["i0"]:end_i]))})

    stable = None
    for i in range(len(midi)):
        m = midi[i]
        if np.isnan(m):
            if cur is not None and (i - cur["last"]) > 3:
                close(cur, cur["last"] + 1)
                cur = None
            continue
        r = int(round(m))
        near_onset = any((i + k) in onset_frames for k in (-1, 0, 1))
        if cur is None:
            cur = {"i0": i, "p": r, "last": i}
            continue
        if r != cur["p"]:
            # require the new pitch to persist 3 frames (~35 ms) before splitting
            ahead = midi[i:i + 3]
            if np.all(np.abs(ahead - r) < 0.6):
                close(cur, i)
                cur = {"i0": i, "p": r, "last": i}
                continue
        elif near_onset and i - cur["i0"] > 5:
            close(cur, i)
            cur = {"i0": i, "p": r, "last": i}
            continue
        cur["last"] = i
    close(cur, len(midi))
    if notes:
        ref = np.percentile([n["vel"] for n in notes], 95) or 1.0
        for n in notes:
            n["vel"] = round(float(min(1.0, n["vel"] / ref)), 3)
    return notes


def low_roots(notes: list[dict], lo: int = 28, hi: int = 52) -> list[dict]:
    """Bass fallback: lowest note of each onset cluster, octave-shifted into bass range."""
    out = []
    notes = sorted(notes, key=lambda n: n["t"])
    i = 0
    while i < len(notes):
        j = i
        while j + 1 < len(notes) and notes[j + 1]["t"] - notes[i]["t"] < 0.05:
            j += 1
        low = min(notes[i:j + 1], key=lambda n: n["pitch"])
        p = low["pitch"]
        while p > hi:
            p -= 12
        while p < lo:
            p += 12
        out.append({**low, "pitch": p})
        i = j + 1
    # monophonic: truncate overlaps
    for a, b in zip(out, out[1:]):
        if a["t"] + a["dur"] > b["t"]:
            a["dur"] = round(max(0.03, b["t"] - a["t"]), 4)
    return out


def transcribe_part(part: str, stem_path, mode: str = "normal") -> dict:
    y, sr = read_audio(stem_path, mono=True)
    ons = onsets(y, sr)
    if part == "bass" and mode == "normal":
        notes = bass_notes(stem_path, ons)
        hint = "mono"
    elif part == "bass":  # low roots of guitar/keys
        notes = low_roots(poly_notes(stem_path, fmin=40.0, fmax=1000.0))
        hint = "mono"
    elif part == "keys":
        notes = poly_notes(stem_path, fmin=50.0, fmax=4200.0)
        if mode == "upper":
            notes = [n for n in notes if n["pitch"] >= 55]
        hint = "poly"
    else:
        notes = poly_notes(stem_path, fmin=70.0, fmax=2100.0)
        hint = "poly"
    return {"notes": notes, "onsets": ons, "polyphony_hint": hint}
