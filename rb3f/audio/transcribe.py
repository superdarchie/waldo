"""Pitched transcription for notes_<part>.json (guitar, bass, keys).

* polyphonic (guitar, keys): basic-pitch 0.4.0, ONNX model (CPU onnxruntime), on the routed stem
* monophonic (bass): pYIN f0 on the bass stem (11.025 kHz, 11.6 ms hop) + onset-aware segmentation
* onsets: librosa spectral-flux onset envelope of the routed stem, strength normalised 0-1 per song;
  each onset is timed at the *start of its rise* (30 % of the way from the preceding minimum to the
  flux peak), not at the peak: peaks run 17-28 ms behind hand-placed attacks on guitar, bass and
  piano stems (measured on the arranged evil_woman / uprising parts), the rise point 6-16 ms
* silence gate: notes whose attack sits where the stem is silent (`stem_level` more than
  SILENT_REL_DB below the stem's own loud level, p95 of its frames) are dropped - basic-pitch reads
  noise / bleed on a silent stem as notes (uprising guitar: ~230 gems on digital silence)
Raw (not quantised) - the charter snaps to the beat grid.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from rb3f.audio import frame_rms_db, read_audio

ONSET_SR = 22050
ONSET_HOP = 256
ONSET_RISE = 0.3           # onset time = where the flux rise reaches 30 % of its height

# stem level (silence gate). The thresholds are relative to the stem's own loud level so that
# quiet-but-real playing survives: arranged gems on evil_woman / uprising sit at most 34 dB below
# the stem's p95 frame level, noise gems on silent stems 60-80 dB below.
LEVEL_HOP = 0.01
LEVEL_WIN_HOPS = 5          # 50 ms RMS window
SILENT_REL_DB = 45.0        # below ref - 45 dB: the stem is silent
SILENT_ABS_DB = -75.0       # ... and never louder than this counts as silence either
QUIET_REL_DB = 30.0         # below ref - 30 dB a note needs attack (onset) evidence
_LEVEL_CACHE: dict = {}


def level_envelope(y: np.ndarray, sr: int, hop_s: float = LEVEL_HOP, win_hops: int = LEVEL_WIN_HOPS):
    """(times, dBFS) RMS on a 10 ms hop with a centred 50 ms window (mono or stereo input)."""
    y = np.asarray(y)
    if y.ndim == 2:
        y = y.mean(axis=1)
    h = max(1, int(round(sr * hop_s)))
    n = len(y) // h
    if n == 0:
        return np.array([0.0]), np.array([-120.0])
    blk = y[:n * h].astype(np.float32).reshape(n, h)
    e = (blk.astype(np.float64) ** 2).mean(axis=1)
    if win_hops > 1:
        k = np.ones(win_hops) / win_hops
        e = np.convolve(e, k, mode="same")
    t = (np.arange(n) + 0.5) * h / sr
    return t, 10 * np.log10(np.maximum(e, 1e-12))


def stem_level(path) -> tuple[np.ndarray, np.ndarray]:
    """Level envelope of an audio file (cached per path and modification time)."""
    import soundfile as sf

    p = Path(path)
    key = (str(p.resolve()), p.stat().st_mtime)
    if key not in _LEVEL_CACHE:
        if len(_LEVEL_CACHE) > 16:
            _LEVEL_CACHE.clear()
        x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        _LEVEL_CACHE[key] = level_envelope(x.mean(axis=1), sr)
    return _LEVEL_CACHE[key]


def level_reference(db: np.ndarray, floor: float = -80.0) -> float:
    """The stem's loud level: p95 of its frames above `floor` dBFS (-120 for a silent stem)."""
    live = np.asarray(db)[np.asarray(db) > floor]
    return float(np.percentile(live, 95)) if len(live) >= 20 else -120.0


def level_at(t: np.ndarray, db: np.ndarray, times, pre: float = 0.03, post: float = 0.15) -> np.ndarray:
    """Attack level at each time: the loudest frame in [time - pre, time + post]."""
    times = np.asarray(list(times), dtype=float)
    out = np.full(len(times), -120.0)
    if len(t) == 0:
        return out
    a = np.searchsorted(t, times - pre)
    b = np.searchsorted(t, times + post)
    for k, (i, j) in enumerate(zip(a, b)):
        if i < len(db):
            out[k] = float(db[i:max(j, i + 1)].max())
    return out


def silence_threshold(ref: float) -> float:
    return max(ref - SILENT_REL_DB, SILENT_ABS_DB)


def silent_spans(t: np.ndarray, db: np.ndarray, ref: float | None = None, min_len: float = 1.0) -> list:
    """[[t0, t1]] stretches of at least `min_len` seconds where the stem is silent."""
    if ref is None:
        ref = level_reference(db)
    thr = silence_threshold(ref)
    out, on = [], None
    for ti, d in zip(t, db):
        if d < thr and on is None:
            on = ti
        elif d >= thr and on is not None:
            if ti - on >= min_len:
                out.append([round(float(on), 3), round(float(ti), 3)])
            on = None
    if on is not None and t[-1] - on >= min_len:
        out.append([round(float(on), 3), round(float(t[-1]), 3)])
    return out


def gate_notes(notes: list[dict], t: np.ndarray, db: np.ndarray) -> tuple[list[dict], int]:
    """Drop notes whose attack sits on a silent stretch of the stem; returns (kept, n_dropped)."""
    if not notes:
        return notes, 0
    ref = level_reference(db)
    lv = level_at(t, db, [float(n["t"]) for n in notes])
    thr = silence_threshold(ref)
    kept = [n for n, l in zip(notes, lv) if l >= thr]
    return kept, len(notes) - len(kept)


def _attack_frames(envn: np.ndarray, pk: np.ndarray, rise: float = ONSET_RISE, look: int = 8) -> np.ndarray:
    """Fractional frame where each flux peak's rise reaches `rise` of its height (the attack),
    searching back at most `look` frames to the preceding minimum."""
    out = []
    for p in np.asarray(pk, dtype=int):
        j = p
        while j > 0 and p - j < look and envn[j - 1] <= envn[j]:
            j -= 1
        lo = float(envn[j])
        thr = lo + rise * (float(envn[p]) - lo)
        k = p
        while k > j and envn[k - 1] >= thr:
            k -= 1
        if k > j and envn[k] > envn[k - 1]:
            f = (thr - float(envn[k - 1])) / (float(envn[k]) - float(envn[k - 1]))
            out.append(k - 1 + min(1.0, max(0.0, f)))
        else:
            out.append(float(k))
    return np.array(out, dtype=float)


def onsets(y: np.ndarray, sr: int, active_db: float = -50.0, delta: float = 0.07) -> list[dict]:
    """Onset times (attack start, see module doc) + strength (0-1, relative to this stem's
    99.5th-percentile flux)."""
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
    t = _attack_frames(envn, pk) * ONSET_HOP / ONSET_SR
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
    lt, ldb = level_envelope(y, sr)
    notes, gated = gate_notes(notes, lt, ldb)
    return {"notes": notes, "onsets": ons, "polyphony_hint": hint, "silence_gated": gated,
            "level_ref_db": round(level_reference(ldb), 1)}
