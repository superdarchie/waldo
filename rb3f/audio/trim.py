"""Lead-in / lead-out handling for `rb3f beats` (source = audio/decoded.wav, unpadded).

Policy (user requirement, see docs/AUDIO_NOTES.md §Lead-in):
1. Dead air (digital silence / near-silent noise floor, < -50 dBFS and > 40 dB under the song's
   loud level) at the head and tail is ALWAYS trimmed (0.25 s pre-roll / 0.5 s post-roll kept).
2. Any other lead-in / lead-out is KEPT by default, but detected and classified
   (crowd | speech | effects | ambience | music | unknown) and reported in beatgrid.json
   ("lead_in" / "lead_out") and the stage notes.
3. A non-silent lead-in is cut only on request: `--trim-head auto` (to 1 s before the first musical
   event, 0.5 s fade-in) or `--trim-head SECONDS`; same for the tail (`--trim-tail`, 1.5 s after the
   last musical event, 1 s fade-out). `--keep-intro` / `--keep-outro` are the explicit defaults.

First musical event = earliest of
  * the first confident beat run (>= 8 beat_this beats with p > 0.6 and steady spacing),
  * the first sustained (>= 1.5 s) *tonal* activity in a pitched instrument stem (bass, guitar,
    piano, other; spectral flatness < 0.2 so applause / noise in those stems does not count),
  * the first *sung* vocal (pYIN-voiced frames held within +-0.5 semitone for >= 0.25 s; speech,
    with short gliding syllables, does not count),
  * drums-stem activity only when a confident beat run confirms it.
Last musical event is the mirror image.
"""
from __future__ import annotations

import numpy as np

from rb3f.audio import frame_rms_db, read_audio

DEAD_DB = -50.0
LONG_LEADIN = 4.0
HOP_S = 0.05


def dead_air_bounds(x: np.ndarray, sr: int) -> tuple[float, float, float]:
    t, db = frame_rms_db(x, sr, hop_s=0.02, win_s=0.04)
    loud = np.percentile(db, 95)
    thr = min(DEAD_DB, loud - 40.0)
    on = np.where(db > thr)[0]
    if len(on) == 0:
        return 0.0, len(x) / sr, thr
    s0 = max(0.0, t[on[0]] - 0.02 - 0.25)
    e0 = min(len(x) / sr, t[on[-1]] + 0.02 + 0.5)
    return float(s0), float(e0), float(thr)


def _runs(mask: np.ndarray, min_len: int, max_gap: int = 6):
    """(start, end) frame index pairs of True runs, closing gaps <= max_gap, keeping runs >= min_len."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j, gap = i, 0
            k = i
            while k + 1 < n:
                k += 1
                if mask[k]:
                    j, gap = k, 0
                else:
                    gap += 1
                    if gap > max_gap:
                        break
            if j - i + 1 >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def beat_runs(b: np.ndarray, bp_at: np.ndarray, min_beats: int = 8):
    """[(t_first, t_last)] of confident steady beat runs."""
    runs, i = [], 0
    while i < len(b):
        if bp_at[i] <= 0.6:
            i += 1
            continue
        j = i
        while j + 1 < len(b) and bp_at[j + 1] > 0.6:
            ibi = np.diff(b[i:j + 2])
            if len(ibi) >= 3 and abs(ibi[-1] / np.median(ibi) - 1) > 0.12:
                break
            j += 1
        if j - i + 1 >= min_beats:
            runs.append((float(b[i]), float(b[j])))
        i = j + 1
    return runs


def tonal_activity(y: np.ndarray, sr: int, mix_db_fn):
    """Frame mask (HOP_S) of active + tonal frames of a pitched stem."""
    import librosa

    y = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
    hop = int(22050 * HOP_S)
    flat = librosa.feature.spectral_flatness(y=y, n_fft=2048, hop_length=hop)[0]
    t, db = frame_rms_db(y, 22050, hop_s=HOP_S, win_s=0.1)
    n = min(len(flat), len(db))
    mdb = mix_db_fn(t[:n])
    active = (db[:n] > -45) & (db[:n] > mdb - 20)
    return t[:n], active & (flat[:n] < 0.2), active, flat[:n]


def sung_mask(y: np.ndarray, sr: int, t0: float, t1: float):
    """Times (HOP_S frames) where the vocal stem holds a steady pitch >= 0.25 s (singing, not speech)."""
    import librosa

    a, b = int(max(0, t0) * sr), int(min(len(y) / sr, t1) * sr)
    seg = y[a:b]
    if len(seg) < sr:
        return np.array([]), np.array([], bool), np.array([], bool)
    seg = librosa.resample(seg, orig_sr=sr, target_sr=11025)
    hop = 256
    f0, voiced, _ = librosa.pyin(seg, fmin=70, fmax=1000, sr=11025, frame_length=1024, hop_length=hop)
    tt = t0 + librosa.frames_to_time(np.arange(len(f0)), sr=11025, hop_length=hop)
    midi = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    sung = np.zeros(len(midi), bool)
    i = 0
    need = int(round(0.25 * 11025 / hop))
    while i < len(midi):
        if np.isnan(midi[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(midi) and not np.isnan(midi[j + 1]) and abs(midi[j + 1] - midi[i:j + 1].mean()) < 0.5:
            j += 1
        if j - i + 1 >= need:
            sung[i:j + 1] = True
        i = j + 1
    return tt, sung, voiced.astype(bool)


def detect_edges(x: np.ndarray, sr: int, stems: dict, b: np.ndarray, bp_at: np.ndarray) -> dict:
    """Return dead-air bounds, first/last musical event and lead-in/out classification (source time)."""
    import librosa

    mono = x.mean(1) if x.ndim == 2 else x
    s0, e0, thr = dead_air_bounds(mono, sr)
    mt, mdb = frame_rms_db(mono, sr, hop_s=HOP_S, win_s=0.1)
    mix_db_fn = lambda tt: np.interp(tt, mt, mdb)
    cands_first, cands_last, ev = [], [], {}
    src_first, src_last = [], []
    runs = beat_runs(b, bp_at)
    if runs:
        cands_first.append(runs[0][0])
        cands_last.append(runs[-1][1])
        src_first.append("beats")
        src_last.append("beats")
        ev["beats"] = [round(runs[0][0], 2), round(runs[-1][1], 2)]
    need = int(1.5 / HOP_S)
    for name in ("bass", "guitar", "piano", "other"):
        if name not in stems:
            continue
        t, tonal, _, _ = tonal_activity(stems[name], sr, mix_db_fn)
        r = _runs(tonal, need)
        if r:
            cands_first.append(float(t[r[0][0]]))
            cands_last.append(float(t[r[-1][1]]))
            src_first.append(name)
            src_last.append(name)
            ev[name] = [round(float(t[r[0][0]]), 2), round(float(t[r[-1][1]]), 2)]
    if "drums" in stems and runs:
        t, db = frame_rms_db(stems["drums"], sr, hop_s=HOP_S, win_s=0.1)
        act = (db > -45) & (db > mix_db_fn(t) - 20)
        for a, z in _runs(act, need):
            ta, tz = float(t[a]), float(t[z])
            if any(r0 - 2 <= ta <= r1 for r0, r1 in runs):
                cands_first.append(max(ta, runs[0][0] - 2.0))
                src_first.append("drums")
                ev["drums"] = round(ta, 2)
                break
    dur = len(mono) / sr
    voc = stems.get("vocals")
    # sung vocals: only search the edges (pyin is slow); 90 s at each end is plenty
    if voc is not None:
        for lo, hi, first in ((s0, min(dur, s0 + 90), True), (max(0, e0 - 90), e0, False)):
            tt, sung, _ = sung_mask(voc, sr, lo, hi)
            if len(tt):
                r = _runs(sung, int(0.6 / (256 / 11025)), max_gap=8)
                if r:
                    (cands_first if first else cands_last).append(float(tt[r[0][0]] if first else tt[r[-1][1]]))
                    (src_first if first else src_last).append("sung")
                    ev["sung_first" if first else "sung_last"] = round(float(tt[r[0][0]] if first else tt[r[-1][1]]), 2)
    if not cands_first:
        # no stems / nothing confident: first loud frame of the mix (conservative = no lead-in)
        cands_first, cands_last = [s0], [e0]
    # a single source only counts when corroborated (another source within 6 s, or it is the
    # confident beat run): a tonal sound effect in `other` (clock chimes) or a stray steady pitch
    # in the vocal stem is not "music" on its own
    def corroborated(ts, srcs, sign):
        ok = []
        for t, s in zip(ts, srcs):
            if s == "beats" or any(s2 != s and 0 <= sign * (t2 - t) <= 6.0 for t2, s2 in zip(ts, srcs)):
                ok.append(t)
        return ok

    cf = corroborated(cands_first, src_first or ["mix"] * len(cands_first), 1) or cands_first
    cl = corroborated(cands_last, src_last or ["mix"] * len(cands_last), -1) or cands_last
    first_music = max(s0, min(cf))
    last_music = min(e0, max(cl))
    lead_in = classify(mono, sr, stems, s0, first_music, mix_db_fn)
    lead_out = classify(mono, sr, stems, last_music, e0, mix_db_fn)
    return {"dead_air_head_end": round(s0, 3), "dead_air_tail_start": round(e0, 3), "dead_air_db": round(thr, 1),
            "first_music": round(first_music, 3), "last_music": round(last_music, 3), "evidence": ev,
            "lead_in": {"seconds": round(first_music - s0, 3), **lead_in},
            "lead_out": {"seconds": round(e0 - last_music, 3), **lead_out}}


def classify(mono, sr, stems, a: float, z: float, mix_db_fn) -> dict:
    """Heuristic class of a non-musical edge region [a, z] (source seconds)."""
    import librosa

    if z - a < 1.0:
        return {"kind": "none"}
    seg = mono[int(a * sr):int(z * sr)]
    y = librosa.resample(seg, orig_sr=sr, target_sr=22050)
    hop = int(22050 * HOP_S)
    flat = librosa.feature.spectral_flatness(y=y, hop_length=hop)[0]
    t, db = frame_rms_db(y, 22050, hop_s=HOP_S, win_s=0.1)
    loud_ref = float(np.percentile(mix_db_fn(np.linspace(0, len(mono) / sr, 2000)), 95))
    level = float(np.median(db)) - loud_ref
    onset = librosa.onset.onset_strength(y=y, sr=22050, hop_length=hop)
    peaks = librosa.util.peak_pick(onset, pre_max=2, post_max=2, pre_avg=5, post_avg=5, delta=0.3, wait=2)
    onset_rate = len(peaks) / max(1e-3, z - a)
    f = {"level_db_vs_song": round(level, 1), "flatness_median": round(float(np.median(flat)), 3),
         "onset_rate_per_s": round(onset_rate, 2)}
    voc_ratio, speechy = 0.0, 0.0
    voc = stems.get("vocals")
    if voc is not None:
        vt, vdb = frame_rms_db(voc[int(a * sr):int(z * sr)], sr, hop_s=HOP_S, win_s=0.1)
        vact = vdb > max(-45, float(np.median(db)) - 12)
        voc_ratio = float(np.mean(vact)) if len(vact) else 0.0
        if voc_ratio > 0.15:
            tt, sung, voiced = sung_mask(voc, sr, a, z)
            if len(tt):
                speechy = float(np.mean(voiced & ~sung)) / max(1e-3, float(np.mean(voiced))) if voiced.any() else 0.0
        f.update({"vocal_active_ratio": round(voc_ratio, 2), "voiced_unsteady_share": round(speechy, 2)})
    if voc_ratio > 0.3 and speechy > 0.6:
        kind = "speech"
    elif f["flatness_median"] > 0.15 and onset_rate > 3.0 and level > -30:
        kind = "crowd"             # dense broadband transients: applause / cheering
    elif level < -30 and onset_rate < 2.0:
        kind = "ambience"
    elif level > -45:
        kind = "effects"
    else:
        kind = "unknown"
    return {"kind": kind, "features": f}


def plan(edges: dict, dur: float, trim_head=None, trim_tail=None) -> dict:
    """Cut points in source seconds. trim_* = None (keep, default) | 'auto' | float seconds."""
    head, tail_end = edges["dead_air_head_end"], edges["dead_air_tail_start"]
    head_fade = tail_fade = 0.0
    reason = ["dead air trimmed" if head > 0.05 or dur - tail_end > 0.05 else "no dead air"]
    li, lo = edges["lead_in"], edges["lead_out"]
    li["kept"] = lo["kept"] = True
    if trim_head == "auto":
        if li["seconds"] > 1.5 and li["kind"] not in ("music", "none"):
            head = max(head, edges["first_music"] - 1.0)
            head_fade = 0.5
            li["kept"] = False
            reason.append(f"lead-in ({li['kind']}) cut to 1 s before first music (--trim-head auto)")
    elif trim_head is not None:
        head = float(trim_head)
        head_fade = 0.5 if head > 0 else 0.0
        li["kept"] = head <= edges["dead_air_head_end"] + 0.05 or li["seconds"] < 0.5 and head < edges["first_music"]
        if head > edges["first_music"]:
            reason.append("WARNING: forced head cut is after the first musical event")
        reason.append(f"head forced to {head:.2f} s (--trim-head)")
    if trim_tail == "auto":
        if lo["seconds"] > 2.5 and lo["kind"] not in ("music", "none"):
            tail_end = min(tail_end, edges["last_music"] + 1.5)
            tail_fade = 1.0
            lo["kept"] = False
            reason.append(f"lead-out ({lo['kind']}) cut 1.5 s after last music (--trim-tail auto)")
    elif trim_tail is not None:
        tail_end = dur - float(trim_tail)
        tail_fade = 1.0 if float(trim_tail) > 0 else 0.0
        reason.append(f"tail forced to {float(trim_tail):.2f} s (--trim-tail)")
    head = min(max(0.0, head), dur - 1.0)
    tail_end = max(head + 1.0, min(dur, tail_end))
    return {"head_seconds": round(head, 4), "tail_seconds": round(dur - tail_end, 4),
            "head_fade": head_fade, "tail_fade": tail_fade, "reason": "; ".join(reason)}


def apply(x: np.ndarray, sr: int, tr: dict) -> np.ndarray:
    a = int(round(tr["head_seconds"] * sr))
    z = len(x) - int(round(tr["tail_seconds"] * sr))
    y = np.array(x[a:z], dtype=np.float32, copy=True)
    for fade, at_head in ((tr["head_fade"], True), (tr["tail_fade"], False)):
        n = min(len(y), int(fade * sr))
        if n > 0:
            ramp = np.linspace(0, 1, n, dtype=np.float32) if at_head else np.linspace(1, 0, n, dtype=np.float32)
            if at_head:
                y[:n] *= ramp[:, None] if y.ndim == 2 else ramp
            else:
                y[-n:] *= ramp[:, None] if y.ndim == 2 else ramp
    # 5 ms safety fades so a dead-air cut never clicks
    n = int(0.005 * sr)
    if len(y) > 2 * n:
        r = np.linspace(0, 1, n, dtype=np.float32)
        y[:n] *= r[:, None] if y.ndim == 2 else r
        y[-n:] *= r[::-1, None] if y.ndim == 2 else r[::-1]
    return y


def load_stems(raw_dir) -> dict:
    out = {}
    for name in ("bass", "guitar", "piano", "other", "drums", "vocals"):
        f = raw_dir / f"{name}.wav"
        if f.exists():
            out[name] = read_audio(f, mono=True)[0]
    return out
