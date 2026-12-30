"""`rb3f beats`: beat/downbeat tracking (beat_this final0, no DBN) -> padded beatgrid.json.

Steps: model logits -> minimal peak picking -> clean-up (drop doubled beats, fill gaps) ->
felt-pulse choice (prefer 70-180 BPM, alternatives recorded) -> bar assignment from downbeats
(dominant meter, irregular bars kept and flagged) -> padding so that bar 1 beat 1 is t = 0 and
the first real downbeat is a bar line at bar >= 3 and t >= 3.0 s -> synthetic beats forwards past
the end -> padded audio/mix.wav (+ padded stems if separation already ran).
"""
from __future__ import annotations

import numpy as np

from rb3f import config
from rb3f.audio import SR, Paths, frame_rms_db, free_gpu, read_audio, require, stage, write_wav

FPS = 50
MIN_LEAD = 3.0
TAIL = 4.0


# ----------------------------------------------------------------------------- model
def run_beat_this(x: np.ndarray, sr: int, checkpoint: str = "final0"):
    import torch
    from beat_this.inference import Audio2Frames
    from beat_this.model.postprocessor import Postprocessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a2f = Audio2Frames(checkpoint_path=checkpoint, device=dev, float16=False)
    bl, dl = a2f(x, sr)
    beats, downs = Postprocessor(type="minimal", fps=FPS)(bl, dl)
    bp = torch.sigmoid(bl).cpu().numpy()
    dp = torch.sigmoid(dl).cpu().numpy()
    del a2f
    free_gpu()
    return np.asarray(beats, float), np.asarray(downs, float), bp, dp


def _prob_at(prob: np.ndarray, t, win: int = 2):
    t = np.atleast_1d(t)
    idx = np.clip(np.round(np.asarray(t) * FPS).astype(int), 0, len(prob) - 1)
    out = np.empty(len(idx))
    for k, i in enumerate(idx):
        out[k] = prob[max(0, i - win):i + win + 1].max()
    return out


def _local_ibi(b: np.ndarray, k: int = 8) -> np.ndarray:
    ibi = np.diff(b)
    out = np.empty(len(ibi))
    for i in range(len(ibi)):
        out[i] = np.median(ibi[max(0, i - k):i + k + 1])
    return out


# ----------------------------------------------------------------------------- clean-up
def drop_close(b: np.ndarray, bp: np.ndarray, inferred: np.ndarray | None = None, frac: float = 0.6):
    """Remove beats closer than `frac` x the local beat interval.

    Of each too-close pair the beat whose removal leaves the more regular grid goes (the new interval
    closest to the local interval, |log(new / local)|), so an 8th-note pair inside a run of quarter
    beats does not turn into a 1.5-beat interval ("half-beat phase slip"). Only when both choices are
    about equally regular (within 0.1) does activation decide, and an inferred (generated) beat is
    dropped before a tracked one. Returns (beats, inferred, n_dropped)."""
    b = np.asarray(b, float).copy()
    inf = np.zeros(len(b), bool) if inferred is None else np.asarray(inferred, bool).copy()
    n0 = len(b)
    while len(b) > 8:
        loc = _local_ibi(b)
        bad = np.where(np.diff(b) < frac * loc)[0]
        if not len(bad):
            break
        i = bad[0]
        L = loc[i]

        def irregularity(j):
            if j <= 0 or j >= len(b) - 1:
                return 0.35          # an edge beat: no interval to judge, mildly prefer keeping it
            return abs(np.log((b[j + 1] - b[j - 1]) / L))

        ca, cb = irregularity(i), irregularity(i + 1)
        if abs(ca - cb) >= 0.1:
            drop = i if ca < cb else i + 1
        elif inf[i] != inf[i + 1]:
            drop = i if inf[i] else i + 1
        else:
            pa, pb = _prob_at(bp, [b[i], b[i + 1]])
            drop = i if pa < pb else i + 1
        b = np.delete(b, drop)
        inf = np.delete(inf, drop)
    return b, inf, n0 - len(b)


def clean_beats(b: np.ndarray, bp: np.ndarray, low: list) -> tuple[np.ndarray, np.ndarray]:
    """Drop spurious extra beats, fill dropouts by interpolation. Returns beats + inferred mask."""
    b = np.sort(np.asarray(b, float))
    if len(b) < 8:
        return b, np.zeros(len(b), bool)
    # 1. too-close beats: drop the one whose removal keeps the grid regular
    b, _, _ = drop_close(b, bp)
    # 2. gaps: fill with evenly spaced inferred beats
    return fill_gaps(b, np.zeros(len(b), bool), low)


def fill_gaps(b: np.ndarray, inferred: np.ndarray, low: list, k: int = 8):
    """Fill intervals longer than 1.6 x the local interval with evenly spaced inferred beats."""
    loc = _local_ibi(b, k)
    ibi = np.diff(b)
    out, inf = [b[0]], [bool(inferred[0])]
    for i in range(len(ibi)):
        n = int(round(ibi[i] / loc[i]))
        if ibi[i] > 1.6 * loc[i] and n >= 2:
            for j in range(1, n):
                out.append(b[i] + ibi[i] * j / n)
                inf.append(True)
            low.append([round(b[i], 3), round(b[i + 1], 3), f"beat gap filled ({n - 1} inferred beats)"])
        out.append(b[i + 1])
        inf.append(bool(inferred[i + 1]))
    return np.array(out), np.array(inf)


METRIC_RATIOS = ((0.25, "beats at 4x the song pulse"), (1 / 3, "beats at 3x the song pulse"),
                 (0.5, "beats at 2x the song pulse"), (2 / 3, "beats at 3/2 of the song pulse"),
                 (1.5, "beats at 2/3 of the song pulse"), (2.0, "beats at half the song pulse"),
                 (3.0, "beats at a third of the song pulse"))


def fix_metric_level(b, inferred, d, onset_env, low, env_fps=100):
    """Re-grid spans whose local beat rate is a simple multiple (4, 3, 2, 3/2, 2/3, 1/2, 1/3) of the pulse.

    Typical failure on musical-theatre intros (polyrhythmic log drums, rubato piano): the tracker
    locks to a dotted/triplet/double level for 10-30 s. Such a span (plus any unstable beats between
    it and the nearest stable stretch) is replaced by the song-pulse grid extrapolated from the
    nearest stable stretch (>= 8 beats within 7% of the song pulse), each beat snapped to a clearly
    stronger mix onset within +-50 ms. Downbeats inside the span are dropped (bars are then counted
    from the stable side). Every correction is listed in confidence.low_spans."""
    if len(b) < 24:
        return b, inferred, d
    G = float(np.median(np.diff(b)))
    loc = _local_ibi(b, 6)
    n = len(loc)
    stable = np.abs(np.log(loc / G)) < 0.07
    match = np.full(n, -1)
    for k, (ratio, _) in enumerate(METRIC_RATIOS):
        # half/third-rate spans are subdivided (they follow the tracker's own tempo), so they may
        # also sit in a section whose tempo differs from the song median by up to ~20 % (the windows
        # still do not overlap: 3/2 covers 1.40-1.61 x G, 2 covers 1.64-2.44, 3 covers 2.46-3.66)
        tol = 0.2 if ratio >= 2.0 else 0.07
        match[np.abs(np.log(loc / (ratio * G))) < tol] = k
    runs, i = [], 0
    while i < n:
        if match[i] >= 0:
            j = i
            while j + 1 < n and (match[j + 1] >= 0 or (not stable[j + 1] and j + 2 < n and match[j + 2] >= 0)):
                j += 1
            if j - i + 1 >= 8:
                ks = match[i:j + 1]
                runs.append((i, j, int(np.bincount(ks[ks >= 0]).argmax())))
            i = j + 1
        else:
            i += 1
    if not runs:
        return b, inferred, d
    # stable stretches: >= 8 consecutive stable intervals
    stretches, i = [], 0
    while i < n:
        if stable[i]:
            j = i
            while j + 1 < n and stable[j + 1]:
                j += 1
            if j - i + 1 >= 8:
                stretches.append((i, j))
            i = j + 1
        else:
            i += 1

    def snap(t):
        i0 = int(round((t - 0.05) * env_fps))
        i1 = int(round((t + 0.05) * env_fps)) + 1
        if i0 < 0 or i1 > len(onset_env) or i1 <= i0:
            return t
        seg = onset_env[i0:i1]
        k = int(np.argmax(seg))
        mid = int(round(t * env_fps)) - i0
        if 0 <= mid < len(seg) and seg[k] > 1.3 * seg[mid]:
            return (i0 + k) / env_fps
        return t

    keep = np.ones(len(b), bool)
    new_b, drop_d = [], []
    for i0, i1, k in runs:
        why = METRIC_RATIOS[k][1]
        ratio = METRIC_RATIOS[k][0]
        if ratio >= 2.0:
            # tracker at half / a third of the pulse: its beats are real pulse beats, so keep them and
            # subdivide each interval evenly (follows the tracker's tempo instead of extrapolating one;
            # the tracker's downbeats stay valid, so the span is not frozen for the bar logic)
            seg = b[i0:i1 + 2]
            iv = np.diff(seg)
            tp = float(np.median(iv)) / ratio
            for a0, a1 in zip(seg[:-1], seg[1:]):
                m = max(1, int(round((a1 - a0) / tp)))
                new_b += [float(a0 + (a1 - a0) * q / m) for q in range(1, m)]
            low.append([round(float(seg[0]), 3), round(float(seg[-1]), 3),
                        f"metrical level corrected ({why}; tracker beats subdivided x{int(round(ratio))}, "
                        f"{60 / tp:.1f} BPM)"])
            continue
        after = [s for s in stretches if s[0] > i1]
        before = [s for s in stretches if s[1] < i0]
        model = b[i0:i1 + 2]
        # tracker beats denser than the pulse (2x/3x/4x) are everywhere: only lock when very close
        # (2x/3x/4x spans: plain extrapolation + onset snapping, which scored better on Mess)
        tol = 0.2 if METRIC_RATIOS[k][0] >= 0.6 else 0.0

        def track(anchor, direction, T, limit):
            """Walk from the stable side at the song pulse; lock onto the tracker's own beats when
            one falls on a predicted pulse position (they are every 2nd/3rd pulse), so tempo drift
            in the span is followed instead of extrapolated."""
            out, prev, Tl = [], anchor, T
            while (prev + direction * Tl > limit) if direction < 0 else (prev + direction * Tl < limit):
                pred = prev + direction * Tl
                j = int(np.argmin(np.abs(model - pred))) if len(model) else -1
                if tol > 0 and j >= 0 and abs(model[j] - pred) < tol * Tl:
                    t = float(model[j])
                    Tl = float(np.clip(0.7 * Tl + 0.3 * abs(t - prev), 0.85 * T, 1.15 * T))
                else:
                    t = snap(pred)
                out.append(t)
                prev = t
            return out

        if after:
            s0, s1 = after[0]
            T = float(np.median(np.diff(b[s0:min(s1 + 2, s0 + 17)])))
            lo, anchor = b[i0], b[s0]
            gen = track(anchor, -1, T, lo - 0.5 * T)[::-1]
            keep[i0:s0] = False
            span = (lo, anchor)
        elif before:
            s0, s1 = before[-1]
            T = float(np.median(np.diff(b[max(s0, s1 - 15):s1 + 2])))
            anchor, hi = b[s1 + 1], b[i1 + 1]
            gen = track(anchor, 1, T, hi + 0.5 * T)
            keep[s1 + 2:i1 + 2] = False
            span = (anchor, hi)
        else:
            continue
        new_b += gen
        drop_d.append((span[0] - 0.05, span[1] - 0.05))
        low.append([round(span[0], 3), round(span[1], 3),
                    f"metrical level corrected ({why}; re-gridded at {60 / T:.1f} BPM from the nearest stable beats)"])
    b2 = np.concatenate([b[keep], new_b])
    inf2 = np.concatenate([inferred[keep], np.ones(len(new_b), bool)]).astype(bool)
    o = np.argsort(b2)
    b2, inf2 = b2[o], inf2[o]
    ok = np.concatenate([[True], np.diff(b2) > 0.4 * G])
    b2, inf2 = b2[ok], inf2[ok]
    # where a re-gridded span meets the kept beats, the generated grid and the tracker's beats can
    # leave a beat only part of an interval away (an extra beat shifts every later bar line by one):
    # remove such junction beats the same way clean_beats removes doubled beats
    if drop_d:
        before = b2.copy()
        b2, inf2, nd = drop_close(b2, np.ones(1), inf2)
        if nd:
            gone = np.setdiff1d(np.round(before, 6), np.round(b2, 6))
            for x in gone:
                low.append([round(float(x) - G, 3), round(float(x) + G, 3),
                            "extra beat at the edge of a re-gridded span removed"])
    # short stretches the tracker followed at the other level (too short to be a run) now stand out
    # as gaps against the corrected neighbours: fill them as clean_beats does
    b2, inf2 = fill_gaps(b2, inf2, low)
    d2 = np.array([x for x in d if not any(a <= x <= z for a, z in drop_d)])
    return b2, inf2, d2


SLIP_LO, SLIP_HI = 1.3, 1.7        # an interval of ~1.5 local beats = the tracker moved by half a beat
SLIP_MAX_BEATS = 48                 # stretches shorter than this (12 bars) may be re-phased to their neighbours


PHASE_KEEP_RATIO = 1.25             # pitched onsets this much stronger on the beats than between: keep


def _onset_ratio(env: np.ndarray, beats_t: np.ndarray, fps: int = 100, w: int = 3) -> float:
    """Mean onset strength at the beats / at the midpoints between them (>1: onsets on the beats)."""
    def at(ts):
        i = np.round(np.asarray(ts) * fps).astype(int)
        return np.array([env[max(0, k - w):k + w + 1].max() if 0 <= k < len(env) else 0.0 for k in i])
    if len(beats_t) < 2:
        return 1.0
    mids = (beats_t[:-1] + beats_t[1:]) / 2
    return float(at(beats_t).mean() / max(1e-6, at(mids).mean()))


def pitched_onset_envelope(stems: dict, sr: int, head_seconds: float = 0.0) -> np.ndarray | None:
    """Onset envelope (100 fps, trimmed time) of the summed pitched stems (bass, guitar, piano, other)."""
    import librosa

    a = int(round(head_seconds * sr))
    env = None
    for name in ("bass", "guitar", "piano", "other"):
        x = stems.get(name)
        if x is None or len(x) <= a + sr:
            continue
        e = librosa.onset.onset_strength(y=np.asarray(x[a:], np.float32), sr=sr, hop_length=sr // 100)
        env = e if env is None else env[:min(len(env), len(e))] + e[:min(len(env), len(e))]
    if env is None:
        return None
    return env / (np.percentile(env, 99) + 1e-9)


def repair_phase_slips(b: np.ndarray, inferred: np.ndarray, low: list, cand: np.ndarray | None = None,
                       phase_env: np.ndarray | None = None, env_fps: int = 100):
    """Undo half-beat phase slips of the tracker.

    In 8th-note passages (piano intros, ticking percussion, quiet verses) the tracker sometimes slides
    from the beat to the off-beat and back. In the beat list that shows as a single interval of ~1.5
    local beats; every slip costs half a beat, so the bar logic later absorbs pairs of them as odd
    bars. Stretches between slips are re-phased onto their neighbours, shortest first, when
      * the stretch is shorter than SLIP_MAX_BEATS, and
      * it is interior and the neighbours on both sides are in phase with each other (the time
        between them is a whole number of beats, +-0.2, at a common tempo within 6 %), or it is the
        first/last stretch and its neighbour is at least twice as long.
    New beats are spaced evenly between the neighbours (or extrapolated at the neighbour's tempo at
    the song edges) and snapped to a tracked candidate beat within 12 % of a beat when there is one.
    With `phase_env` (onsets of the separated pitched stems), a stretch whose pitched onsets fall on
    its current beats (ratio >= PHASE_KEEP_RATIO vs the midpoints) is not moved.
    A slip between two long stretches is reported and gets an optional beat in its middle (see
    assign_bars). Returns (beats, inferred, optional)."""
    b = np.asarray(b, float)
    inferred = np.asarray(inferred, bool)
    if len(b) < 16:
        return b, inferred, np.zeros(len(b), bool)
    cand = np.sort(np.asarray(cand if cand is not None else b, float))

    def snap(t, T):
        if len(cand):
            j = int(np.argmin(np.abs(cand - t)))
            if abs(cand[j] - t) < 0.12 * T:
                return float(cand[j]), False
        return float(t), True

    for _ in range(64):
        loc = _local_ibi(b, 8)
        r = np.diff(b) / loc
        slips = np.where((r > SLIP_LO) & (r < SLIP_HI))[0]
        if not len(slips):
            break
        # stretches as [first, last] beat indices
        starts = np.concatenate([[0], slips + 1])
        ends = np.concatenate([slips, [len(b) - 1]])
        lens = ends - starts + 1
        done = False
        for s in np.argsort(lens, kind="stable"):
            if lens[s] >= SLIP_MAX_BEATS:
                break
            a, z = starts[s], ends[s]
            if 0 < s < len(starts) - 1:
                L1, R0 = a - 1, z + 1                        # last beat of left, first of right neighbour
                Tl = float(np.median(np.diff(b[max(0, L1 - 8):L1 + 1]))) if L1 >= 1 else loc[L1]
                Tr = float(np.median(np.diff(b[R0:min(len(b), R0 + 9)]))) if R0 < len(b) - 1 else loc[R0 - 1]
                if abs(np.log(Tl / Tr)) > 0.06:
                    continue
                T = (Tl + Tr) / 2
                m = (b[R0] - b[L1]) / T
                if abs(m - round(m)) > 0.2 or round(m) < 2:
                    continue
                m = int(round(m))
                new = [b[L1] + (b[R0] - b[L1]) * q / m for q in range(1, m)]
                lo_i, hi_i = L1 + 1, R0                      # replace b[lo_i:hi_i]
            elif s == 0:
                if len(starts) < 2 or lens[1] < 2 * lens[0]:
                    continue
                R0 = z + 1
                T = float(np.median(np.diff(b[R0:min(len(b), R0 + 9)])))
                new = []
                t = b[R0] - T
                while t > b[a] - 0.5 * T:
                    new.append(t)
                    t -= T
                new = new[::-1]
                lo_i, hi_i = 0, R0
            else:
                if lens[s - 1] < 2 * lens[s]:
                    continue
                L1 = a - 1
                T = float(np.median(np.diff(b[max(0, L1 - 8):L1 + 1])))
                new = []
                t = b[L1] + T
                while t < b[z] + 0.5 * T:
                    new.append(t)
                    t += T
                lo_i, hi_i = L1 + 1, len(b)
            if phase_env is not None and z - a >= 3:
                # independent check: pitched-stem onsets (bass/guitar/keys) must not clearly sit on
                # the stretch's current beats rather than between them
                cur = b[a:z + 1]
                if _onset_ratio(phase_env, cur, env_fps) >= PHASE_KEEP_RATIO:
                    continue
            snapped = [snap(t, T) for t in new]
            nb = np.array([t for t, _ in snapped])
            ni = np.array([f for _, f in snapped], bool)
            t0, t1 = b[lo_i], b[hi_i - 1]
            b = np.concatenate([b[:lo_i], nb, b[hi_i:]])
            inferred = np.concatenate([inferred[:lo_i], ni, inferred[hi_i:]])
            low.append([round(float(t0), 3), round(float(t1), 3),
                        f"beat phase slip repaired ({hi_i - lo_i} beats the tracker had half a beat off "
                        f"re-phased onto the surrounding beats, now {len(nb)})"])
            done = True
            break
        if not done:
            break
    # a slip between two long stretches stays: whether the music gained or lost half a beat there
    # (1.5-beat interval = one beat, or two half-length beats) is left to the bar logic, which
    # sees an optional beat in the middle of the interval and keeps it only if the bar evidence
    # after the slip needs the extra beat
    loc = _local_ibi(b, 8)
    r = np.diff(b) / loc
    optional = np.zeros(len(b), bool)
    ins_t, ins_inf = [], []
    for i in np.where((r > SLIP_LO) & (r < SLIP_HI))[0]:
        t, f = snap((b[i] + b[i + 1]) / 2, loc[i])
        ins_t.append(t)
        ins_inf.append(f)
        low.append([round(float(b[i]), 3), round(float(b[i + 1]), 3),
                    "beat phase jump of half a beat between two long stretches (one side may be on the off-beat); "
                    "beat count across it decided by the bar evidence"])
    if ins_t:
        b = np.concatenate([b, ins_t])
        inferred = np.concatenate([inferred, ins_inf]).astype(bool)
        optional = np.concatenate([optional, np.ones(len(ins_t), bool)])
        o = np.argsort(b, kind="stable")
        b, inferred, optional = b[o], inferred[o], optional[o]
    return b, inferred, optional


def halve_local(b: np.ndarray, inferred: np.ndarray, d: np.ndarray, low: list, alpha: float = 20.0):
    """Go from double-time tracking to the song pulse with a *local* phase choice.

    A single global "every other beat" pick goes wrong as soon as the tracker gains or loses one
    beat anywhere (a stop, a fill, a stretch it tracked at the right level): from there on the grid
    sits on the off-beats. Instead a dynamic programme selects a subsequence of the tracked beats:
    steps of 1, 2 or 3 tracked beats, cost alpha * log(step / local pulse)^2, reward 1 per selected
    beat that carries a tracked downbeat (+-70 ms). The local pulse is 2x the local beat interval
    where the tracker runs at double time and the local interval where it already runs at the pulse,
    so stretches tracked at the right level are kept whole and the parity in double-time stretches
    follows the downbeats; changing parity costs ~3 downbeats of evidence."""
    n = len(b)
    if n < 8:
        return b[::2], inferred[::2]
    ibi = np.diff(b)
    T = 2 * float(np.median(ibi))
    loc = _local_ibi(b, 8)
    tl = np.where(loc < 0.7 * T, 2 * loc, loc)             # local pulse interval at each interval
    tl_b = np.concatenate([[tl[0]], np.maximum(tl[:-1], tl[1:]), [tl[-1]]]) if len(tl) > 1 else np.full(n, T)
    rew = np.array([1.0 if len(d) and np.min(np.abs(d - x)) < 0.07 else 0.0 for x in b]) + 1e-3
    NEG = -1e18
    V = np.full(n, NEG)
    back = np.full(n, -1)
    V[:3] = rew[:3]
    for i in range(1, n):
        for g in (1, 2, 3):
            j = i - g
            if j < 0 or V[j] <= NEG / 2:
                continue
            c = V[j] - alpha * np.log((b[i] - b[j]) / tl_b[i]) ** 2 + rew[i]
            if c > V[i]:
                V[i], back[i] = c, j
    end = int(np.argmax(V[-3:])) + n - 3
    sel = [end]
    while back[sel[-1]] >= 0:
        sel.append(int(back[sel[-1]]))
    sel = np.array(sel[::-1])
    # report: double-time stretches that were halved, and parity changes inside them
    steps = np.diff(sel)
    i = 0
    while i < len(steps):
        if steps[i] >= 2:
            j = i
            while j + 1 < len(steps) and steps[j + 1] >= 2:
                j += 1
            if j - i >= 3:
                odd = int(np.sum(steps[i:j + 1] != 2))
                low.append([round(float(b[sel[i]]), 3), round(float(b[sel[j + 1]]), 3),
                            "double-time tracking halved (parity chosen locally from the downbeats"
                            + (f"; {odd} parity change{'s' if odd > 1 else ''})" if odd else ")")])
            i = j + 1
        else:
            i += 1
    return b[sel], inferred[sel]


def choose_pulse(b: np.ndarray, d: np.ndarray, bp: np.ndarray, inferred: np.ndarray, low: list | None = None):
    """Felt-pulse choice: halve if > 180 BPM, double if < 70 BPM. Returns beats, inferred, info."""
    bpm = 60.0 / np.median(np.diff(b))
    mids = (b[:-1] + b[1:]) / 2
    mid_prob = float(np.mean(_prob_at(bp, mids))) if len(mids) else 0.0
    beat_prob = float(np.mean(_prob_at(bp, b)))
    alts = [{"factor": 0.5, "bpm": round(bpm / 2, 2)}, {"factor": 2.0, "bpm": round(bpm * 2, 2)}]
    factor = 1.0
    if bpm > 180 and bpm / 2 >= 70:
        factor = 0.5
    elif bpm < 70 and bpm * 2 <= 180:
        factor = 2.0
    if factor == 0.5:
        b, inferred = halve_local(b, inferred, d, low if low is not None else [])
    elif factor == 2.0:
        nb = np.empty(2 * len(b) - 1)
        nb[0::2] = b
        nb[1::2] = (b[:-1] + b[1:]) / 2
        ni = np.ones(len(nb), bool)
        ni[0::2] = inferred
        b, inferred = nb, ni
    info = {"model_bpm": round(bpm, 2), "chosen_factor": factor, "bpm": round(bpm * factor, 2),
            "alternatives": [a for a in alts if a["factor"] != factor] + ([{"factor": 1.0, "bpm": round(bpm, 2)}] if factor != 1.0 else []),
            "offbeat_activation": round(mid_prob, 3), "beat_activation": round(beat_prob, 3)}
    return b, inferred, info


def beat_features(b: np.ndarray, y: np.ndarray | None, sr: int, dp: np.ndarray) -> dict:
    """Per-beat downbeat evidence: model downbeat activation, chord-change novelty, low-band onset."""
    f = {"dp": _prob_at(dp, b)}
    if y is None or len(b) < 4:
        return f
    import librosa

    y22 = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=hop)
    low = librosa.onset.onset_strength(y=y22, sr=22050, hop_length=hop, fmax=180.0, n_mels=24)
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=22050, hop_length=hop)
    idx = np.searchsorted(ft, b)
    cb = []
    for i in range(len(b)):
        a0 = idx[i]
        a1 = idx[i + 1] if i + 1 < len(b) else min(len(ft), a0 + 20)
        cb.append(chroma[:, a0:max(a0 + 1, a1)].mean(1))
    cb = np.array(cb)
    cn = cb / (np.linalg.norm(cb, axis=1, keepdims=True) + 1e-9)
    change = np.zeros(len(b))
    for i in range(2, len(b) - 2):
        u, v = cn[i - 2:i].mean(0), cn[i:i + 2].mean(0)
        change[i] = 1 - float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    lo = np.array([low[max(0, k - 2):k + 3].max() if k < len(low) else 0.0 for k in idx])
    f["chord_change"] = change
    f["low_onset"] = lo
    f["chroma_hb"] = half_beat_chroma(chroma, ft, b)
    return f


def half_beat_chroma(chroma: np.ndarray, ft: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n_beats, 24): mean chroma over each half of every beat, mean-removed and unit-normalised."""
    mids = np.concatenate([(b[:-1] + b[1:]) / 2, [b[-1] + (b[-1] - b[-2]) / 2 if len(b) > 1 else b[-1]]])
    ends = np.concatenate([b[1:], [2 * mids[-1] - b[-1]]])
    out = np.zeros((len(b), 24))
    for i in range(len(b)):
        for h, (s0, s1) in enumerate(((b[i], mids[i]), (mids[i], ends[i]))):
            a0, a1 = np.searchsorted(ft, [s0, s1])
            a0 = min(a0, chroma.shape[1] - 1)
            out[i, 12 * h:12 * h + 12] = chroma[:, a0:max(a0 + 1, a1)].mean(1)
    out -= out.mean(1, keepdims=True)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


REPEAT_SIM = 0.75      # cosine similarity of two-bar chroma contexts that counts as "the same material"
REPEAT_MARGIN = 0.15   # vote share by which one bar phase must beat the other
REPEAT_MIN_WEIGHT = 2.0


def repetition_votes(X: np.ndarray, pos: np.ndarray, S: np.ndarray, M: int, guard: int | None = None):
    """Bar-phase votes for the beats S from repeated material elsewhere in the song.

    For each beat i in S, its two-bar chroma context (M beats either side, half-beat chroma) is
    matched against every beat j outside S (and more than `guard` beats away from S, so adjacent
    material does not vote). The top 5 matches with similarity >= REPEAT_SIM vote, weighted by
    similarity, for the shift (pos_j - pos_i) mod M: 0 means the same music sits at the same bar
    position under the current labels. Independent of the downbeat activation. Returns
    (normalised votes, total weight)."""
    n = len(X)
    guard = 4 * M if guard is None else guard
    idx = np.clip(np.arange(-M, M)[None, :] + np.arange(n)[:, None], 0, n - 1)
    ctx = X[idx].reshape(n, -1)
    ctx = ctx / (np.linalg.norm(ctx, axis=1, keepdims=True) + 1e-9)
    ok = np.ones(n, bool)
    ok[max(0, S.min() - guard):min(n, S.max() + 1 + guard)] = False
    cand = np.where(ok)[0]
    v = np.zeros(M)
    if not len(cand):
        return v, 0.0
    for i in S:
        s = ctx[cand] @ ctx[i]
        for kk in np.argsort(s)[::-1][:5]:
            if s[kk] >= REPEAT_SIM:
                v[(pos[cand[kk]] - pos[i]) % M] += s[kk]
    w = float(v.sum())
    return (v / w if w > 0 else v), w


ALLOWED_IRREGULAR = (2, 3, 4, 5)   # emitted as 2/4 .. 5/4


def _bars_of(pos0: np.ndarray, M: int):
    """[(start, end)] beat-index ranges of the complete bars of a 0-based position sequence."""
    downs = np.where(pos0 == 0)[0]
    return list(zip(downs[:-1], downs[1:]))


def verify_irregular_bars(pos: np.ndarray, X: np.ndarray | None, M: int, max_pair_bars: int = 16):
    """Check every irregular bar from the Viterbi against repetition evidence (`repetition_votes`).

    The Viterbi's strongest input is the tracker's downbeat activation, which can flip to the
    half bar for a few bars (quiet verses, sparse intros) and flip back: two odd bars whose shifts
    cancel. Such a pair is reverted to the prevailing meter (the stretch between them relabelled
    from the left) unless the repeated material votes for the shifted phase by REPEAT_MARGIN; with no
    usable repetition evidence a cancelling pair within `max_pair_bars` bars is also reverted. A
    single odd bar whose shorter side runs to the song edge is reverted only when the repetition
    votes for the regular phase by the margin, and otherwise kept. Returns (pos (1-based), notes)
    where notes maps the start time index of each examined odd bar to a verdict string."""
    pos0 = np.asarray(pos, int) - 1
    n = len(pos0)
    notes: dict = {}
    if n < 4 * M:
        return pos0 + 1, notes
    if X is None:                      # no audio features: no repetition evidence at all
        X = np.zeros((n, 24))

    def relabel(lo, hi, anchor):
        idx = np.arange(lo, hi)
        pos0[lo:hi] = (idx - anchor) % M

    def phi_of(S, anchor):
        return int(((S[0] - anchor) % M - pos0[S[0]]) % M)

    def verdict(v, w, phi):
        if w < REPEAT_MIN_WEIGHT:
            return "none", f"no repeated material to compare (weight {w:.1f})"
        txt = f"repetition votes {v[0]:.2f} for the odd bar vs {v[phi]:.2f} for regular meter"
        if v[phi] - v[0] >= REPEAT_MARGIN:
            return "regular", txt
        if v[0] - v[phi] >= REPEAT_MARGIN:
            return "odd", txt
        return "unclear", txt

    for _ in range(4 * n):
        bars = _bars_of(pos0, M)
        irr = [(s, e) for s, e in bars if e - s != M and (s, e) not in notes]
        if not irr:
            break
        allirr = [(s, e) for s, e in bars if e - s != M]
        acted = False
        # 1. neighbouring odd bars whose shifts cancel
        for (s1, e1), (s2, e2) in zip(allirr[:-1], allirr[1:]):
            if (s1, e1) in notes and (s2, e2) in notes:
                continue
            if ((e1 - s1 - M) + (e2 - s2 - M)) % M:
                continue
            S = np.arange(e1, s2) if s2 > e1 else np.arange(s1, e2)
            nb = len(S) / M
            phi = phi_of(S, s1)
            v, w = repetition_votes(X, pos0, S, M)
            kind, txt = verdict(v, w, phi)
            if kind == "regular" or (kind in ("none", "unclear") and nb <= max_pair_bars):
                relabel(s1, e2, s1)
                notes[("reverted", s1, e2)] = (f"bar phase flip reverted: odd bars of {e1 - s1} and {e2 - s2} beats "
                                               f"cancel ({nb:.0f} bars between); {txt}")
            else:
                notes[(s1, e1)] = notes[(s2, e2)] = f"kept: {txt}"
            acted = True
            break
        if acted:
            continue
        # 2. a single odd bar with a short side running to the song edge
        s, e = irr[0]
        first, last = allirr[0] == (s, e), allirr[-1] == (s, e)
        left_short = s <= n - e
        if left_short and first and s > 0:
            S, lo, hi, anchor = np.arange(0, s), 0, e, e
        elif not left_short and last and e < n:
            S, lo, hi, anchor = np.arange(e, n), s, n, s
        else:
            notes[(s, e)] = "kept (not checked: no short side to test)"
            continue
        phi = phi_of(S, anchor)
        v, w = repetition_votes(X, pos0, S, M)
        kind, txt = verdict(v, w, phi)
        if kind == "regular":
            relabel(lo, hi, anchor)
            notes[("reverted", lo, hi)] = f"odd bar of {e - s} beats reverted ({len(S)} beats re-phased); {txt}"
        else:
            notes[(s, e)] = ("confirmed: " if kind == "odd" else "kept, not confirmed: ") + txt
    return pos0 + 1, notes


def assign_bars(b: np.ndarray, feats: dict, low: list, meter_hint: int | None = None,
                penalty: float = 9.0, frozen: np.ndarray | None = None, regular: np.ndarray | None = None,
                optional: np.ndarray | None = None):
    """Bar positions by a Viterbi over bar-position states with a regular-meter prior.

    Evidence per beat z = logit(downbeat activation) + 0.8 * chord-change z + 0.6 * low-onset z.
    States are positions 1..Lmax; pos -> pos+1 is free up to the meter M; closing a bar of any
    other allowed length (2..5 beats) costs `penalty`, so a turnaround bar needs strong evidence on
    both sides; weak/conflicting evidence simply continues the prevailing meter and phase. Returns
    (bar_index, pos, first_downbeat_index, meter, keep); bar_index is 0 at the first downbeat, -1 for
    pickup beats. `optional` beats (the middle of a half-beat phase jump) may be skipped by the
    Viterbi at no cost; `keep` marks the beats that remain (bar_index/pos refer to b[keep]).
    Odd bars are then checked against repetition evidence (verify_irregular_bars)."""
    n = len(b)
    dp = np.clip(feats["dp"], 0.02, 0.98)
    z = np.log(dp / (1 - dp))
    z = np.clip(z, -4, 4)

    def std(v):
        v = np.asarray(v, float)
        return np.clip((v - np.median(v)) / (np.std(v) + 1e-9), -3, 3)

    if "chord_change" in feats:
        z = z + 0.8 * std(feats["chord_change"]) + 0.6 * std(feats["low_onset"])
    if frozen is None:
        frozen = np.zeros(n, bool)
    if regular is None:
        regular = np.zeros(n, bool)
    # inside re-gridded (metrical-level corrected) spans the model's downbeats are unreliable:
    # neutral evidence and no irregular bars - the phase from the stable side continues.
    # `regular` spans (tracker beats subdivided) keep their evidence but allow no irregular bar.
    z = np.where(frozen, 0.0, z)
    regular = regular | frozen
    # meter: best average downbeat evidence over periods 3 and 4 (others only as irregular bars)
    if meter_hint:
        M = meter_hint
    else:
        score = {}
        for m in (3, 4):
            best = max(np.mean(z[ph::m]) - np.mean(np.delete(z, np.arange(ph, n, m))) for ph in range(m))
            score[m] = best
        M = 4 if score[4] >= score[3] - 0.15 else 3
    L = max(M, max(ALLOWED_IRREGULAR))
    S = L  # states: position 1..L (index 0..L-1)
    NEG = -1e9
    emit = np.zeros((n, S))
    emit[:, 0] = z / 2
    emit[:, 1:] = -z[:, None] / 2
    trans = np.full((S, S), NEG)
    for p in range(S):        # p = position index (0-based) of the previous beat
        if p + 1 < S:
            trans[p, p + 1] = 0.0 if p + 1 < M else -penalty    # extending past M costs once
        length = p + 1
        if length == M:
            trans[p, 0] = 0.0
        elif length in ALLOWED_IRREGULAR:
            # a long bar already paid when it passed position M; a short bar pays on closing
            trans[p, 0] = 0.0 if length > M else -penalty
    # positions beyond M continuing further cost nothing extra once entered (already paid)
    for p in range(M, S - 1):
        trans[p, p + 1] = 0.0
    trans_reg = np.where(trans == -penalty, NEG, trans)
    start = np.array([0.0 if p < M else NEG for p in range(S)])
    if optional is None:
        optional = np.zeros(n, bool)
    V = start + emit[0]
    back = np.zeros((n, S), int)
    skip = np.zeros((n, S), bool)
    for i in range(1, n):
        cand = V[:, None] + (trans_reg if regular[i] else trans)
        back[i] = np.argmax(cand, 0)
        Vn = cand[back[i], np.arange(S)] + emit[i]
        if optional[i]:
            # an optional beat may be left out: the state stays where the previous beat was
            sk = V + 0.01 > Vn
            Vn = np.where(sk, V + 0.01, Vn)
            back[i] = np.where(sk, np.arange(S), back[i])
            skip[i] = sk
        V = Vn
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(V))
    keep = np.ones(n, bool)
    for i in range(n - 1, 0, -1):
        keep[i] = not skip[i, path[i]]
        path[i - 1] = back[i, path[i]]
    if not keep.all():
        b, z, path = b[keep], z[keep], path[keep]
        feats = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in feats.items()}
        n = len(b)
    pos = path + 1
    if not np.any(pos == 1):
        pos = (np.arange(n) % M) + 1
    # odd bars must also be supported by evidence that does not come from the downbeat activation
    pos, notes = verify_irregular_bars(pos, feats.get("chroma_hb"), M)
    for key, txt in notes.items():
        if key[0] == "reverted":
            low.append([round(float(b[key[1]]), 3), round(float(b[min(n - 1, key[2])]), 3), txt])
    downs = np.where(pos == 1)[0]
    first = int(downs[0])
    bar = np.cumsum(pos == 1) - 1
    bar[:first] = -1
    # report irregular bars and weak-evidence stretches
    for k in range(len(downs)):
        s0 = downs[k]
        e0 = downs[k + 1] if k + 1 < len(downs) else None
        if e0 is not None and e0 - s0 != M:
            why = notes.get((s0, e0), "kept (no chroma to check)")
            low.append([round(b[s0], 3), round(b[e0], 3), f"irregular bar: {e0 - s0}/4 (meter {M}/4) - strong evidence; {why}"])
    # meter uncertain: over 4-bar windows the chosen phase is not clearly the best phase
    win = 4 * M
    i = 0
    while i + win <= n:
        seg = z[i:i + win]
        ph_chosen = int(np.argmax(np.bincount((np.where(pos[i:i + win] == 1)[0]) % M, minlength=M)))
        means = [seg[ph::M].mean() for ph in range(M)]
        margin = means[ph_chosen] - max(m for j, m in enumerate(means) if j != ph_chosen)
        if margin < 0.5:
            j = i + win
            while j + M <= n:
                seg2 = z[j - win + M:j + M]
                means2 = [seg2[ph::M].mean() for ph in range(M)]
                pc2 = int(np.argmax(np.bincount((np.where(pos[j - win + M:j + M] == 1)[0]) % M, minlength=M)))
                if means2[pc2] - max(m for jj, m in enumerate(means2) if jj != pc2) >= 0.5:
                    break
                j += M
            low.append([round(b[i], 3), round(b[min(n - 1, j - 1)], 3),
                        "meter uncertain (weak/conflicting downbeat evidence; prevailing meter and phase kept)"])
            i = j
        else:
            i += M
    return bar, pos, first, M, keep


def flag_tempo(b: np.ndarray, real: np.ndarray, low: list):
    if len(b) < 16:
        return 0.0
    ibi = np.diff(b)
    loc = _local_ibi(b, 6)
    dev = np.abs(np.log2(ibi / loc))
    # rolling instability over 8 beats
    unstable = np.array([np.median(dev[max(0, i - 4):i + 4]) > 0.06 for i in range(len(ibi))])
    # global tempo drift: local tempo vs song median
    g = np.median(ibi)
    drift = np.abs(np.log2(loc / g)) > 0.12
    for mask, why in ((unstable, "rubato / unsteady tempo"), (drift, "tempo differs >8% from song median (tempo change)")):
        i = 0
        while i < len(mask):
            if mask[i]:
                j = i
                while j + 1 < len(mask) and mask[j + 1]:
                    j += 1
                if j - i >= 3:
                    low.append([round(b[i], 3), round(b[j + 1], 3), why])
                i = j + 1
            else:
                i += 1
    return float(np.mean(unstable))


def music_bounds(mix: np.ndarray, sr: int):
    t, db = frame_rms_db(mix, sr, hop_s=0.02, win_s=0.05)
    thr = max(np.percentile(db, 99) - 50.0, -65.0)
    on = np.where(db > thr)[0]
    if len(on) == 0:
        return 0.0, len(mix) / sr
    return float(t[on[0]] - 0.025), float(t[on[-1]] + 0.025)


# ----------------------------------------------------------------------------- main
def onset_envelope(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    env = librosa.onset.onset_strength(y=x, sr=sr, hop_length=sr // 100, aggregate=np.median)
    return env / (np.percentile(env, 99) + 1e-9)


SMOOTH_K = 4              # beats either side of the local linear fit
SMOOTH_MAX_MOVE = 0.03    # a beat further than this from the fit is real timing, not frame jitter
SMOOTH_MAX_RMS = 0.012    # the window must be steady: fit residual RMS below this
SMOOTH_TEMPO_STEP = 0.06  # |log| change of local tempo (4 intervals before vs after) that ends a segment
SMOOTH_BLOCK = ("beat gap filled", "rubato", "music before", "music after", "beat phase jump",
                "beat phase slip", "extra beat at the edge", "re-gridded")


def smooth_beat_times(b: np.ndarray, low: list, k: int = SMOOTH_K):
    """Remove the 20 ms frame jitter of beat_this (50 fps) from steady passages.

    Each beat is replaced by a straight-line fit (beat index -> time) over the k beats either side,
    but only when the whole window lies inside one steady segment and the fit is good:
      * segments end where the local tempo (median of 4 intervals before vs after a beat) changes by
        more than SMOOTH_TEMPO_STEP, and windows never touch a span flagged as gap-filled, rubato,
        free-time (music before/after the tracked beats), half-beat phase jump/slip repair, junction
        repair or extrapolated re-grid - tempo changes, stops and free passages stay as tracked;
      * the window's fit residual RMS is below SMOOTH_MAX_RMS and the beat moves by less than
        SMOOTH_MAX_MOVE.
    Only times change: the number and order of beats (hence bars and time signatures) are kept.
    Returns (beats, info); info is recorded in the grid under "smoothing"."""
    b = np.asarray(b, float)
    n = len(b)
    out = b.copy()
    if n < 2 * k + 2:
        return out, {"applied": False, "reason": "too few beats"}
    blocked = np.zeros(n, bool)
    for s0, s1, why in low:
        if any(w in why for w in SMOOTH_BLOCK):
            blocked |= (b >= s0 - 1e-6) & (b <= s1 + 1e-6)
    ibi = np.diff(b)
    brk = np.zeros(n, bool)           # brk[i]: segment boundary between beat i-1 and beat i
    for i in range(1, n - 1):
        before, after = ibi[max(0, i - 4):i], ibi[i:i + 4]
        if abs(np.log(np.median(after) / np.median(before))) > SMOOTH_TEMPO_STEP:
            brk[i] = True
    seg = np.cumsum(brk)
    x0 = np.arange(-k, k + 1)
    for i in range(k, n - k):
        a, z = i - k, i + k + 1
        if blocked[a:z].any() or seg[a] != seg[z - 1]:
            continue
        c = np.polyfit(x0, b[a:z], 1)
        res = b[a:z] - np.polyval(c, x0)
        if np.sqrt(np.mean(res ** 2)) > SMOOTH_MAX_RMS:
            continue
        if abs(c[1] - b[i]) < SMOOTH_MAX_MOVE:
            out[i] = float(c[1])
    # strict order is guaranteed by the tolerances, but never risk it
    for i in np.where(np.diff(out) <= 0.5 * np.diff(b))[0]:
        out[i], out[i + 1] = b[i], b[i + 1]
    shift = np.abs(out - b)
    moved = shift > 1e-9
    info = {"applied": True,
            "method": f"local linear fit over +-{k} beats inside steady segments (moves < "
                      f"{SMOOTH_MAX_MOVE * 1000:.0f} ms, fit RMS < {SMOOTH_MAX_RMS * 1000:.0f} ms; not across tempo "
                      f"changes > {SMOOTH_TEMPO_STEP:.0%} or flagged gap/rubato/free-time/phase-repair spans)",
            "beats_moved": int(moved.sum()), "beats_total": int(n),
            "max_shift_ms": round(float(shift.max()) * 1000, 1),
            "median_shift_ms": round(float(np.median(shift[moved])) * 1000, 1) if moved.any() else 0.0}
    return out, info


def build_grid(b, d, bp, dp, dur_src, ms_src, me_src, onset_env=None, y=None, sr=SR, pad_hint_samples=None,
               phase_env=None, smooth: bool = True):
    low: list = []
    raw = np.sort(np.asarray(b, float))
    b, inferred = clean_beats(b, bp, low)
    b, inferred, pulse = choose_pulse(b, d, bp, inferred, low)
    if onset_env is not None:
        b, inferred, d = fix_metric_level(b, inferred, d, onset_env, low)
    b, inferred, optional = repair_phase_slips(b, inferred, low, cand=raw, phase_env=phase_env)
    frozen = np.zeros(len(b), bool)
    regular = np.zeros(len(b), bool)
    for s0, s1, why in low:
        if why.startswith("metrical level corrected"):
            inside = (b >= s0 - 0.05) & (b <= s1 + 0.05)
            if "re-gridded" in why:
                frozen |= inside
            else:
                regular |= inside
    bar, pos, first, meter, kept = assign_bars(b, beat_features(b, y, sr, dp), low, frozen=frozen,
                                               regular=regular, optional=optional)
    b0 = b
    b, inferred = b[kept], inferred[kept]
    for i in np.where(optional)[0]:
        low.append([round(float(b0[i - 1]) if i else float(b0[i]), 3), round(float(b0[min(len(b0) - 1, i + 1)]), 3),
                    "half-beat phase jump resolved: " + ("extra beat kept" if kept[i] else "no extra beat")])
    instab = flag_tempo(b, ~inferred, low)
    smoothing = None
    if smooth:
        b, smoothing = smooth_beat_times(b, low)
    ibi = np.diff(b)
    open_ibi = float(np.median(ibi[:8]))
    close_ibi = float(np.median(ibi[-8:]))
    # earliest real beat sits at (bar[0], pos[0]) relative to the first downbeat (bar 0)
    # padded position: first downbeat is bar k (1-based); bar 1 beat 1 at t=0
    fd_i = int(np.where(pos == 1)[0][0])
    beats_before_first = lambda k: (k - 1) * meter + (bar[0] * meter + (pos[0] - 1))  # beat slots from bar1b1 to b[0]
    k = 3
    while True:
        nslots = beats_before_first(k)
        pad = nslots * open_ibi - b[0]
        # first real downbeat = earliest tracked beat on beat 1 (pickup bars count too)
        t_down = b[fd_i] + pad
        bar_down = int(bar[fd_i]) + k
        if nslots >= 1 and pad >= 0 and t_down >= MIN_LEAD and bar_down >= 3 and ms_src + pad >= 2.6:
            break
        k += 1
    pad_samples = int(round(pad * SR))
    pad_note = None
    if pad_hint_samples is not None and pad_hint_samples != pad_samples:
        # keep an existing time base when the count-in can absorb it (synthetic beats within 15 % of
        # the opening tempo; they all lie before the music): every other analysis file of the song
        # is in padded time
        ph = pad_hint_samples / SR
        best = None
        for kk in range(3, k + 8):
            ns = beats_before_first(kk)
            if ns < 1 or ph < 0 or b[fd_i] + ph < MIN_LEAD or int(bar[fd_i]) + kk < 3 or ms_src + ph < 2.6:
                continue
            dev = abs(np.log((b[0] + ph) / ns / open_ibi))
            if best is None or dev < best[0]:
                best = (dev, kk)
        if best is not None and best[0] < np.log(1.15):
            k, pad_samples = best[1], int(pad_hint_samples)
            pad_note = "kept"
        else:
            pad_note = "changed"
    pad = pad_samples / SR
    nslots = beats_before_first(k)
    real_t = b + pad
    syn_ibi = real_t[0] / nslots
    beats = []
    # synthetic count-in
    for s in range(nslots):
        barno = s // meter + 1
        beats.append({"t": round(s * syn_ibi, 6), "bar": barno, "beat": s % meter + 1, "synthetic": True})
    probs = _prob_at(bp, b)
    for i in range(len(b)):
        e = {"t": round(float(real_t[i]), 6), "bar": int(bar[i] + k), "beat": int(pos[i]), "synthetic": False,
             "p": round(float(probs[i]), 2)}
        if inferred[i]:
            e["inferred"] = True
        beats.append(e)
    beats[0]["t"] = 0.0
    duration = dur_src + pad + TAIL
    music_start, music_end = ms_src + pad, me_src + pad
    # extend forwards: past the audio end and >= 4 bars after music_end, ending on a bar line
    last = beats[-1]
    t, barno, bt = last["t"], last["bar"], last["beat"]
    end_bar_needed = None
    while True:
        t += close_ibi
        bt += 1
        if bt > meter:
            bt, barno = 1, barno + 1
            if end_bar_needed is None and t >= music_end:
                end_bar_needed = barno + 4
            if t > duration + close_ibi and end_bar_needed is not None and barno >= end_bar_needed:
                beats.append({"t": round(t, 6), "bar": barno, "beat": 1, "synthetic": True})
                break
        beats.append({"t": round(t, 6), "bar": barno, "beat": bt, "synthetic": True})
    # music before the first tracked beat?
    if b[0] - ms_src > 2 * open_ibi:
        low.append([round(music_start, 3), round(float(real_t[0]), 3), "music before first tracked beat (free-time intro?)"])
    if me_src - b[-1] > 2 * close_ibi:
        low.append([round(float(real_t[-1]), 3), round(music_end, 3), "music after last tracked beat"])
    # time signatures: change whenever the number of beats per bar changes
    per_bar = {}
    for e in beats:
        per_bar[e["bar"]] = max(per_bar.get(e["bar"], 0), e["beat"])
    ts, cur = [], None
    for barno in sorted(per_bar):
        n = per_bar[barno]
        if barno == max(per_bar):
            n = cur or n  # last (possibly incomplete) bar keeps the meter
        if n != cur:
            ts.append({"bar": barno, "num": int(n), "den": 4})
            cur = n
    # shift low spans into padded time
    low_padded = []
    for s in low:
        if "music before" in s[2] or "music after" in s[2]:
            low_padded.append(s)
        else:
            low_padded.append([round(s[0] + pad, 3), round(s[1] + pad, 3), s[2]])
    # half/double-time ambiguity: high activation between beats
    if pulse["offbeat_activation"] > 0.25:
        low_padded.append([round(float(real_t[0]), 3), round(float(real_t[-1]), 3),
                           f"half/double-time ambiguous (off-beat activation {pulse['offbeat_activation']})"])
    flagged = flagged_fraction(low_padded, music_start, music_end)
    overall = float(np.clip(pulse["beat_activation"] * (1 - flagged) * (1 - 0.5 * instab), 0, 1))
    grid = {
        "duration": round(duration, 6), "pad_seconds": round(pad, 6), "pad_samples": pad_samples,
        "tail_silence": TAIL, "beats": beats, "time_signatures": ts,
        "music_start": round(music_start, 3), "music_end": round(music_end, 3),
        "first_downbeat": {"t": round(float(real_t[fd_i]), 6), "bar": int(bar[fd_i]) + k},
        "first_tracked_downbeat": {"t": round(float(real_t[first]), 6), "bar": k},
        "tempo": {**pulse, "opening_bpm": round(60 / open_ibi, 2), "closing_bpm": round(60 / close_ibi, 2),
                  "meter": meter, "model": "beat_this final0 (minimal postprocessing, no DBN)"},
        "confidence": {"overall": round(overall, 3), "low_spans": sorted(low_padded),
                       "components": {"beat_activation": pulse["beat_activation"], "flagged_fraction": round(flagged, 3),
                                      "unsteady_fraction": round(instab, 3)}},
    }
    grid["smoothing"] = smoothing or {"applied": False}
    if pad_note:
        grid["time_base"] = ("kept from the previous grid" if pad_note == "kept"
                             else "changed: the previous padding could not be kept")
    return grid


# how much a flagged span lowers confidence (fraction of its duration); the first match wins.
# Repairs that left a regular, evidenced grid count little; spans where the grid is a guess count most.
SPAN_SEVERITY = (
    ("half/double-time ambiguous", 0.0), ("half-beat phase jump resolved", 0.0),
    ("music before", 0.6), ("music after", 0.6), ("beat phase jump", 0.6),
    ("beat gap filled", 0.5), ("extra beat at the edge", 0.3),
    ("metrical level corrected", 0.35),            # re-gridded by extrapolation (subdivided: below)
    ("irregular bar", 0.5), ("rubato", 0.3), ("meter uncertain", 0.3), ("beat phase slip repaired", 0.3),
    ("bar phase flip reverted", 0.15), ("odd bar of", 0.15), ("double-time tracking halved", 0.1),
    ("tempo differs", 0.1),
)


def span_severity(why: str) -> float:
    if why.startswith("metrical level corrected") and "subdivided" in why:
        return 0.15
    if why.startswith("irregular bar") and "confirmed:" in why and "not confirmed" not in why:
        return 0.2
    for key, w in SPAN_SEVERITY:
        if key in why:
            return w
    return 0.3


def flagged_fraction(spans: list, t0: float, t1: float, step: float = 0.05) -> float:
    """Severity-weighted share of [t0, t1] covered by flagged spans. Overlapping spans count once
    (the most severe one), so long harmless flags no longer drive the score to zero."""
    if t1 <= t0:
        return 0.0
    grid_t = np.arange(t0, t1, step)
    sev = np.zeros(len(grid_t))
    for s0, s1, why in spans:
        w = span_severity(why)
        if w <= 0:
            continue
        m = (grid_t >= s0) & (grid_t < s1)
        sev[m] = np.maximum(sev[m], w)
    return float(sev.mean()) if len(sev) else 0.0


def check_grid(g: dict) -> list[str]:
    errs = []
    ts = [e["t"] for e in g["beats"]]
    if ts[0] != 0.0 or g["beats"][0]["bar"] != 1 or g["beats"][0]["beat"] != 1:
        errs.append("bar 1 beat 1 not at t=0")
    if any(b <= a for a, b in zip(ts, ts[1:])):
        errs.append("beats not strictly increasing")
    fd = g["first_downbeat"]
    if fd["bar"] < 3 or fd["t"] < MIN_LEAD:
        errs.append("first downbeat too early")
    real1 = [e for e in g["beats"] if not e["synthetic"] and e["beat"] == 1]
    if real1 and (real1[0]["bar"] < 3 or real1[0]["t"] < MIN_LEAD):
        errs.append("first real downbeat before bar 3 / 3.0 s")
    if any(not e["synthetic"] and e["t"] < 2.5 for e in g["beats"]) and g["music_start"] < 2.5:
        errs.append("music before 2.5 s")
    if not any(e["t"] == fd["t"] and e["beat"] == 1 for e in g["beats"]):
        errs.append("first downbeat not on a bar line")
    if ts[-1] < g["duration"]:
        errs.append("beats do not reach past the end")
    endbars = [e for e in g["beats"] if e["t"] > g["music_end"] and e["beat"] == 1]
    if len(endbars) < 4:
        errs.append("fewer than 4 bars after music_end")
    return errs


def arranged_markers(song_root) -> list:
    """Files that show a song has been hand-arranged on its current grid (chart/notes_*.md, chart/review.md)."""
    from pathlib import Path

    chart = Path(song_root) / "chart"
    if not chart.is_dir():
        return []
    return sorted(str(f.relative_to(song_root)).replace("\\", "/")
                  for f in list(chart.glob("notes_*.md")) + list(chart.glob("review.md")))


def beats(slug: str, checkpoint: str = "final0", reuse: bool = False, trim_head=None, trim_tail=None,
          force_arranged: bool = False) -> dict:
    from rb3f.audio import separate as sep

    p = Paths(slug)
    marks = arranged_markers(p.root)
    if marks and not force_arranged:
        raise SystemExit(
            f"refusing to rebuild the beat grid of '{slug}': it has been hand-arranged on its current grid "
            f"({', '.join(marks)}). A new grid can move bar lines, beats and padding under the arrangement. "
            f"Re-run with --force-arranged only if you mean to re-arrange it.")
    require(p.decoded, "new")
    x, sr = read_audio(p.decoded)
    ms, me = music_bounds(x, sr)
    cache = p.analysis / "beat_this_raw.npz"
    if reuse and cache.exists():
        z = np.load(cache)
        b, d, bp, dp = z["b"], z["d"], z["bp"], z["dp"]
    else:
        with stage(p, "beats") as rec:
            b, d, bp, dp = run_beat_this(x.mean(1), sr, checkpoint)
            rec["raw_beats"] = len(b)
            rec["raw_downbeats"] = len(d)
        p.analysis.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, b=b, d=d, bp=bp, dp=dp)
    if len(b) < 8:
        raise SystemExit(f"beat tracker found only {len(b)} beats - is this music?")
    # ---- lead-in / lead-out: dead air always trimmed, anything else detected + kept unless requested
    from rb3f.audio import trim as trimmod

    stems = trimmod.load_stems(p.raw) if p.raw.exists() else {}
    edges = trimmod.detect_edges(x, sr, stems, b, _prob_at(bp, b))
    tr = trimmod.plan(edges, len(x) / sr, trim_head=trim_head, trim_tail=trim_tail)
    y = trimmod.apply(x, sr, tr)
    head = tr["head_seconds"]
    dur_t = len(y) / sr
    fm = edges["first_music"] - head
    lm = edges["last_music"] - head
    # tracked beats inside a (kept) non-musical lead-in / lead-out are not real beats
    bt = b - head                       # trimmed time
    keep = (bt >= max(0.0, fm - 0.15)) & (bt <= min(dur_t, max(lm, me - head) + 0.5))
    if edges["lead_out"]["kind"] in ("none", "music"):
        keep = (bt >= max(0.0, fm - 0.15)) & (bt <= dur_t)
    b2 = b[keep] - head
    dt_ = d - head
    d2 = dt_[(dt_ >= max(0.0, fm - 0.15)) & (dt_ <= dur_t)]
    off = int(round(head * FPS))
    bp2, dp2 = bp[off:], dp[off:]
    ms2 = max(0.0, fm)
    me2 = lm if edges["lead_out"]["kind"] not in ("none", "music") else min(dur_t, me - head)
    me2 = max(me2, ms2 + 1.0)
    # re-running on a song that already has a grid with the same trim: keep its padding if possible
    pad_hint = None
    if p.beatgrid.exists():
        try:
            old = config.load_json(p.beatgrid)
            if (abs(old["trim"]["head_seconds"] - tr["head_seconds"]) < 1e-6
                    and abs(old["trim"]["tail_seconds"] - tr["tail_seconds"]) < 1e-6):
                pad_hint = int(old["pad_samples"])
        except (KeyError, TypeError, ValueError):
            pad_hint = None
    g = build_grid(b2, d2, bp2, dp2, dur_t, ms2, me2, onset_env=onset_envelope(y.mean(1), sr), y=y.mean(1), sr=sr,
                   pad_hint_samples=pad_hint, phase_env=pitched_onset_envelope(stems, sr, head) if stems else None)
    if g.get("time_base", "").startswith("changed"):
        print("WARNING: padding differs from the previous grid - re-run `rb3f analyze` (all padded-time files move)")
    errs = check_grid(g)
    if errs:
        raise RuntimeError("beat grid violates contract: " + "; ".join(errs))
    pad = g["pad_samples"]
    total = pad + len(y) + int(round(TAIL * SR))
    g["duration"] = round(total / SR, 6)
    off_s = g["pad_seconds"] - head
    li, lo = dict(edges["lead_in"]), dict(edges["lead_out"])
    li["first_music_t"] = round(edges["first_music"] + off_s, 3)
    lo["last_music_t"] = round(edges["last_music"] + off_s, 3)
    g["trim"] = {**tr, "source_offset_seconds": round(off_s, 6),
                 "note": "padded_t = source_t - head_seconds + pad_seconds = source_t + source_offset_seconds"}
    g["lead_in"], g["lead_out"] = li, lo
    g["edge_evidence"] = {**edges["evidence"], "dead_air_db": edges["dead_air_db"]}
    out = np.zeros((total, 2), np.float32)
    out[pad:pad + len(y)] = y
    write_wav(p.mix, out)
    config.save_json(p.beatgrid, g)
    if (p.raw / "drums.wav").exists():
        sep.materialize(slug)
    t = g["tempo"]
    config.mark_stage(slug, "beats", f"{t['bpm']} BPM (x{t['chosen_factor']}), meter {t['meter']}, pad {g['pad_seconds']:.3f} s, "
                                    f"conf {g['confidence']['overall']}, {len(g['confidence']['low_spans'])} low spans; "
                                    f"trim head {g['trim']['head_seconds']:.2f} s tail {g['trim']['tail_seconds']:.2f} s "
                                    f"({g['trim']['reason']}); lead-in {g['lead_in']['seconds']:.1f} s {g['lead_in']['kind']} "
                                    f"kept={g['lead_in']['kept']}; lead-out {g['lead_out']['seconds']:.1f} s {g['lead_out']['kind']} "
                                    f"kept={g['lead_out']['kept']}")
    print(f"beatgrid: {t['bpm']} BPM, {t['meter']}/4, pad {g['pad_seconds']:.3f} s, first downbeat bar "
          f"{g['first_downbeat']['bar']} @ {g['first_downbeat']['t']:.3f} s, confidence {g['confidence']['overall']}")
    print(f"trim: head {g['trim']['head_seconds']:.2f} s, tail {g['trim']['tail_seconds']:.2f} s ({g['trim']['reason']}); "
          f"lead-in {g['lead_in']['seconds']:.1f} s {g['lead_in']['kind']} (kept={g['lead_in']['kept']}), "
          f"lead-out {g['lead_out']['seconds']:.1f} s {g['lead_out']['kind']} (kept={g['lead_out']['kept']})")
    return g
