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
def clean_beats(b: np.ndarray, bp: np.ndarray, low: list) -> tuple[np.ndarray, np.ndarray]:
    """Drop spurious extra beats, fill dropouts by interpolation. Returns beats + inferred mask."""
    b = np.sort(np.asarray(b, float))
    if len(b) < 8:
        return b, np.zeros(len(b), bool)
    # 1. too-close beats: drop the weaker one
    changed = True
    while changed and len(b) > 8:
        changed = False
        loc = _local_ibi(b)
        ibi = np.diff(b)
        bad = np.where(ibi < 0.6 * loc)[0]
        if len(bad):
            i = bad[0]
            pa, pb = _prob_at(bp, [b[i], b[i + 1]])
            drop = i if pa < pb else i + 1
            b = np.delete(b, drop)
            changed = True
    # 2. gaps: fill with evenly spaced inferred beats
    loc = _local_ibi(b)
    ibi = np.diff(b)
    out, inferred = [b[0]], [False]
    for i in range(len(ibi)):
        n = int(round(ibi[i] / loc[i]))
        if ibi[i] > 1.6 * loc[i] and n >= 2:
            for j in range(1, n):
                out.append(b[i] + ibi[i] * j / n)
                inferred.append(True)
            low.append([round(b[i], 3), round(b[i + 1], 3), f"beat gap filled ({n - 1} inferred beats)"])
        out.append(b[i + 1])
        inferred.append(False)
    return np.array(out), np.array(inferred)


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
        match[np.abs(np.log(loc / (ratio * G))) < 0.07] = k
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
    d2 = np.array([x for x in d if not any(a <= x <= z for a, z in drop_d)])
    return b2[ok], inf2[ok], d2


def choose_pulse(b: np.ndarray, d: np.ndarray, bp: np.ndarray, inferred: np.ndarray):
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
        # keep the phase that contains most downbeats
        best = None
        for ph in (0, 1):
            sel = b[ph::2]
            hits = sum(np.min(np.abs(sel - x)) < 0.07 for x in d) if len(d) else 0
            if best is None or hits > best[0]:
                best = (hits, ph)
        ph = best[1]
        b, inferred = b[ph::2], inferred[ph::2]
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
    return f


ALLOWED_IRREGULAR = (2, 3, 4, 5)   # emitted as 2/4 .. 5/4


def assign_bars(b: np.ndarray, feats: dict, low: list, meter_hint: int | None = None,
                penalty: float = 9.0, frozen: np.ndarray | None = None):
    """Bar positions by a Viterbi over bar-position states with a regular-meter prior.

    Evidence per beat z = logit(downbeat activation) + 0.8 * chord-change z + 0.6 * low-onset z.
    States are positions 1..Lmax; pos -> pos+1 is free up to the meter M; closing a bar of any
    other allowed length (2..5 beats) costs `penalty`, so a turnaround bar needs strong evidence on
    both sides; weak/conflicting evidence simply continues the prevailing meter and phase. Returns
    (bar_index, pos, first_downbeat_index, meter); bar_index is 0 at the first downbeat, -1 for
    pickup beats."""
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
    # inside re-gridded (metrical-level corrected) spans the model's downbeats are unreliable:
    # neutral evidence and no irregular bars - the phase from the stable side continues
    z = np.where(frozen, 0.0, z)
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
    V = start + emit[0]
    back = np.zeros((n, S), int)
    for i in range(1, n):
        cand = V[:, None] + (trans_reg if frozen[i] else trans)
        back[i] = np.argmax(cand, 0)
        V = cand[back[i], np.arange(S)] + emit[i]
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(V))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    pos = path + 1
    downs = np.where(pos == 1)[0]
    if len(downs) == 0:
        pos = (np.arange(n) % M) + 1
        downs = np.where(pos == 1)[0]
    first = int(downs[0])
    bar = np.cumsum(pos == 1) - 1
    bar[:first] = -1
    # report irregular bars and weak-evidence stretches
    for k in range(len(downs)):
        s0 = downs[k]
        e0 = downs[k + 1] if k + 1 < len(downs) else None
        if e0 is not None and e0 - s0 != M:
            low.append([round(b[s0], 3), round(b[e0], 3), f"irregular bar: {e0 - s0}/4 (meter {M}/4) - strong evidence"])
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
    return bar, pos, first, M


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


def build_grid(b, d, bp, dp, dur_src, ms_src, me_src, onset_env=None, y=None, sr=SR):
    low: list = []
    b, inferred = clean_beats(b, bp, low)
    b, inferred, pulse = choose_pulse(b, d, bp, inferred)
    if onset_env is not None:
        b, inferred, d = fix_metric_level(b, inferred, d, onset_env, low)
    frozen = np.zeros(len(b), bool)
    for s0, s1, why in low:
        if why.startswith("metrical level corrected"):
            frozen |= (b >= s0 - 0.05) & (b <= s1 + 0.05)
    bar, pos, first, meter = assign_bars(b, beat_features(b, y, sr, dp), low, frozen=frozen)
    instab = flag_tempo(b, ~inferred, low)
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
    bad_t = sum(s[1] - s[0] for s in low_padded if "half/double" not in s[2])
    span = max(1.0, music_end - music_start)
    overall = float(np.clip(pulse["beat_activation"] * (1 - min(1.0, bad_t / span)) * (1 - 0.5 * instab), 0, 1))
    grid = {
        "duration": round(duration, 6), "pad_seconds": round(pad, 6), "pad_samples": pad_samples,
        "tail_silence": TAIL, "beats": beats, "time_signatures": ts,
        "music_start": round(music_start, 3), "music_end": round(music_end, 3),
        "first_downbeat": {"t": round(float(real_t[fd_i]), 6), "bar": int(bar[fd_i]) + k},
        "first_tracked_downbeat": {"t": round(float(real_t[first]), 6), "bar": k},
        "tempo": {**pulse, "opening_bpm": round(60 / open_ibi, 2), "closing_bpm": round(60 / close_ibi, 2),
                  "meter": meter, "model": "beat_this final0 (minimal postprocessing, no DBN)"},
        "confidence": {"overall": round(overall, 3), "low_spans": sorted(low_padded)},
    }
    return grid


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


def beats(slug: str, checkpoint: str = "final0", reuse: bool = False, trim_head=None, trim_tail=None) -> dict:
    from rb3f.audio import separate as sep

    p = Paths(slug)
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
    g = build_grid(b2, d2, bp2, dp2, dur_t, ms2, me2, onset_env=onset_envelope(y.mean(1), sr), y=y.mean(1), sr=sr)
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
