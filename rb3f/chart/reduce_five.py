"""Five-lane difficulty reductions X -> H -> M -> E (guitar, bass, keys).

`reduce_all(expert_gems, tempo_map, part, sections=None) -> {"H", "M", "E"}`

Each step reduces the difficulty above it (the corpus shows Harmonix charts are nested:
99.8 % of Medium onsets are Hard onsets, 99.5 % of Easy onsets are Medium onsets, and only
0.1 % of lower-difficulty onsets are not Expert onsets — notes are removed, never shifted).

One step =
1. **Onset selection.** Every gem of the parent gets a survival probability from a small
   gradient-boosted model fitted on the Harmonix corpus (features: metric position, gaps to
   the neighbours in beats and ms, tempo, chord size, sustain, repeated colour, local
   density; see `features()`), or, when the fitted model file is missing, from the measured
   survival rate of its metric position. Probabilities are averaged over bars whose parent
   content is identical so repeated riffs reduce identically. Guard rails: minimum spacing
   per difficulty, no bar of the parent left empty for long stretches.
2. **Lanes.** Hard keeps the Expert lanes. Medium / Easy (guitar, bass) shift each note down
   by a per-note window offset (0, 1, 2 ... lanes) predicted by a second fitted model from
   the local lane range, then enforce the window (G-B on Medium with orange kept only for
   rare peaks, G-Y on Easy) and the direction of motion between consecutive gems. Keys keep
   all five colours (authoring reference §4).
3. **Chords.** Hard: no 3-note chords (keep the outer pair), no G+O. Medium: two notes max,
   never G+B / G+O / R+O. Easy: single notes (the chord's root).
4. **Sustains.** Kept only when the parent sustain is long enough for the difficulty, then
   trimmed to leave the difficulty's gap before the next gem (1/16 Hard, 1/8 Medium/Easy),
   dropped if the remaining tail is stumpy.
5. **Flags.** Forced HOPOs are removed on Medium/Easy (forced strum is put on notes that
   would otherwise auto-HOPO there); Hard keeps the Expert flags that still apply.
6. **Colour coverage.** Every colour used on Expert appears at least once on each lower
   difficulty (authoring reference §2.4) when this can be done legally.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from rb3f.chart.five_common import (LANES, LIDX, SIXTEENTH, TPQ, as_lists, canon, chord_legal, is_natural_hopo)

POS_CODES = {0: 0, 12: 1, 6: 2, 18: 2, 8: 3, 16: 3, 4: 4, 20: 4, 3: 5, 9: 5, 15: 5, 21: 5}
FEATURE_NAMES = ["pos", "beat_in_bar", "strong_beat", "gp", "gn", "gp2", "gn2", "bpm", "csize", "dur",
                 "same_prev", "same_next", "jump_prev", "dens1", "dens2", "pos_prev", "pos_next",
                 "gp_ms", "gn_ms", "part", "hopo", "rest_before", "rest_after", "xdens1"]
LANE_FEATURE_NAMES = ["root", "top", "csize", "lo1", "hi1", "lo2", "hi2", "lo4", "hi4", "lo8", "hi8",
                      "hi_past", "hi_fut", "lo_past", "lo_fut", "gp", "jump_prev", "root_prev", "gn",
                      "jump_next", "ndistinct4", "dur", "part"]
PART_CODE = {"guitar": 0, "bass": 1, "keys": 2}

# Fallback survival rate by metric class (measured on the 115 Harmonix charts, X->H, H->M, M->E
# conditional rates would be similar; these are X->diff rates, used only without the model file).
_FALLBACK_SURVIVAL = {
    "H": {"downbeat": .978, "beat": .928, "8th": .76, "16th": .36, "triplet": .54, "32nd": .06, "other": .37},
    "M": {"downbeat": .953, "beat": .807, "8th": .268, "16th": .177, "triplet": .183, "32nd": .03, "other": .27},
    "E": {"downbeat": .939, "beat": .401, "8th": .175, "16th": .077, "triplet": .125, "32nd": .02, "other": .10},
}

# Parameters (sustain thresholds etc.); values set by five_train.fit_params() on the training
# songs and copied here. See docs/FIVELANE_NOTES.md.
PARAMS = {
    "threshold": {"H": 0.5, "M": 0.5, "E": 0.5},
    "min_ioi_ticks": {"H": 0, "M": 240, "E": 240},     # corpus p1 of inter-onset interval
    "min_ioi_ms": {"H": 0.0, "M": 150.0, "E": 250.0},
    "sustain_min": {"H": 0, "M": 480, "E": 720},         # parent sustain (ticks) needed to keep a tail
    "sustain_min_ms": {"H": 0.0, "M": 0.0, "E": 0.0},
    "sustain_gap": {"H": SIXTEENTH, "M": 2 * SIXTEENTH, "E": 2 * SIXTEENTH},
    "sustain_stub": {"H": SIXTEENTH, "M": 2 * SIXTEENTH, "E": 2 * SIXTEENTH},
    "empty_bars": {"H": 1, "M": 1, "E": 2},              # a parent bar with gems may not go empty if
                                                         # this many neighbouring child bars are empty
    "top_lane": {"M": 3, "E": 2},
    "use_lane_models": {"H": False, "M": True, "E": True},   # H: Expert lanes (holdout: 0.882 vs 0.860 with the model)
    "dir_penalty": 0.35,
    "same_penalty": 0.5,
    "region_lanes": {"M": True, "E": True},     # monotone region maps (_region_lanes) on M/E
    "accent_swap": {"M": True, "E": True},      # keep a bar's accents (_keep_accents)
}
REGION_PARAMS = {"flat": 1.5, "dir": 3.0, "hyst": 1.0, "chord": 1.0}


def _model():
    try:
        from rb3f.chart import five_reduce_model as m
        return m.MODELS
    except Exception:
        return None


# ----------------------------------------------------------------------------- features
def _pos_info(tm, tick: int):
    bar, beat, frac = tm.bar_beat(tick)
    q = int(round(frac * 24)) % 24
    nbeats = len(tm.beat_ticks_in_bar(bar))
    return POS_CODES.get(q, 6), beat - 1, nbeats


def features(gems, tm, part: str, xgems=None) -> np.ndarray:
    """One onset-survival feature row per gem of `gems` (the chart being reduced). `xgems`
    (the Expert chart) adds the Expert density around each gem."""
    n = len(gems)
    F = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    if n == 0:
        return F
    ticks = np.array([int(g[0]) for g in gems], dtype=np.int64)
    secs = np.array([tm.tick_to_sec(int(t)) for t in ticks])
    lanes = [canon(str(g[2])) for g in gems]
    xt = np.array(sorted(int(g[0]) for g in (xgems if xgems is not None else gems)), dtype=np.int64)
    pos = [_pos_info(tm, int(t)) for t in ticks]
    BIG = 8.0
    for i in range(n):
        t = int(ticks[i])
        bl = tm.beat_len_at(t)
        p, bib, nb = pos[i]
        gp = (t - ticks[i - 1]) / bl if i > 0 else BIG
        gn = (ticks[i + 1] - t) / bl if i + 1 < n else BIG
        gp2 = (t - ticks[i - 2]) / bl if i > 1 else BIG
        gn2 = (ticks[i + 2] - t) / bl if i + 2 < n else BIG
        d1 = np.searchsorted(ticks, t + bl) - np.searchsorted(ticks, t - bl)
        d2 = np.searchsorted(ticks, t + 2 * bl) - np.searchsorted(ticks, t - 2 * bl)
        xd = np.searchsorted(xt, t + bl) - np.searchsorted(xt, t - bl)
        prev_l = lanes[i - 1] if i > 0 else None
        next_l = lanes[i + 1] if i + 1 < n else None
        jp = LIDX[lanes[i][0]] - LIDX[prev_l[0]] if prev_l else 0
        hop = 1.0 if (i > 0 and len(lanes[i]) == 1 and lanes[i] != prev_l and t - ticks[i - 1] <= 170) else 0.0
        F[i] = [p, bib, 1.0 if (nb == 4 and bib == 2) else 0.0, min(gp, BIG), min(gn, BIG), min(gp2, BIG),
                min(gn2, BIG), tm.bpm_at(t), len(lanes[i]), int(gems[i][1]) / bl,
                1.0 if lanes[i] == prev_l else 0.0, 1.0 if lanes[i] == next_l else 0.0, jp, d1, d2,
                pos[i - 1][0] if i > 0 else -1, pos[i + 1][0] if i + 1 < n else -1,
                min(2000.0, 1000 * (secs[i] - secs[i - 1])) if i > 0 else 2000.0,
                min(2000.0, 1000 * (secs[i + 1] - secs[i])) if i + 1 < n else 2000.0,
                PART_CODE.get(part, 0), hop, 1.0 if gp >= 2 else 0.0, 1.0 if gn >= 2 else 0.0, xd]
    return F


def lane_features(child, x_lanes: list[str], part: str) -> np.ndarray:
    """Lane-window features per selected gem: its Expert root/top lane and the Expert lane
    range of the surrounding selected gems (±1, 2, 4, 8 beats; past-only and future-only
    4-beat windows), gaps and jumps to the neighbours."""
    n = len(child)
    F = np.zeros((n, len(LANE_FEATURE_NAMES)))
    if n == 0:
        return F
    ts = np.array([int(g[0]) for g in child], dtype=np.int64)
    roots = np.array([LIDX[l[0]] for l in x_lanes])
    tops = np.array([LIDX[l[-1]] for l in x_lanes])
    for i in range(n):
        t = int(ts[i])
        row = [roots[i], tops[i], len(x_lanes[i])]
        for w in (TPQ, 2 * TPQ, 4 * TPQ, 8 * TPQ):
            a = np.searchsorted(ts, t - w)
            b = np.searchsorted(ts, t + w, side="right")
            row += [roots[a:b].min(), tops[a:b].max()]
        a = np.searchsorted(ts, t - 4 * TPQ)
        b = np.searchsorted(ts, t + 4 * TPQ, side="right")
        row += [tops[a:i + 1].max(), tops[i:b].max(), roots[a:i + 1].min(), roots[i:b].min()]
        row += [min(int(t - ts[i - 1]), 8 * TPQ) if i > 0 else 8 * TPQ,
                int(roots[i] - roots[i - 1]) if i > 0 else 0, int(roots[i - 1]) if i > 0 else -1,
                min(int(ts[i + 1] - t), 8 * TPQ) if i + 1 < n else 8 * TPQ,
                int(roots[i + 1] - roots[i]) if i + 1 < n else 0, len(set(roots[a:b].tolist())),
                min(int(child[i][1]), 8 * TPQ), PART_CODE.get(part, 0)]
        F[i] = row
    return F


# ----------------------------------------------------------------------------- helpers
def _bar_groups(gems, tm) -> dict:
    """Group gem indices by bar, and bars by identical content (relative tick, dur, lanes)."""
    by_bar = defaultdict(list)
    for i, g in enumerate(gems):
        by_bar[tm.bar_of(int(g[0]))].append(i)
    sig = defaultdict(list)
    for bar, idx in by_bar.items():
        b0 = tm.bar_start_tick(bar)
        key = (tm.ts_at(b0), tuple((int(gems[i][0]) - b0, int(gems[i][1]), canon(gems[i][2])) for i in idx))
        sig[key].append(bar)
    return by_bar, sig


def _survival(parent, tm, part, diff, xgems) -> np.ndarray:
    M = _model()
    if M is not None and diff in M.get("survive", {}):
        from rb3f.chart.five_gbm import predict_proba
        return predict_proba(M["survive"][diff], features(parent, tm, part, xgems))
    tab = _FALLBACK_SURVIVAL[diff]
    out = np.zeros(len(parent))
    for i, g in enumerate(parent):
        out[i] = tab.get(tm.metric_level(int(g[0])), 0.3)
    return out


def _select(parent, tm, part, diff, xgems, oracle=None) -> list[int]:
    n = len(parent)
    if n == 0:
        return []
    if oracle is not None:
        s = set(oracle)
        return [i for i, g in enumerate(parent) if int(g[0]) in s]
    p = _survival(parent, tm, part, diff, xgems)
    # motif consistency: identical parent bars share the averaged probabilities
    by_bar, sig = _bar_groups(parent, tm)
    for key, bars in sig.items():
        if len(bars) < 2:
            continue
        mat = np.array([[p[i] for i in by_bar[b]] for b in bars])
        avg = mat.mean(axis=0)
        for b in bars:
            for j, i in enumerate(by_bar[b]):
                p[i] = avg[j]
    thr = PARAMS["threshold"][diff]
    keep = p >= thr
    # minimum spacing: walk left to right, when two kept gems are too close drop the weaker
    min_t = PARAMS["min_ioi_ticks"][diff]
    min_ms = PARAMS["min_ioi_ms"][diff]
    if min_t or min_ms:
        idx = [i for i in range(n) if keep[i]]
        changed = True
        while changed:
            changed = False
            idx = [i for i in range(n) if keep[i]]
            for a, b in zip(idx, idx[1:]):
                ta, tb = int(parent[a][0]), int(parent[b][0])
                if tb - ta < min_t or 1000 * (tm.tick_to_sec(tb) - tm.tick_to_sec(ta)) < min_ms:
                    drop = a if p[a] < p[b] else b
                    keep[drop] = False
                    changed = True
                    break
    if PARAMS["accent_swap"].get(diff):
        _keep_accents(parent, keep, p, tm, by_bar, min_t, min_ms)
    # never leave a stretch of parent music empty: every parent bar with gems keeps at least
    # one gem unless a neighbouring child bar already has gems (per empty_bars)
    eb = PARAMS["empty_bars"][diff]
    bars = sorted(by_bar)
    child_has = {b: any(keep[i] for i in by_bar[b]) for b in bars}
    for b in bars:
        if child_has[b]:
            continue
        near = [child_has.get(b + k, False) for k in range(-eb, eb + 1) if k]
        if eb == 1 or not any(near):
            # keep the most probable gem (prefer the earliest on ties)
            best = max(by_bar[b], key=lambda i: (p[i], -i))
            keep[best] = True
            child_has[b] = True
    if not keep.any():
        keep[int(np.argmax(p))] = True
    return [i for i in range(n) if keep[i]]


def _keep_accents(parent, keep, p, tm, by_bar, min_t, min_ms) -> None:
    """A bar whose accents (chords among single notes, or notes held a beat or more among short
    ones) all fall out while lighter gems of the same bar survive swaps its weakest survivor for
    its most probable accent (the off-beat stab of a chug is the hook, not the light strum on
    the beat), when the spacing rules allow it. In place on `keep`."""
    n = len(parent)
    for b, idx in by_bar.items():
        sizes = {len(canon(parent[i][2])) for i in idx}
        held = {i for i in idx if int(parent[i][1]) >= tm.beat_len_at(int(parent[i][0]))}
        acc = [i for i in idx if (len(sizes) > 1 and len(canon(parent[i][2])) > 1) or
               (held and len(held) < len(idx) and i in held)]
        if not acc or any(keep[i] for i in acc):
            continue
        light = [i for i in idx if keep[i] and i not in acc]
        if not light:
            continue
        def close(i, j):
            ti, tj = int(parent[i][0]), int(parent[j][0])
            return abs(tj - ti) < min_t or 1000 * abs(tm.tick_to_sec(tj) - tm.tick_to_sec(ti)) < min_ms

        for a in sorted(acc, key=lambda i: (-p[i], i)):
            clash = [j for j in range(n) if j != a and keep[j] and close(a, j)]
            if any(j in acc or j not in idx for j in clash):
                continue                      # only light gems of this bar may give way
            drop = clash or [min(light, key=lambda i: (p[i], i))]
            for j in drop:
                keep[j] = False
            keep[a] = True
            break


def _fix_chord(lanes: str, diff: str, prev_lanes: str | None = None) -> str:
    s = canon(lanes)
    if chord_legal(s, diff):
        return s
    li = [LIDX[c] for c in s]
    if diff == "E":
        return LANES[li[0]]
    if len(li) > 2:
        li = [li[0], li[-1]]
    lo, hi = li[0], li[-1]
    if diff == "X":
        return LANES[lo] + LANES[min(hi, 3)] if lo == 0 else LANES[max(lo, 1)] + LANES[hi]
    cand = LANES[lo] + LANES[hi]
    if chord_legal(cand, diff):
        return cand
    # Hard: G+O -> R+O ; Medium: G+B -> G+Y, G+O -> G+Y / R+Y, R+O -> R+B
    width = hi - lo
    for w in range(min(width, 2), 0, -1):
        c = LANES[lo] + LANES[lo + w]
        if chord_legal(c, diff):
            alt = LANES[hi - w] + LANES[hi]
            if diff == "H" and chord_legal(alt, diff):
                return alt
            return c
    return LANES[lo]


# ----------------------------------------------------------------------------- lanes
def lanes_from(idx) -> str:
    return "".join(LANES[i] for i in sorted(set(idx)))


def _ranked(model_key, diff, F):
    M = _model()
    if M is None or diff not in M.get(model_key, {}):
        return None
    from rb3f.chart.five_gbm import predict_proba
    mod = M[model_key][diff]
    pr = predict_proba(mod, F)
    cl = mod["classes"]
    return [[(cl[k], float(pr[i, k])) for k in np.argsort(-pr[i])] for i in range(len(F))]


def _assign_lanes(child, x_lanes, part, diff) -> list[str]:
    """Lanes of the selected gems from their Expert lanes: a root offset (window shift) and a
    chord width, each predicted by a fitted model from the local Expert lane range; then the
    difficulty window, chord legality and the direction of motion are enforced."""
    n = len(child)
    if n == 0:
        return []
    top = 4 if (part == "keys" or diff == "H") else PARAMS["top_lane"][diff]
    F = lane_features(child, x_lanes, part)
    use = PARAMS["use_lane_models"][diff]
    shifts = _ranked("shift", diff, F) if use else None
    widths = _ranked("width", diff, F) if diff != "E" and use else None
    out = []
    prev = None
    for i in range(n):
        xl = [LIDX[c] for c in x_lanes[i]]
        xr, xw = xl[0], xl[-1] - xl[0]
        if diff == "E":
            wc = [(0, 1.0)]
        elif len(xl) == 1:
            wc = [(0, 1.0)]
        elif widths is not None:
            wc = [(w, p) for w, p in widths[i] if w <= xw]
        else:
            wc = [(xw, 1.0), (1, 0.5), (0, 0.1)]
        sc = shifts[i] if shifts is not None else [(min(0, top - xl[-1]) if diff != "H" else 0, 1.0)] + \
            [(s, 0.01) for s in (0, -1, -2, 1, -3)]
        best = None
        for s, ps in sc:
            r = xr + s
            if r < 0:
                continue
            for w, pw in wc:
                if r + w > top:
                    continue
                lanes = LANES[r] + (LANES[r + w] if w else "")
                if not chord_legal(lanes, diff):
                    continue
                score = ps * pw
                # direction of motion versus the previous gem
                if prev is not None:
                    dx = xr - LIDX[x_lanes[i - 1][0]]
                    dc = r - LIDX[prev[0]]
                    if dx and (dc == 0 or (dc > 0) != (dx > 0)):
                        score *= PARAMS["dir_penalty"]
                    elif not dx and x_lanes[i] == x_lanes[i - 1] and lanes != prev:
                        score *= PARAMS["same_penalty"]
                if best is None or score > best[0]:
                    best = (score, lanes)
        if best is None:
            best = (0, LANES[min(top, max(0, xr))])
        out.append(best[1])
        prev = best[1]
    return out


def _regions(child, tm, gap_beats: float = 2.0, max_bars: int = 4) -> list[list[int]]:
    """Runs of child gems split at rests >= gap_beats and every max_bars bars."""
    out, cur, b0 = [], [], None
    for i, g in enumerate(child):
        t = int(g[0])
        if cur:
            prev = int(child[cur[-1]][0])
            if t - prev >= gap_beats * tm.beat_len_at(prev) or tm.bar_of(t) - b0 >= max_bars:
                out.append(cur)
                cur = []
        if not cur:
            b0 = tm.bar_of(t)
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def _region_lanes(child, x_lanes, part, diff, tm) -> list[str]:
    """Medium / Easy lanes from one monotone Expert-lane -> child-lane map per region (a phrase
    of up to 4 bars): the same Expert lane (= the same pitch, the Expert map is stable) gets the
    same lane, a higher Expert lane never a lower one, the same chord the same voicing. Among all
    monotone maps into the difficulty's window the one with the best fitted-model score wins
    (sum of log P(shift) of the lane-shift model per gem), minus REGION_PARAMS["flat"] per move
    that the map flattens and ["dir"] when the step into the region breaks the direction; the
    previous region's map is kept when it scores within ["hyst"] of the best (no needless
    window moves)."""
    import itertools
    import math

    n = len(child)
    if n == 0:
        return []
    top = 4 if part == "keys" else PARAMS["top_lane"][diff]
    use = PARAMS["use_lane_models"][diff]
    F = lane_features(child, x_lanes, part)
    shifts = _ranked("shift", diff, F) if use else None
    probs = [dict(s) for s in shifts] if shifts is not None else None
    RP = REGION_PARAMS
    xr = [LIDX[l[0]] for l in x_lanes]
    xt = [LIDX[l[-1]] for l in x_lanes]
    out = [""] * n
    prev_map = None
    prev = None                          # (expert root, child root) of the previous gem
    for reg in _regions(child, tm):
        U = sorted({LIDX[c] for i in reg for c in x_lanes[i]})

        def score(f):
            sc = 0.0
            for k, i in enumerate(reg):
                s = f[xr[i]] - xr[i]
                p = probs[i].get(s, 0.0) if probs is not None else (1.0 if s == min(0, top - xt[i]) else 0.3)
                sc += math.log(max(p, 1e-3))
                if diff != "E" and xt[i] != xr[i] and f[xt[i]] == f[xr[i]]:
                    sc -= RP["chord"]           # an Expert chord would collapse to one note
                if k:
                    j = reg[k - 1]
                    if xr[i] != xr[j] and f[xr[i]] == f[xr[j]]:
                        sc -= RP["flat"]
            if prev is not None:
                dx = xr[reg[0]] - prev[0]
                dc = f[xr[reg[0]]] - prev[1]
                if dx and (dc == 0 or (dc > 0) != (dx > 0)):
                    sc -= RP["dir"]
                elif not dx and dc:
                    sc -= RP["flat"]
            return sc + 0.01 * len(set(f.values()))

        best, best_f = None, None
        for vals in itertools.combinations_with_replacement(range(top + 1), len(U)):
            f = dict(zip(U, vals))
            sc = score(f)
            if best is None or sc > best + 1e-9:
                best, best_f = sc, f
        if prev_map is not None and all(u in prev_map for u in U):
            f0 = {u: prev_map[u] for u in U}
            if score(f0) >= best - RP["hyst"]:
                best_f = f0
        f = best_f
        for i in reg:
            r = f[xr[i]]
            if diff == "E" or len(x_lanes[i]) == 1:
                out[i] = LANES[r]
            else:
                t = f[xt[i]]
                out[i] = LANES[r] + LANES[t] if t > r else LANES[r]
            prev = (xr[i], r)
        prev_map = {**(prev_map or {}), **f}
    return out


CHILD_RUN_MAX = {"H": 99, "M": 12, "E": 10}


def _break_child_runs(lanes, x_lanes, diff, top) -> list[str]:
    """Runs of identical child gems longer than CHILD_RUN_MAX[diff] that the reduction created
    (the Expert gems under them differ) get their Expert motion back: a gem whose Expert root is
    above the run's most common Expert root moves one lane up, below one lane down (when the
    lane exists in the window). Runs that are identical on Expert stay."""
    from collections import Counter

    out = list(lanes)
    n = len(out)
    lim = CHILD_RUN_MAX.get(diff, 99)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and out[j + 1] == out[i]:
            j += 1
        if j - i + 1 > lim:
            run = list(range(i, j + 1))
            xr = [LIDX[x_lanes[k][0]] for k in run]
            if len(set(xr)) > 1:
                main = Counter(xr).most_common(1)[0][0]
                for k, r in zip(run, xr):
                    if r == main:
                        continue
                    d = 1 if r > main else -1
                    li = [LIDX[c] for c in out[k]]
                    nl = [x + d for x in li]
                    if min(nl) >= 0 and max(nl) <= top:
                        out[k] = lanes_from(nl)
        i = j + 1
    return out


def _stamp_lanes(child, lanes, x_lanes, tm) -> list[str]:
    """Bars whose selected gems and Expert lanes are identical get identical lanes (the first
    instance's choice), so a repeated riff reduces the same way every time."""
    by_bar = defaultdict(list)
    for i, g in enumerate(child):
        by_bar[tm.bar_of(int(g[0]))].append(i)
    first = {}
    out = list(lanes)
    for bar in sorted(by_bar):
        idx = by_bar[bar]
        b0 = tm.bar_start_tick(bar)
        key = tuple((int(child[i][0]) - b0, x_lanes[i]) for i in idx)
        if key in first:
            src = first[key]
            for i, j in zip(idx, src):
                out[i] = lanes[j]
        else:
            first[key] = idx
    return out


# ----------------------------------------------------------------------------- sustains / flags
def _sustains(child, diff, tm) -> list[list]:
    out = []
    smin = PARAMS["sustain_min"][diff]
    smin_ms = PARAMS["sustain_min_ms"][diff]
    gap = PARAMS["sustain_gap"][diff]
    stub = PARAMS["sustain_stub"][diff]
    for i, g in enumerate(child):
        t, d = int(g[0]), int(g[1])
        if d > 0:
            if d < smin or 1000 * tm.duration_sec(t, d) < smin_ms:
                d = 0
        if d > 0 and i + 1 < len(child):
            nxt = int(child[i + 1][0])
            if t + d > nxt - gap:
                d = nxt - gap - t
            if d < stub or d <= SIXTEENTH:
                d = 0
        out.append([t, max(0, d), g[2], g[3]])
    return out


def _flags(child, diff, part="guitar") -> list[list]:
    """Medium/Easy: no forced HOPOs. Guitar/bass get force-strum on every gem (Harmonix lays
    strum spans over 100 % of Medium/Easy, CORPUS_FINDINGS §1); keys (0 % strum spans in the
    corpus) only where an auto-HOPO would otherwise appear."""
    out = []
    prev = None
    for g in child:
        fl = g[3]
        if diff in "ME":
            fl = "s" if (part != "keys" or is_natural_hopo(prev, g)) else ""
        elif diff == "H":
            if "h" in fl and len(g[2]) > 1 and prev is not None and len(prev[2]) > 1:
                fl = ""          # chord-to-chord HOPOs are reduced on Hard
        out.append([g[0], g[1], g[2], fl])
        prev = g
    return out


def _cover_colours(child, x_lanes_used: set, diff, part, parent_map, tm=None) -> list[list]:
    """Every colour used on Expert appears at least once (authoring reference §2.4), when this
    can be done without breaking the contour: the colour goes on a single note that is a local
    extreme in its direction (both neighbours stay on its side) and whose Expert lane reaches
    the colour (`parent_map`: tick -> Expert lanes); the best candidate is the one whose Expert
    lane is furthest out, then the longest held, then the latest. All colours missing at once
    are placed from the nearest to the furthest, so a lane two away can follow a lane one away."""
    child = [list(g) for g in child]
    for _round in range(2):
        have = set("".join(g[2] for g in child))
        missing = [c for c in LANES if c in x_lanes_used and c not in have]
        if not missing:
            break
        for c in missing:
            ci = LIDX[c]
            best = None
            for i, g in enumerate(child):
                if len(g[2]) != 1:
                    continue
                cur = LIDX[g[2]]
                if cur == ci:
                    continue
                up = ci > cur
                xl = parent_map.get(int(g[0]), g[2])
                xe = LIDX[xl[-1]] if up else LIDX[xl[0]]
                if (up and xe < ci) or (not up and xe > ci):
                    continue
                nb = [child[j][2] for j in (i - 1, i + 1) if 0 <= j < len(child)]
                if up and any(LIDX[x[-1]] >= cur for x in nb):
                    continue
                if not up and any(LIDX[x[0]] <= cur for x in nb):
                    continue
                score = (abs(xe - cur), -abs(ci - cur), g[1], i)
                if best is None or score > best[0]:
                    best = (score, i)
            if best is not None:
                i0 = best[1]
                old_l, xl0 = child[i0][2], parent_map.get(int(child[i0][0]))
                reg = next((r for r in _regions(child, tm) if i0 in r), [i0]) if tm is not None else [i0]
                for i in reg:          # the same Expert lane keeps one lane inside the region
                    if child[i][2] == old_l and parent_map.get(int(child[i][0])) == xl0:
                        child[i][2] = c
    return child


# ----------------------------------------------------------------------------- main
def reduce_step(parent, tm, part: str, diff: str, xgems=None, oracle=None) -> list[list]:
    parent = as_lists(parent)
    xgems = as_lists(xgems) if xgems is not None else parent
    idx = _select(parent, tm, part, diff, xgems, oracle)
    child = [list(parent[i]) for i in idx]
    xmap = {int(g[0]): g[2] for g in xgems}
    xl = [xmap.get(int(g[0]), g[2]) for g in child]
    if PARAMS["region_lanes"].get(diff):
        lanes = _region_lanes(child, xl, part, diff, tm)
    else:
        lanes = _assign_lanes(child, xl, part, diff)
    lanes = _break_child_runs(lanes, xl, diff, 4 if (part == "keys" or diff == "H") else PARAMS["top_lane"][diff])
    lanes = _stamp_lanes(child, lanes, xl, tm)
    lanes = [_fix_chord(l, diff) for l in lanes]
    for g, l in zip(child, lanes):
        g[2] = l
    child = _sustains(child, diff, tm)
    used = set("".join(g[2] for g in xgems))
    child = _cover_colours(child, used, diff, part, xmap, tm)
    child = _flags(child, diff, part)
    return as_lists(child)


PHRASE_MIN_GEMS = {"H": 3, "M": 3, "E": 2}      # Harmonix: 98 / 90 / 95 % of phrases have at least this


def fill_phrases(diffs: dict, spans, tm, part: str, min_gems: dict | None = None) -> dict:
    """Make every span (overdrive phrase) playable on every lower difficulty: a span with fewer
    than `min_gems[d]` gems (and none held a beat or more) gets gems of the difficulty above put
    back, strongest metric position first, within the difficulty's spacing rules. A re-added
    gem takes the lanes of the nearest child gem that has the same Expert lanes (so one pitch
    keeps one lane), else the parent's lanes clamped into the window and made legal.
    `diffs` = {"X", "H", "M", "E": gem lists}; returns new {"H", "M", "E"}. For the chart
    pipeline to call after overdrive placement (spans = [(tick, dur)])."""
    min_gems = min_gems or PHRASE_MIN_GEMS
    X = as_lists(diffs["X"])
    xmap = {int(g[0]): canon(g[2]) for g in X}
    out = {}
    parent = X
    W = {"downbeat": 4, "beat": 3, "8th": 2, "16th": 1, "triplet": 1}
    for d in "HME":
        child = as_lists(diffs[d])
        top = 4 if (part == "keys" or d == "H") else PARAMS["top_lane"][d]
        for t0, dur in sorted((int(s[0]), int(s[1])) for s in spans):
            t1 = t0 + max(1, dur)
            inside = [g for g in child if t0 <= g[0] < t1]
            if len(inside) >= min_gems[d] or any(g[1] >= tm.beat_len_at(g[0]) for g in inside):
                continue
            have = {g[0] for g in child}
            cand = [g for g in parent if t0 <= g[0] < t1 and g[0] not in have]
            cand.sort(key=lambda g: (-W.get(tm.metric_level(g[0]), 0), g[0]))
            for g in cand:
                if len([x for x in child if t0 <= x[0] < t1]) >= min_gems[d]:
                    break
                ts = sorted(x[0] for x in child)
                k = int(np.searchsorted(ts, g[0]))
                ok = True
                for j in (k - 1, k):
                    if 0 <= j < len(ts):
                        dt = abs(ts[j] - g[0])
                        ms = 1000 * abs(tm.tick_to_sec(ts[j]) - tm.tick_to_sec(g[0]))
                        if dt < max(PARAMS["min_ioi_ticks"][d], 120) or ms < PARAMS["min_ioi_ms"][d]:
                            ok = False
                if not ok:
                    continue
                xl = xmap.get(g[0], g[2])
                same = [x for x in child if xmap.get(x[0]) == xl]
                if same:
                    lanes = min(same, key=lambda x: abs(x[0] - g[0]))[2]
                else:
                    lanes = lanes_from([min(top, LIDX[c]) for c in canon(g[2])])
                if d == "E":
                    lanes = lanes[0]
                child.append([g[0], 0, _fix_chord(lanes, d), "s" if d in "ME" and part != "keys" else ""])
                child.sort(key=lambda x: x[0])
        child = _sustains(as_lists(child), d, tm)
        out[d] = as_lists(child)
        parent = out[d]
    return out


def reduce_all(expert_gems: list, tempo_map, part: str, sections=None, _oracle=None) -> dict:
    """Expert gems -> {"H": [...], "M": [...], "E": [...]} in chart.json form.

    `sections` is accepted for interface stability (section starts are not yet used: the
    fitted models already keep section downbeats at 95-98 %)."""
    X = as_lists(expert_gems)
    X = [[t, d, _fix_chord(l, "X"), f] for t, d, l, f in X]
    out = {}
    parent = X
    for d in "HME":
        out[d] = reduce_step(parent, tempo_map, part, d, X, None if _oracle is None else _oracle.get(d))
        parent = out[d]
    return out
