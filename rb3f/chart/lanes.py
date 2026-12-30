"""Lane assignment for five-lane Expert charts (DESIGN §6.3, CHARTER_GUIDE "Lanes follow the
melody's shape").

Input: quantised events with `extra["mp"]` (anchor pitch: the note for single notes, the root
for chords), `extra["chord"]` (bool), `extra["span"]` (voicing span in semitones), strength.

* **Phrases**: split at rests >= 1 beat, at section starts and at most every 4 bars.
* **Rank map** inside a phrase: the distinct anchor pitches are placed left-to-right with an
  interval-aware spacing (1 lane for steps up to a major third, 2 for a fourth to a sixth,
  3 for a seventh/octave and more), compressed to the section's lane width (choruses and solos
  use all five lanes, other sections four) and offset by the phrase's register within the
  part (low phrases sit left, high phrases right). Same pitch = same lane in a phrase and the
  direction of motion is exact.
* **Wrapping**: when the phrase has more distinct pitches than lanes, lanes follow the
  sequence of intervals (1 lane per step, 2 for leaps) and wrap by two lanes at the edges
  (G-R-Y / R-Y-B / Y-B-O windows), so runs keep moving in the right direction.
* **Chords**: root lane = anchor (root) pitch rank, width 2 for open voicings (fifth or wider:
  GY / RB / YO), 1 for close ones (GR / RY / YB / BO). Three-note chords only for accents
  (the strongest few chord hits on section starts), never G+O.
* **Strum patterns**: runs of >= 4 identical chord gems are re-voiced by accent: strong strokes
  keep the chord, weak strokes become the chord's top or root note (root first when a bass note
  leads the change), so a strummed bar becomes chord / note figures instead of a wall.
"""
from __future__ import annotations

import numpy as np

LANES = "GRYBO"


def lane_gap(semitones: int, octave_gap: int = 2) -> int:
    """Lanes between two adjacent distinct pitches of a phrase. Harmonix Expert single-note
    steps are +-1 lane 48 %, +-2 17 %, +-3 6 % (CORPUS_FINDINGS §2): steps up to a fourth
    take one lane, larger leaps two, octaves `octave_gap` (3 on bass)."""
    a = abs(int(semitones))
    if a == 0:
        return 0
    if a <= 5:
        return 1
    if a < 12:
        return 2
    return octave_gap


def phrases(events, tm, section_starts: list[int], max_bars: int = 4, rest_beats: float = 1.0) -> list[list[int]]:
    out, cur = [], []
    ss = sorted(section_starts)
    si = 0
    start_bar = None
    for i, e in enumerate(events):
        brk = False
        if cur:
            prev = events[cur[-1]]
            bl = tm.beat_len_at(prev.tick)
            end = prev.tick + max(prev.extra.get("held_ticks", 0), 0)
            if e.tick - max(end, prev.tick) >= rest_beats * bl and e.tick - prev.tick >= 1.5 * bl:
                brk = True
            while si < len(ss) and ss[si] <= e.tick:
                if ss[si] > prev.tick:
                    brk = True
                si += 1
            if tm.bar_of(e.tick) - start_bar >= max_bars:
                brk = True
        else:
            while si < len(ss) and ss[si] <= e.tick:
                si += 1
        if brk:
            out.append(cur)
            cur = []
        if not cur:
            start_bar = tm.bar_of(e.tick)
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def rank_map(pitches: list[int], width: int, register: float, reserve_top: dict | None = None,
             octave_gap: int = 2) -> dict | None:
    """pitch -> lane for a phrase with <= width distinct pitches, else None. `reserve_top`
    {pitch: lanes needed above the root} keeps room for chord widths."""
    u = sorted(set(pitches))
    if len(u) > width:
        return None
    if len(u) == 1:
        span = [0]
    else:
        gaps = [lane_gap(b - a, octave_gap) for a, b in zip(u, u[1:])]
        need = (reserve_top or {}).get(u[-1], 0)
        # compress the largest gaps first until it fits
        while sum(gaps) + need > width - 1 and max(gaps) > 1:
            k = int(np.argmax(gaps))
            gaps[k] -= 1
        if sum(gaps) + need > width - 1:
            need = max(0, width - 1 - sum(gaps))
        span = [0]
        for g in gaps:
            span.append(span[-1] + g)
    res = reserve_top or {}
    used = max(s + res.get(p, 0) for p, s in zip(u, span))
    if width >= 5:
        lo_a, hi_a = 0, 4
    else:
        lo_a, hi_a = (1, 4) if register > 0.5 else (0, 3)
    room = (hi_a - lo_a) - used
    if room < 0:
        lo_a, room = 0, max(0, 4 - used)
    off = lo_a + int(round(register * room))
    return {p: min(4, s + off) for p, s in zip(u, span)}


def _greedy_windows(pitches: list[int], idx: list[int], width: int) -> list[list[int]]:
    out, cur, seen = [], [], set()
    for i in idx:
        p = pitches[i]
        if cur and p not in seen and len(seen) >= width:
            out.append(cur)
            cur, seen = [], set()
        cur.append(i)
        seen.add(p)
    if cur:
        out.append(cur)
    return out


def windowed_lanes(pitches: list[int], groups: list[list[int]], width: int = 5, reserve: dict | None = None,
                   octave_gap: int = 2) -> list[int]:
    """Wrapping for phrases with more distinct pitches than lanes: each group (a bar, or a
    greedy run of <= width distinct pitches) gets its own rank map placed by its register within
    the whole phrase (so the hand moves with the line: G-R-Y / R-Y-B / Y-B-O windows), then each
    window is nudged so the step from the previous window keeps the pitch direction."""
    n = len(pitches)
    out = [0] * n
    lo, hi = min(pitches), max(pitches)
    windows = []
    for g in groups:
        windows.extend(_greedy_windows(pitches, g, width))
    prev_last = None
    for w in windows:
        ps = [pitches[i] for i in w]
        reg = ((float(np.mean(ps)) - lo) / (hi - lo)) if hi > lo else 0.5
        m = rank_map(ps, width, reg, reserve, octave_gap) or {p: 2 for p in ps}
        lanes = [m[p] for p in ps]
        if prev_last is not None:
            pp, pl = pitches[prev_last], out[prev_last]
            d = ps[0] - pp

            def ok(k):
                l0 = lanes[0] + k
                return (d > 0 and l0 > pl) or (d < 0 and l0 < pl) or (d == 0 and l0 == pl)

            if not ok(0):
                need = [(reserve or {}).get(p, 0) for p in ps]
                for k in sorted(range(-4, 5), key=abs):
                    if all(0 <= x + k and x + k + r <= 4 for x, r in zip(lanes, need)) and ok(k):
                        lanes = [x + k for x in lanes]
                        break
        for i, l in zip(w, lanes):
            out[i] = l
        prev_last = w[-1]
    return out


def wrap_lanes(pitches: list[int], register: float = 0.5) -> list[int]:
    """Lanes for a line with more than five distinct pitches (greedy windows)."""
    if not pitches:
        return []
    return windowed_lanes(list(pitches), [list(range(len(pitches)))])


def chord_width(e) -> int:
    return 2 if e.extra.get("span", 0) >= 7 else 1


# ----------------------------------------------------------------------------- stable pitch maps
FLAT_SHARE_MAX = 0.04       # a song-wide map may flatten at most this share of the melodic moves
GROUP_FLAT_SHARE_MAX = 0.10 # ... a section-group map this share (else moving windows)
W_SPACING = 0.25            # cost per lane of deviation from the interval-aware spacing
MERGE_COST = 1.0            # cost of sharing a lane between two neighbouring pitches (as one flat move)


def _pair_counts(seqs: list[list[int]]) -> dict:
    """Weighted counts of nearby distinct pitch pairs inside phrases: consecutive notes 1.0,
    one note apart 0.75 (both would look flat if mapped to one lane). Keys (lo, hi)."""
    c: dict = {}
    for s in seqs:
        for k in range(len(s)):
            for d, w in ((1, 1.0), (2, 0.75)):
                if k + d < len(s) and s[k] != s[k + d]:
                    a, b = sorted((s[k], s[k + d]))
                    c[(a, b)] = c.get((a, b), 0.0) + w
    return c


def fit_monotone(seqs: list[list[int]], need: dict | None = None, width: int = 5, octave_gap: int = 2,
                 register: float = 0.5, max_flat: float = FLAT_SHARE_MAX) -> dict | None:
    """One pitch -> lane map for a whole passage (DESIGN §6.3: same pitch = same colour, higher
    pitch never further left). `seqs` are the anchor-pitch sequences of its phrases.

    The map is monotone: distinct pitches are placed left to right, adjacent pitches may share a
    lane only when they rarely sound next to each other (the cost is the number of nearby moves
    that would look flat, `_pair_counts`); lane steps follow the interval (lane_gap) as far as
    the width allows. Solved exactly by dynamic programming over runs of merged pitches.
    `need` = lanes needed above a pitch (chord width). Returns None when the best map still
    flattens more than `max_flat` of the moves (the passage needs moving windows instead)."""
    u = sorted({p for s in seqs for p in s})
    if not u:
        return {}
    need = need or {}
    n = len(u)
    ix = {p: i for i, p in enumerate(u)}
    pairs = _pair_counts([[ix[p] for p in s] for s in seqs])
    total = sum(pairs.values())
    # flat[a][b]: cost of one lane for pitches a..b
    flat = [[0.0] * n for _ in range(n)]
    mcost = [[0.0] * n for _ in range(n)]       # flat + MERGE_COST per merged neighbour
    for a in range(n):
        acc = 0.0
        for b in range(a, n):
            acc += sum(pairs.get((k, b), 0.0) for k in range(a, b))
            flat[a][b] = acc
            mcost[a][b] = acc + MERGE_COST * (b - a)
    adj = [pairs.get((i, i + 1), 0.0) for i in range(n - 1)]
    want = [lane_gap(u[i + 1] - u[i], octave_gap) for i in range(n - 1)]
    nmax = [max(need.get(u[k], 0) for k in range(a, n)) for a in range(n)]
    INF = float("inf")
    top = width - 1
    # best[i][L] = (cost, back) for pitches 0..i-1 placed, last run on lane L
    best = [[(INF, None)] * width for _ in range(n + 1)]
    for j in range(n):                      # first run 0..j
        rn = max(need.get(u[k], 0) for k in range(0, j + 1))
        for L in range(width):
            if L + rn > top:
                continue
            c = mcost[0][j]
            if c < best[j + 1][L][0]:
                best[j + 1][L] = (c, (0, None))
    for i in range(1, n):
        for L in range(width):
            c0 = best[i][L][0]
            if c0 == INF:
                continue
            for j in range(i, n):
                rn = max(need.get(u[k], 0) for k in range(i, j + 1))
                for L2 in range(L + 1, width):
                    if L2 + rn > top:
                        break
                    sp = W_SPACING * abs((L2 - L) - want[i - 1]) * (1.0 + adj[i - 1])
                    c = c0 + mcost[i][j] + sp
                    if c < best[j + 1][L2][0]:
                        best[j + 1][L2] = (c, (i, L))
    end = min(range(width), key=lambda L: (best[n][L][0], L))
    if best[n][end][0] == INF:
        return None
    lanes = [0] * n
    k, L = n, end
    flat_cost = 0.0
    while k > 0:
        _c, (i, Lp) = best[k][L]
        for m in range(i, k):
            lanes[m] = L
        flat_cost += flat[i][k - 1]
        k, L = i, (Lp if Lp is not None else 0)
    if total and flat_cost > max_flat * total:
        return None
    # place the map by register inside the lanes it leaves free
    lo, hi = min(lanes), max(lanes[m] + need.get(u[m], 0) for m in range(n))
    room = top - (hi - lo)
    off = int(round(register * room)) - lo
    return {p: lanes[ix[p]] + off for p in u}


def _from_memory(gp: list[int], memory: dict, need: dict, octave_gap: int) -> dict | None:
    """The window's map from the lanes its pitches had before, when that is still a legal,
    strictly increasing map: known pitches keep their lane, new ones slot in between their known
    neighbours (interval-aware step from the lower one). None when it does not fit."""
    u = sorted(set(gp))
    known = [p for p in u if p in memory]
    if not known:
        return None
    m = {p: memory[p] for p in known}
    if any(m[a] >= m[b] for a, b in zip(known, known[1:])):
        return None
    for p in u:
        if p in m:
            continue
        lo = max([q for q in m if q < p], default=None)
        hi = min([q for q in m if q > p], default=None)
        lo_l = m[lo] + 1 if lo is not None else 0
        hi_l = m[hi] - 1 if hi is not None else 4
        if lo_l > hi_l:
            return None
        want = m[lo] + lane_gap(p - lo, octave_gap) if lo is not None else m[hi] - lane_gap(hi - p, octave_gap)
        m[p] = max(lo_l, min(hi_l, want))
    if any(m[p] + need.get(p, 0) > 4 or m[p] < 0 for p in u):
        return None
    return m


def sticky_windows(phrases_pitches: list[list[int]], need: dict | None = None, register: float = 0.5,
                   bar_groups: list | None = None, octave_gap: int = 2) -> list[list[int]]:
    """Lanes for passages too wide for one map. Each phrase (or, when a phrase has more than
    five distinct pitches, each bar / greedy run of five) gets its own interval-aware rank map;
    the map is then shifted so that as many of its notes as possible keep the lane their pitch
    had last time (the window moves only when the range demands it), with the step from the
    previous window keeping the direction of the pitch motion."""
    need = need or {}
    out = []
    memory: dict = {}                      # pitch -> lane it was last charted on
    prev_last = None                       # (pitch, lane)
    for k, ps in enumerate(phrases_pitches):
        lanes = [0] * len(ps)
        bars = (bar_groups[k] if bar_groups else None) or [0] * len(ps)
        groups = [list(range(len(ps)))]
        if len(set(ps)) > 5:
            groups, cur, cb = [], [], None
            for i, b in enumerate(bars):
                if cur and b != cb:
                    groups.append(cur)
                    cur = []
                cur.append(i)
                cb = b
            if cur:
                groups.append(cur)
            fine = []
            for g in groups:
                fine.extend([[g[j] for j in w] for w in _greedy_windows([ps[i] for i in g], list(range(len(g))), 5)])
            groups = fine
        for g in groups:
            gp = [ps[i] for i in g]
            m = _from_memory(gp, memory, need, octave_gap) or rank_map(gp, 5, register, need, octave_gap) \
                or {p: 2 for p in gp}
            base = [m[p] for p in gp]
            lo_s = -min(base)
            hi_s = 4 - max(b + need.get(p, 0) for b, p in zip(base, gp))
            cands = list(range(lo_s, hi_s + 1)) or [0]

            def direction_ok(sh):
                if prev_last is None:
                    return True
                pp, pl = prev_last
                d, l0 = gp[0] - pp, base[0] + sh
                return (d > 0 and l0 > pl) or (d < 0 and l0 < pl) or (d == 0 and l0 == pl)

            def score(sh):
                keep = sum(1 for b, p in zip(base, gp) if memory.get(p) == b + sh)
                return (direction_ok(sh), keep, -abs(sh))

            sh = max(cands, key=score)
            ln = [max(0, min(4, b + sh)) for b in base]
            for i, l in zip(g, ln):
                lanes[i] = l
            for p, l in zip(gp, ln):
                memory[p] = l
            prev_last = (gp[-1], ln[-1])
        out.append(lanes)
    return out


def assign_stable(events, tm, part: str, section_info, register_of, group_of=None, report=None) -> list[str]:
    """Lanes with a stable pitch -> lane mapping (see module doc and FIVELANE_NOTES §1 step 6):

    1. one monotone map for the whole part when it fits five lanes with almost no flattened
       moves (`fit_monotone`) - a line built on a few pitches keeps one lane per pitch all song;
    2. else one map per section group (all repeats of a section share it);
    3. else sticky ladder windows inside the group (`sticky_windows`): the window moves only when
       a phrase's range does not fit the current one.
    Chords: root lane from the map, width 2 for open voicings (fifth or wider), else 1."""
    n = len(events)
    lanes = [""] * n
    if not n:
        return lanes
    og = 3 if part == "bass" else 2
    starts = [s for s in section_info("starts")]
    phs = phrases(events, tm, starts)
    need = {}
    for e in events:
        if e.extra.get("chord") and part != "bass":
            need[e.extra["mp"]] = max(need.get(e.extra["mp"], 0), chord_width(e))
    seqs = [[events[i].extra["mp"] for i in ph] for ph in phs]
    roots = [None] * n
    how = {}
    # chords narrowed to one lane above the root may be needed to keep the roots apart
    need1 = {p: min(1, w) for p, w in need.items()}
    m = fit_monotone(seqs, need, 5, og, 0.5)
    if m is None and need:
        m = fit_monotone(seqs, need1, 5, og, 0.5)
    if m is not None:
        for ph in phs:
            for i in ph:
                roots[i] = m[events[i].extra["mp"]]
        how["part"] = "one map"
    else:
        gkey = (lambda t: group_of(t)) if group_of else (lambda t: section_info(t).get("label"))
        by_g: dict = {}
        for ph in phs:
            by_g.setdefault(gkey(events[ph[0]].tick), []).append(ph)
        for g, gph in by_g.items():
            gseq = [[events[i].extra["mp"] for i in ph] for ph in gph]
            width = section_info(events[gph[0][0]].tick).get("width", 5)
            reg = float(np.mean([register_of(p) for s in gseq for p in s]))
            gm = None
            # the section's own width (4 lanes outside choruses) only when it costs (almost) no
            # flattening; otherwise all five lanes with up to GROUP_FLAT_SHARE_MAX flattened moves
            for w, mf, nd in ((width, FLAT_SHARE_MAX, need), (5, FLAT_SHARE_MAX, need1),
                              (5, GROUP_FLAT_SHARE_MAX, need), (5, GROUP_FLAT_SHARE_MAX, need1)):
                gm = fit_monotone(gseq, nd, w, og, reg, mf)
                if gm is not None:
                    break
            if gm is not None:
                for ph in gph:
                    for i in ph:
                        roots[i] = gm[events[i].extra["mp"]]
                how[str(g)] = "group map"
                continue
            bars = [[tm.bar_of(events[i].tick) for i in ph] for ph in gph]
            res = sticky_windows(gseq, need, reg, bars, og)
            for ph, ls in zip(gph, res):
                for i, l in zip(ph, ls):
                    roots[i] = l
            how[str(g)] = "windows"
    for i, e in enumerate(events):
        r = int(roots[i])
        if e.extra.get("chord") and part != "bass":
            w = chord_width(e)
            if r + w > 4:
                if 4 - r >= 1:
                    w = 4 - r
                else:
                    r = 4 - w
            lanes[i] = LANES[r] + LANES[r + w]
        else:
            lanes[i] = LANES[r]
    if report is not None:
        report["lane_maps"] = how
    return lanes


def pitch_lane_stability(events, lanes) -> float:
    """Share of gems on their anchor pitch's most common root lane (1.0 = one lane per pitch)."""
    from collections import Counter

    by_p: dict = {}
    for e, l in zip(events, lanes):
        by_p.setdefault(e.extra.get("mp"), Counter())[l[0]] += 1
    tot = sum(sum(c.values()) for c in by_p.values())
    return round(sum(max(c.values()) for c in by_p.values()) / tot, 3) if tot else 1.0


def assign(events, tm, part: str, section_info, register_of) -> list[str]:
    """Lanes for every event. `section_info(tick) -> dict(width=..)`; `register_of(pitch) -> 0..1`."""
    n = len(events)
    lanes = [""] * n
    starts = [s for s in section_info("starts")]
    for ph in phrases(events, tm, starts):
        info = section_info(events[ph[0]].tick)
        width = info.get("width", 5)
        anchors = [events[i].extra["mp"] for i in ph]
        reg = float(np.mean([register_of(p) for p in anchors]))
        chord_need = {}
        for i in ph:
            e = events[i]
            if e.extra.get("chord"):
                chord_need[e.extra["mp"]] = max(chord_need.get(e.extra["mp"], 0), chord_width(e))
        m = rank_map(anchors, width, reg, chord_need or None, 3 if part == "bass" else 2)
        if m is not None:
            roots = [m[p] for p in anchors]
        else:
            # one window per bar (bars keep their own shape -> motif consistency), greedy inside
            groups, cur, cb = [], [], None
            for k, i in enumerate(ph):
                b = tm.bar_of(events[i].tick)
                if cur and b != cb:
                    groups.append(cur)
                    cur = []
                cur.append(k)
                cb = b
            if cur:
                groups.append(cur)
            roots = windowed_lanes(anchors, groups, width, chord_need or None, 3 if part == "bass" else 2)
        for k, i in enumerate(ph):
            e = events[i]
            r = roots[k]
            if e.extra.get("chord") and part != "bass":
                w = chord_width(e)
                if r + w > 4:
                    if 4 - r >= 1:
                        w = 4 - r
                    else:
                        r = 4 - w
                lanes[i] = LANES[r] + LANES[r + w]
            else:
                lanes[i] = LANES[r]
    return lanes


def add_accents(events, lanes, part: str, tm, section_starts, share: float = 0.03) -> list[str]:
    """Three-note chords on the strongest chord hits that start a section or a phrase."""
    if part == "bass":
        return lanes
    cand = []
    ss = set(section_starts)
    for i, (e, l) in enumerate(zip(events, lanes)):
        if len(l) != 2:
            continue
        bar = tm.bar_of(e.tick)
        on_start = e.tick == tm.bar_start_tick(bar) and any(abs(e.tick - s) <= tm.beat_len_at(e.tick) for s in ss)
        prev_gap = e.tick - events[i - 1].tick if i else 10 ** 6
        score = e.strength + (0.5 if on_start else 0) + (0.2 if prev_gap >= 2 * tm.beat_len_at(e.tick) else 0) \
            + (0.2 if e.extra.get("held_ticks", 0) >= 2 * tm.beat_len_at(e.tick) else 0)
        cand.append((score, i))
    if not cand:
        return lanes
    k = max(0, int(share * len(events)))
    out = list(lanes)
    for score, i in sorted(cand, reverse=True)[:k]:
        if score < 1.1:
            break
        a, b = LANES.index(out[i][0]), LANES.index(out[i][1])
        if b - a == 2:
            new = LANES[a] + LANES[a + 1] + LANES[b]
        elif b + 1 <= 4 and not (a == 0 and b + 1 == 4):
            new = LANES[a] + LANES[b] + LANES[b + 1]
        elif a - 1 >= 0 and not (a - 1 == 0 and b == 4):
            new = LANES[a - 1] + LANES[a] + LANES[b]
        else:
            continue
        if "G" in new and "O" in new:
            continue
        out[i] = new
    return out


def strum_patterns(events, lanes, tm, min_run: int = 6, weak_pct: float = 35) -> list[str]:
    """Re-voice runs of identical chord gems by accent (see module doc)."""
    out = list(lanes)
    n = len(events)
    i = 0
    while i < n:
        if len(out[i]) < 2:
            i += 1
            continue
        j = i
        while j + 1 < n and out[j + 1] == out[i] and \
                events[j + 1].tick - events[j].tick <= tm.beat_len_at(events[j].tick):
            j += 1
        run = list(range(i, j + 1))
        if len(run) >= min_run:
            acc = []
            for k in run:
                e = events[k]
                bar, beat, frac = tm.bar_beat(e.tick)
                metric = 0.35 if frac < 1e-6 and beat == 1 else 0.25 if frac < 1e-6 else 0.1 if abs(frac - 0.5) < 1e-6 else 0.0
                acc.append(e.strength + metric)
            thr = float(np.percentile(acc, weak_pct))
            shape = out[i]
            root, top = shape[0], shape[-1]
            first = events[run[0]]
            bass_leads = first.extra.get("bass_leads", False)
            for n_k, (k, a) in enumerate(zip(run, acc)):
                e = events[k]
                if n_k == 0:
                    if bass_leads:
                        out[k] = root
                    continue
                if a >= thr:
                    continue
                # weak stroke: follow the voicing's top note when it is the stronger voice
                tp = e.extra.get("top_strong", True)
                out[k] = top if tp else root
            if bass_leads and len(run) > 1 and len(out[run[1]]) == 1:
                out[run[1]] = shape
        i = j + 1
    return out


def break_long_runs(events, lanes, max_run: int = 7, pedal_max: int = 24, tm=None, octave: int = 2) -> list[str]:
    """Identical-gem runs longer than `max_run` that hide real pitch motion (different anchor
    pitches merged onto one lane) get the moving notes back: a note above the run's main pitch
    moves one lane right, a note below one lane left. A run of one repeated pitch (a pedal, a
    chug) keeps its lane up to `pedal_max` gems (below the corpus p90 of the longest run per
    chart: guitar 27, bass 32, keys 16); a longer one is played root / octave: its off-beat gems
    (every gem not on a beat; every second gem when all are on beats) move `octave` lanes up
    (down when there is no room) - one fixed second lane for the run, as a bass octave figure."""
    from collections import Counter

    out = list(lanes)
    n = len(out)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and out[j + 1] == out[i]:
            j += 1
        if j - i + 1 > max_run:
            run = list(range(i, j + 1))
            anchors = [events[k].extra.get("mp") for k in run]
            if len(set(anchors)) > 1:
                main = Counter(anchors).most_common(1)[0][0]
                for k in run:
                    p = events[k].extra.get("mp")
                    if p == main:
                        continue
                    d = 1 if p > main else -1
                    li = [LANES.index(c) for c in out[k]]
                    nl = [x + d for x in li]
                    if min(nl) >= 0 and max(nl) <= 4:
                        out[k] = "".join(LANES[x] for x in nl)
            elif j - i + 1 > pedal_max:
                li = [LANES.index(c) for c in out[i]]
                d = octave if max(li) + octave <= 4 else -octave
                if min(li) + d >= 0:
                    offs = [tm is not None and tm.metric_level(events[k].tick) not in ("downbeat", "beat") for k in run]
                    if not any(offs):             # all on beats: every second gem instead
                        offs = [m % 2 == 1 for m in range(len(run))]
                    for k, off in zip(run, offs):
                        if off:
                            out[k] = "".join(LANES[x + d] for x in li)
        i = j + 1
    return out
