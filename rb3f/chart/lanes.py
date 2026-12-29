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


def break_long_runs(events, lanes, max_run: int = 7) -> list[str]:
    """Identical-gem runs longer than the corpus p90 are broken by moving every other weak gem
    of the run one lane towards the centre (pedal tones keep their first and accented notes)."""
    out = list(lanes)
    n = len(out)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and out[j + 1] == out[i]:
            j += 1
        if j - i + 1 > max_run:
            run = list(range(i, j + 1))
            s = sorted(run, key=lambda k: events[k].strength)
            weak = set(s[: len(run) // 3])
            for k in run[1::2]:
                if k not in weak:
                    continue
                l = out[k]
                li = [LANES.index(c) for c in l]
                d = 1 if li[0] < 2 else -1
                nl = [x + d for x in li]
                if min(nl) >= 0 and max(nl) <= 4:
                    out[k] = "".join(LANES[x] for x in nl)
        i = j + 1
    return out
