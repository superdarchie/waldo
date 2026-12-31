"""Overdrive phrases, unisons, drum fill (activation) lanes and vocal overdrive.

Rules (research/rb3_authoring_reference.md §3.4, §7; measured on the Harmonix corpus):
* about one phrase per 40 beats of the instrument's playing span (corpus median 42 beats),
  about one bar long (corpus: 4 beats in 70 % of phrases), evenly spread;
* unisons (guitar + bass + drums, keys when it plays there; identical spans) for about half
  the phrases, never in the last 12 bars; no phrase at all in the last 8 bars;
* every phrase holds at least one gem on every difficulty (phrases are part-level, so they
  are identical across difficulties by construction);
* drum fills: one bar long (two at >= 170 BPM, half a bar at < 70 BPM), ending exactly on the
  bar line where a gem (the activation note) sits, roughly every 4 bars (corpus median 4.7),
  preferring the drummer's real fills and section ends; never in, touching or right before an
  overdrive phrase, and not before the first phrase can have been earned;
* vocals: whole phrases, about one per 5 phrases, evenly spread, none in the last 8 bars.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict

from rb3f.model import DIFFS, Chart, DrumPart, FivePart, Span, VocalPart
from rb3f.timing import TempoMap

BEATS_PER_PHRASE = 40
NO_OD_LAST_BARS = 8
NO_UNISON_LAST_BARS = 12
UNISON_SHARE = 0.4            # corpus: 40 % of guitar phrases are full unisons
FILL_EVERY_BARS = 4
VOCAL_PHRASES_PER_OD = 5
INSTRUMENTS = ("guitar", "bass", "drums", "keys")


# ============================================================================ helpers
def _diff_ticks(part) -> dict[str, list[int]]:
    return {d: sorted(g.tick for g in part.diffs.get(d, [])) for d in DIFFS}


MIN_X_GEMS = 4                 # never a phrase on a bar with fewer Expert gems (a drums phrase
                               # over a drum rest held one Easy gem)
RICH_GEMS = {"H": 3, "M": 3, "E": 2}   # preferred: playable on every difficulty (five_qa.od_thin)


def bar_counts(part, tm: TempoMap) -> dict[str, dict[int, int]]:
    per: dict[str, dict[int, int]] = {}
    for d in DIFFS:
        c: dict[int, int] = defaultdict(int)
        for g in part.diffs.get(d, []):
            c[tm.bar_of(g.tick)] += 1
        per[d] = c
    return per


def min_x_gems(per_x: dict[int, int]) -> int:
    """MIN_X_GEMS, lowered for a sparse part to its own typical bar. A slow single-note part
    (two notes a bar) has no bar with four Expert gems, and a part without any overdrive phrase
    fails validation; the rule is there to keep phrases off bars far emptier than the part's norm."""
    vals = sorted(v for v in per_x.values() if v > 0)
    if not vals:
        return MIN_X_GEMS
    # the part's fuller bars (upper quartile), never below two gems while any bar has two
    thr = max(2, min(MIN_X_GEMS, vals[min(len(vals) - 1, (3 * len(vals)) // 4)]))
    return thr if vals[-1] >= thr else vals[-1]


def bars_with_gems(part, tm: TempoMap) -> dict[int, int]:
    """bar -> minimum gem count over the four difficulties (0 if any difficulty is empty there,
    or when Expert has fewer than MIN_X_GEMS gems there: such a bar never gets a phrase)."""
    per = bar_counts(part, tm)
    thr = min_x_gems(per["X"])
    return {b: (min(per[d].get(b, 0) for d in DIFFS) if per["X"][b] >= thr else 0) for b in per["X"]}


def bar_tiers(part, tm: TempoMap, orchestrated=None) -> dict[int, int]:
    """bar -> preference tier for a phrase (0 best): +2 when the part's gems there exist only as
    orchestrated filler (chart_report sources), +1 when a lower difficulty would hold fewer
    than RICH_GEMS. `_pick` takes the lowest tier within its search radius."""
    per = bar_counts(part, tm)
    orch = set(orchestrated or ())
    return {b: (2 if b in orch else 0) + (0 if all(per[d].get(b, 0) >= n for d, n in RICH_GEMS.items()) else 1)
            for b in per["X"]}


def _span_of_bar(tm: TempoMap, bar: int) -> Span:
    s, e = tm.bar_start_tick(bar), tm.bar_end_tick(bar)
    return Span(s, e - s)


def _beats_between(tm: TempoMap, t0: int, t1: int) -> float:
    n = 0
    for bar in range(tm.bar_of(t0), tm.bar_of(max(t0, t1 - 1)) + 1):
        n += sum(1 for b in tm.beat_ticks_in_bar(bar) if t0 <= b < t1)
    return float(n)


def _even_targets(first: int, last: int, n: int) -> list[float]:
    span = max(1, last - first + 1)
    return [first + (k + 0.5) * span / n for k in range(n)]


def _pick(cands: dict[int, int], target: float, taken: set[int], radius: float, min_gap: int,
          tiers: dict[int, int] | None = None) -> int | None:
    best, bscore = None, None
    for b, n in cands.items():
        if n <= 0 or abs(b - target) > radius:
            continue
        if any(abs(b - t) < min_gap for t in taken):
            continue
        score = (abs(b - target) / max(1.0, radius)) - 0.05 * min(n, 6) + 10.0 * (tiers or {}).get(b, 0)
        if bscore is None or score < bscore:
            best, bscore = b, score
    return best


# ============================================================================ instruments
def place_overdrive(chart: Chart, tm: TempoMap, parts=None, keep=(), fills_avoid=None, orchestrated=None) -> dict:
    """(Re)place overdrive on the given instrument parts (default: all present).

    `keep`: parts whose existing phrases must stay (used by `--only`: new phrases of the
    rebuilt part reuse their unison spans where possible). `orchestrated`: {part: bars} whose
    gems are orchestrated filler, not the part's own stem; within a phrase's search window a
    stem-based bar always wins over them, and a bar holding RICH_GEMS (H 3 / M 3 / E 2) wins
    over one that does not. A bar with fewer than MIN_X_GEMS Expert gems never gets a phrase.
    """
    present = [p for p in INSTRUMENTS if isinstance(chart.parts.get(p), (FivePart, DrumPart))
               and chart.parts[p].diffs.get("X")]
    todo = [p for p in (parts or present) if p in present]
    report: dict = {"parts": {}}
    if not todo:
        return report
    cand = {p: bars_with_gems(chart.parts[p], tm) for p in present}
    tiers = {p: bar_tiers(chart.parts[p], tm, (orchestrated or {}).get(p)) for p in present}
    last_bar = {p: max(cand[p]) for p in present}
    first_bar = {p: min(cand[p]) for p in present}
    song_last = max(last_bar.values())
    fill_bars = fills_avoid or set()
    want = {}
    for p in todo:
        gx = chart.parts[p].diffs["X"]
        beats = _beats_between(tm, gx[0].tick, gx[-1].tick + 1)
        want[p] = max(1, int(round(beats / BEATS_PER_PHRASE)))
    # bars where every core part plays on every difficulty (keys optional)
    core = [p for p in ("guitar", "bass", "drums") if p in present]
    uni_ok = {}
    if len(core) >= 2:
        for b in set.intersection(*(set(cand[p]) for p in core)):
            n = min(cand[p].get(b, 0) for p in core)
            if n > 0 and b <= song_last - NO_UNISON_LAST_BARS and b not in fill_bars:
                uni_ok[b] = n
    chosen: dict[str, set[int]] = {p: set() for p in todo}
    exact: dict[str, dict[int, Span]] = {p: {} for p in todo}     # unison bar -> the kept span
    unison: set[int] = set()
    kept_spans = {p: list(chart.parts[p].overdrive) for p in keep if p in chart.parts}
    avoid: set[int] = set()
    if kept_spans:
        # join the kept parts' unisons (identical spans that >= 2 kept parts share) with the
        # very same span; keep clear of every bar their single-instrument phrases cover (an
        # overlapping but different span would be a broken unison)
        cnt: dict[tuple, int] = defaultdict(int)
        for q, spans in kept_spans.items():
            for key in {(s.tick, s.dur) for s in spans}:
                cnt[key] += 1

        def covered(t, d):
            return set(range(tm.bar_of(t), tm.bar_of(max(t, t + d - 1)) + 1))

        shared = [Span(t, d) for (t, d), n in sorted(cnt.items()) if n >= 2]
        for (t, d), n in cnt.items():
            if n == 1:
                avoid |= covered(t, d)
        for p in todo:
            ticks = _diff_ticks(chart.parts[p])
            for s in shared:
                b = tm.bar_of(s.tick)
                every = all(bisect.bisect_left(ticks[d], s.tick) < bisect.bisect_left(ticks[d], s.tick + s.dur)
                            for d in DIFFS)
                nx = bisect.bisect_left(ticks["X"], s.tick + s.dur) - bisect.bisect_left(ticks["X"], s.tick)
                if (every and nx >= min_x_gems(bar_counts(chart.parts[p], tm)["X"])
                        and b <= last_bar[p] - NO_OD_LAST_BARS and tiers[p].get(b, 0) < 2):
                    chosen[p].add(b)
                    exact[p][b] = s
                    unison.add(b)
                elif any(cand[p].get(x, 0) > 0 for x in covered(s.tick, s.dur)):
                    avoid |= covered(s.tick, s.dur)     # cannot join: stay clear of it
    elif uni_ok and len([p for p in todo if p in core]) >= 2:
        n_uni = max(1, int(round(UNISON_SHARE * min(want[p] for p in todo if p in core))))
        lo = min(first_bar[p] for p in core)
        hi = min(last_bar[p] for p in core) - NO_UNISON_LAST_BARS
        if hi > lo:
            rad = (hi - lo + 1) / n_uni / 2 + 1
            utier = {b: max(tiers[p].get(b, 0) for p in core) for b in uni_ok}
            for tgt in _even_targets(lo, hi, n_uni):
                b = _pick(uni_ok, tgt, unison, rad, 6, utier)
                if b is not None:
                    unison.add(b)
        for p in todo:
            for b in unison:
                if p in core or (cand[p].get(b, 0) > 0 and tiers[p].get(b, 0) < 2):   # keys: not on filler
                    chosen[p].add(b)
    singles: set[int] = set()
    for p in todo:
        lo, hi = first_bar[p], last_bar[p] - NO_OD_LAST_BARS
        if hi < lo:
            hi = lo
        n = want[p]
        okc = {b: c for b, c in cand[p].items() if lo <= b <= hi and b not in fill_bars and c > 0
               and not any(abs(b - a) <= 1 for a in avoid)}
        extra = n - len(chosen[p])
        if extra > 0:
            rad = (hi - lo + 1) / n / 2 + 1
            # stagger each part's solo phrases so they do not stack into accidental unisons
            shift = (todo.index(p) % 3) * (hi - lo + 1) / n / 4
            for tgt in _even_targets(lo, hi, n):
                tgt = min(hi, tgt + shift)
                if len(chosen[p]) >= n:
                    break
                if any(abs(b - tgt) <= rad * 0.75 for b in chosen[p]):
                    continue
                b = _pick({k: v for k, v in okc.items() if k not in singles}, tgt, chosen[p], rad, 4, tiers[p])
                if b is None:
                    b = _pick(okc, tgt, chosen[p], rad, 4, tiers[p])
                if b is not None:
                    chosen[p].add(b)
        singles |= {b for b in chosen[p] if b not in unison}
        spans = [exact[p].get(b) or _span_of_bar(tm, b) for b in sorted(chosen[p])]
        chart.parts[p].overdrive = spans
        report["parts"][p] = {"phrases": len(spans), "target": n,
                              "unison": sorted(b for b in chosen[p] if b in unison)}
    report["unison_bars"] = sorted(unison)
    return report


# ============================================================================ drum fills
def place_fills(chart: Chart, tm: TempoMap, musical_fills=None, sections=None, require_all_diffs=True) -> dict:
    """Drum fill lanes. With require_all_diffs=False only Expert needs the end gem: the caller
    then re-reduces with `reduce_all(keep_ticks=fill_end_ticks(chart))`."""
    d = chart.parts.get("drums")
    if not isinstance(d, DrumPart) or not d.diffs.get("X"):
        return {"fills": 0}
    X = d.diffs["X"]
    xt = sorted(g.tick for g in X)
    xs = set(xt)
    # Magma: "No gems after drum fill ... for <diff> difficulty" -> the fill-end gem must exist
    # on every difficulty (the reducers keep it when told: reduce_all(keep_ticks=...))
    diff_sets = [{g.tick for g in d.diffs.get(k, [])} for k in (DIFFS if require_all_diffs else ('X',))]
    diff_last = [max(s) if s else -1 for s in diff_sets]
    per_bar = defaultdict(int)
    for t in xt:
        per_bar[tm.bar_of(t)] += 1
    # never a lane in the part's last two bars that hold gems (the ending: the compiler needs a
    # gem after the lane on every difficulty, and an activation there has nothing left to play)
    tail_bars = set(sorted(per_bar)[-2:])
    od_bars = set()
    for o in d.overdrive:
        for b in range(tm.bar_of(o.tick), tm.bar_of(max(o.tick, o.tick + o.dur - 1)) + 1):
            od_bars.add(b)
    first_od_end = min((o.tick + o.dur for o in d.overdrive), default=xt[0])
    sec_starts = sorted({tm.bar_of(int(t)) for t, _n in (sections or chart.sections)})
    musical = set(musical_fills or [])
    last = tm.bar_of(xt[-1])
    solos = [(s.tick, s.tick + s.dur) for s in d.solos]

    def fill_len_bars(bar) -> float:
        bpm = tm.bpm_at(tm.bar_start_tick(bar))
        return 2.0 if bpm >= 170 else (0.5 if bpm < 70 else 1.0)

    def ok(bar) -> bool:
        L = fill_len_bars(bar)
        nb = int(math.ceil(L))
        first = bar - nb + 1
        if first < 1:
            return False
        end = tm.bar_start_tick(bar + 1)
        if not all(end in dset for dset in diff_sets):
            return False                        # activation note on the bar line, every difficulty
        if not all(lt > end + 10 for lt in diff_last):
            return False                        # Magma: a gem strictly after the lane's end gem
        if any(b in tail_bars for b in range(first, bar + 1)):
            return False
        start = tm.bar_start_tick(first) if L >= 1 else end - (tm.bar_end_tick(bar) - tm.bar_start_tick(bar)) // 2
        if start < first_od_end:
            return False
        if any(b in od_bars for b in range(first - 1, bar + 2)):
            return False                        # never in, touching or right before overdrive
        if per_bar.get(bar + 1, 0) < 2 or per_bar.get(bar, 0) < 1:
            return False                        # no fill before a long rest
        if any(s < end and start < e for s, e in solos):
            return False
        return True

    chosen: list[int] = []
    last_fill = -99

    def gap_ok(bar):
        return all(abs(bar - c) >= 3 for c in chosen)

    prio = []
    for b in range(1, last):
        if (b + 1) in sec_starts:
            prio.append((0, b))
        elif b in musical:
            prio.append((1, b))
    for _p, b in sorted(prio):
        if ok(b) and gap_ok(b):
            chosen.append(b)
    chosen.sort()
    # fill the gaps: one at the end of every 4-bar phrase that is at least 4 bars from others
    for b in range(1, last):
        L = fill_len_bars(b)
        every = FILL_EVERY_BARS * (2 if L >= 2 else (0.5 if L < 1 else 1))
        if any(abs(b - c) < max(2, every - 1) for c in chosen):
            continue
        sec0 = max([s for s in sec_starts if s <= b] or [1])
        if (b - sec0 + 1) % max(2, int(every)) != 0:
            continue
        if ok(b):
            chosen.append(b)
            chosen.sort()
    spans = []
    for b in sorted(chosen):
        L = fill_len_bars(b)
        end = tm.bar_start_tick(b + 1)
        if L >= 1:
            start = tm.bar_start_tick(b - int(L) + 1)
        else:
            start = end - (tm.bar_end_tick(b) - tm.bar_start_tick(b)) // 2
        spans.append(Span(start, end - start))
    d.fills = spans
    return {"fills": len(spans), "bars": sorted(chosen)}


# ============================================================================ vocals
def place_vocal_overdrive(chart: Chart, tm: TempoMap) -> dict:
    v = chart.parts.get("vocals")
    if not isinstance(v, VocalPart) or not v.phrases:
        return {"phrases": 0}
    ph = sorted(v.phrases, key=lambda s: s.tick)
    notes = sorted(n.tick for n in v.notes)
    last_bar = tm.bar_of(max(notes)) if notes else tm.bar_of(ph[-1].tick)
    spans = [(n.tick, n.tick + max(1, n.dur)) for p_ in ("vocals", "harm1") if isinstance(chart.parts.get(p_), VocalPart)
             for n in chart.parts[p_].notes]

    def clear(s):          # the compiler rejects overdrive that begins / ends while a note sounds
        a, b = s.tick, s.tick + s.dur
        return not any(x < a <= y or x < b < y for x, y in spans)
    usable = [i for i, s in enumerate(ph) if tm.bar_of(s.tick + s.dur) <= last_bar - NO_OD_LAST_BARS
              and bisect.bisect_left(notes, s.tick + s.dur) > bisect.bisect_left(notes, s.tick) and clear(s)]
    if not usable:
        usable = [i for i in range(len(ph)) if clear(ph[i])][: max(1, len(ph) // 2)] or             [i for i in range(len(ph))][: max(1, len(ph) // 2)]
    n = max(1, int(round(len(ph) / VOCAL_PHRASES_PER_OD)))
    picked = []
    for k in range(n):
        tgt = (k + 0.5) * len(ph) / n
        i = min(usable, key=lambda i: (abs(i - tgt), i))
        if i not in picked and all(abs(i - j) >= 2 for j in picked):
            picked.append(i)
    # RBN: no more than 4 vocal OD phrases before the first deploy point (a > 600 ms gap between phrases)
    gap_k = next((k for k in range(len(ph) - 1)
                  if tm.tick_to_sec(ph[k + 1].tick) - tm.tick_to_sec(ph[k].tick + ph[k].dur) > 0.6), None)
    if gap_k is None:
        gap_k = len(ph) - 1                       # no deploy point at all: the whole song is "before" it
    early = sorted(i for i in picked if i <= gap_k)
    picked = [i for i in picked if i not in early[4:]]
    v.overdrive = [Span(ph[i].tick, ph[i].dur) for i in sorted(picked)]
    h1 = chart.parts.get("harm1")
    if isinstance(h1, VocalPart):
        h1.overdrive = list(v.overdrive)       # PART VOCALS and HARM1 must match (RB3 bug)
    return {"phrases": len(v.overdrive), "of": len(ph)}


def check_phrases_have_gems(chart: Chart) -> list[str]:
    """Overdrive phrases that lost every gem on some difficulty (after a re-reduction)."""
    out = []
    for p in INSTRUMENTS:
        part = chart.parts.get(p)
        if not isinstance(part, (FivePart, DrumPart)):
            continue
        dt = _diff_ticks(part)
        for s in part.overdrive:
            for d in DIFFS:
                ts = dt[d]
                i = bisect.bisect_left(ts, s.tick)
                if not (i < len(ts) and ts[i] < s.tick + s.dur):
                    out.append(f"{p} {d} phrase at tick {s.tick}")
    return out


def fill_end_ticks(chart: Chart) -> list[int]:
    d = chart.parts.get("drums")
    return sorted(f.tick + f.dur for f in d.fills) if isinstance(d, DrumPart) else []


def drop_unsupported_fills(chart: Chart) -> list[int]:
    """Remove fills whose end tick lacks a gem on some difficulty, or with no gem strictly after
    that end gem on some difficulty (Magma: "No gems after drum fill"; e.g. after a hand edit)."""
    d = chart.parts.get("drums")
    if not isinstance(d, DrumPart):
        return []
    sets = [{g.tick for g in d.diffs.get(k, [])} for k in DIFFS]
    lasts = [max(s_) if s_ else -1 for s_ in sets]
    keep, dropped = [], []
    for f in d.fills:
        e = f.tick + f.dur
        (keep if all(e in s_ for s_ in sets) and all(lt > e + 10 for lt in lasts) else dropped).append(f)
    d.fills = keep
    return [f.tick for f in dropped]
