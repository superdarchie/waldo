"""Drum reductions X -> H -> M -> E (Harmonix limb rules, authoring reference §3.3).

Each tier is derived from the one above, so whatever a tier removes stays removed below it
and every removal is applied the same way at every occurrence of a pattern (the rules only
look at metric position, tempo and neighbours, never at randomness).

Hard   : kicks thinned in runs (no two kicks closer than HARD_KICK_GAP, strongest metric
         position wins), no kicks under the fills the drummer plays, ghost/drag snares on 16th
         offbeats removed, 16th single-pad rolls halved at >= 140 BPM (or longer than 2 beats),
         right hand at 8ths max above 170 BPM, one cymbal per hit (double crashes -> crash),
         unless a quarter note of space precedes it.
Medium : right-hand timekeeping in quarters at >= 140 BPM; no kick or snare between
         timekeeping gems; kicks only on beats (>= 105 BPM) or 8ths; no 3-limb hits (the kick
         goes); one kick per bar at >= 170 BPM; same-pad runs no faster than 8ths; downbeat
         crash gets a kick, off-beat crashes lose theirs; triplet off-beats removed; no kicks in
         fills; nothing within a 16th after a crash at >= 160 BPM.
Easy   : nothing paired with the kick; per section either hands-only (loud sections) or
         kick/snare alternation (quiet ones); timekeeping in quarters; at least an 8th note
         between hits (a quarter at >= 140 BPM); one kick per bar at >= 170 BPM.

Thresholds are from the reference and were tuned against the Harmonix charts in
`corpus/mid` (see docs/DRUMS_QA_NOTES.md for the scores).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from rb3f.model import canon_drums
from rb3f.timing import TempoMap

WEIGHT = {"downbeat": 6, "beat": 5, "8th": 3, "16th": 2, "triplet": 2, "32nd": 1, "other": 1}
HARD_KICK_GAP = 121            # ticks: kept kicks on Hard are more than a 16th apart
MED_KICK_BEATS_BPM = 105       # Medium: kicks on beats only at or above this tempo
FAST_RH_HARD = 170             # Hard: right hand no faster than 8ths above this
FAST_RH_MED = 140              # Medium: right hand in quarters at/above this
ONE_KICK_BPM = 170             # Medium/Easy: one kick per bar at/above this
ROLL_BPM = 140                 # Hard: no 16th rolls at/above this
EASY_QUARTER_GAP_BPM = 130     # Easy: quarter-note spacing at/above this
CYMBALS = "YBG"
PADS = "RYBGybg"


class _Ctx:
    def __init__(self, tm: TempoMap):
        self.tm = tm
        self._lvl: dict[int, str] = {}
        self._bpm: dict[int, float] = {}
        self._bl: dict[int, int] = {}

    def lvl(self, t: int) -> str:
        v = self._lvl.get(t)
        if v is None:
            v = self._lvl[t] = self.tm.metric_level(t)
        return v

    def w(self, t: int) -> int:
        return WEIGHT.get(self.lvl(t), 1)

    def bpm(self, t: int) -> float:
        v = self._bpm.get(t)
        if v is None:
            v = self._bpm[t] = self.tm.bpm_at(t)
        return v

    def beat(self, t: int) -> int:
        v = self._bl.get(t)
        if v is None:
            v = self._bl[t] = self.tm.beat_len_at(t)
        return v

    def on_beat(self, t: int) -> bool:
        return self.lvl(t) in ("downbeat", "beat")


def _pads(ln: str) -> str:
    return "".join(c for c in ln if c != "K")


def _set(g: dict, t: int, ln: str) -> None:
    ln = canon_drums(ln)
    if ln:
        g[t] = ln
    else:
        g.pop(t, None)


def _drop(g: dict, t: int, lanes: str) -> None:
    if t in g:
        _set(g, t, "".join(c for c in g[t] if c not in lanes))


def _fix_clash(ln: str) -> str:
    for c in "YBG":
        if c in ln and c.lower() in ln:
            ln = ln.replace(c, "")
    return ln


def _runs(ticks: list[int], gap_fn) -> list[list[int]]:
    runs: list[list[int]] = []
    for t in ticks:
        if runs and t - runs[-1][-1] <= gap_fn(runs[-1][-1]):
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _mid_bar_beat(tm: TempoMap, t: int) -> bool:
    bar, beat, _f = tm.bar_beat(t)
    n = len(tm.beat_ticks_in_bar(bar))
    return n >= 4 and n % 2 == 0 and beat == n // 2 + 1


def timekeeping_lane(g: dict, ticks: list[int]) -> str | None:
    c = Counter(ch for t in ticks for ch in g.get(t, "") if ch in CYMBALS)
    if not c:
        return None
    ln, n = c.most_common(1)[0]
    return ln if n >= 3 else None


def _bars(g: dict, tm: TempoMap) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for t in sorted(g):
        out[tm.bar_of(t)].append(t)
    return out


def detect_fill_bars(g: dict, tm: TempoMap) -> set[int]:
    """Bars that look like fills: >= 3 tom hits, or mostly snare/tom with no timekeeping."""
    out = set()
    for bar, ticks in _bars(g, tm).items():
        toms = sum(1 for t in ticks for c in g[t] if c in "ybg")
        tk = timekeeping_lane(g, ticks)
        if toms >= 3:
            out.add(bar)
        elif tk is None and len(ticks) >= 6 and sum(1 for t in ticks if "R" in g[t]) >= 4:
            out.add(bar)
    return out


# ============================================================================ Hard
def to_hard(X: dict, cx: _Ctx, fill_bars: set[int]) -> dict:
    tm = cx.tm
    g = dict(X)
    # kicks under fills (keep a kick that carries a crash or sits on the downbeat)
    for t in sorted(g):
        if "K" in g[t] and tm.bar_of(t) in fill_bars and "G" not in g[t] and cx.lvl(t) != "downbeat":
            _drop(g, t, "K")
    # kicks (measured on the corpus, docs/DRUMS_QA_NOTES.md): downbeats stay; kick under the
    # backbeat snare goes; an 8th pickup straight into the next kick goes; 16th / triplet
    # kicks stay only when isolated
    kicks = [t for t in sorted(g) if "K" in g[t]]
    drop = []
    for i, t in enumerate(kicks):
        lvl = cx.lvl(t)
        e8 = cx.beat(t) // 2
        prev_close = i > 0 and t - kicks[i - 1] <= e8
        next_close = i + 1 < len(kicks) and kicks[i + 1] - t <= e8
        ln = g[t]
        if lvl == "downbeat":
            continue
        if lvl == "beat":
            bi = tm.bar_beat(t)[1]
            if "R" in ln and bi % 2 == 0:
                drop.append(t)
            continue
        if lvl == "8th":
            if next_close:
                drop.append(t)
            continue
        if lvl in ("16th", "triplet"):
            if prev_close or next_close:
                drop.append(t)
            continue
        drop.append(t)               # 32nd / off-grid
    for t in drop:
        _drop(g, t, "K")
    # ghost / drag snares: 16th-offbeat snares with a snare a 16th away, not part of a roll;
    # 32nd snares always go
    sn = [t for t in sorted(g) if "R" in g[t]]
    sn_runs = _runs(sn, lambda t: cx.beat(t) // 4 + 2)
    for run in sn_runs:
        for t in run:
            lvl = cx.lvl(t)
            if lvl in ("32nd", "other"):
                _drop(g, t, "R")
            elif lvl == "16th" and len(run) >= 2 and (len(run) < 4 or cx.bpm(t) >= ROLL_BPM):
                _drop(g, t, "R")
    # single-pad 16th rolls
    for pad in PADS:
        ts = [t for t in sorted(g) if pad in g[t] and len(_pads(g[t])) == 1]
        for run in _runs(ts, lambda t: cx.beat(t) // 4 + 2):
            if len(run) < 4:
                continue
            span_beats = (run[-1] - run[0]) / cx.beat(run[0])
            if cx.bpm(run[0]) >= ROLL_BPM or span_beats > 2.0:
                for t in run:
                    if cx.lvl(t) in ("16th", "32nd", "other"):
                        _drop(g, t, pad)
    # right hand at fast tempos: no 16th timekeeping, 8ths only below FAST_RH_HARD
    for bar, ticks in _bars(g, tm).items():
        tk = timekeeping_lane(g, ticks)
        if not tk:
            continue
        for t in ticks:
            if tk in g.get(t, "") and cx.lvl(t) in ("16th", "32nd", "triplet", "other"):
                _drop(g, t, tk)
            elif tk in g.get(t, "") and cx.lvl(t) == "8th" and cx.bpm(t) >= FAST_RH_HARD:
                _drop(g, t, tk)
    # one cymbal per hit unless a quarter note of space precedes it
    ticks = sorted(g)
    for i, t in enumerate(ticks):
        if t not in g:
            continue
        cy = [c for c in g[t] if c in CYMBALS]
        if len(cy) >= 2:
            prev = ticks[i - 1] if i else None
            if prev is None or t - prev < cx.beat(t):
                keep = "G" if "G" in cy else cy[0]
                _drop(g, t, "".join(c for c in cy if c != keep))
    return g


# ============================================================================ Medium
def to_medium(H: dict, cx: _Ctx, fill_bars: set[int]) -> dict:
    tm = cx.tm
    g = dict(H)
    for bar, ticks in _bars(g, tm).items():
        tk = timekeeping_lane(g, ticks)
        if tk:
            for t in ticks:
                if tk in g.get(t, "") and not cx.on_beat(t) and (cx.bpm(t) >= FAST_RH_MED or cx.lvl(t) != "8th"):
                    _drop(g, t, tk)
            tks = [t for t in ticks if tk in g.get(t, "")]
            if len(tks) >= 2:
                for t in ticks:
                    if t in g and tk not in g[t] and tks[0] < t < tks[-1] and t not in tks:
                        # kick/snare between right-hand gems
                        if not any(c in g[t] for c in "Gybg"):
                            _drop(g, t, "KR")
    # floor tom folds into the blue tom (Harmonix Medium/Easy use two toms in ~70% of the
    # corpus charts that have a floor tom)
    for t in sorted(g):
        ln = g[t]
        if "g" in ln:
            _set(g, t, _fix_clash(ln.replace("g", "") if "b" in ln else ln.replace("g", "b")))
    # kicks: downbeats and the mid-bar strong beat; others go (corpus: 2/4 kicks kept ~20%)
    for t in sorted(g):
        ln = g.get(t, "")
        if "K" not in ln:
            continue
        lvl = cx.lvl(t)
        strong = lvl == "downbeat" or (lvl == "beat" and _mid_bar_beat(tm, t))
        if not strong and not (lvl == "8th" and cx.bpm(t) < 80 and "G" not in ln):
            _drop(g, t, "K")
        elif tm.bar_of(t) in fill_bars and not ("G" in ln and lvl == "downbeat"):
            _drop(g, t, "K")
        elif len(_pads(ln)) >= 2:
            _drop(g, t, "K")
    # crash on a downbeat/beat gets a kick; off-beat crashes do not
    for t in sorted(g):
        ln = g[t]
        if "G" in ln:
            if cx.lvl(t) == "downbeat" and len(_pads(ln)) == 1:
                _set(g, t, ln + "K")
            elif not cx.on_beat(t):
                _drop(g, t, "K")
    # one kick per bar at fast tempos
    for bar, ticks in _bars(g, tm).items():
        ks = [t for t in ticks if "K" in g.get(t, "")]
        if ks and cx.bpm(ks[0]) >= ONE_KICK_BPM:
            for t in ks[1:]:
                _drop(g, t, "K")
    # triplet off-beats
    for t in sorted(g):
        if cx.lvl(t) in ("triplet", "other", "32nd"):
            g.pop(t, None)
    # same-pad runs no faster than 8ths
    for pad in PADS:
        ts = [t for t in sorted(g) if pad in g[t]]
        for run in _runs(ts, lambda t: cx.beat(t) // 2 - 1):
            if len(run) < 2:
                continue
            for t in run:
                if cx.lvl(t) == "16th":
                    _drop(g, t, pad)
    # 16th leftovers that now crowd an 8th neighbour
    ticks = sorted(g)
    for i, t in enumerate(ticks):
        if t in g and cx.lvl(t) == "16th":
            nb = [u for u in ticks[max(0, i - 1):i + 2] if u != t and u in g and abs(u - t) <= cx.beat(t) // 4 + 2]
            if nb:
                g.pop(t, None)
    # nothing right after a crash at fast tempos
    ticks = sorted(g)
    for i, t in enumerate(ticks):
        if t in g and "G" in g[t] and cx.bpm(t) >= 160:
            for u in ticks[i + 1:i + 3]:
                if u - t <= cx.beat(t) // 4 + 2:
                    g.pop(u, None)
    return g


# ============================================================================ Easy
def section_modes(g: dict, tm: TempoMap, sections, end: int) -> dict[int, str]:
    """bar -> 'hands' | 'kick'. Loud sections (chorus-like) hands only, quiet ones kick/snare."""
    from rb3f.chart.drums import section_bars

    modes: dict[int, str] = {}
    secs = section_bars(sections, tm, end) if sections else []
    for s in secs:
        # corpus (Easy bars that drop the hats for kick/snare): verse 60 %, hook 66 %,
        # bridge 28 %, prechorus 26 %, chorus / intro / outro / riff <= 6 %
        lab = str(s.get("label", "")).lower()
        energy = s.get("energy")
        quiet = ("verse" in lab or "hook" in lab) and (energy is None or energy < 0.75)
        mode = "kick" if quiet else "hands"
        for b in range(s["bar0"], s["bar1"]):
            modes[b] = mode
    return modes


def to_easy(M: dict, cx: _Ctx, sections=None) -> dict:
    tm = cx.tm
    g = dict(M)
    end = max(g) + 1 if g else 0
    modes = section_modes(g, tm, sections, end)
    for bar, ticks in _bars(g, tm).items():
        mode = modes.get(bar, "hands")
        tk = timekeeping_lane(g, ticks)
        kicks_in_bar = sum(1 for t in ticks if "K" in g[t])
        rs = sum(1 for t in ticks if "R" in g[t])
        if mode == "kick" and (kicks_in_bar == 0 or rs == 0):
            mode = "hands"
        for t in ticks:
            ln = g.get(t, "")
            if not ln:
                continue
            if mode == "kick":
                # kick/snare alternation: kicks and snares, crashes on accents
                if "G" in ln:
                    _set(g, t, "G")
                elif "K" in ln:
                    _set(g, t, "K")
                elif "R" in ln:
                    _set(g, t, "R")
                elif any(c in ln for c in "ybg"):
                    _set(g, t, "".join(c for c in ln if c in "ybg")[:1])
                else:
                    g.pop(t, None)
            else:
                # hands only: the kick goes everywhere (corpus: lone kicks dropped too)
                pads = _pads(ln)
                if pads:
                    _set(g, t, pads)
                else:
                    g.pop(t, None)
    # one cymbal per hit, at most snare+cymbal or two toms
    for t in list(g):
        ln = g[t]
        cy = [c for c in ln if c in CYMBALS]
        if len(cy) >= 2:
            keep = "G" if "G" in cy else cy[0]
            _drop(g, t, "".join(c for c in cy if c != keep))
    # spacing: about an 8th between hits (a quarter at fast tempos); priority keeps beats,
    # snare and crash over hats, hats over kick
    def prio(t):
        ln = g[t]
        return (cx.w(t), ("G" in ln) * 2 + ("R" in ln) * 2 + any(c in ln for c in "ybg") + ("K" not in ln))

    ticks = sorted(g)
    kept: list[int] = []
    for t in sorted(ticks, key=lambda t: (tuple(-x for x in prio(t)), t)):
        gap = cx.beat(t) if cx.bpm(t) >= EASY_QUARTER_GAP_BPM else cx.beat(t) // 2
        if all(abs(t - u) >= gap - 2 for u in kept):
            kept.append(t)
    g = {t: g[t] for t in sorted(kept)}
    # never empty a bar that Medium plays (a kick-only passage in a hands-only section would
    # vanish): keep its strongest hits on the downbeat / mid-bar beat as legal shapes
    have = _bars(g, tm)
    for bar, ticks in _bars(M, tm).items():
        if have.get(bar):
            continue
        strong = [t for t in ticks if cx.lvl(t) == "downbeat" or (cx.lvl(t) == "beat" and _mid_bar_beat(tm, t))]
        for t in strong or ticks[:1]:
            g[t] = legal_shape(M[t], "E")
    g = {t: g[t] for t in sorted(g)}
    # one kick per bar at fast tempos
    for bar, ticks in _bars(g, tm).items():
        ks = [t for t in ticks if "K" in g[t]]
        if ks and cx.bpm(ks[0]) >= ONE_KICK_BPM:
            for t in ks[1:]:
                g.pop(t, None)
    return g


# ============================================================================ entry point
def legal_shape(lanes: str, diff: str) -> str:
    """The same hit simplified to what `diff` allows (<= 2 pads; M no 3 limbs; E no kick+pad)."""
    ln = canon_drums(lanes)
    pads = _pads(ln)
    if len(pads) > 2:
        from rb3f.chart.drums import limit_pads

        ln = limit_pads(ln)
        pads = _pads(ln)
    if diff == "M" and "K" in ln and len(pads) >= 2:
        ln = pads
    if diff == "E" and "K" in ln and pads:
        ln = pads
    return canon_drums(_fix_clash(ln))


def _protect(lower: dict, upper: dict, keep_ticks, diff: str, cx: "_Ctx") -> None:
    """Make sure every tick in keep_ticks carries a gem (drum-fill activation notes)."""
    for t in keep_ticks or ():
        if t in lower or t not in upper:
            continue
        lower[t] = legal_shape(upper[t], diff)
        if diff == "E":                 # keep Easy's spacing around the restored hit
            gap = cx.beat(t) // 2
            for u in [u for u in lower if u != t and abs(u - t) < gap - 2]:
                lower.pop(u, None)


def reduce_all(expert, tempo_map: TempoMap, sections=None, fill_bars=None, keep_ticks=None) -> dict:
    """Expert drum gems ([[tick, lanes]] or DrumGem) -> {"H": [...], "M": [...], "E": [...]}.

    `sections`: chart.json `[[tick, "prc_x"]]` or sections.json dicts (used for the Easy
    hands-only / kick-snare choice). `fill_bars`: bars holding the drummer's fills (from
    `drums.build_expert` report); detected from tom density when omitted. `keep_ticks`: ticks
    that must keep a gem on every difficulty (drum-fill ends: Magma rejects a fill with no
    gem after it), simplified to a legal shape.
    """
    X: dict[int, str] = {}
    for gm in expert:
        t, ln = int(gm[0]), canon_drums(str(gm[1]))
        if ln:
            X[t] = canon_drums(X.get(t, "") + ln)
    cx = _Ctx(tempo_map)
    fb = set(fill_bars) if fill_bars is not None else detect_fill_bars(X, tempo_map)
    H = to_hard(X, cx, fb)
    _protect(H, X, keep_ticks, "H", cx)
    M = to_medium(H, cx, fb)
    _protect(M, H, keep_ticks, "M", cx)
    E = to_easy(M, cx, sections)
    _protect(E, M, keep_ticks, "E", cx)
    return {k: [[t, v[t]] for t in sorted(v)] for k, v in (("H", H), ("M", M), ("E", E))}


# ============================================================================ evaluation
def score_against(pred: list, truth: list, tol: int = 10) -> dict:
    """Per-lane onset F1 of a predicted difficulty against the real one (tick tolerance)."""
    import bisect

    out = {}
    for lane in "KRYyBbGg" + "*":
        p = sorted(int(g[0]) for g in pred if (lane == "*" or lane in g[1]))
        r = sorted(int(g[0]) for g in truth if (lane == "*" or lane in g[1]))
        if not p and not r:
            continue
        used = set()
        tp = 0
        for t in p:
            i = bisect.bisect_left(r, t - tol)
            while i < len(r) and r[i] <= t + tol:
                if i not in used:
                    used.add(i)
                    tp += 1
                    break
                i += 1
        prec = tp / len(p) if p else 0.0
        rec = tp / len(r) if r else 0.0
        out[lane] = {"f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                     "p": round(prec, 4), "r": round(rec, 4), "n_pred": len(p), "n_true": len(r)}
    return out


def corpus_charts(authors=("Harmonix",), limit=None):
    """Yield (mid name, Chart) for corpus charts whose library author is in `authors`."""
    import json

    from rb3f import config
    from rb3f.midi_io import read_midi

    lib = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
    k = 0
    for s in lib:
        m = s.get("mid")
        if not m or (authors and s.get("author") not in authors):
            continue
        p = config.ROOT / m
        if not p.exists():
            continue
        yield p.name, read_midi(p)
        k += 1
        if limit and k >= limit:
            return


def evaluate_corpus(authors=("Harmonix",), limit=None, fill_mode="detect") -> dict:
    """Feed real Expert drums of the corpus to reduce_all and score against real H/M/E."""
    return _evaluate(corpus_charts(authors, limit), fill_mode)


def _evaluate(charts, fill_mode: str = "detect") -> dict:
    """charts: iterable of (name, Chart). Returns per-difficulty aggregate scores."""
    import statistics as st

    from rb3f.tab import drum_shape_error

    agg = {d: defaultdict(list) for d in "HME"}
    viol = {d: Counter() for d in "HME"}
    count_ratio = {d: [] for d in "HME"}
    kick_ratio = {d: [] for d in "HME"}
    true_viol = {d: Counter() for d in "HME"}
    n = 0
    for name, ch in charts:
        d = ch.parts.get("drums")
        if d is None or not d.diffs.get("X"):
            continue
        tm = ch.tempo()
        X = [[g.tick, g.lanes] for g in d.diffs["X"]]
        fb = None
        if fill_mode == "truth":
            fb = sorted({tm.bar_of(f.tick + f.dur - 1) for f in d.fills})
        red = reduce_all(X, tm, sections=ch.sections, fill_bars=fb)
        n += 1
        kx = sum("K" in g[1] for g in X) or 1
        for D in "HME":
            truth = [[g.tick, g.lanes] for g in d.diffs.get(D, [])]
            if not truth:
                continue
            sc = score_against(red[D], truth)
            for lane, v in sc.items():
                agg[D][lane].append(v["f1"])
            count_ratio[D].append(len(red[D]) / max(1, len(truth)))
            kick_ratio[D].append(sum("K" in g[1] for g in red[D]) / max(1, sum("K" in g[1] for g in truth)))
            for g in red[D]:
                e = drum_shape_error(D, g[1])
                if e:
                    viol[D][e] += 1
            for g in truth:
                e = drum_shape_error(D, g[1])
                if e:
                    true_viol[D][e] += 1
    res = {"charts": n}
    for D in "HME":
        res[D] = {"f1_median": {k: round(st.median(v), 3) for k, v in agg[D].items() if v},
                  "f1_mean": {k: round(sum(v) / len(v), 3) for k, v in agg[D].items() if v},
                  "count_ratio_median": round(st.median(count_ratio[D]), 3) if count_ratio[D] else None,
                  "kick_ratio_median": round(st.median(kick_ratio[D]), 3) if kick_ratio[D] else None,
                  "violations": dict(viol[D]), "violations_in_truth": dict(true_viol[D])}
    return res
