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
LOCAL_TEMPO_BARS = 2           # tempo thresholds use the mean tempo over +-2 bars
MIN_BAR_GEMS = 2               # a bar keeps at least this many gems (or all of the tier above's)
HARD_FOTF_MODE = "no_timekeeping"   # see four_on_the_floor_bars
CANON_GAP_BARS = 2             # same-figure bars at most this far apart form one run (canonicalise)


class _Ctx:
    def __init__(self, tm: TempoMap):
        self.tm = tm
        self.fotf: set[int] = set()          # bars with a kick on every beat (Expert)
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
        """Robust local tempo: the mean tempo over +-LOCAL_TEMPO_BARS bars around `t`.

        Beat-tracked tempo maps alternate between two frame-quantised values from beat to
        beat (uprising: 125.0 / 130.4 BPM). The instantaneous value flipped the reducer's
        tempo thresholds (Easy spacing at 130 BPM) inside identical bars."""
        tm = self.tm
        bar = key = tm.bar_of(int(t))
        v = self._bpm.get(key)
        if v is None:
            t0 = tm.bar_start_tick(max(1, bar - LOCAL_TEMPO_BARS))
            t1 = tm.bar_start_tick(bar + LOCAL_TEMPO_BARS + 1)
            dt = tm.tick_to_sec(t1) - tm.tick_to_sec(t0)
            v = (t1 - t0) / tm.tpq / dt * 60.0 if dt > 0 else tm.bpm_at(t)
            self._bpm[key] = v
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
            # four on the floor is the groove's identity: its kick stays under the snare
            if "R" in ln and bi % 2 == 0 and tm.bar_of(t) not in cx.fotf:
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
def _swing_timekeeping(g: dict, cx: _Ctx) -> dict[int, str]:
    """{tick: lane} of swung-8th timekeeping gems Medium keeps (after odd beats)."""
    tm = cx.tm
    out: dict[int, str] = {}
    for bar, ticks in _bars(g, tm).items():
        spans = tm.beat_spans_in_bar(bar)
        if len(spans) < 3:
            continue
        sw: dict[int, str] = {}
        for i, (b0, b1) in enumerate(spans):
            t = b0 + int(round(2 * (b1 - b0) / 3))
            if t in g and _pads(g[t]):
                sw[i] = g[t]
        lanes = Counter(c for ln in sw.values() for c in _pads(ln) if c != "R")
        if not lanes:
            continue
        lane, n = lanes.most_common(1)[0]
        if n < max(3, len(spans) - 1):
            continue
        for i, ln in sw.items():
            if i % 2 == 0 and lane in ln:
                b0, b1 = spans[i]
                out[b0 + int(round(2 * (b1 - b0) / 3))] = lane
    return out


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
    # corpus charts that have a floor tom) - unless the floor tom is the only tom the part
    # plays (a floor-tom groove keeps its drum)
    single_tom_bars = {bar for bar, ticks in _bars(g, tm).items()
                       if {c for t in ticks for c in g[t] if c in "ybg"} == {"g"}}
    for t in sorted(g):
        if tm.bar_of(t) in single_tom_bars:
            continue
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
    # triplet off-beats go, except a shuffle's right hand: when a pad plays the swung 8th
    # (2/3 of the beat) on most beats of the bar, it stays after beats 1 and 3 so the swing
    # survives (uprising: K . g | R | K . g | R)
    swing_keep = _swing_timekeeping(g, cx)
    for t in sorted(g):
        if cx.lvl(t) in ("triplet", "other", "32nd"):
            if t in swing_keep:
                _set(g, t, swing_keep[t])
            else:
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
        if mode == "hands" and kicks_in_bar and rs:
            # hands only would leave nothing but the snare (the right hand plays toms on
            # triplets, or rests): the groove is the kick/snare alternation then
            legal = [t for t in ticks if _pads(g[t]) and cx.lvl(t) in ("downbeat", "beat", "8th")]
            if {c for t in legal for c in _pads(g[t])} - {"G"} <= {"R"}:
                mode = "kick"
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
    """Make sure every tick in keep_ticks carries a gem (drum-fill activation notes) and is
    followed by at least one more gem (Magma: "No gems after drum fill" when the activation
    gem is the part's last one on that difficulty)."""
    for t in keep_ticks or ():
        if t not in upper:
            continue
        if t not in lower:
            lower[t] = legal_shape(upper[t], diff)
            if diff == "E":                 # keep Easy's spacing around the restored hit
                gap = cx.beat(t) // 2
                for u in [u for u in lower if u != t and abs(u - t) < gap - 2]:
                    lower.pop(u, None)
        if not any(u > t + 10 for u in lower):
            later = sorted(u for u in upper if u > t + 10)
            gap = cx.beat(t) // 2 if diff == "E" else 0
            spaced = [u for u in later if u - t >= gap - 2]
            # Easy's spacing gives way when the only later gem is too close: the build
            # fails without it
            u = (spaced or later or [None])[0]
            if u is not None:
                lower[u] = legal_shape(upper[u], diff)


def four_on_the_floor_bars(X: dict, tm: TempoMap, mode: str | None = None) -> set[int]:
    """Bars of >= 3 beats with a kick on every beat whose 2/4 kicks Hard keeps.

    Harmonix drops the kick under the backbeat snare on Hard even in long four-on-the-floor
    runs (11 % kept over 26 songs below 140 BPM; measured in docs/DRUMS_QA_NOTES.md), so by
    default (`HARD_FOTF_MODE = "no_timekeeping"`) only bars without a hat/ride pulse keep it:
    there the kick *is* the pulse (uprising's floor-tom stomp). "runs" keeps it in runs of
    >= 4 such bars below 140 BPM as well; "off" never keeps it."""
    mode = mode or HARD_FOTF_MODE
    if mode == "off":
        return set()
    cand = {}
    for bar, ticks in _bars(X, tm).items():
        beats = tm.beat_ticks_in_bar(bar)
        if len(beats) >= 3 and all("K" in X.get(b, "") for b in beats):
            cand[bar] = timekeeping_lane(X, ticks) is None
    out = {b for b, no_tk in cand.items() if no_tk}
    if mode == "runs":
        for b in cand:
            lo, hi = b, b
            while lo - 1 in cand:
                lo -= 1
            while hi + 1 in cand:
                hi += 1
            if hi - lo + 1 >= 4 and tm.bpm_at(tm.bar_start_tick(b)) < 140:
                out.add(b)
    return out


def _bar_key(X: dict, tm: TempoMap, bar: int, ticks: list[int]) -> tuple:
    """Expert figure of a bar with every cymbal read as one class (a crash bar and a ride
    bar playing the same rhythm share the key; the crash is restored per bar)."""
    s0 = tm.bar_start_tick(bar)
    L = tm.bar_end_tick(bar) - s0
    items = []
    for t in ticks:
        ln = X[t]
        cyl = "".join(sorted({("C" if c in CYMBALS else c) for c in ln}))
        items.append((t - s0, cyl))
    # the timekeeping cymbal still tells hat bars from ride bars
    return (L, timekeeping_lane(X, ticks), tuple(sorted(items)))


def _spacing_ok(g: dict, t: int, cx: _Ctx, diff: str) -> bool:
    """Easy: no other gem closer than its minimum gap."""
    if diff != "E":
        return True
    gap = cx.beat(t) if cx.bpm(t) >= EASY_QUARTER_GAP_BPM else cx.beat(t) // 2
    return all(abs(u - t) >= gap - 2 for u in g if u != t and abs(u - t) < 2 * gap)


def canonicalise(lower: dict, X: dict, cx: _Ctx, diff: str, protect=(), fill_bars=(), modes=None) -> int:
    """Bars with the same Expert figure get the same reduction (the most common one).

    The members' own crashes are kept: where the Expert bar has G, the canonical gem's
    cymbal becomes G. Bars holding a protected tick, or where the canonical bar would break
    Easy's spacing against its neighbours, keep their own reduction. Returns bars changed."""
    tm = cx.tm
    xb = _bars(X, tm)
    lb = _bars(lower, tm)
    prot_bars = {tm.bar_of(t) for t in protect}
    by_key: dict[tuple, list[int]] = defaultdict(list)
    for bar, ticks in xb.items():
        by_key[(bar in fill_bars, (modes or {}).get(bar)) + _bar_key(X, tm, bar, ticks)].append(bar)
    # runs: same-figure bars close to each other (Harmonix varies Easy by section, e.g.
    # kick/snare in the verse and hands only in the chorus, so the whole song is not one group)
    groups: list[list[int]] = []
    for bars in by_key.values():
        bars = sorted(bars)
        run = [bars[0]]
        for b in bars[1:]:
            if b - run[-1] <= CANON_GAP_BARS:
                run.append(b)
            else:
                groups.append(run)
                run = [b]
        groups.append(run)
    changed = 0
    for bars in groups:
        if len(bars) < 2:
            continue
        pats = {}
        for b in bars:
            s0 = tm.bar_start_tick(b)
            pats[b] = tuple(sorted((t - s0, lower[t]) for t in lb.get(b, [])))
        best, n = Counter(pats.values()).most_common(1)[0]
        if n < 2:
            continue
        for b in bars:
            if pats[b] == best or b in prot_bars:
                continue
            s0 = tm.bar_start_tick(b)
            new = {}
            for off, ln in best:
                t = s0 + off
                xl = X.get(t, "")
                if "G" in xl and "G" not in ln:
                    # this bar's crash replaces the canonical cymbal (Easy: crash instead of kick)
                    ln = "".join(c for c in ln if c not in CYMBALS) + "G"
                elif "G" not in xl and "G" in ln:
                    if t in lower:                 # the canonical bar's crash is not ours:
                        new[t] = lower[t]          # keep our own gem on that slot
                        continue
                    cy = [c for c in xl if c in "YB"]
                    ln = ln.replace("G", cy[0] if cy else "")
                ln = legal_shape(ln, diff) if ln else ""
                if ln:
                    new[t] = ln
            # the member's own crash stays where the canonical bar has no gem
            for t in lb.get(b, []):
                if "G" in lower[t] and t not in new:
                    new[t] = legal_shape("G" + ("K" if diff != "E" and "K" in lower[t] else ""), diff)
            trial = {t: v for t, v in lower.items() if tm.bar_of(t) != b}
            trial.update(new)
            if not all(_spacing_ok(trial, t, cx, diff) for t in new):
                continue
            for t in lb.get(b, []):
                lower.pop(t, None)
            lower.update(new)
            changed += 1
    return changed


def ensure_min_gems(lower: dict, upper: dict, cx: _Ctx, diff: str, spans=None) -> int:
    """Every bar (and every given span) keeps min(MIN_BAR_GEMS, gems above) gems: an
    overdrive phrase (one bar) never holds a single gem on a lower difficulty."""
    tm = cx.tm
    added = 0
    windows = []
    for bar, ticks in _bars(upper, tm).items():
        windows.append((tm.bar_start_tick(bar), tm.bar_end_tick(bar)))
    for s in spans or ():
        windows.append((int(s[0]), int(s[0]) + int(s[1])))
    lt = sorted(lower)
    ut = sorted(upper)
    import bisect

    for a, b in windows:
        have = [t for t in lt[bisect.bisect_left(lt, a):bisect.bisect_left(lt, b)] if t in lower]
        cand = [t for t in ut[bisect.bisect_left(ut, a):bisect.bisect_left(ut, b)] if t not in lower]
        need = min(MIN_BAR_GEMS, len(have) + len(cand)) - len(have)
        if need <= 0:
            continue
        cand.sort(key=lambda t: (-cx.w(t), t))
        for t in cand:
            if need <= 0:
                break
            trial = dict(lower)
            trial[t] = legal_shape(upper[t], diff)
            if not trial[t] or (len(have) and not _spacing_ok(trial, t, cx, diff)):
                continue
            lower[t] = trial[t]
            need -= 1
            added += 1
        lt = sorted(lower)
    return added


def reduce_all(expert, tempo_map: TempoMap, sections=None, fill_bars=None, keep_ticks=None, od_spans=None) -> dict:
    """Expert drum gems ([[tick, lanes]] or DrumGem) -> {"H": [...], "M": [...], "E": [...]}.

    `sections`: chart.json `[[tick, "prc_x"]]` or sections.json dicts (used for the Easy
    hands-only / kick-snare choice). `fill_bars`: bars holding the drummer's fills (from
    `drums.build_expert` report); detected from tom density when omitted. `keep_ticks`: ticks
    that must keep a gem on every difficulty (drum-fill ends: Magma rejects a fill with no
    gem after it), simplified to a legal shape. `od_spans`: [[tick, dur]] overdrive phrases
    that must keep at least MIN_BAR_GEMS gems on every difficulty.

    After Medium and Easy: bars with the same Expert figure are given the same reduction
    (`canonicalise`); after every tier no bar or phrase is left with a single gem
    (`ensure_min_gems`).
    """
    X: dict[int, str] = {}
    for gm in expert:
        t, ln = int(gm[0]), canon_drums(str(gm[1]))
        if ln:
            X[t] = canon_drums(X.get(t, "") + ln)
    cx = _Ctx(tempo_map)
    cx.fotf = four_on_the_floor_bars(X, tempo_map)
    fb = set(fill_bars) if fill_bars is not None else detect_fill_bars(X, tempo_map)
    keep = list(keep_ticks or ())

    def finish(lower, upper, diff):
        # Hard stays per-bar (corpus: canonicalising Hard lowered its B-lane F1 0.962 -> 0.939;
        # its cymbal rule depends on the space before each hit)
        if diff != "H":
            canonicalise(lower, X, cx, diff, protect=keep, fill_bars=fb,
                         modes=section_modes(lower, tempo_map, sections, max(X) + 1) if diff == "E" and X else None)
        ensure_min_gems(lower, upper, cx, diff, od_spans)
        _protect(lower, upper, keep, diff, cx)
        return lower

    H = finish(to_hard(X, cx, fb), X, "H")
    M = finish(to_medium(H, cx, fb), H, "M")
    E = finish(to_easy(M, cx, sections), M, "E")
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
