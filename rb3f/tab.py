"""Text tab view / apply for AI charters (DESIGN §4).

Five-lane and drum parts render one line per bar::

    @part guitar X
    # bar 17  verse_1  4/4  bpm 126.0
    17 | G . . . | GY - - . | R . R . | Y . . . |

Tokens inside a beat divide it evenly (1, 2, 3, 4, 6, 8, 12 or 16 per beat). `.` = nothing,
`-` = the previous gem's sustain continues through this slot, otherwise a gem: five-lane
letters from GRYBO (+ `^` force HOPO, `!` force strum); drums K R Y B G + toms y b g.
Two optional gem suffixes make every chart exactly representable:

* `@+N` / `@-N`: the gem sits N ticks after / before its slot (only for gems off every grid);
* `=N` (five-lane): the sustain is exactly N ticks long (480 = a quarter note). `show` writes it
  only when the `-` run cannot express the length; the `-` run is still drawn as a picture of
  it, and on apply a `-` run after an `=N` gem must agree with N.

A sustain is fully described by the text: a plain token has no sustain; a `-` run ends at the
start of the next slot that is not `-` (or at the end of the last bar of a run of consecutive
bars in the file), shortened to leave a 1/16 gap when a gem follows (a run shorter than a 1/16
after that is dropped, with a warning).

Vocals (vocals / harm1 / harm2 / harm3) use a list form, one line per bar::

    @part vocals
    @phrase 17.1 - 18.3.5
    17 | 1.00 0.50 C4 "syl-" | 1.50 0.50 D4 "la" |

(beat position, length in beats, pitch or `-` for unpitched, lyric token with RB suffixes such
as `#` talky / `^` lenient talky / `+` slide). Positions `bar.beat[.frac]`, e.g. `18.3.5` =
bar 18 beat 3.5. Lyrics are masked as `"~"` unless explicitly requested (a masked lyric on
apply means "keep this note's existing lyric").

`apply_tab()` replaces exactly the bars present; any error rejects the whole text. What it
writes for five-lane and drum bars is determined by the text alone, so show -> apply is the
identity. The one piece of state from outside the file is a sustain coming into the first bar
of a stretch from an earlier bar that is not in the file: it is left exactly as it is while the
leading `-` run matches what `show` prints, and re-cut to the run (or to the bar line, with no
run) when you change it. Sustains that overlap the next gem are refused (keys X/H: a warning);
ones that leave less than a 1/32 before it are warned about.
Vocal notes whose rendering is unchanged are kept bit-exact (their lyric is masked).
"""
from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass
from typing import NamedTuple, Optional

from rb3f.model import (DIFFS, FIVE_LANES, Chart, DrumGem, DrumPart, FiveGem, FivePart, Span, VocalNote, VocalPart,
                        canon_drums, canon_five)
from rb3f.timing import TempoMap

RESOLUTIONS = (1, 2, 3, 4, 6, 8, 12, 16)
WANT_RES_MAX = 4             # show refines a beat up to 16ths to draw a sustain end exactly
SUSTAIN_GAP = 120            # 1/16 gap left before the next gem when a '-' run runs into it
SUSTAIN_MIN = 121            # shorter '-' tails are dropped (dur 0), same threshold as midi_io
GAP_FLOOR = 60               # a sustain ending closer than 1/32 to the next gem is warned about ([GB] floor);
                             # one running into the next gem (overlap) is refused
HOPO_TICKS = 170             # RB auto-HOPO threshold (research/rb3_authoring_reference.md §2.2)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_CHARS = "cCdDefFgGaAb"    # lowercase natural, UPPERCASE = sharp of that letter


class TabError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors[:20]) + (f" (+{len(errors) - 20} more)" if len(errors) > 20 else ""))
        self.errors = errors


# ============================================================================ shape rules
def five_shape_error(part_name: str, diff: str, lanes: str, flags: str = "") -> str | None:
    n = len(lanes)
    if n == 0:
        return "empty gem"
    if diff in ("M", "E") and "h" in flags:
        # forced strum (!) is fine and normal on M/E (Harmonix covers 100 % of M/E gems with
        # strum spans; the reducer writes it); forced HOPOs are an Expert/Hard tool ([GB])
        return f"forced HOPO (^) not allowed on {diff}; use a plain token or ! (forced strum)"
    if part_name == "keys":
        lim = {"X": 3, "H": 3, "M": 2, "E": 1}[diff]
        if n > lim:
            return f"{n}-note chord not allowed on keys {diff}"
        return None
    if diff == "E" and n > 1:
        return "no chords on Easy"
    if diff == "M":
        if n > 2:
            return "Medium allows 2-note chords only"
        if lanes in ("GB", "GO", "RO"):
            return f"chord {lanes} not allowed on Medium"
    if diff == "H":
        if n > 2:
            return "no 3-note chords on Hard"
        if lanes == "GO":
            return "chord GO not allowed on Hard"
    if diff == "X":
        if n > 3:
            return f"{n}-note chord not allowed"
        if n == 3 and "G" in lanes and "O" in lanes:
            return "3-note chord with both G and O"
    return None


def drum_shape_error(diff: str, lanes: str) -> str | None:
    if not lanes:
        return "empty gem"
    pads = [c for c in lanes if c != "K"]
    for c in "YBG":
        if c in lanes and c.lower() in lanes:
            return f"{c} as cymbal and tom at once"
    if len(pads) > 2:
        return "more than two pads at once"
    if diff == "E" and "K" in lanes and pads:
        return "Easy never pairs kick with a pad"
    if diff == "M" and "K" in lanes and len(pads) >= 2:
        return "no 3-limb hits on Medium"
    return None


# ============================================================================ helpers
def _beat_slots(b0: int, b1: int, r: int) -> list[int]:
    return [b0 + round(i * (b1 - b0) / r) for i in range(r)]


def _choose_res(b0: int, b1: int, ticks: list[int], want: list[int] = (), between=()) -> int:
    """Tokens for one beat: the smallest resolution whose slots hit every gem tick exactly,
    refined (up to 16ths) so that sustain ends in `want` fall on a slot and every (lo, hi) in
    `between` has a slot strictly inside it (room for a '-'). Gems off every grid get the
    resolution with the most exact hits (the rest are drawn with @ offsets)."""
    n = len(ticks)

    def exact(r, ts):
        s = set(_beat_slots(b0, b1, r))
        return all(t in s for t in ts)

    def room(r, only_gap):
        s = _beat_slots(b0, b1, r)
        return all(any(lo < x < hi for x in s) for lo, hi, gap in between if gap or not only_gap)

    rg = next((r for r in RESOLUTIONS if r >= n and exact(r, ticks)), None)
    if rg is not None:
        # 1: every sustain end on a slot with room for its '-'; 2: room for the runs that end at
        # the next gem (their end is implied by the 1/16 gap); otherwise the gems' own grid
        for ends, only_gap in ((want, False), ((), True)):
            if not ends and not between:
                continue
            for r in RESOLUTIONS:
                if r > max(WANT_RES_MAX, rg):
                    break
                if r >= n and exact(r, ticks) and exact(r, ends) and room(r, only_gap):
                    return r
        return rg
    cands = [r for r in RESOLUTIONS if r >= n] or [RESOLUTIONS[-1]]

    def score(r):
        slots = _beat_slots(b0, b1, r)
        idx = _assign_slots(slots, ticks)
        hits = sum(1 for t, j in zip(ticks, idx) if j >= 0 and slots[j] == t)
        return (-hits, sum(abs(t - slots[j]) for t, j in zip(ticks, idx) if j >= 0), r)
    return min(cands, key=score)


def _assign_slots(slots: list[int], ticks: list[int]) -> list[int]:
    """Distinct, increasing slot indices nearest to each (sorted) tick; -1 when there is no room."""
    n, r = len(ticks), len(slots)
    idx = [min(range(r), key=lambda k: (abs(slots[k] - t), k)) for t in ticks]
    for i in range(1, n):
        idx[i] = max(idx[i], idx[i - 1] + 1)
    if n and idx[-1] > r - 1:
        idx[-1] = r - 1
        for i in range(n - 2, -1, -1):
            idx[i] = min(idx[i], idx[i + 1] - 1)
    return [i if i >= 0 else -1 for i in idx]


def chart_end(chart: Chart, tm: TempoMap) -> int:
    if chart.events.end is not None:
        return chart.events.end
    last = chart.last_content_tick()
    return tm.bar_start_tick(tm.bar_of(last) + 1)


def n_bars(chart: Chart, tm: TempoMap) -> int:
    end = chart_end(chart, tm)
    return tm.bar_of(max(0, end - 1))


def section_at(chart: Chart, tick: int) -> str:
    name = ""
    for t, s in sorted(chart.sections):
        if t <= tick:
            name = s
        else:
            break
    return name[4:] if name.startswith("prc_") else name


def pitch_name(p: int | None) -> str:
    if p is None:
        return "-"
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


def parse_pitch(s: str) -> int | None:
    if s in ("-", "x", "X", "none"):
        return None
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)", s)
    if not m:
        raise ValueError(f"bad pitch {s!r}")
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1).upper()]
    acc = {"#": 1, "b": -1, "": 0}[m.group(2)]
    return (int(m.group(3)) + 1) * 12 + base + acc


def _fmt_num(x: float) -> str:
    return f"{x:.2f}"


def fmt_pos(tm: TempoMap, tick: int) -> str:
    bar, beat, frac = tm.bar_beat(tick)
    if abs(frac) < 1e-9:
        return f"{bar}.{beat}"
    f = f"{frac:.3f}"[2:].rstrip("0") or "0"
    return f"{bar}.{beat}.{f}"


def parse_pos(tm: TempoMap, s: str) -> int:
    m = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?", s.strip())
    if not m:
        raise ValueError(f"bad position {s!r}")
    bar, beat = int(m.group(1)), int(m.group(2))
    frac = float("0." + m.group(3)) if m.group(3) else 0.0
    spans = tm.beat_spans_in_bar(bar)
    if not 1 <= beat <= len(spans) + 1:
        raise ValueError(f"beat {beat} out of range in bar {bar}")
    if beat == len(spans) + 1:          # "bar.N+1" = end of bar
        return tm.bar_end_tick(bar)
    b0, b1 = spans[beat - 1]
    return int(round(b0 + frac * (b1 - b0)))


def _quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# ============================================================================ analysis overlay
@dataclass
class Analysis:
    sections: list | None = None      # [{t0,t1,label,group,energy}]
    chords: list | None = None        # [{t0,t1,label}]
    onsets: list | None = None        # [(t, strength)]
    notes: list | None = None         # [(t, pitch, vel)]
    drum_hits: list | None = None     # [(t, cls, vel)]
    vocal_syl: list | None = None     # [(t0, t1, pitch)]
    low_spans: list | None = None


def load_analysis(song_dir, part: str) -> Analysis:
    import json
    from pathlib import Path

    ad = Path(song_dir) / "analysis"
    a = Analysis()

    def j(name):
        p = ad / name
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    s = j("sections.json")
    if s:
        a.sections = s.get("sections")
    c = j("chords.json")
    if c:
        a.chords = c.get("chords")
    bg = j("beatgrid.json")
    if bg:
        a.low_spans = (bg.get("confidence") or {}).get("low_spans")
    if part in ("guitar", "bass", "keys"):
        n = j(f"notes_{part}.json")
        if n:
            a.onsets = [(o["t"], o.get("strength", 1.0)) for o in n.get("onsets", [])]
            a.notes = [(x["t"], x.get("pitch"), x.get("vel", 1.0)) for x in n.get("notes", [])]
    elif part == "drums":
        d = j("drums.json")
        if d:
            a.drum_hits = [(h["t"], h.get("cls", ""), h.get("vel", 1.0)) for h in d.get("hits", [])]
            a.onsets = [(h[0], h[2]) for h in a.drum_hits]
    else:
        v = j("vocals.json")
        if v:
            syl = []
            for ph in (v.get("lead") or {}).get("phrases", []):
                for w in ph.get("words", []):
                    for sy in w.get("syllables", []):
                        syl.append((sy.get("t0"), sy.get("t1"), sy.get("pitch")))
            a.vocal_syl = syl
    return a


DRUM_CLS_CHAR = {"kick": "k", "snare": "s", "hihat_closed": "h", "hihat_open": "o", "tom_high": "1",
                 "tom_mid": "2", "tom_low": "3", "ride": "r", "crash": "c", "perc_low": "l",
                 "perc_mid": "m", "perc_high": "p"}


def _overlay_lines(tm: TempoMap, bar: int, beat_slots: list[list[int]], an: Analysis) -> list[str]:
    out = []
    spans = tm.beat_spans_in_bar(bar)
    t_bar0, t_bar1 = tm.tick_to_sec(tm.bar_start_tick(bar)), tm.tick_to_sec(tm.bar_end_tick(bar))

    flat = [s for slots in beat_slots for s in slots]

    def windows():
        # Voronoi windows: each analysis event belongs to exactly one (nearest) slot
        k = 0
        for bi, slots in enumerate(beat_slots):
            b0, b1 = spans[bi]
            step = (b1 - b0) / len(slots)
            ws = []
            for s in slots:
                lo = (flat[k - 1] + s) / 2 if k > 0 else s - step / 2
                hi = (s + flat[k + 1]) / 2 if k + 1 < len(flat) else s + step / 2
                ws.append((tm.tick_to_sec(lo), tm.tick_to_sec(hi)))
                k += 1
            yield ws

    def line(label, fn):
        groups = []
        for wins in windows():
            groups.append(" ".join(fn(a, b) for a, b in wins))
        out.append(f"#  {label:<3}: " + " | ".join(groups))

    if an.onsets:
        ts = sorted(an.onsets)
        keys = [t for t, _ in ts]

        def on(a, b):
            i, j = bisect.bisect_left(keys, a), bisect.bisect_left(keys, b)
            if i >= j:
                return "."
            s = max(x[1] for x in ts[i:j])
            return str(max(1, min(9, int(math.ceil(s * 9)))))
        line("on", on)
    if an.notes:
        ns = sorted((n for n in an.notes if n[1] is not None), key=lambda n: n[0])
        keys = [n[0] for n in ns]

        def pc(a, b):
            i, j = bisect.bisect_left(keys, a), bisect.bisect_left(keys, b)
            if i >= j:
                return "."
            best = max(ns[i:j], key=lambda n: n[2])
            return PC_CHARS[int(round(best[1])) % 12]
        line("pc", pc)
    if an.drum_hits:
        hs = sorted(an.drum_hits)
        keys = [h[0] for h in hs]

        def dr(a, b):
            i, j = bisect.bisect_left(keys, a), bisect.bisect_left(keys, b)
            if i >= j:
                return "."
            cl = sorted(set(DRUM_CLS_CHAR.get(h[1], "?") for h in hs[i:j]))
            return "".join(cl)[:3]
        line("dr", dr)
    if an.vocal_syl:
        items = []
        for t0, t1, p in an.vocal_syl:
            if t0 is None or not (t_bar0 <= t0 < t_bar1):
                continue
            tick = tm.sec_to_tick(t0)
            _b, beat, frac = tm.bar_beat(tick)
            ln = (tm.sec_to_tick(t1) - tick) / tm.beat_len_at(tick) if t1 else 0
            items.append(f"{beat + frac:.2f} {ln:.2f} {pitch_name(None if p is None else int(round(p)))}")
        if items:
            out.append("#  asr: " + " | ".join(items))
    return out


def _header_extra(tm: TempoMap, bar: int, an: Analysis | None) -> str:
    if an is None:
        return ""
    bits = []
    t0, t1 = tm.tick_to_sec(tm.bar_start_tick(bar)), tm.tick_to_sec(tm.bar_end_tick(bar))
    if an.chords:
        toks = []
        for b0, _b1 in tm.beat_spans_in_bar(bar):
            ts = tm.tick_to_sec(b0)
            lab = "."
            for c in an.chords:
                if c["t0"] <= ts + 1e-6 < c["t1"]:
                    lab = c["label"]
                    break
            toks.append(lab)
        # only print a chord when it changes
        prev = None
        shown = []
        for lab in toks:
            shown.append(lab if lab != prev else ".")
            prev = lab
        half = max(1, len(shown) // 2)
        bits.append("chords: " + " | ".join(" ".join(shown[i:i + half]) for i in range(0, len(shown), half)))
    if an.sections:
        for s in an.sections:
            if s["t0"] <= t0 + 1e-6 < s["t1"]:
                bits.append(f"ana: {s.get('label')} g{s.get('group')} e{float(s.get('energy', 0)):.2f}")
                break
    if an.low_spans:
        if any(a < t1 and b > t0 for a, b, *_ in an.low_spans):
            bits.append("LOW-CONFIDENCE GRID")
    return ("  " + "  ".join(bits)) if bits else ""


# ============================================================================ grid engine
class GTok(NamedTuple):
    """One gem token: lanes, flag ("h" force HOPO, "s" force strum, ""), tick offset from its
    slot, explicit sustain length (None = given by the '-' run that follows)."""
    lanes: str
    flag: str = ""
    off: int = 0
    dur: Optional[int] = None


def _flag_of(flags: str) -> str:
    return "h" if "h" in flags else ("s" if "s" in flags else "")


def tok_text(t, kind: str) -> str:
    if isinstance(t, str):
        return t
    s = canon_five(t.lanes) if kind == "five" else canon_drums(t.lanes)
    if kind == "five":
        s += {"h": "^", "s": "!"}.get(t.flag, "")
    if t.off:
        s += f"@{t.off:+d}"
    if t.dur is not None:
        s += f"={t.dur}"
    return s


def _wanted_ends(gems) -> tuple[list[int], list[tuple[int, int, bool]]]:
    """What show needs to draw every sustain as a '-' run: ends that must fall on a slot, and
    (gem tick, end, gap_rule) triples that need a slot in between for at least one '-'. A
    sustain that stops exactly 1/16 before the next gem is drawn as a run up to that gem (the
    gap rule restores the end)."""
    ends, between = set(), []
    for i, g in enumerate(gems):
        if getattr(g, "dur", 0) > 0:
            e = g.tick + g.dur
            if i + 1 < len(gems) and e == gems[i + 1].tick - SUSTAIN_GAP:
                between.append((g.tick, gems[i + 1].tick, True))
                continue
            ends.add(e)
            between.append((g.tick, e, False))
    return sorted(ends), between


def _dash_until(gems: list, i: int) -> int:
    g = gems[i]
    if g.dur <= 0:
        return -1
    e = g.tick + g.dur
    if i + 1 < len(gems) and e == gems[i + 1].tick - SUSTAIN_GAP:
        return gems[i + 1].tick
    return e


def _render(tm: TempoMap, gems: list, bars: list[int], kind: str, explicit=frozenset()):
    """Lay out `gems` (sorted, one difficulty) over `bars` (sorted).

    Returns (rows, stream, lossy): rows = {bar: [(slots, toks)] per beat}; stream = the slot
    stream [(bar, slot_tick, tok)] in order (tok "." / "-" / GTok); lossy = bars where gems had
    to be dropped from the picture (more gems in a beat than 16 slots). Gems whose tick is in
    `explicit` carry their exact sustain length (`=N`)."""
    gticks = [g.tick for g in gems]
    want, between = _wanted_ends(gems) if kind == "five" else ([], [])
    index = {g.tick: i for i, g in enumerate(gems)}
    rows: dict[int, list] = {}
    gem_at: dict[tuple, object] = {}
    lossy: set[int] = set()
    for bar in bars:
        beats = []
        for bi, (b0, b1) in enumerate(tm.beat_spans_in_bar(bar)):
            i0, i1 = bisect.bisect_left(gticks, b0), bisect.bisect_left(gticks, b1)
            ws = want[bisect.bisect_left(want, b0):bisect.bisect_left(want, b1)]
            bw = [x for x in between if b0 <= x[0] < b1 and x[1] <= b1]
            r = _choose_res(b0, b1, gticks[i0:i1], ws, bw)
            slots = _beat_slots(b0, b1, r)
            toks: list = ["."] * r
            for k, j in enumerate(_assign_slots(slots, gticks[i0:i1])):
                g = gems[i0 + k]
                if j < 0 or toks[j] != ".":
                    lossy.add(bar)
                    continue
                dur = g.dur if (kind == "five" and g.tick in explicit) else None
                toks[j] = GTok(g.lanes, _flag_of(g.flags) if kind == "five" else "", g.tick - slots[j], dur)
                gem_at[(bar, bi, j)] = g
            beats.append((slots, toks))
        rows[bar] = beats
    if kind == "five":                                 # draw sustains as '-' runs
        prev, sus_end = None, -1
        for bar in bars:
            if prev is None or bar != prev + 1:
                b0 = tm.bar_start_tick(bar)
                i = bisect.bisect_left(gticks, b0) - 1
                sus_end = _dash_until(gems, i) if i >= 0 else -1
            for bi, (slots, toks) in enumerate(rows[bar]):
                for j, st in enumerate(slots):
                    if isinstance(toks[j], GTok):
                        g = gem_at[(bar, bi, j)]
                        sus_end = _dash_until(gems, index[g.tick])
                    elif st < sus_end:
                        toks[j] = "-"
            prev = bar
    stream = [(bar, st, t) for bar in bars for slots, toks in rows[bar] for st, t in zip(slots, toks)]
    return rows, stream, lossy


def _runs(tm: TempoMap, stream: list):
    """Read a slot stream. Returns (gems, leads, errors):

    gems  = [(i, run_end, run_open, n_dash)] for every gem token at stream index i; run_end is
            None without a '-' run, else the tick where the run stops (next non-'-' slot, or the
            end of the last bar of a stretch of consecutive bars when `run_open`);
    leads = {bar: (end, open)} for '-' runs at the start of a stretch;
    errors = (i, message) for '-' after an empty slot."""
    n = len(stream)

    def cons(j):
        return j > 0 and (stream[j][0] == stream[j - 1][0] or stream[j][0] == stream[j - 1][0] + 1)

    def run_from(i):
        j = i
        while j < n and stream[j][2] == "-" and (j == i or cons(j)):
            j += 1
        closed = j < n and cons(j)
        end = stream[j][1] if closed else tm.bar_end_tick(stream[j - 1][0])
        return j, end, not closed

    gems, leads, errs = [], {}, []
    i = 0
    while i < n:
        bar, _st, tok = stream[i]
        if tok == "-":
            j, end, op = run_from(i)
            if i == 0 or not cons(i):
                leads[bar] = (end, op)
            else:
                errs.append((i, "'-' after an empty slot (nothing to sustain)"))
            i = j
            continue
        if tok == ".":
            i += 1
            continue
        if i + 1 < n and stream[i + 1][2] == "-" and cons(i + 1):
            j, end, op = run_from(i + 1)
            gems.append((i, end, op, j - i - 1))
            i = j
        else:
            gems.append((i, None, False, 0))
            i += 1
    return gems, leads, errs


def _build_grid(tm: TempoMap, kind: str, stream: list, gems_orig: list, present: list[int]):
    """Gems of one difficulty after replacing the bars `present` by `stream`.

    Returns (out, info): info["edited"] = ticks of gems written from the text plus a re-cut
    incoming sustain, info["errors"] / info["warnings"] = [(bar, message)], info["dash"] =
    ticks whose length came from a '-' run (show uses it to decide where =N is needed)."""
    pset = set(present)
    errors, warnings = [], []
    entries, leads, run_errs = _runs(tm, stream)
    for i, msg in run_errs:
        errors.append((stream[i][0], msg))
    kept = [g for g in gems_orig if tm.bar_of(g.tick) not in pset]
    new, dash = [], {}
    for i, run_end, run_open, ndash in entries:
        bar, st, t = stream[i]
        tick = st + t.off
        if t.off:
            beat = next(((b0, b1) for b0, b1 in tm.beat_spans_in_bar(bar) if b0 <= st < b1), None)
            if beat is None or not (beat[0] <= tick < beat[1]):
                errors.append((bar, f"{tok_text(t, kind)}: the @ offset moves the gem out of its beat"))
                continue
        if kind == "drums":
            new.append(DrumGem(tick, canon_drums(t.lanes)))
            continue
        if t.dur is not None:
            if ndash:
                end = tick + t.dur
                dslots = [stream[k][1] for k in range(i + 1, i + 1 + ndash)]
                nxt = stream[i + 1 + ndash] if i + 1 + ndash < len(stream) and not run_open else None
                if any(s >= end for s in dslots) or (nxt is not None and nxt[2] == "." and nxt[1] < end):
                    errors.append((bar, f"{tok_text(t, kind)}: the '-' run after it does not match ={t.dur} "
                                        "(fix the run or drop the =N)"))
                    continue
            new.append(FiveGem(tick, t.dur, canon_five(t.lanes), t.flag))
        elif run_end is not None:
            new.append(FiveGem(tick, run_end - tick, canon_five(t.lanes), t.flag))
            dash[tick] = ndash
        else:
            new.append(FiveGem(tick, 0, canon_five(t.lanes), t.flag))
    ticks_new = [g.tick for g in new]
    dup = sorted({x for x in ticks_new if ticks_new.count(x) > 1})
    for x in dup:
        errors.append((tm.bar_of(x), f"two gems at tick {x}"))
    out = sorted(kept + new, key=lambda g: g.tick)
    edited = set(ticks_new)
    if kind == "five":
        otick = [g.tick for g in out]
        o_rows, o_stream, _ = _render(tm, gems_orig, present, kind)
        _e, o_leads, _x = _runs(tm, o_stream)
        prev = None
        for bar in present:
            stretch_start = prev is None or bar != prev + 1
            prev = bar
            if not stretch_start:
                continue
            new_lead, old_lead = leads.get(bar), o_leads.get(bar)
            if new_lead == old_lead:
                continue
            b0 = tm.bar_start_tick(bar)
            idx = bisect.bisect_left(otick, b0) - 1
            if idx < 0:
                errors.append((bar, "'-' at bar start but no earlier gem to sustain"))
                continue
            g = out[idx]
            if new_lead is not None:
                out[idx] = g._replace(dur=new_lead[0] - g.tick)
                dash[g.tick] = 1
            else:
                out[idx] = g._replace(dur=b0 - g.tick if g.dur > 0 and g.tick + g.dur > b0 else g.dur)
            edited.add(g.tick)
        # '-' runs that run into the next gem leave a 1/16 gap; too-short runs are dropped
        for k, g in enumerate(out):
            if g.tick not in dash or g.dur <= 0:
                continue
            d = g.dur
            if k + 1 < len(out) and g.tick + d > out[k + 1].tick - SUSTAIN_GAP:
                d = out[k + 1].tick - SUSTAIN_GAP - g.tick
            if d < SUSTAIN_MIN:
                warnings.append((tm.bar_of(g.tick), f"'-' run after the gem at {fmt_pos(tm, g.tick)} is shorter "
                                                    "than a 1/16 once the gap is left: no sustain"))
                d = 0
            out[k] = g._replace(dur=d)
    return out, {"edited": edited, "errors": errors, "warnings": warnings, "dash": set(dash)}


def render_rows(tm: TempoMap, gems: list, bars: list[int], kind: str):
    """(rows, lossy) for show: exact by construction; =N only where a '-' run cannot say it."""
    gems = sorted(gems, key=lambda g: g.tick)
    rows, stream, lossy = _render(tm, gems, bars, kind)
    if kind != "five":
        return rows, lossy
    out, _info = _build_grid(tm, kind, stream, gems, bars)
    got = {g.tick: g.dur for g in out}
    explicit = {g.tick for g in gems if tm.bar_of(g.tick) in set(bars) and got.get(g.tick) != g.dur}
    if explicit:
        rows, stream, lossy = _render(tm, gems, bars, kind, explicit)
    return rows, lossy


# ============================================================================ show
def _bar_range(spec: str | None, total: int) -> list[int]:
    if not spec:
        return list(range(1, total + 1))
    out = []
    for piece in spec.split(","):
        piece = piece.strip()
        if "-" in piece:
            a, b = piece.split("-", 1)
            a = int(a) if a else 1
            b = int(b) if b else total
        else:
            a = b = int(piece)
        out.extend(range(max(1, a), min(total, b) + 1))
    return sorted(set(out))


def show(chart: Chart, part: str, diff: str = "X", bars: str | None = None,
         analysis: Analysis | None = None, lyrics: bool = False) -> str:
    """Render part/diff for the given bar spec ("17-24", "5", "1-4,9-12" or None = all)."""
    if part not in chart.parts:
        raise KeyError(f"chart has no part {part!r}")
    p = chart.parts[part]
    tm = chart.tempo()
    total = n_bars(chart, tm)
    sel = _bar_range(bars, total)
    if isinstance(p, VocalPart):
        return _show_vocals(chart, part, p, tm, sel, analysis, lyrics)
    kind = "five" if isinstance(p, FivePart) else "drums"
    gems = sorted(p.diffs.get(diff, []), key=lambda g: g.tick)
    rows, lossy = render_rows(tm, gems, sel, kind)
    lines = [f"@part {part} {diff}"]
    if kind == "five":
        lines.append("# tokens: . empty, - sustain continues, GRYBO lanes, ^ force HOPO, ! force strum; "
                     "=N exact sustain in ticks (480 = 1/4), @+N tick offset from the slot")
    else:
        lines.append("# tokens: . empty, K kick, R snare, Y/B/G cymbals, y/b/g toms; @+N tick offset from the slot")
    if analysis is not None and analysis.notes:
        lines.append("# pc: lowercase = natural, UPPERCASE = sharp (C = C#)")
    for bar in sel:
        b0 = tm.bar_start_tick(bar)
        num, den = tm.ts_at(b0)
        hdr = f"# bar {bar}  {section_at(chart, b0) or '-'}  {num}/{den}  bpm {tm.bpm_at(b0):.1f}"
        hdr += _header_extra(tm, bar, analysis)
        if bar in lossy:
            hdr += "  !! more gems in a beat than 16 slots: some are not shown, do not apply this bar"
        lines.append(hdr)
        if analysis is not None:
            lines.extend(_overlay_lines(tm, bar, [s for s, _t in rows[bar]], analysis))
        lines.append(f"{bar} | " + " | ".join(" ".join(tok_text(t, kind) for t in toks) for _s, toks in rows[bar])
                     + " |")
    return "\n".join(lines) + "\n"


def _vocal_tokens(tm: TempoMap, n: VocalNote, lyrics: bool) -> tuple[str, str, str, str]:
    from rb3f.midi_io import join_lyric

    _bar, beat, frac = tm.bar_beat(n.tick)
    bl = tm.beat_len_at(n.tick)
    pos = _fmt_num(beat + frac)
    ln = _fmt_num(n.dur / bl)
    pt = pitch_name(n.pitch)
    if lyrics:
        ly = join_lyric(n.lyric, n.flags)
    else:
        ly = join_lyric("+" if "+" in n.flags and n.lyric.startswith("+") else "~", n.flags)
    return pos, ln, pt, _quote(ly)


def _show_vocals(chart, part, p: VocalPart, tm, sel, analysis, lyrics) -> str:
    lines = [f"@part {part}"]
    lines.append("# note: <beat pos> <length in beats> <pitch|-> \"lyric\"   positions bar.beat[.frac]")
    if not lyrics:
        lines.append('# lyrics masked as "~" (kept on apply); use --lyrics with --out to see them')
    b_first = tm.bar_start_tick(sel[0]) if sel else 0
    b_last = tm.bar_end_tick(sel[-1]) if sel else 0
    selset = set(sel)
    for s in p.phrases:
        if tm.bar_of(s.tick) in selset:
            lines.append(f"@phrase {fmt_pos(tm, s.tick)} - {fmt_pos(tm, s.tick + s.dur)}")
    notes = sorted(p.notes, key=lambda n: n.tick)
    by_bar: dict[int, list] = {}
    for n in notes:
        if b_first <= n.tick < b_last:
            by_bar.setdefault(tm.bar_of(n.tick), []).append(n)
    for bar in sel:
        b0 = tm.bar_start_tick(bar)
        num, den = tm.ts_at(b0)
        hdr = f"# bar {bar}  {section_at(chart, b0) or '-'}  {num}/{den}  bpm {tm.bpm_at(b0):.1f}"
        if analysis is not None:
            hdr += _header_extra(tm, bar, analysis)
        lines.append(hdr)
        if analysis is not None:
            lines.extend(_overlay_lines(tm, bar, [], analysis) if analysis.vocal_syl else [])
        items = [" ".join(_vocal_tokens(tm, n, lyrics)) for n in by_bar.get(bar, [])]
        lines.append(f"{bar} |" + ("".join(f" {it} |" for it in items) if items else ""))
    return "\n".join(lines) + "\n"


# ============================================================================ apply
_FIVE_TOK = re.compile(r"^([GRYBO]+)([\^!]?)(?:@([+-]\d+))?(?:=(\d+))?$")
_DRUM_TOK = re.compile(r"^([KRYBGybg]+)(?:@([+-]\d+))?$")
_BAR_LINE = re.compile(r"^\s*(\d+)\s*\|(.*)$")


def _parse_blocks(text: str) -> list[dict]:
    blocks = []
    cur = None
    for ln_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@part"):
            bits = line.split()
            if len(bits) < 2:
                raise TabError([f"line {ln_no}: @part needs a part name"])
            cur = {"part": bits[1], "diff": bits[2] if len(bits) > 2 else None, "bars": [], "phrases": [],
                   "line": ln_no}
            blocks.append(cur)
            continue
        if cur is None:
            raise TabError([f"line {ln_no}: content before any @part line"])
        if line.startswith("@phrase"):
            cur["phrases"].append((ln_no, line[len("@phrase"):].strip()))
            continue
        m = _BAR_LINE.match(line)
        if not m:
            raise TabError([f"line {ln_no}: cannot parse {line[:40]!r}"])
        cur["bars"].append((ln_no, int(m.group(1)), m.group(2)))
    return blocks


def apply_tab(chart: Chart, text: str) -> tuple[Chart, dict]:
    """Return (new_chart, summary). Raises TabError listing every problem; `chart` is untouched."""
    new = chart.copy()
    tm = new.tempo()
    total = n_bars(new, tm)
    errors: list[str] = []
    warnings: list[str] = []
    summary: dict = {}
    blocks = _parse_blocks(text)
    if not blocks:
        raise TabError(["no @part block found"])
    seen = set()
    for b in blocks:
        part = b["part"]
        if part not in new.parts:
            errors.append(f"line {b['line']}: chart has no part {part!r}")
            continue
        p = new.parts[part]
        key = (part, b["diff"])
        if key in seen:
            errors.append(f"line {b['line']}: duplicate block for {part} {b['diff'] or ''}")
        seen.add(key)
        bars_in = [x[1] for x in b["bars"]]
        dup = {x for x in bars_in if bars_in.count(x) > 1}
        if dup:
            errors.append(f"{part}: bars repeated in file: {sorted(dup)}")
        for ln_no, bar, _ in b["bars"]:
            if not 1 <= bar <= total:
                errors.append(f"line {ln_no}: bar {bar} outside the song (1-{total})")
        if errors:
            continue
        try:
            if isinstance(p, VocalPart):
                n = _apply_vocals(new, tm, part, p, b, errors)
            else:
                diff = b["diff"]
                if diff not in DIFFS:
                    errors.append(f"line {b['line']}: difficulty must be one of X H M E")
                    continue
                n = _apply_grid(new, tm, part, p, diff, b, errors, warnings)
            summary[f"{part} {b['diff'] or ''}".strip()] = n
        except ValueError as e:
            errors.append(f"{part}: {e}")
    if errors:
        raise TabError(errors)
    new.sort()
    from rb3f import provenance

    for part, diff in seen:
        p0, p1 = chart.parts.get(part), new.parts.get(part)
        if isinstance(p1, (FivePart, DrumPart)) and diff in DIFFS and \
                [list(g) for g in p0.diffs.get(diff, [])] != [list(g) for g in p1.diffs.get(diff, [])]:
            provenance.record(new, part, [diff], "tab")
    if warnings:
        summary["warnings"] = warnings
    return new, summary


def _parse_grid_bars(tm: TempoMap, kind: str, bars: list, errors: list):
    """[(ln_no, bar, body)] -> (stream, line_of) or (None, line_of) after errors."""
    stream, line_of, ok = [], {}, True
    for ln_no, bar, body in bars:
        line_of[bar] = ln_no
        body = body.strip()
        if body.endswith("|"):
            body = body[:-1]
        beats = [x.strip() for x in body.split("|")]
        spans = tm.beat_spans_in_bar(bar)
        if len(beats) != len(spans):
            errors.append(f"line {ln_no}: bar {bar} has {len(beats)} beats, expected {len(spans)}")
            ok = False
            continue
        for bi, (beat, (b0, b1)) in enumerate(zip(beats, spans)):
            toks = beat.split()
            if len(toks) not in RESOLUTIONS:
                errors.append(f"line {ln_no}: bar {bar} beat {bi + 1} has {len(toks)} tokens "
                              f"(allowed {','.join(map(str, RESOLUTIONS))})")
                ok = False
                continue
            for st, tok in zip(_beat_slots(b0, b1, len(toks)), toks):
                if tok in (".", "-"):
                    if tok == "-" and kind == "drums":
                        errors.append(f"line {ln_no}: bar {bar}: '-' (sustain) is not valid on drums")
                        ok = False
                    stream.append((bar, st, tok))
                    continue
                m = (_FIVE_TOK if kind == "five" else _DRUM_TOK).match(tok)
                if not m or len(set(m.group(1))) != len(m.group(1)):
                    hint = ""
                    if kind == "drums" and "=" in tok:
                        hint = " (drums have no sustains)"
                    errors.append(f"line {ln_no}: bar {bar}: bad {'five-lane' if kind == 'five' else 'drum'} "
                                  f"token {tok!r}{hint}")
                    ok = False
                    continue
                if kind == "five":
                    flag = {"^": "h", "!": "s", "": ""}[m.group(2)]
                    off = int(m.group(3)) if m.group(3) else 0
                    dur = int(m.group(4)) if m.group(4) is not None else None
                    stream.append((bar, st, GTok(canon_five(m.group(1)), flag, off, dur)))
                else:
                    off = int(m.group(2)) if m.group(2) else 0
                    stream.append((bar, st, GTok(canon_drums(m.group(1)), "", off, None)))
    return (stream if ok else None), line_of


def _natural_hopo(prev, g) -> bool:
    if prev is None or len(g.lanes) > 1 or g.tick - prev.tick > HOPO_TICKS:
        return False
    return g.lanes not in prev.lanes or len(prev.lanes) > 1


def _apply_grid(chart: Chart, tm: TempoMap, part: str, p, diff: str, block: dict, errors: list,
                warnings: list) -> dict:
    kind = "five" if isinstance(p, FivePart) else "drums"
    bars = sorted(block["bars"], key=lambda x: x[1])
    present = sorted({bar for _, bar, _ in bars})
    pset = set(present)
    stream, line_of = _parse_grid_bars(tm, kind, bars, errors)
    if stream is None:
        return {}
    gems = sorted(p.diffs.get(diff, []), key=lambda g: g.tick)
    out, info = _build_grid(tm, kind, stream, gems, present)
    where = f"{part} {diff}"

    def at(bar):
        return f"line {line_of.get(bar, block['line'])}: bar {bar}"

    for bar, msg in info["errors"]:
        errors.append(f"{at(bar)}: {msg}")
    if info["errors"]:
        return {}
    for bar, msg in info["warnings"]:
        warnings.append(f"{where} bar {bar}: {msg}")
    orig_at = {g.tick: g for g in gems}
    n_err = len(errors)
    prev = None
    otick = [g.tick for g in out]
    check = set(info["edited"])          # + any sustain coming into a stretch from outside it
    for i, bar in enumerate(present):
        if i == 0 or bar != present[i - 1] + 1:
            j = bisect.bisect_left(otick, tm.bar_start_tick(bar)) - 1
            if j >= 0:
                check.add(out[j].tick)
    for k, g in enumerate(out):
        mine = tm.bar_of(g.tick) in pset
        if mine:
            o = orig_at.get(g.tick)
            same_gem = o is not None and o.lanes == g.lanes and getattr(o, "flags", "") == getattr(g, "flags", "")
            if not same_gem:                 # legality is checked on new or changed gems only
                err = (five_shape_error(part, diff, g.lanes, g.flags) if kind == "five"
                       else drum_shape_error(diff, g.lanes))
                if err:
                    errors.append(f"{at(tm.bar_of(g.tick))}: {tok_text(GTok(g.lanes, getattr(g, 'flags', '')), kind)}"
                                  f": {err}")
            if kind == "five" and diff in "ME" and "s" not in g.flags and _natural_hopo(prev, g):
                warnings.append(f"{where} bar {tm.bar_of(g.tick)}: {g.lanes} at {fmt_pos(tm, g.tick)} would be an "
                                f"auto-HOPO on {diff}: write it as {g.lanes}! (forced strum) or space the notes")
        if kind == "five" and g.dur > 0 and g.tick in check and k + 1 < len(out):
            nx = out[k + 1]
            gap = nx.tick - (g.tick + g.dur)
            if gap < GAP_FLOOR:
                what = (f"sustain of {g.lanes} at {fmt_pos(tm, g.tick)} ({g.dur} ticks) "
                        + ("overlaps" if gap < 0 else f"ends {gap} ticks before")
                        + f" the next gem at {fmt_pos(tm, nx.tick)}")
                if part == "keys" and diff in "XH" and gap < 0:
                    warnings.append(f"{where}: {what} (allowed on keys {diff})")
                elif gap >= 0:
                    warnings.append(f"{where} bar {tm.bar_of(g.tick)}: {what} (1/16 = 120 is standard; "
                                    f"={max(0, nx.tick - g.tick - SUSTAIN_GAP)} leaves it)")
                else:
                    errors.append(f"{at(tm.bar_of(g.tick))}: {what}; shorten it "
                                  f"(at most ={max(0, nx.tick - g.tick - SUSTAIN_GAP)} leaves a 1/16)")
        if kind == "five" and g.dur > 0 and g.tick in info["edited"] and g.dur < SUSTAIN_MIN and g.tick not in info["dash"]:
            warnings.append(f"{where} bar {tm.bar_of(g.tick)}: ={g.dur} is shorter than a 1/16; RB3 plays it "
                            "as a plain gem")
        prev = g
    if len(errors) > n_err:
        return {}
    old_in = [g for g in gems if tm.bar_of(g.tick) in pset]
    new_in = [g for g in out if tm.bar_of(g.tick) in pset]
    same = len(set(old_in) & set(new_in))
    p.diffs[diff] = out
    return {"bars": len(present), "kept": same, "new_or_changed": len(new_in) - same,
            "removed": len(old_in) - same}


_VOC_ITEM = re.compile(r'^\s*([0-9.]+)\s+([0-9.]+)\s+(\S+)\s+"((?:[^"\\]|\\.)*)"\s*$')


def _apply_vocals(chart: Chart, tm: TempoMap, part: str, p: VocalPart, block: dict, errors: list) -> dict:
    from rb3f.midi_io import split_lyric

    present = {bar for _, bar, _ in block["bars"]}
    # original renderings for preservation
    orig_notes = [n for n in p.notes if tm.bar_of(n.tick) in present]
    by_key_masked = {}
    by_key_full = {}
    for n in orig_notes:
        bar = tm.bar_of(n.tick)
        by_key_masked.setdefault((bar,) + _vocal_tokens(tm, n, False), []).append(n)
        by_key_full.setdefault((bar,) + _vocal_tokens(tm, n, True), []).append(n)
    new_notes = []
    changed = 0
    for ln_no, bar, body in block["bars"]:
        body = body.strip()
        items = [x for x in body.split("|") if x.strip()]
        b0, b1 = tm.bar_start_tick(bar), tm.bar_end_tick(bar)
        for it in items:
            m = _VOC_ITEM.match(it)
            if not m:
                errors.append(f"line {ln_no}: bar {bar}: cannot parse note #{items.index(it) + 1} "
                              '(expected: <pos> <len> <pitch|-> "lyric")')
                continue
            pos_s, len_s, pitch_s, ly_q = m.groups()
            ly_raw = re.sub(r"\\(.)", r"\1", ly_q)
            key_full = (bar, pos_s, len_s, pitch_s, _quote(ly_raw))
            pool = by_key_full.get(key_full) or by_key_masked.get(key_full)
            if pool:
                new_notes.append(pool.pop(0))
                continue
            try:
                pitch = parse_pitch(pitch_s)
                pos, ln = float(pos_s), float(len_s)
            except ValueError as e:
                errors.append(f"line {ln_no}: bar {bar}: {e}")
                continue
            spans = tm.beat_spans_in_bar(bar)
            bi = int(math.floor(pos)) - 1
            if not (0 <= bi < len(spans)):
                errors.append(f"line {ln_no}: bar {bar}: beat position {pos_s} outside the bar")
                continue
            s0, s1 = spans[bi]
            tick = int(round(s0 + (pos - bi - 1) * (s1 - s0)))
            dur = int(round(ln * (s1 - s0)))
            if not (b0 <= tick < b1):
                errors.append(f"line {ln_no}: bar {bar}: note start outside the bar")
                continue
            if dur <= 0:
                errors.append(f"line {ln_no}: bar {bar}: note length must be > 0")
                continue
            if pitch is not None and not 36 <= pitch <= 84:
                errors.append(f"line {ln_no}: bar {bar}: pitch {pitch_s} outside 36-84 (C2-C6)")
                continue
            lyric, flags = split_lyric(ly_raw)
            if lyric.rstrip("$%") == "~":
                # masked lyric on a note whose timing changed: reuse the lyric of the
                # original note at the same start tick, if any
                same = [n for n in orig_notes if n.tick == tick]
                if not same:
                    errors.append(f"line {ln_no}: bar {bar}: masked lyric \"~\" on a new note; write the lyric")
                    continue
                lyric, flags = same[0].lyric, same[0].flags
            if not lyric and "+" not in flags:
                errors.append(f"line {ln_no}: bar {bar}: empty lyric")
                continue
            new_notes.append(VocalNote(tick, dur, pitch, lyric, flags))
            changed += 1
    # phrases
    new_phr = []
    for ln_no, spec in block["phrases"]:
        m = re.fullmatch(r"(\S+)\s*-\s*(\S+)", spec)
        if not m:
            errors.append(f"line {ln_no}: bad @phrase {spec!r}")
            continue
        try:
            a, b = parse_pos(tm, m.group(1)), parse_pos(tm, m.group(2))
        except ValueError as e:
            errors.append(f"line {ln_no}: {e}")
            continue
        if tm.bar_of(a) not in present:
            errors.append(f"line {ln_no}: phrase starts in bar {tm.bar_of(a)}, which is not in this file")
            continue
        if b - a < tm.tpq:
            errors.append(f"line {ln_no}: phrase shorter than a quarter note")
            continue
        orig = [s for s in p.phrases if fmt_pos(tm, s.tick) == m.group(1) and fmt_pos(tm, s.tick + s.dur) == m.group(2)]
        new_phr.append(orig[0] if orig else Span(a, b - a))
    if errors:
        return {}
    keep_notes = [n for n in p.notes if tm.bar_of(n.tick) not in present]
    p.notes = sorted(keep_notes + new_notes, key=lambda n: n.tick)
    if block["phrases"] or any(tm.bar_of(s.tick) in present for s in p.phrases):
        p.phrases = sorted([s for s in p.phrases if tm.bar_of(s.tick) not in present] + new_phr)
    return {"bars": len(present), "new_or_changed": changed}
