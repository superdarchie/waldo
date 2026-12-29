"""Text tab view / apply for AI charters (DESIGN §4).

Five-lane and drum parts render one line per bar::

    @part guitar X
    # bar 17  verse_1  4/4  bpm 126.0
    17 | G . . . | GY - - . | R . R . | Y . . . |

Tokens inside a beat divide it evenly (1, 2, 3, 4, 6 or 8 per beat). `.` = nothing,
`-` = the previous gem's sustain continues through this slot, otherwise a gem: five-lane
letters from GRYBO (+ `^` force HOPO, `!` force strum); drums K R Y B G + toms y b g.

Vocals (vocals / harm1 / harm2 / harm3) use a list form, one line per bar::

    @part vocals
    @phrase 17.1 - 18.3.5
    17 | 1.00 0.50 C4 "syl-" | 1.50 0.50 D4 "la" |

(beat position, length in beats, pitch or `-` for unpitched, lyric token with RB suffixes such
as `#` talky / `^` lenient talky / `+` slide). Positions `bar.beat[.frac]`, e.g. `18.3.5` =
bar 18 beat 3.5. Lyrics are masked as `"~"` unless explicitly requested (a masked lyric on
apply means "keep this note's existing lyric").

`apply_tab()` replaces exactly the bars present; any error rejects the whole text. Gems whose
rendering is unchanged are kept bit-exact (so show -> apply is the identity even for
off-grid gems and exact sustain lengths).
"""
from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass

from rb3f.model import (DIFFS, FIVE_LANES, Chart, DrumGem, DrumPart, FiveGem, FivePart, Span, VocalNote, VocalPart,
                        canon_drums, canon_five)
from rb3f.timing import TempoMap

RESOLUTIONS = (1, 2, 3, 4, 6, 8)
SUSTAIN_GAP = 120            # 1/16 gap left before the next gem when a sustain runs into it
SUSTAIN_MIN = 121            # shorter tails are dropped (dur 0), same threshold as midi_io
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
    if diff in ("M", "E") and flags:
        return f"forced HOPO/strum not allowed on {diff}"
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


def _choose_res(b0: int, b1: int, ticks: list[int]) -> tuple[int, bool]:
    """Smallest resolution whose slots hit every tick (±1); (8, False) when none does."""
    for r in RESOLUTIONS:
        slots = _beat_slots(b0, b1, r)
        if all(any(abs(t - s) <= 1 for s in slots) for t in ticks):
            return r, True
    return 8, not ticks


def _nearest_slot(slots: list[int], t: int) -> int:
    return min(range(len(slots)), key=lambda i: abs(slots[i] - t))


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


# ============================================================================ show
def _render_bar_tokens(tm: TempoMap, bar: int, gems, kind: str, sus_end_before: int):
    """Tokens for one bar.

    Returns (beats [[tokens]], beat_slots [[ticks]], lossy, owners) where owners maps a slot
    tick to the original gems drawn there (several when off-grid gems collide)."""
    spans = tm.beat_spans_in_bar(bar)
    beats_tok, beat_slots = [], []
    lossy = False
    owners: dict[int, list] = {}
    for b0, b1 in spans:
        in_beat = [g for g in gems if b0 <= g.tick < b1]
        r, exact = _choose_res(b0, b1, [g.tick for g in in_beat])
        if not exact:
            lossy = True
        slots = _beat_slots(b0, b1, r)
        toks = ["."] * r
        for g in in_beat:
            i = _nearest_slot(slots, g.tick)
            if toks[i] != ".":
                lossy = True
            else:
                toks[i] = _gem_token(g, kind)
            owners.setdefault(slots[i], []).append(g)
        beats_tok.append(toks)
        beat_slots.append(slots)
    if kind == "five":
        sus_end = sus_end_before
        for bi in range(len(spans)):
            for si, st in enumerate(beat_slots[bi]):
                if beats_tok[bi][si] != ".":
                    g = owners[st][0]
                    sus_end = g.tick + g.dur if g.dur > 0 else -1
                elif st < sus_end:
                    beats_tok[bi][si] = "-"
    return beats_tok, beat_slots, lossy, owners


def _gem_token(g, kind: str) -> str:
    if kind == "five":
        fl = "^" if "h" in g.flags else ("!" if "s" in g.flags else "")
        return canon_five(g.lanes) + fl
    return canon_drums(g.lanes)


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
    ticks = [g.tick for g in gems]
    lines = [f"@part {part} {diff}"]
    if kind == "five":
        lines.append("# tokens: . empty, - sustain, GRYBO lanes, ^ force HOPO, ! force strum")
    else:
        lines.append("# tokens: . empty, K kick, R snare, Y/B/G cymbals, y/b/g toms")
    if analysis is not None and analysis.notes:
        lines.append("# pc: lowercase = natural, UPPERCASE = sharp (C = C#)")
    for bar in sel:
        b0, b1 = tm.bar_start_tick(bar), tm.bar_end_tick(bar)
        i0, i1 = bisect.bisect_left(ticks, b0), bisect.bisect_left(ticks, b1)
        # sustain from earlier gems
        sus = -1
        if kind == "five" and i0 > 0:
            g = gems[i0 - 1]
            if g.dur > 0 and g.tick + g.dur > b0:
                sus = g.tick + g.dur
        toks, slots, lossy, _own = _render_bar_tokens(tm, bar, gems[i0:i1], kind, sus)
        num, den = tm.ts_at(b0)
        hdr = f"# bar {bar}  {section_at(chart, b0) or '-'}  {num}/{den}  bpm {tm.bpm_at(b0):.1f}"
        hdr += _header_extra(tm, bar, analysis)
        if lossy:
            hdr += "  !! off-grid gems approximated (unchanged tokens keep the exact gems)"
        lines.append(hdr)
        if analysis is not None:
            lines.extend(_overlay_lines(tm, bar, slots, analysis))
        lines.append(f"{bar} | " + " | ".join(" ".join(t) for t in toks) + " |")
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
_FIVE_TOK = re.compile(r"^([GRYBO]+)([\^!]?)$")
_DRUM_TOK = re.compile(r"^[KRYBGybg]+$")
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
    summary = {}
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
                n = _apply_grid(new, tm, part, p, diff, b, errors)
            summary[f"{part} {b['diff'] or ''}".strip()] = n
        except ValueError as e:
            errors.append(f"{part}: {e}")
    if errors:
        raise TabError(errors)
    new.sort()
    return new, summary


def _stream_keys(tm: TempoMap, stream: list[tuple[int, int, str]]):
    """Describe a slot stream [(bar, slot_tick, token)] (bars ascending).

    Returns (gem_keys, lead_runs, dangling): gem_keys = [(index, (slot, token, run_end, open))],
    run_end None when the gem has no '-' run; lead_runs = {bar: (end, open)} for '-' runs at the
    start of a stretch of consecutive bars; dangling = indices of '-' after an empty slot."""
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

    keys, leads, dangling = [], {}, []
    i = 0
    while i < n:
        bar, st, tok = stream[i]
        if tok == "-":
            j, end, op = run_from(i)
            if i == 0 or not cons(i):
                leads[bar] = (end, op)
            elif stream[i - 1][2] == ".":
                dangling.append(i)
            i = j
            continue
        if tok == ".":
            i += 1
            continue
        if i + 1 < n and stream[i + 1][2] == "-" and cons(i + 1):
            j, end, op = run_from(i + 1)
            keys.append((i, (st, tok, end, op)))
            i = j
        else:
            keys.append((i, (st, tok, None, False)))
            i += 1
    return keys, leads, dangling


def _apply_grid(chart: Chart, tm: TempoMap, part: str, p, diff: str, block: dict, errors: list) -> dict:
    kind = "five" if isinstance(p, FivePart) else "drums"
    bars = sorted(block["bars"], key=lambda x: x[1])
    present = sorted({bar for _, bar, _ in bars})
    pset = set(present)
    # ---- parse tokens into a slot stream
    parsed: dict[int, list[tuple[int, str]]] = {}
    shape_err: dict[int, str] = {}     # only enforced on gems that are new or changed
    line_of = {}
    ok = True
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
        slots_toks = []
        for bi, (beat, (b0, b1)) in enumerate(zip(beats, spans)):
            toks = beat.split()
            if len(toks) not in RESOLUTIONS:
                errors.append(f"line {ln_no}: bar {bar} beat {bi + 1} has {len(toks)} tokens (allowed 1,2,3,4,6,8)")
                ok = False
                continue
            for st, tok in zip(_beat_slots(b0, b1, len(toks)), toks):
                if tok in (".", "-"):
                    if tok == "-" and kind == "drums":
                        errors.append(f"line {ln_no}: bar {bar}: '-' (sustain) is not valid on drums")
                        ok = False
                    slots_toks.append((st, tok))
                    continue
                if kind == "five":
                    m = _FIVE_TOK.match(tok)
                    if not m or len(set(m.group(1))) != len(m.group(1)):
                        errors.append(f"line {ln_no}: bar {bar}: bad five-lane token {tok!r}")
                        ok = False
                        continue
                    lanes = canon_five(m.group(1))
                    err = five_shape_error(part, diff, lanes, {"^": "h", "!": "s", "": ""}[m.group(2)])
                    tok = lanes + m.group(2)
                else:
                    if not _DRUM_TOK.match(tok) or len(set(tok)) != len(tok):
                        errors.append(f"line {ln_no}: bar {bar}: bad drum token {tok!r}")
                        ok = False
                        continue
                    err = drum_shape_error(diff, tok)
                    tok = canon_drums(tok)
                if err:
                    shape_err[st] = f"line {ln_no}: bar {bar}: {tok}: {err}"
                slots_toks.append((st, tok))
        parsed[bar] = slots_toks
    if not ok:
        return {}
    gems = sorted(p.diffs.get(diff, []), key=lambda g: g.tick)
    gticks = [g.tick for g in gems]
    # ---- original rendering of the same bars
    o_stream, owners = [], {}
    for bar in present:
        b0, b1 = tm.bar_start_tick(bar), tm.bar_end_tick(bar)
        i0, i1 = bisect.bisect_left(gticks, b0), bisect.bisect_left(gticks, b1)
        sus = -1
        if kind == "five" and i0 > 0 and gems[i0 - 1].dur > 0 and gems[i0 - 1].tick + gems[i0 - 1].dur > b0:
            sus = gems[i0 - 1].tick + gems[i0 - 1].dur
        toks, slots, _lossy, own = _render_bar_tokens(tm, bar, gems[i0:i1], kind, sus)
        owners.update(own)
        o_stream.extend((bar, slots[bi][si], toks[bi][si]) for bi in range(len(toks)) for si in range(len(toks[bi])))
    o_keys, o_leads, _ = _stream_keys(tm, o_stream)
    pool: dict[tuple, list] = {}
    for _i, k in o_keys:
        pool.setdefault(k, []).append(owners.get(k[0], []))
    # ---- parsed stream
    n_stream = [(bar, st, tok) for bar in present for st, tok in parsed[bar]]
    n_keys, n_leads, dangling = _stream_keys(tm, n_stream)
    for i in dangling:
        bar = n_stream[i][0]
        errors.append(f"line {line_of[bar]}: bar {bar}: '-' after an empty slot (nothing to sustain)")
    if dangling:
        return {}
    kept = [g for g in gems if tm.bar_of(g.tick) not in pset]
    added, edited = [], set()
    reused = 0
    for _i, k in n_keys:
        if pool.get(k):
            olds = pool[k].pop(0)
            added.extend(olds)
            reused += len(olds)
            continue
        st, tok, run_end, _op = k
        if st in shape_err:
            errors.append(shape_err[st])
            continue
        lanes, flags = _tok_to_lanes(tok, kind)
        if kind == "five":
            g = FiveGem(st, (run_end - st) if run_end is not None else 0, lanes, flags)
        else:
            g = DrumGem(st, lanes)
        added.append(g)
        edited.add(g)
    out = sorted(kept + added, key=lambda g: g.tick)
    if kind == "five":
        otick = [g.tick for g in out]
        for bar in present:
            if (bar - 1) in pset:
                continue
            b0 = tm.bar_start_tick(bar)
            new_lead, old_lead = n_leads.get(bar), o_leads.get(bar)
            if new_lead == old_lead:
                continue
            idx = bisect.bisect_left(otick, b0) - 1
            if idx < 0:
                errors.append(f"line {line_of[bar]}: bar {bar}: '-' at bar start but no earlier gem to sustain")
                continue
            g = out[idx]
            if new_lead is not None:
                ng = g._replace(dur=new_lead[0] - g.tick)
            else:
                ng = g._replace(dur=b0 - g.tick if g.dur > 0 and g.tick + g.dur > b0 else g.dur)
            out[idx] = ng
            edited.add(ng)
        # gap rule for new / edited sustains (1/16 before the next gem), min length
        for k, g in enumerate(out):
            if g not in edited or g.dur <= 0:
                continue
            nxt = out[k + 1].tick if k + 1 < len(out) else None
            d = g.dur
            if nxt is not None and g.tick + d > nxt - SUSTAIN_GAP:
                d = nxt - SUSTAIN_GAP - g.tick
            out[k] = g._replace(dur=d if d >= SUSTAIN_MIN else 0)
    if errors:
        return {}
    p.diffs[diff] = out
    old_n = sum(1 for g in gems if tm.bar_of(g.tick) in pset)
    return {"bars": len(present), "kept": reused, "new_or_changed": len(edited), "removed": max(0, old_n - reused)}


def _tok_to_lanes(tok: str, kind: str) -> tuple[str, str]:
    if kind == "five":
        m = _FIVE_TOK.match(tok)
        return canon_five(m.group(1)), {"^": "h", "!": "s", "": ""}[m.group(2)]
    return canon_drums(tok), ""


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
