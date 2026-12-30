"""`rb3f marks show|apply|unison`: overdrive, unisons, solos, trill/tremolo lanes and drum
fill / roll / swell lanes as text, in bar.beat terms (DESIGN §4 companion to `rb3f tab`).

    @marks guitar
    od 17.1 - 18.1          # 4 beats | gems X 8 H 6 M 4 E 2 | unison bass drums
    solo 33.1 - 41.1        # 32 beats | gems X 64 H 50 M 33 E 20
    trill none
    tremolo none

* One `@marks <part>` block per part; one line per marker: `<kind> <start> - <end> [vN]`, or
  `<kind> none`. Positions are `bar.beat[.frac]` (`18.1` = the bar line of bar 18; `17.5` in
  4/4 is also the end of bar 17) or `t<tick>` for an exact tick. `vN` keeps a lane velocity
  (trill/tremolo/roll/swell 41-50 = also on Hard).
* Apply replaces, for each part in the file, every kind that appears in its block (a kind
  that does not appear is left alone; `<kind> none` clears it). `#` starts a comment.
* Kinds: guitar/bass/keys `od solo trill tremolo`; drums `od fill solo roll swell`; vocals `od`
  (a vocal overdrive phrase must coincide with a phrase marker; HARM1 follows PART VOCALS).

Apply runs the checks the validator and Magma make and rejects the whole file on any error:
no overlaps within a kind; every overdrive phrase holds a gem on every difficulty; overdrive
phrases that overlap another part's phrase must be identical (a unison) - `--lenient-unison`
turns that into a warning for single-part arranger copies; drum fills end on a bar line, have
the activation gem at their end on every difficulty and never overlap or touch a drum
overdrive phrase; markers inside the song. Warnings: phrases in the last 8 bars, partial
unisons, solos / lanes over no Expert gem, fills before the first phrase.
"""
from __future__ import annotations

import bisect
import re
import sys
from pathlib import Path

from rb3f import config
from rb3f.model import DIFFS, Chart, DrumPart, FivePart, Span, VocalPart
from rb3f.tab import TabError, chart_end
from rb3f.timing import TempoMap

FIVE_KINDS = ("od", "solo", "trill", "tremolo")
DRUM_KINDS = ("od", "fill", "solo", "roll", "swell")
VOCAL_KINDS = ("od",)
ATTR = {"od": "overdrive", "solo": "solos", "trill": "trills", "tremolo": "tremolos", "fill": "fills",
        "roll": "rolls", "swell": "swells"}
INSTRUMENTS = ("guitar", "bass", "drums", "keys")
CORE = ("guitar", "bass", "drums")
NO_OD_LAST_BARS = 8


def kinds_of(p) -> tuple:
    if isinstance(p, DrumPart):
        return DRUM_KINDS
    if isinstance(p, FivePart):
        return FIVE_KINDS
    if isinstance(p, VocalPart):
        return VOCAL_KINDS
    return ()


# ============================================================================ positions
def fmt_tick(tm: TempoMap, tick: int) -> str:
    bar, beat, frac = tm.bar_beat(tick)
    if abs(frac) < 1e-9:
        s = f"{bar}.{beat}"
    else:
        s = f"{bar}.{beat}." + (f"{frac:.4f}"[2:].rstrip("0") or "0")
    try:
        if parse_tick(tm, s) == tick:
            return s
    except ValueError:
        pass
    return f"t{tick}"


def parse_tick(tm: TempoMap, s: str) -> int:
    s = s.strip()
    m = re.fullmatch(r"t(\d+)", s)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?", s)
    if not m:
        raise ValueError(f"bad position {s!r} (bar.beat[.frac] or t<tick>)")
    bar, beat = int(m.group(1)), int(m.group(2))
    frac = float("0." + m.group(3)) if m.group(3) else 0.0
    if bar < 1:
        raise ValueError(f"bad bar in {s!r}")
    spans = tm.beat_spans_in_bar(bar)
    if not 1 <= beat <= len(spans) + 1 or (beat == len(spans) + 1 and frac):
        raise ValueError(f"beat {beat} out of range in bar {bar} ({len(spans)} beats)")
    if beat == len(spans) + 1:
        return tm.bar_end_tick(bar)
    b0, b1 = spans[beat - 1]
    return int(round(b0 + frac * (b1 - b0)))


# ============================================================================ counting
def gems_in(part, t0: int, t1: int) -> dict[str, int]:
    """Gems starting inside [t0, t1) per difficulty (vocals: notes under key 'notes')."""
    if isinstance(part, VocalPart):
        return {"notes": sum(1 for n in part.notes if t0 <= n.tick < t1)}
    out = {}
    for d in DIFFS:
        ts = sorted(g.tick for g in part.diffs.get(d, []))
        out[d] = bisect.bisect_left(ts, t1) - bisect.bisect_left(ts, t0)
    return out


def _beats(tm: TempoMap, t0: int, t1: int) -> float:
    n = 0.0
    for bar in range(tm.bar_of(t0), tm.bar_of(max(t0, t1 - 1)) + 1):
        for b0, b1 in tm.beat_spans_in_bar(bar):
            lo, hi = max(b0, t0), min(b1, t1)
            if hi > lo:
                n += (hi - lo) / (b1 - b0)
    return n


def _count_txt(c: dict) -> str:
    if "notes" in c:
        return f"notes {c['notes']}"
    return "gems " + " ".join(f"{d} {c[d]}" for d in DIFFS)


def unisons(chart: Chart) -> dict[tuple[int, int], list[str]]:
    """{(tick, dur): parts} for overdrive spans that are identical on two or more instruments."""
    by: dict[tuple, list] = {}
    for p in INSTRUMENTS:
        part = chart.parts.get(p)
        if isinstance(part, (FivePart, DrumPart)):
            for s in part.overdrive:
                by.setdefault((s.tick, s.dur), []).append(p)
    return {k: v for k, v in sorted(by.items()) if len(v) > 1}


# ============================================================================ show
def show(chart: Chart, parts=None) -> str:
    tm = chart.tempo()
    names = [p for p in (parts or list(chart.parts)) if kinds_of(chart.parts.get(p))]
    if parts is None:
        names = [p for p in names if p not in ("harm1", "harm2", "harm3")]
    uni = unisons(chart)
    lines = ["# rb3f marks: <kind> <start> - <end> [vN]; positions bar.beat[.frac] or t<tick>; "
             "'<kind> none' clears a kind", "# counts are gems starting inside the span per difficulty "
             "(vocals: notes)"]
    for name in names:
        p = chart.parts[name]
        lines.append(f"@marks {name}")
        for kind in kinds_of(p):
            spans = sorted(getattr(p, ATTR[kind]), key=lambda s: s.tick)
            if not spans:
                lines.append(f"{kind} none")
                continue
            for s in spans:
                txt = f"{kind} {fmt_tick(tm, s.tick)} - {fmt_tick(tm, s.tick + s.dur)}"
                if s.vel is not None:
                    txt += f" v{s.vel}"
                bits = [f"{round(_beats(tm, s.tick, s.tick + s.dur), 2):g} beats", _count_txt(gems_in(p, s.tick, s.tick + s.dur))]
                if kind == "od" and isinstance(p, (FivePart, DrumPart)):
                    others = [q for q in uni.get((s.tick, s.dur), []) if q != name]
                    if others:
                        bits.append("unison " + " ".join(others))
                    else:
                        over = [q for q in INSTRUMENTS if q != name and isinstance(chart.parts.get(q), (FivePart, DrumPart))
                                and any(o.tick < s.tick + s.dur and s.tick < o.tick + o.dur
                                        for o in chart.parts[q].overdrive)]
                        if over:
                            bits.append("!! overlaps a different phrase on " + " ".join(over))
                if kind == "fill":
                    e = s.tick + s.dur
                    miss = [d for d in DIFFS if e not in {g.tick for g in p.diffs.get(d, [])}]
                    bits.append("activation gem " + ("on every difficulty" if not miss else "MISSING on " + "".join(miss)))
                lines.append(f"{txt:<34}# " + " | ".join(bits))
    if uni:
        lines.append("# unisons: " + "; ".join(f"{fmt_tick(tm, t)}-{fmt_tick(tm, t + d)} {'+'.join(ps)}"
                                                for (t, d), ps in uni.items()))
    return "\n".join(lines) + "\n"


# ============================================================================ apply
_LINE = re.compile(r"^(\w+)\s+(\S+)\s*-\s*(\S+)(?:\s+v(\d+))?$")


def parse(text: str) -> list[dict]:
    blocks, cur, errors = [], None, []
    for ln_no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("@marks"):
            bits = line.split()
            if len(bits) != 2:
                errors.append(f"line {ln_no}: '@marks <part>' expected")
                cur = None
                continue
            cur = {"part": bits[1], "line": ln_no, "items": []}
            blocks.append(cur)
            continue
        if line.startswith("@part"):
            errors.append(f"line {ln_no}: this is a tab file (@part); use `rb3f tab apply` for gems")
            continue
        if cur is None:
            errors.append(f"line {ln_no}: content before any '@marks <part>' line")
            continue
        bits = line.split()
        if len(bits) == 2 and bits[1] == "none":
            cur["items"].append((ln_no, bits[0], None))
            continue
        m = _LINE.match(line)
        if not m:
            errors.append(f"line {ln_no}: cannot parse {line[:50]!r} (expected '<kind> <start> - <end> [vN]')")
            continue
        cur["items"].append((ln_no, m.group(1), (m.group(2), m.group(3), m.group(4))))
    if errors:
        raise TabError(errors)
    if not blocks:
        raise TabError(["no '@marks <part>' block found"])
    return blocks


def _overlaps(a: Span, b: Span) -> bool:
    return a.tick < b.tick + b.dur and b.tick < a.tick + a.dur


def apply_marks(chart: Chart, text: str, lenient_unison: bool = False) -> tuple[Chart, dict]:
    """Return (new_chart, summary); raises TabError listing every problem (`chart` untouched)."""
    new = chart.copy()
    tm = new.tempo()
    end = chart_end(new, tm)
    errors, warnings = [], []
    summary: dict = {}
    edited: dict[str, dict] = {}
    seen = set()
    for b in parse(text):
        name = b["part"]
        p = new.parts.get(name)
        if name in seen:
            errors.append(f"line {b['line']}: second @marks block for {name}")
            continue
        seen.add(name)
        if not kinds_of(p):
            errors.append(f"line {b['line']}: chart has no part {name!r} with markers")
            continue
        if name in ("harm1",):
            errors.append(f"line {b['line']}: HARM1 overdrive follows PART VOCALS; edit @marks vocals")
            continue
        newk: dict[str, list] = {}
        for ln_no, kind, spec in b["items"]:
            if kind not in kinds_of(p):
                errors.append(f"line {ln_no}: {name} has no '{kind}' markers (kinds: {' '.join(kinds_of(p))})")
                continue
            lst = newk.setdefault(kind, [])
            if spec is None:
                continue
            try:
                t0, t1 = parse_tick(tm, spec[0]), parse_tick(tm, spec[1])
            except ValueError as e:
                errors.append(f"line {ln_no}: {e}")
                continue
            if t1 <= t0:
                errors.append(f"line {ln_no}: {kind} ends before it starts")
                continue
            if t1 > end:
                errors.append(f"line {ln_no}: {kind} runs past [end] ({fmt_tick(tm, end)})")
                continue
            vel = int(spec[2]) if spec[2] else None
            if vel is not None and not 1 <= vel <= 127:
                errors.append(f"line {ln_no}: velocity v{vel} outside 1-127")
                continue
            if vel is not None and kind in ("od", "fill", "solo"):
                errors.append(f"line {ln_no}: {kind} takes no velocity")
                continue
            lst.append((ln_no, Span(t0, t1 - t0, vel)))
        for kind, items in newk.items():
            items.sort(key=lambda x: x[1].tick)
            for (l1, a), (l2, c) in zip(items, items[1:]):
                if _overlaps(a, c):
                    errors.append(f"line {l2}: {kind} {fmt_tick(tm, c.tick)} overlaps the {kind} on line {l1}")
            old = {(x.tick, x.dur, x.vel) for x in getattr(chart.parts[name], ATTR[kind])}
            setattr(p, ATTR[kind], [s for _l, s in items])
            edited.setdefault(name, {})[kind] = {(s.tick, s.dur) for _l, s in items if (s.tick, s.dur, s.vel) not in old}
            summary[f"{name} {kind}"] = len(items)
            if isinstance(p, VocalPart) and kind == "od":
                phr = {(s.tick, s.dur) for s in p.phrases}
                for ln_no, s in items:
                    if (s.tick, s.dur) not in phr:
                        errors.append(f"line {ln_no}: vocal overdrive {fmt_tick(tm, s.tick)} - "
                                      f"{fmt_tick(tm, s.tick + s.dur)} is not exactly a phrase marker")
                h1 = new.parts.get("harm1")
                if isinstance(h1, VocalPart):
                    h1.overdrive = list(p.overdrive)
    if errors:
        raise TabError(errors)
    errs, warns = check(new, tm, edited, lenient_unison)
    if errs:
        raise TabError(errs)
    summary["warnings"] = warnings + warns
    return new, summary


def check(chart: Chart, tm: TempoMap, changed: dict[str, dict[str, set]], lenient_unison: bool = False):
    """Legality of the changed markers against the whole chart. `changed` = {part: {kind:
    {(tick, dur), ...}}}: the spans that are new or moved (unchanged markers are not re-judged;
    `marks show` flags the old problems with '!!')."""
    errors, warnings = [], []
    uni = unisons(chart)
    for name, kinds in changed.items():
        p = chart.parts[name]
        if isinstance(p, VocalPart):
            for s in p.overdrive:
                if (s.tick, s.dur) in kinds.get("od", set()) and not any(s.tick <= n.tick < s.tick + s.dur
                                                                          for n in p.notes):
                    errors.append(f"vocals od {fmt_tick(tm, s.tick)}: no note inside")
            continue
        gx = sorted(g.tick for g in p.diffs.get("X", []))
        last_bar = tm.bar_of(gx[-1]) if gx else 0
        new_od = [s for s in p.overdrive if (s.tick, s.dur) in kinds.get("od", set())]
        for s in new_od:
            where = f"{name} od {fmt_tick(tm, s.tick)} - {fmt_tick(tm, s.tick + s.dur)}"
            c = gems_in(p, s.tick, s.tick + s.dur)
            empty = [d for d in DIFFS if c[d] == 0]
            if empty:
                errors.append(f"{where}: no gem on {' '.join(empty)} (every difficulty needs one)")
            if tm.bar_of(s.tick) > last_bar - NO_OD_LAST_BARS:
                warnings.append(f"{where}: in the last {NO_OD_LAST_BARS} bars of the part")
            for q in INSTRUMENTS:
                qp = chart.parts.get(q)
                if q == name or not isinstance(qp, (FivePart, DrumPart)):
                    continue
                for o in qp.overdrive:
                    if _overlaps(s, o) and (o.tick, o.dur) != (s.tick, s.dur):
                        msg = (f"{where} overlaps {q} od {fmt_tick(tm, o.tick)} - {fmt_tick(tm, o.tick + o.dur)}: "
                               "a unison needs identical spans on every part (or move it clear)")
                        (warnings if lenient_unison else errors).append(msg)
            parts_here = uni.get((s.tick, s.dur), [name])
            if len(parts_here) > 1:
                missing = [q for q in CORE if q not in parts_here and isinstance(chart.parts.get(q), (FivePart, DrumPart))
                           and gems_in(chart.parts[q], s.tick, s.tick + s.dur)["X"] > 0]
                if missing:
                    warnings.append(f"{where}: partial unison ({'+'.join(parts_here)}; "
                                    f"{' '.join(missing)} also play here)")
        if isinstance(p, DrumPart):
            dsets = {d: {g.tick for g in p.diffs.get(d, [])} for d in DIFFS}
            first_od_end = min((o.tick + o.dur for o in p.overdrive), default=None)
            coda = chart.events.coda
            new_fill = kinds.get("fill", set())

            def touches(f, o):
                return o.tick <= f.tick + f.dur and f.tick <= o.tick + o.dur

            for f in p.fills:
                e = f.tick + f.dur
                is_new = (f.tick, f.dur) in new_fill
                hits = [o for o in p.overdrive if touches(f, o)]
                if not is_new and not any(o in new_od for o in hits):
                    continue
                where = f"drums fill {fmt_tick(tm, f.tick)} - {fmt_tick(tm, e)}"
                if coda is not None and f.tick >= coda:
                    continue                          # big rock ending lane
                for o in hits:
                    errors.append(f"{where}: overlaps or touches drum od {fmt_tick(tm, o.tick)} - "
                                  f"{fmt_tick(tm, o.tick + o.dur)}")
                if not is_new:
                    continue
                if tm.bar_start_tick(tm.bar_of(e)) != e:
                    errors.append(f"{where}: must end on a bar line")
                miss = [d for d in DIFFS if e not in dsets[d]]
                if miss:
                    errors.append(f"{where}: no gem where it ends (activation note) on {' '.join(miss)}")
                if first_od_end is not None and e <= first_od_end:
                    warnings.append(f"{where}: before the first overdrive phrase can be earned")
                for s2 in p.solos + p.rolls + p.swells:
                    if _overlaps(f, s2):
                        warnings.append(f"{where}: over a solo/roll/swell marker")
        for kind, spans in kinds.items():
            if kind not in ("solo", "trill", "tremolo", "roll", "swell"):
                continue
            for s2 in getattr(p, ATTR[kind]):
                if (s2.tick, s2.dur) not in spans:
                    continue
                if gems_in(p, s2.tick, s2.tick + s2.dur)["X"] == 0:
                    warnings.append(f"{name} {kind} {fmt_tick(tm, s2.tick)}: covers no Expert gem")
                if kind == "trill" and isinstance(p, FivePart):
                    lanes = {c for g in p.diffs.get("X", []) if s2.tick <= g.tick < s2.tick + s2.dur for c in g.lanes}
                    order = "GRYBO"
                    if lanes and (len(lanes) != 2 or abs(order.index(min(lanes, key=order.index))
                                                         - order.index(max(lanes, key=order.index))) != 1):
                        warnings.append(f"{name} trill {fmt_tick(tm, s2.tick)}: Expert gems are not two adjacent lanes")
    return errors, warnings


# ============================================================================ unison helper
def unison_report(chart: Chart, t0: int, t1: int, parts=None) -> str:
    tm = chart.tempo()
    parts = [p for p in (parts or INSTRUMENTS) if isinstance(chart.parts.get(p), (FivePart, DrumPart))]
    out = [f"# span {fmt_tick(tm, t0)} - {fmt_tick(tm, t1)} ({round(_beats(tm, t0, t1), 2):g} beats)"]
    for q in parts:
        qp = chart.parts[q]
        c = gems_in(qp, t0, t1)
        over = [f"{fmt_tick(tm, o.tick)}-{fmt_tick(tm, o.tick + o.dur)}" for o in qp.overdrive
                if o.tick < t1 and t0 < o.tick + o.dur]
        same = any((o.tick, o.dur) == (t0, t1 - t0) for o in qp.overdrive)
        flag = "" if all(c[d] for d in DIFFS) else "   !! empty on " + " ".join(d for d in DIFFS if not c[d])
        out.append(f"{q:<7}{_count_txt(c)}"
                   + (f"   od here: {' '.join(over)}" + (" (identical)" if same else "") if over else "   no od here")
                   + flag)
    return "\n".join(out) + "\n"


def make_unison(chart: Chart, t0: int, t1: int, parts) -> tuple[Chart, dict]:
    """Put an overdrive phrase [t0, t1) on every part in `parts`, replacing the phrases of
    those parts that overlap it; same checks as apply."""
    new = chart.copy()
    tm = new.tempo()
    span = Span(t0, t1 - t0)
    errors, replaced = [], {}
    for q in parts:
        qp = new.parts.get(q)
        if not isinstance(qp, (FivePart, DrumPart)):
            errors.append(f"chart has no charted part {q!r}")
            continue
        gone = [o for o in qp.overdrive if _overlaps(o, span)]
        replaced[q] = [f"{fmt_tick(tm, o.tick)}-{fmt_tick(tm, o.tick + o.dur)}" for o in gone]
        qp.overdrive = sorted([o for o in qp.overdrive if not _overlaps(o, span)] + [span], key=lambda s: s.tick)
    if errors:
        raise TabError(errors)
    errs, warns = check(new, tm, {q: {"od": {(t0, t1 - t0)}} for q in parts})
    if errs:
        raise TabError(errs)
    return new, {"replaced": replaced, "warnings": warns}


# ============================================================================ CLI
def _chart_file(slug: str) -> Path:
    return config.song_dir(slug) / "chart" / "chart.json"


def _save(slug: str, cf: Path, chart: Chart) -> str:
    from rb3f.tabcli import snapshot

    snap = snapshot(slug, cf, "pre_marks")
    chart.save(cf)
    return snap.name


def cmd_show(a) -> int:
    cf = _chart_file(a.slug)
    if not cf.exists():
        print(f"no chart: {cf}", file=sys.stderr)
        return 1
    ch = Chart.load(cf)
    parts = [a.part] if a.part else None
    if a.part and a.part not in ch.parts:
        print(f"chart has no part {a.part!r}", file=sys.stderr)
        return 1
    text = show(ch, parts)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(text)
    return 0


def _report_result(summary: dict) -> None:
    warnings = summary.pop("warnings", [])
    for k, v in summary.items():
        print(f"{k}: {v}")
    for w in warnings:
        print(f"  WARNING: {w}")


def cmd_apply(a) -> int:
    cf = _chart_file(a.slug)
    if not cf.exists():
        print(f"no chart: {cf}", file=sys.stderr)
        return 1
    ch = Chart.load(cf)
    try:
        new, summary = apply_marks(ch, Path(a.file).read_text(encoding="utf-8"), lenient_unison=a.lenient_unison)
    except TabError as e:
        print(f"REJECTED ({len(e.errors)} errors); chart unchanged:", file=sys.stderr)
        for err in e.errors:
            print("  " + err, file=sys.stderr)
        return 1
    _report_result(summary)
    if a.dry_run:
        print("dry run: nothing written")
        return 0
    print(f"applied; snapshot {_save(a.slug, cf, new)}")
    return 0


def cmd_unison(a) -> int:
    cf = _chart_file(a.slug)
    if not cf.exists():
        print(f"no chart: {cf}", file=sys.stderr)
        return 1
    ch = Chart.load(cf)
    tm = ch.tempo()
    try:
        t0, t1 = parse_tick(tm, a.start), parse_tick(tm, a.end)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    if t1 <= t0:
        print("the span ends before it starts", file=sys.stderr)
        return 2
    parts = [x for x in (a.parts.split(",") if a.parts else []) if x] or None
    print(unison_report(ch, t0, t1, parts), end="")
    if not a.apply:
        return 0
    use = parts or [q for q in INSTRUMENTS if isinstance(ch.parts.get(q), (FivePart, DrumPart))]
    try:
        new, res = make_unison(ch, t0, t1, use)
    except TabError as e:
        print(f"REJECTED ({len(e.errors)} errors); chart unchanged:", file=sys.stderr)
        for err in e.errors:
            print("  " + err, file=sys.stderr)
        return 1
    for q, gone in res["replaced"].items():
        print(f"{q}: od {a.start} - {a.end}" + (f" (replaced {' '.join(gone)})" if gone else ""))
    for w in res["warnings"]:
        print(f"  WARNING: {w}")
    print(f"applied; snapshot {_save(a.slug, cf, new)}")
    return 0


def register(subparsers) -> None:
    mp = subparsers.add_parser("marks", help="overdrive / unison / solo / trill / tremolo / drum fill markers as text")
    ms = mp.add_subparsers(dest="marks_cmd")
    s = ms.add_parser("show", help="print every marker per part with gem counts per difficulty")
    s.add_argument("slug")
    s.add_argument("--part", default=None, help="one part (default: all instrument and vocal parts)")
    s.add_argument("--out", default=None, help="write to a file instead of stdout")
    s.set_defaults(func=cmd_show)
    a = ms.add_parser("apply", help="replace the marker kinds present in a marks file (all checks first)")
    a.add_argument("slug")
    a.add_argument("file")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--lenient-unison", action="store_true",
                   help="overlapping but different overdrive spans on two parts: warn instead of reject "
                        "(single-part arranger copies; the reviewer lines unisons up)")
    a.set_defaults(func=cmd_apply)
    u = ms.add_parser("unison", help="gem counts per part and difficulty for a proposed unison span; "
                                     "--apply puts the phrase on those parts")
    u.add_argument("slug")
    u.add_argument("start", help="bar.beat[.frac] or t<tick>, e.g. 17.1")
    u.add_argument("end", help="e.g. 18.1 (the bar line after the phrase)")
    u.add_argument("--parts", default=None, help="comma list, default guitar,bass,drums,keys")
    u.add_argument("--apply", action="store_true", help="write the phrase to those parts (replacing overlapping ones)")
    u.set_defaults(func=cmd_unison)
    mp.set_defaults(func=lambda _a: (mp.print_help(), 2)[1])
