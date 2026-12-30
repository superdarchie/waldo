"""`rb3f chart <slug>`: the baseline charter. Builds `chart/chart.json` for every part.

Order: tempo map (beatgrid) -> drums Expert (`drums.py`) and five-lane Expert (sibling
`fivelane.py`, through an adapter with a placeholder fallback) -> practice sections ->
reductions (`reduce_drums.py`, sibling `reduce_five.py`) -> vocals (vocals agent's
`vocals.tochart`, when importable) -> lead-in / tail clean-up -> EVENTS -> overdrive, unisons,
drum fills, vocal overdrive.

`--only <part>` rebuilds one part (Expert + reductions + its overdrive, reusing the other parts'
unison spans) and leaves every other part untouched; `--only-reduce <part>` re-runs only the
reductions of one part from its (possibly hand-edited) Expert, skipping difficulties an
arranger wrote (`rb3f.provenance`; `--force` overrides); `--only-overdrive <part>` re-places one
part's overdrive (and, for drums, the fill lanes) from its current chart; `--only events`
refreshes the practice sections from analysis/sections.json. Partial runs never move
[music_start]/[music_end]/[end] (the song length) and never touch another part. Every run
snapshots the previous chart into `chart/history/` first and records who wrote each
difficulty in `chart.json` (`extra.provenance`).
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from rb3f import config
from rb3f.model import DIFFS, Chart, DrumGem, DrumPart, FiveGem, FivePart, Span, VocalPart, canon_drums, canon_five
from rb3f.timing import TempoMap

FIVE = ("guitar", "bass", "keys")
PARTS = ("guitar", "bass", "drums", "keys", "vocals")
MIN_GEM_SEC = 3.0
MIN_VOCAL_SEC = 2.6


class ChartError(RuntimeError):
    pass


# ============================================================================ adapters
def _spans(v) -> list[Span]:
    out = []
    for x in v or []:
        if isinstance(x, Span):
            out.append(x)
        else:
            out.append(Span(int(x[0]), int(x[1]), int(x[2]) if len(x) > 2 and x[2] is not None else None))
    return out


def five_expert(slug: str, part: str, tm: TempoMap, rep: dict) -> dict | None:
    """Sibling's fivelane.build_expert, else the placeholder."""
    try:
        from rb3f.chart.fivelane import build_expert
    except ImportError:
        build_expert = None
    if build_expert is not None:
        # fivelane resolves songs under ROOT/songs but also accepts a song folder path; pass
        # the folder when config.SONGS points elsewhere (tests, scratch folders)
        sd = config.song_dir(slug)
        arg = slug if Path(config.ROOT / "songs" / slug).resolve() == Path(sd).resolve() else str(sd)
        try:
            res = build_expert(arg, part, tm)
            rep["five_source"] = "fivelane"
            return res
        except FileNotFoundError as e:
            rep["five_error"] = f"fivelane: {e}"
            return None
        except Exception as e:
            rep["five_error"] = f"fivelane failed: {type(e).__name__}: {e}"
            rep["five_traceback"] = traceback.format_exc(limit=4)
    rep["five_source"] = "placeholder"
    return placeholder_five(slug, part, tm)


def placeholder_five(slug: str, part: str, tm: TempoMap) -> dict | None:
    """Quantised stem onsets on one lane (a testable stand-in until fivelane exists)."""
    nj = config.song_dir(slug) / "analysis" / f"notes_{part}.json"
    if not nj.exists():
        return None
    d = json.loads(nj.read_text(encoding="utf-8"))
    ts = [o["t"] for o in d.get("onsets", []) if o.get("strength", 1.0) >= 0.3] or [n["t"] for n in d.get("notes", [])]
    ticks = sorted({tm.snap(tm.sec_to_tick_float(float(t)), 4) for t in ts})
    gems, last = [], -10_000
    for t in ticks:
        if t - last >= 120:
            gems.append([t, 0, "G", ""])
            last = t
    return {"X": gems, "solos": [], "trills": [], "tremolos": [], "report": {"placeholder": True}}


def five_reduce(expert: list, tm: TempoMap, part: str, sections, rep: dict) -> dict:
    try:
        from rb3f.chart.reduce_five import reduce_all
    except ImportError:
        reduce_all = None
    if reduce_all is not None:
        try:
            try:
                out = reduce_all(expert, tm, part, sections=sections)
            except TypeError:
                out = reduce_all(expert, tm, part)
            rep["reduce_source"] = "reduce_five"
            return out
        except Exception as e:
            rep["reduce_error"] = f"reduce_five failed: {type(e).__name__}: {e}"
    rep["reduce_source"] = "placeholder"
    return placeholder_reduce_five(expert, tm)


def placeholder_reduce_five(expert: list, tm: TempoMap) -> dict:
    """Metric thinning with legal shapes: H 8ths, M beats, E every other beat, single lanes low."""
    def thin(gems, keep_lvls, min_gap, max_lanes, bad_pairs):
        out, last = [], -10_000
        for g in gems:
            t, dur, lanes = int(g[0]), int(g[1]), canon_five(g[2])
            if tm.metric_level(t) not in keep_lvls or t - last < min_gap:
                continue
            lanes = lanes[:max_lanes]
            if len(lanes) == 2 and lanes in bad_pairs:
                lanes = lanes[0]
            out.append([t, dur, lanes, ""])
            last = t
        for i in range(len(out) - 1):           # sustains leave a 1/16 gap
            if out[i][1] and out[i][0] + out[i][1] > out[i + 1][0] - 120:
                d = out[i + 1][0] - 120 - out[i][0]
                out[i][1] = d if d >= 240 else 0
        return out
    H = thin(expert, ("downbeat", "beat", "8th"), 120, 2, ("GO",))
    M = thin(H, ("downbeat", "beat"), 240, 2, ("GB", "GO", "RO"))
    E = thin(M, ("downbeat", "beat"), 720, 1, ())
    return {"H": H, "M": M, "E": E}


def vocals_part(slug: str, tm: TempoMap, rep: dict, target_vocals=None) -> dict:
    try:
        from rb3f.vocals.tochart import vocals_to_chart
    except ImportError:
        rep["vocals_source"] = "none (rb3f.vocals.tochart not available)"
        return {}
    try:
        res = vocals_to_chart(slug, tm)
    except Exception as e:
        rep["vocals_source"] = f"vocals_to_chart failed: {type(e).__name__}: {e}"
        return {}
    out = {}
    for k in ("vocals", "harm1", "harm2", "harm3"):       # harm1: duet layout (rb3f.vocals.tochart.duet_layout)
        v = (res or {}).get(k)
        if v:
            out[k] = VocalPart.from_json({**v, "kind": "vocals"})
    if target_vocals:
        n = int(target_vocals)
        if n < 3:
            out.pop("harm3", None)
        if n < 2:
            out.pop("harm2", None)
            out.pop("harm1", None)
    rep["vocals_source"] = "vocals_to_chart"
    rep["vocal_parts"] = 1 + sum(1 for k in ("harm2", "harm3") if k in out and out[k].notes)
    return out


# ============================================================================ helpers
def _load(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def snapshot(cf: Path, tag: str) -> Path | None:
    if not cf.exists():
        return None
    hist = cf.parent / "history"
    hist.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dst = hist / f"chart_{stamp}_{tag}.json"
    k = 1
    while dst.exists():
        dst = hist / f"chart_{stamp}_{tag}_{k}.json"
        k += 1
    dst.write_bytes(cf.read_bytes())
    return dst


def five_part_from(res: dict, red: dict) -> FivePart:
    p = FivePart()
    p.diffs["X"] = [FiveGem(int(g[0]), int(g[1]), canon_five(str(g[2])), str(g[3]) if len(g) > 3 and g[3] else "")
                    for g in res.get("X", [])]
    for d in ("H", "M", "E"):
        p.diffs[d] = [FiveGem(int(g[0]), int(g[1]), canon_five(str(g[2])), str(g[3]) if len(g) > 3 and g[3] else "")
                      for g in red.get(d, [])]
    p.solos = _spans(res.get("solos"))
    p.trills = _spans(res.get("trills"))
    p.tremolos = _spans(res.get("tremolos"))
    return p


def drum_diffs(X: list, red: dict) -> dict:
    out = {"X": [DrumGem(int(t), canon_drums(ln)) for t, ln in X]}
    for d in ("H", "M", "E"):
        out[d] = [DrumGem(int(t), canon_drums(ln)) for t, ln in red.get(d, [])]
    return out


def clean_lead_in(chart: Chart, tm: TempoMap, rep: dict, parts=None) -> None:
    lim = tm.sec_to_tick(MIN_GEM_SEC)
    vlim = tm.sec_to_tick(MIN_VOCAL_SEC)
    dropped = {}
    for name, p in chart.parts.items():
        if parts is not None and name not in parts:
            continue
        if isinstance(p, (FivePart, DrumPart)):
            for d in DIFFS:
                n0 = len(p.diffs[d])
                p.diffs[d] = [g for g in p.diffs[d] if g.tick >= lim]
                if len(p.diffs[d]) < n0:
                    dropped[f"{name}.{d}"] = n0 - len(p.diffs[d])
        elif isinstance(p, VocalPart):
            n0 = len(p.notes)
            p.notes = [n for n in p.notes if n.tick >= vlim]
            if len(p.notes) < n0:
                dropped[name] = n0 - len(p.notes)
    if dropped:
        rep["dropped_lead_in"] = dropped


def clean_tail(chart: Chart, tm: TempoMap, rep: dict, parts=None) -> None:
    """Drop gems that would sit at/after [end] (only when the audio is too short)."""
    end = chart.events.end
    if end is None:
        return
    lim = end - tm.beat_len_at(max(0, end - 1))
    dropped = {}
    for name, p in chart.parts.items():
        if parts is not None and name not in parts:
            continue
        if isinstance(p, FivePart):
            for d in DIFFS:
                keep = []
                for g in p.diffs[d]:
                    if g.tick >= lim:
                        continue
                    if g.dur and g.tick + g.dur > lim:
                        g = FiveGem(g.tick, max(0, lim - g.tick - 120) if lim - g.tick - 120 >= 240 else 0, g.lanes, g.flags)
                    keep.append(g)
                if len(keep) < len(p.diffs[d]):
                    dropped[f"{name}.{d}"] = len(p.diffs[d]) - len(keep)
                p.diffs[d] = keep
        elif isinstance(p, DrumPart):
            for d in DIFFS:
                n0 = len(p.diffs[d])
                p.diffs[d] = [g for g in p.diffs[d] if g.tick < lim]
                if len(p.diffs[d]) < n0:
                    dropped[f"{name}.{d}"] = n0 - len(p.diffs[d])
        elif isinstance(p, VocalPart):
            n0 = len(p.notes)
            p.notes = [n for n in p.notes if n.tick + n.dur < lim]
            p.phrases = [s for s in p.phrases if s.tick + s.dur < lim]
            if len(p.notes) < n0:
                dropped[name] = n0 - len(p.notes)
    for name, p in chart.parts.items():
        if parts is not None and name not in parts:
            continue
        for attr in ("overdrive", "solos", "fills", "trills", "tremolos"):
            if hasattr(p, attr):
                setattr(p, attr, [Span(s.tick, min(s.dur, lim - s.tick), s.vel) for s in getattr(p, attr)
                                  if s.tick < lim])
    if dropped:
        rep["dropped_tail"] = dropped


def _fills_and_rereduce(chart, tm, fill_bars, sections_json, report, od_mod, reduce_drums) -> dict:
    """Place fills where Expert has the activation gem, then re-reduce the drums so every
    difficulty keeps that gem (Magma: "No gems after drum fill ... for easy difficulty") and
    every overdrive phrase keeps >= 2 gems on every difficulty (`od_spans`)."""
    res = od_mod.place_fills(chart, tm, musical_fills=fill_bars, require_all_diffs=False)
    d = chart.parts.get("drums")
    if isinstance(d, DrumPart) and (d.fills or d.overdrive):
        X = [[g.tick, g.lanes] for g in d.diffs["X"]]
        red = reduce_drums.reduce_all(X, tm, sections=chart.sections or sections_json.get("sections"),
                                      fill_bars=sorted(fill_bars or []),
                                      keep_ticks=od_mod.fill_end_ticks(chart),
                                      od_spans=[(o.tick, o.dur) for o in d.overdrive])
        d.diffs = drum_diffs(X, red)
    return res


def tidy_solos(p: FivePart, sources: list, tm: TempoMap, prep: dict) -> None:
    """Solo markers from `fivelane._solos` (sections labelled `solo`, now: guitar or keys >= 6 dB
    up in an instrumental block): a part whose gems there are mostly orchestrated filler (e.g.
    keys doubling the guitar's solo) gets no solo of its own, and markers of consecutive solo
    sections less than a bar apart become one solo."""
    orch = {b for s in sources if s.get("orchestrated") and s.get("bars")
            for b in range(int(s["bars"][0]), int(s["bars"][1]) + 1)}
    keep, dropped = [], []
    for s in sorted(p.solos, key=lambda x: x.tick):
        bars = range(tm.bar_of(s.tick), tm.bar_of(max(s.tick, s.tick + s.dur - 1)) + 1)
        if orch and sum(b in orch for b in bars) * 2 > len(bars):
            dropped.append(tm.bar_of(s.tick))
            continue
        if keep and s.tick - (keep[-1].tick + keep[-1].dur) < tm.bar_end_tick(tm.bar_of(s.tick)) - tm.bar_start_tick(
                tm.bar_of(s.tick)):
            last = keep.pop()
            s = Span(last.tick, s.tick + s.dur - last.tick)
        keep.append(s)
    if dropped:
        prep["solos_dropped_orchestrated"] = dropped
    p.solos = keep


def orchestrated_bars(report: dict, chart: Chart) -> dict[str, set[int]]:
    """{part: bars} the five-lane generator filled with orchestrated figures (chart_report
    parts.<p>.expert.sources), for parts whose Expert is still the generator's
    (`five_qa.orchestration_current`; after a hand edit the bookkeeping is stale)."""
    from rb3f.chart import five_qa

    out: dict[str, set[int]] = {}
    for p, pr in (report.get("parts") or {}).items():
        src = ((pr or {}).get("expert") or {}).get("sources") or []
        if not src or not five_qa.orchestration_current(chart, p):
            continue
        bars = {b for s in src if s.get("orchestrated") and s.get("bars")
                for b in range(int(s["bars"][0]), int(s["bars"][1]) + 1)}
        if bars:
            out[p] = bars
    return out


def fill_od_phrases(chart: Chart, tm: TempoMap, parts, cf: Path | None, report: dict) -> dict[str, list[str]]:
    """After overdrive placement: five-lane phrases holding fewer than 3 / 3 / 2 gems on H / M / E
    get gems of the difficulty above back (`reduce_five.fill_phrases`). Only reducer-written
    difficulties are changed: a part with a hand-written H/M/E is left as it is (reported under
    `od_fill_skipped`). Returns {part: difficulties changed}; the caller records them as "reducer"."""
    try:
        from rb3f.chart.reduce_five import fill_phrases
    except ImportError:
        return {}
    changed: dict[str, list[str]] = {}
    for part in parts:
        p = chart.parts.get(part)
        if part not in FIVE or not isinstance(p, FivePart) or not p.overdrive or not p.diffs.get("X"):
            continue
        hand = hand_written(chart, part, cf) if cf is not None and cf.exists() else {}
        if hand:
            report.setdefault("od_fill_skipped", {})[part] = hand
            continue
        diffs = {d: [list(g) for g in p.diffs[d]] for d in DIFFS}
        new = fill_phrases(diffs, [(s.tick, s.dur) for s in p.overdrive], tm, part)
        done = []
        for d in ("H", "M", "E"):
            gems = [FiveGem(int(g[0]), int(g[1]), canon_five(str(g[2])), str(g[3]) if len(g) > 3 and g[3] else "")
                    for g in new.get(d, [])]
            if [list(g) for g in gems] != diffs[d]:
                p.diffs[d] = gems
                done.append(d)
        if done:
            changed[part] = done
    if changed:
        report["od_phrase_fill"] = changed
    return changed


# ============================================================================ hand-written guard
def hand_written(chart: Chart, part: str, cf: Path, diffs=("H", "M", "E")) -> dict[str, str]:
    """{diff: status} for the difficulties of `part` an arranger wrote (rb3f.provenance)."""
    from rb3f import provenance

    out = {}
    for d in diffs:
        st = provenance.status(chart, part, d, cf)
        if st in provenance.HAND:
            out[d] = st
    return out


def _five_rereduce(p: FivePart, tm: TempoMap, part: str, sections, keep: set[str], prep: dict) -> list[str]:
    """Re-reduce H/M/E of a five-lane part from its Expert, leaving the difficulties in `keep`
    as they are; a kept difficulty is the parent of the next one down. Returns diffs written."""
    X = [list(g) for g in p.diffs["X"]]
    if not keep:
        red = five_reduce(X, tm, part, sections, prep)
        for d in ("H", "M", "E"):
            p.diffs[d] = [FiveGem(int(g[0]), int(g[1]), canon_five(str(g[2])), str(g[3]) if len(g) > 3 and g[3] else "")
                          for g in red.get(d, [])]
        return ["H", "M", "E"]
    try:
        from rb3f.chart.reduce_five import _fix_chord, reduce_step
    except ImportError:
        reduce_step = None
    if reduce_step is None:
        red = five_reduce(X, tm, part, sections, prep)
        chain = {d: red.get(d, []) for d in "HME"}
    else:
        Xf = [[t, d_, _fix_chord(l, "X"), f] for t, d_, l, f in X]
        chain, parent = {}, Xf
        for d in "HME":
            if d in keep:
                parent = [list(g) for g in p.diffs[d]]
                continue
            chain[d] = reduce_step(parent, tm, part, d, Xf)
            parent = chain[d]
        prep["reduce_source"] = "reduce_five (step-wise around hand-written difficulties)"
    done = []
    for d in "HME":
        if d in keep:
            continue
        p.diffs[d] = [FiveGem(int(g[0]), int(g[1]), canon_five(str(g[2])), str(g[3]) if len(g) > 3 and g[3] else "")
                      for g in chain.get(d, [])]
        done.append(d)
    return done


def _record(chart: Chart, written: dict) -> None:
    from rb3f import provenance

    for part, by_diffs in written.items():
        for by, diffs in by_diffs.items():
            provenance.record(chart, part, diffs, by)


def _finish(slug: str, chart: Chart, cf: Path, rpath: Path, report: dict, what: str) -> None:
    chart.sort()
    chart.save(cf)
    config.save_json(rpath, report)
    try:
        config.mark_stage(slug, "chart", f"{what}; parts: " + ", ".join(sorted(chart.parts)))
    except FileNotFoundError:
        pass


# ============================================================================ marker / event runs
def refresh_events(slug: str, log=print) -> dict:
    """`--only events`: practice sections from analysis/sections.json; no part is touched and
    the song length ([end]) is kept (a changed [end] is reported, not applied)."""
    from rb3f.chart import events as events_mod
    from rb3f.validate import audio_seconds

    sd = config.song_dir(slug)
    cf = sd / "chart" / "chart.json"
    rpath = sd / "chart" / "chart_report.json"
    if not cf.exists():
        raise ChartError("--only events needs an existing chart/chart.json")
    sj = _load(sd / "analysis" / "sections.json", {"sections": []}) or {"sections": []}
    chart = Chart.load(cf)
    tm = TempoMap.from_chart(chart)
    secs = events_mod.make_sections(sj.get("sections", []), tm)
    if not secs:
        raise ChartError("analysis/sections.json has no sections; practice sections left as they are")
    end = chart.events.end
    if end is not None:
        secs = [s for s in secs if s[0] < end]
    report = _load(rpath, {}) or {}
    snap = snapshot(cf, "before_chart_events")
    before = [list(x) for x in chart.sections]
    chart.sections = secs
    probe = chart.copy()
    ev = events_mod.place_events(probe, tm, _load(sd / "analysis" / "beatgrid.json", {}), audio_seconds(slug))
    note = None
    if end is not None and ev["end"] != end:
        note = (f"[end] left at bar {tm.bar_of(end - 1) + 1} line (a full `rb3f chart` would put it at tick "
                f"{ev['end']}, bar {tm.bar_of(ev['end'] - 1) + 1})")
    report["events_refresh"] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "sections_before": len(before),
                                "sections": len(secs), "snapshot": str(snap.relative_to(sd)).replace("\\", "/") if snap else None,
                                **({"note": note} if note else {})}
    _finish(slug, chart, cf, rpath, report, "only events")
    log(f"  sections: {len(before)} -> {len(secs)} from analysis/sections.json; parts and [end] untouched")
    if note:
        log(f"  note: {note}")
    return report


def replace_overdrive(slug: str, part: str, log=print) -> dict:
    """`--only-overdrive <part>`: re-place this part's overdrive phrases from its current chart
    (joining the other parts' unisons); for drums also the fill (activation) lanes. Gems,
    other parts, events and length are untouched."""
    from rb3f.chart import overdrive as od_mod

    sd = config.song_dir(slug)
    cf = sd / "chart" / "chart.json"
    rpath = sd / "chart" / "chart_report.json"
    if not cf.exists():
        raise ChartError("--only-overdrive needs an existing chart/chart.json")
    chart = Chart.load(cf)
    tm = TempoMap.from_chart(chart)
    p = chart.parts.get(part)
    report = _load(rpath, {}) or {}
    run: dict = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "part": part}
    snap = snapshot(cf, f"before_chart_overdrive_{part}")
    if snap:
        run["snapshot"] = str(snap.relative_to(sd)).replace("\\", "/")
    if part == "vocals":
        if not isinstance(p, VocalPart):
            raise ChartError("chart has no vocals part")
        run["vocal_overdrive"] = od_mod.place_vocal_overdrive(chart, tm)
        log(f"  vocals: {run['vocal_overdrive'].get('phrases')} overdrive phrase(s)")
    else:
        if not isinstance(p, (FivePart, DrumPart)) or not p.diffs.get("X"):
            raise ChartError(f"chart has no charted {part} part")
        from rb3f.chart.reduce_drums import detect_fill_bars

        others = [q for q in od_mod.INSTRUMENTS if q != part and q in chart.parts]
        # drums: keep phrases off the drummer's own fills (on the current Expert); the fill
        # lanes are re-placed around the new phrases below. Other parts need no fill bars.
        musical = detect_fill_bars({g.tick: g.lanes for g in p.diffs["X"]}, tm) if part == "drums" else set()
        run["overdrive"] = od_mod.place_overdrive(chart, tm, parts=[part], keep=others, fills_avoid=set(musical),
                                                  orchestrated=orchestrated_bars(report, chart))
        filled = fill_od_phrases(chart, tm, [part], cf, run)
        if filled:
            from rb3f import provenance

            provenance.record(chart, part, filled[part], "reducer")
            log(f"  {part}: gems put back into thin phrases on " + "/".join(filled[part]))
        elif run.get("od_fill_skipped"):
            log(f"  {part}: hand-written " + ", ".join(run["od_fill_skipped"][part])
                + " left as they are: check `marks show` for thin phrases")
        bars = sorted(tm.bar_of(s.tick) for s in p.overdrive)
        log(f"  {part}: {len(p.overdrive)} overdrive phrase(s) at bars {bars} "
            f"(unison {run['overdrive'].get('parts', {}).get(part, {}).get('unison', [])})")
        if part == "drums":
            run["fills"] = od_mod.place_fills(chart, tm, musical_fills=musical, require_all_diffs=True)
            log(f"  drums: {run['fills'].get('fills')} fill lane(s) at bars {run['fills'].get('bars')} "
                "(only where every difficulty has the activation gem; gems untouched)")
    lost = od_mod.check_phrases_have_gems(chart)
    if lost:
        run["overdrive_without_gems"] = lost[:20]
        log(f"  WARNING: {len(lost)} overdrive phrase/difficulty pairs have no gem")
    report.setdefault("overdrive_reruns", []).append(run)
    _finish(slug, chart, cf, rpath, report, f"only-overdrive {part}")
    return report


# ============================================================================ main
def build_chart(slug: str, only: str | None = None, only_reduce: str | None = None, log=print,
                only_overdrive: str | None = None, force: bool = False) -> dict:
    """Full baseline run, or one partial run:

    * `only=<part>`: rebuild that part (Expert + reductions + its overdrive);
    * `only="events"`: practice sections from sections.json (`refresh_events`);
    * `only_reduce=<part>`: H/M/E from the current Expert, skipping hand-written difficulties
      unless `force`;
    * `only_overdrive=<part>`: overdrive (+ drum fills) for one part (`replace_overdrive`).

    Partial runs never move [music_start]/[music_end]/[end] or touch another part."""
    if only == "events":
        return refresh_events(slug, log=log)
    if only_overdrive:
        if only_overdrive not in PARTS:
            raise ChartError(f"unknown part {only_overdrive!r} (one of {', '.join(PARTS)})")
        return replace_overdrive(slug, only_overdrive, log=log)
    from rb3f.chart import drums as drums_mod
    from rb3f.chart import events as events_mod
    from rb3f.chart import overdrive as od_mod
    from rb3f.chart import reduce_drums
    from rb3f.validate import audio_seconds

    sd = config.song_dir(slug)
    ad = sd / "analysis"
    cf = sd / "chart" / "chart.json"
    rpath = sd / "chart" / "chart_report.json"
    bg = _load(ad / "beatgrid.json")
    if bg is None:
        raise ChartError(f"{ad / 'beatgrid.json'} not found (run `rb3f beats {slug}`)")
    song = _load(sd / "song.json", {}) or {}
    sections_json = _load(ad / "sections.json", {"sections": []}) or {"sections": []}
    audio_sec = audio_seconds(slug)
    old_report = _load(rpath, {}) or {}
    report: dict = {"slug": slug, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "parts": {}}
    for p in (only, only_reduce):
        if p and p not in PARTS:
            raise ChartError(f"unknown part {p!r} (one of {', '.join(PARTS)})")
    partial = bool(only or only_reduce)
    if partial and not cf.exists():
        raise ChartError("--only/--only-reduce need an existing chart/chart.json")

    if partial:
        chart = Chart.load(cf)
        tm = TempoMap.from_chart(chart)
        report["parts"] = old_report.get("parts", {})
        for k in ("events", "overdrive", "fills", "vocal_overdrive", "sections_source"):
            if k in old_report:
                report[k] = old_report[k]
    else:
        tm = TempoMap.from_beatgrid(bg)
        chart = Chart.empty(tm)
        secs = events_mod.make_sections(sections_json.get("sections", []), tm)
        chart.sections = secs
        report["sections_source"] = "sections.json" if secs else "fallback"

    # ---------------------------------------------------------------- hand-written guard
    target = only or only_reduce
    keep: dict[str, str] = {}
    if partial and target in FIVE + ("drums",) and isinstance(chart.parts.get(target), (FivePart, DrumPart)):
        keep = hand_written(chart, target, cf, ("X", "H", "M", "E") if only else ("H", "M", "E"))
        if keep and only and not force:
            raise ChartError(f"--only {only} would overwrite hand-written {target} "
                             + ", ".join(f"{d} ({st})" for d, st in keep.items())
                             + "; use --only-reduce for H/M/E, or add --force to rebuild anyway")
        if force:
            if keep:
                log(f"  --force: overwriting hand-written {target} " + ", ".join(keep))
                report["forced_over_hand_written"] = {target: keep}
            keep = {}
    snap = snapshot(cf, f"before_chart{'_' + target if partial else ''}")
    if snap:
        report["snapshot"] = str(snap.relative_to(sd)).replace("\\", "/")

    build_parts = [only] if only else ([] if only_reduce else list(PARTS))
    written: dict[str, dict[str, list[str]]] = {}

    # ---------------------------------------------------------------- Expert + reductions
    for part in build_parts:
        prep: dict = {}
        if part == "drums":
            res = drums_mod.build_expert(slug, tm)
            prep["expert"] = res.get("report", {})
            if not res["X"]:
                prep["skipped"] = "no drum hits"
                report["parts"][part] = prep
                log(f"  drums: skipped ({prep['expert'].get('error', 'no gems')})")
                continue
            red = reduce_drums.reduce_all(res["X"], tm, sections=chart.sections or sections_json.get("sections"),
                                          fill_bars=prep["expert"].get("fill_bars"))
            dp = chart.parts.get("drums") if partial and isinstance(chart.parts.get("drums"), DrumPart) else DrumPart()
            dp.diffs = drum_diffs(res["X"], red)
            dp.overdrive, dp.fills = [], []
            chart.parts["drums"] = dp
            written["drums"] = {"generator": ["X"], "reducer": ["H", "M", "E"]}
            log(f"  drums: X {len(res['X'])} gems ({res['report'].get('kit')}), H/M/E "
                f"{len(red['H'])}/{len(red['M'])}/{len(red['E'])}")
        elif part in FIVE:
            res = five_expert(slug, part, tm, prep)
            if not res or not res.get("X"):
                prep["skipped"] = prep.get("five_error") or f"no analysis/notes_{part}.json"
                report["parts"][part] = prep
                log(f"  {part}: skipped ({prep['skipped']})")
                continue
            red = five_reduce(res["X"], tm, part, chart.sections, prep)
            chart.parts[part] = five_part_from(res, red)
            tidy_solos(chart.parts[part], (res.get("report") or {}).get("sources") or [], tm, prep)
            written[part] = {"generator": ["X"], "reducer": ["H", "M", "E"]}
            prep["expert"] = res.get("report", {})
            log(f"  {part}: X {len(res['X'])} gems [{prep['five_source']}/{prep['reduce_source']}], H/M/E "
                f"{len(red.get('H', []))}/{len(red.get('M', []))}/{len(red.get('E', []))}")
        elif part == "vocals":
            vp = vocals_part(slug, tm, prep, song.get("target_vocals"))
            for k in ("vocals", "harm1", "harm2", "harm3"):
                chart.parts.pop(k, None)
            chart.parts.update(vp)
            log(f"  vocals: {prep.get('vocals_source')}" + (f", {prep.get('vocal_parts')} part(s)" if vp else ""))
        report["parts"][part] = prep

    if only_reduce:
        p = chart.parts.get(only_reduce)
        prep = report["parts"].setdefault(only_reduce, {})
        if keep:
            log(f"  {only_reduce}: kept hand-written " + ", ".join(f"{d} ({st})" for d, st in keep.items())
                + " (add --force to overwrite)")
        if isinstance(p, DrumPart):
            X = [[g.tick, g.lanes] for g in p.diffs["X"]]
            # fill bars from the CURRENT Expert (not the baseline's list in chart_report.json)
            fb = sorted(reduce_drums.detect_fill_bars({t: ln for t, ln in X}, tm))
            prep["fill_bars_now"] = fb
            red = reduce_drums.reduce_all(X, tm, sections=chart.sections, fill_bars=fb,
                                          keep_ticks=od_mod.fill_end_ticks(chart),
                                          od_spans=[(o.tick, o.dur) for o in p.overdrive])
            new = drum_diffs(X, red)
            done = [d for d in ("H", "M", "E") if d not in keep]
            for d in done:
                p.diffs[d] = new[d]
        elif isinstance(p, FivePart):
            done = _five_rereduce(p, tm, only_reduce, chart.sections, set(keep), prep)
        else:
            raise ChartError(f"--only-reduce: {only_reduce} has no difficulties to reduce")
        written[only_reduce] = {"reducer": done}
        report["only_reduce"] = {"part": only_reduce, "written": done, "kept_hand_written": keep}
        log(f"  {only_reduce}: re-reduced " + ("/".join(done) or "nothing") + " -> "
            + "/".join(str(len(p.diffs[d])) for d in "HME") + " gems H/M/E")

    # ---------------------------------------------------------------- lead-in, sections, events
    touched = None if not partial else ([only] + (["harm1", "harm2", "harm3"] if only == "vocals" else [])
                                         if only else [only_reduce])
    clean_lead_in(chart, tm, report, parts=touched)
    if not partial:
        if not chart.sections:
            last = chart.last_content_tick()
            first = min((g.tick for p in chart.parts.values() for d in getattr(p, "diffs", {}).values() for g in d),
                        default=tm.sec_to_tick(MIN_GEM_SEC))
            chart.sections = events_mod.fallback_sections(tm, first, last)
            report["sections_source"] = "fallback (no sections.json)"
        report["events"] = events_mod.place_events(chart, tm, bg, audio_sec)
    elif chart.events.end is None:
        report["events"] = events_mod.place_events(chart, tm, bg, audio_sec)
    clean_tail(chart, tm, report, parts=touched)

    # ---------------------------------------------------------------- overdrive / fills
    _record(chart, written)        # provenance now, so the orchestration bookkeeping counts as current
    if not partial:
        fb = set(report["parts"].get("drums", {}).get("expert", {}).get("fill_bars", []))
        report["overdrive"] = od_mod.place_overdrive(chart, tm, fills_avoid=fb,
                                                     orchestrated=orchestrated_bars(report, chart))
        fill_od_phrases(chart, tm, FIVE, None, report)
        report["fills"] = _fills_and_rereduce(chart, tm, fb, sections_json, report, od_mod, reduce_drums)
        report["vocal_overdrive"] = od_mod.place_vocal_overdrive(chart, tm)
    elif only:
        if only == "vocals":
            report["vocal_overdrive"] = od_mod.place_vocal_overdrive(chart, tm)
        else:
            others = [p for p in od_mod.INSTRUMENTS if p != only and p in chart.parts]
            fb = set(report["parts"].get("drums", {}).get("expert", {}).get("fill_bars", []))
            report["overdrive"] = od_mod.place_overdrive(chart, tm, parts=[only], keep=others, fills_avoid=fb,
                                                         orchestrated=orchestrated_bars(report, chart))
            fill_od_phrases(chart, tm, [only], None, report)
            if only == "drums":
                report["fills"] = _fills_and_rereduce(chart, tm, fb, sections_json, report, od_mod, reduce_drums)
    elif only_reduce in FIVE:
        # the phrases stay; re-reduced difficulties must still hold 3 / 3 / 2 gems in each
        # (skipped when the part has hand-written difficulties: `od_fill_skipped`)
        for prt, ds in fill_od_phrases(chart, tm, [only_reduce], cf, report).items():
            written.setdefault(prt, {}).setdefault("reducer", [])
            written[prt]["reducer"] = sorted(set(written[prt]["reducer"]) | set(ds), key="HME".index)
    gone = od_mod.drop_unsupported_fills(chart) if (not partial or target == "drums") else []
    if gone:
        report["fills_dropped_no_end_gem"] = gone
        log(f"  WARNING: dropped {len(gone)} drum fill(s) whose end gem is missing on some difficulty")
    lost = od_mod.check_phrases_have_gems(chart)
    if lost:
        report["overdrive_without_gems"] = lost[:20]
        log(f"  WARNING: {len(lost)} overdrive phrase/difficulty pairs have no gem (see chart_report.json)")
    _record(chart, written)
    what = f"only {only}" if only else (f"only-reduce {only_reduce}" if only_reduce else "all parts")
    _finish(slug, chart, cf, rpath, report, what)
    od = report.get("overdrive", {}).get("parts", {}) if not partial or only else {}
    ev = report.get("events") or {}
    log(f"  events: end {ev.get('end_sec')} s (audio {audio_sec}), sections {len(chart.sections)}"
        + (" [kept: partial run]" if partial else "")
        + ((", OD " + ", ".join(f"{k} {v['phrases']}" for k, v in od.items())) if od else "")
        + (f", fills {report['fills']['fills']}" if "fills" in report and (not partial or only == "drums") else ""))
    return report
