"""`rb3f chart <slug>`: the baseline charter. Builds `chart/chart.json` for every part.

Order: tempo map (beatgrid) -> drums Expert (`drums.py`) and five-lane Expert (sibling
`fivelane.py`, through an adapter with a placeholder fallback) -> practice sections ->
reductions (`reduce_drums.py`, sibling `reduce_five.py`) -> vocals (vocals agent's
`vocals.tochart`, when importable) -> lead-in / tail clean-up -> EVENTS -> overdrive, unisons,
drum fills, vocal overdrive.

`--only <part>` rebuilds one part (Expert + reductions + its overdrive, reusing the other parts'
unison spans) and leaves every other part untouched; `--only-reduce <part>` re-runs only the
reductions of one part from its (possibly hand-edited) Expert. Every run snapshots the previous
chart into `chart/history/` first.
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
    for k in ("vocals", "harm2", "harm3"):
        v = (res or {}).get(k)
        if v:
            out[k] = VocalPart.from_json({**v, "kind": "vocals"})
    if target_vocals:
        n = int(target_vocals)
        if n < 3:
            out.pop("harm3", None)
        if n < 2:
            out.pop("harm2", None)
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


def clean_lead_in(chart: Chart, tm: TempoMap, rep: dict) -> None:
    lim = tm.sec_to_tick(MIN_GEM_SEC)
    vlim = tm.sec_to_tick(MIN_VOCAL_SEC)
    dropped = {}
    for name, p in chart.parts.items():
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


def clean_tail(chart: Chart, tm: TempoMap, rep: dict) -> None:
    """Drop gems that would sit at/after [end] (only when the audio is too short)."""
    end = chart.events.end
    if end is None:
        return
    lim = end - tm.beat_len_at(max(0, end - 1))
    dropped = {}
    for name, p in chart.parts.items():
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
        for attr in ("overdrive", "solos", "fills", "trills", "tremolos"):
            if hasattr(p, attr):
                setattr(p, attr, [Span(s.tick, min(s.dur, lim - s.tick), s.vel) for s in getattr(p, attr)
                                  if s.tick < lim])
    if dropped:
        rep["dropped_tail"] = dropped


def _fills_and_rereduce(chart, tm, fill_bars, sections_json, report, od_mod, reduce_drums) -> dict:
    """Place fills where Expert has the activation gem, then re-reduce the drums so every
    difficulty keeps that gem (Magma: "No gems after drum fill ... for easy difficulty")."""
    res = od_mod.place_fills(chart, tm, musical_fills=fill_bars, require_all_diffs=False)
    d = chart.parts.get("drums")
    if isinstance(d, DrumPart) and d.fills:
        X = [[g.tick, g.lanes] for g in d.diffs["X"]]
        red = reduce_drums.reduce_all(X, tm, sections=chart.sections or sections_json.get("sections"),
                                      fill_bars=sorted(fill_bars or []),
                                      keep_ticks=od_mod.fill_end_ticks(chart))
        d.diffs = drum_diffs(X, red)
    return res


# ============================================================================ main
def build_chart(slug: str, only: str | None = None, only_reduce: str | None = None, log=print) -> dict:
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
    snap = snapshot(cf, f"before_chart{'_' + (only or only_reduce) if partial else ''}")
    if snap:
        report["snapshot"] = str(snap.relative_to(sd)).replace("\\", "/")

    if partial:
        chart = Chart.load(cf)
        tm = TempoMap.from_chart(chart)
        report["parts"] = old_report.get("parts", {})
    else:
        tm = TempoMap.from_beatgrid(bg)
        chart = Chart.empty(tm)
        secs = events_mod.make_sections(sections_json.get("sections", []), tm)
        chart.sections = secs
        report["sections_source"] = "sections.json" if secs else "fallback"

    build_parts = [only] if only else ([] if only_reduce else list(PARTS))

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
        if isinstance(p, DrumPart):
            X = [[g.tick, g.lanes] for g in p.diffs["X"]]
            fb = (old_report.get("parts", {}).get("drums", {}).get("expert", {}) or {}).get("fill_bars")
            red = reduce_drums.reduce_all(X, tm, sections=chart.sections, fill_bars=fb,
                                          keep_ticks=od_mod.fill_end_ticks(chart))
            p.diffs = drum_diffs(X, red)
        elif isinstance(p, FivePart):
            X = [list(g) for g in p.diffs["X"]]
            red = five_reduce(X, tm, only_reduce, chart.sections, prep)
            for d in ("H", "M", "E"):
                p.diffs[d] = [FiveGem(int(g[0]), int(g[1]), canon_five(str(g[2])), str(g[3]) if len(g) > 3 and g[3] else "")
                              for g in red.get(d, [])]
        else:
            raise ChartError(f"--only-reduce: {only_reduce} has no difficulties to reduce")
        log(f"  {only_reduce}: re-reduced H/M/E " + "/".join(str(len(p.diffs[d])) for d in "HME"))

    # ---------------------------------------------------------------- lead-in, sections, events
    clean_lead_in(chart, tm, report)
    if not chart.sections:
        last = chart.last_content_tick()
        first = min((g.tick for p in chart.parts.values() for d in getattr(p, "diffs", {}).values() for g in d),
                    default=tm.sec_to_tick(MIN_GEM_SEC))
        chart.sections = events_mod.fallback_sections(tm, first, last)
        report["sections_source"] = "fallback (no sections.json)"
    report["events"] = events_mod.place_events(chart, tm, bg, audio_sec)
    clean_tail(chart, tm, report)

    # ---------------------------------------------------------------- overdrive / fills
    if not partial:
        fb = set(report["parts"].get("drums", {}).get("expert", {}).get("fill_bars", []))
        report["overdrive"] = od_mod.place_overdrive(chart, tm, fills_avoid=fb)
        report["fills"] = _fills_and_rereduce(chart, tm, fb, sections_json, report, od_mod, reduce_drums)
        report["vocal_overdrive"] = od_mod.place_vocal_overdrive(chart, tm)
    elif only:
        if only == "vocals":
            report["vocal_overdrive"] = od_mod.place_vocal_overdrive(chart, tm)
        else:
            others = [p for p in od_mod.INSTRUMENTS if p != only and p in chart.parts]
            fb = set(report["parts"].get("drums", {}).get("expert", {}).get("fill_bars", []))
            report["overdrive"] = od_mod.place_overdrive(chart, tm, parts=[only], keep=others, fills_avoid=fb)
            if only == "drums":
                report["fills"] = _fills_and_rereduce(chart, tm, fb, sections_json, report, od_mod, reduce_drums)
    gone = od_mod.drop_unsupported_fills(chart)
    if gone:
        report["fills_dropped_no_end_gem"] = gone
        log(f"  WARNING: dropped {len(gone)} drum fill(s) whose end gem is missing on some difficulty")
    lost = od_mod.check_phrases_have_gems(chart)
    if lost:
        report["overdrive_without_gems"] = lost[:20]
        log(f"  WARNING: {len(lost)} overdrive phrase/difficulty pairs have no gem (see chart_report.json)")
    chart.sort()
    chart.save(cf)
    config.save_json(rpath, report)
    try:
        what = f"only {only}" if only else (f"only-reduce {only_reduce}" if only_reduce else "all parts")
        config.mark_stage(slug, "chart", f"{what}; parts: " + ", ".join(sorted(chart.parts)))
    except FileNotFoundError:
        pass
    od = report.get("overdrive", {}).get("parts", {})
    log(f"  events: end {report['events']['end_sec']} s (audio {audio_sec}), sections {len(chart.sections)}"
        + ((", OD " + ", ".join(f"{k} {v['phrases']}" for k, v in od.items())) if od else "")
        + (f", fills {report['fills']['fills']}" if "fills" in report else ""))
    return report
