"""Subcommands of the chart area: `chart <slug>` and `stats <slug>`."""
from __future__ import annotations

import sys


def cmd_chart(a) -> int:
    from rb3f.chart.pipeline import ChartError, build_chart

    print(f"[chart] {a.slug}" + (f" --only {a.only}" if a.only else "") +
          (f" --only-reduce {a.only_reduce}" if a.only_reduce else "") +
          (f" --only-overdrive {a.only_overdrive}" if a.only_overdrive else "") + (" --force" if a.force else ""))
    try:
        build_chart(a.slug, only=a.only, only_reduce=a.only_reduce, only_overdrive=a.only_overdrive, force=a.force)
    except ChartError as e:
        print(f"[chart] ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def stats_table(slug: str, part: str | None = None, diff: str | None = None) -> str:
    """Per-section fun metrics as a compact text table."""
    import bisect

    from rb3f import config
    from rb3f.model import Chart, DrumPart, FivePart
    from rb3f.validate import (DEFAULT_NORMS, lane_entropy, load_analysis, load_norms, longest_run, section_spans,
                               sync_error)

    cf = config.song_dir(slug) / "chart" / "chart.json"
    chart = Chart.load(cf)
    tm = chart.tempo()
    an = load_analysis(slug, tm)
    norms = load_norms() or DEFAULT_NORMS
    spans = section_spans(chart, tm)
    parts = [part] if part else [p for p in ("guitar", "bass", "drums", "keys") if p in chart.parts]
    diffs = [diff] if diff else ["X"]
    lines = []
    for p in parts:
        P = chart.parts.get(p)
        if not isinstance(P, (FivePart, DrumPart)):
            lines.append(f"{p}: not charted")
            continue
        for d in diffs:
            gems = sorted(P.diffs.get(d, []), key=lambda g: g.tick)
            nm = norms.get(f"{p}.{d}", {})
            run, run_at = longest_run(gems)
            ons = an.get("onsets", {}).get(p)
            se = sync_error(gems, tm, ons) if ons else None
            head = (f"{p} {d}: {len(gems)} gems  longest run {run} (p90 {nm.get('run_p90', '?')})  "
                    f"entropy {lane_entropy(gems):.2f} (p10 {nm.get('entropy_p10', '?')})")
            if se:
                head += f"  sync {se['median_ms']} ms, {se['no_onset_share'] * 100:.0f}% no onset"
            lines.append(head)
            lines.append(f"  {'section':<16}{'bar':>5}{'bars':>5}{'notes':>7}{'nps':>6}{'p50':>6}{'run':>5}"
                         f"{'ent':>6}{'sync':>7}{'noon%':>6}  lanes")
            ts = [g.tick for g in gems]
            for t0, t1, s in spans:
                i0, i1 = bisect.bisect_left(ts, t0), bisect.bisect_left(ts, t1)
                sg = gems[i0:i1]
                dur = tm.tick_to_sec(t1) - tm.tick_to_sec(t0)
                nps = len(sg) / dur if dur > 0 else 0.0
                r, _ = longest_run(sg)
                sse = sync_error(sg, tm, ons) if (ons and sg) else None
                lanes = {}
                for g in sg:
                    for c in g.lanes:
                        lanes[c] = lanes.get(c, 0) + 1
                ltxt = " ".join(f"{k}{v}" for k, v in sorted(lanes.items(), key=lambda x: -x[1])[:6])
                b0 = tm.bar_of(t0)
                nb = tm.bar_of(max(t0, t1 - 1)) - b0 + 1
                name = s[4:] if s.startswith("prc_") else s
                lines.append(f"  {name:<16}{b0:>5}{nb:>5}{len(sg):>7}{nps:>6.2f}{nm.get('nps_p50', 0):>6.2f}{r:>5}"
                             f"{lane_entropy(sg):>6.2f}"
                             + (f"{sse['median_ms']:>7.1f}{sse['no_onset_share'] * 100:>6.0f}" if sse else f"{'-':>7}{'-':>6}")
                             + f"  {ltxt}")
    return "\n".join(lines)


def cmd_stats(a) -> int:
    try:
        print(stats_table(a.slug, a.part, a.diff))
    except FileNotFoundError as e:
        print(f"[stats] ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def register(sub) -> None:
    p = sub.add_parser("chart", help="baseline charter: chart/chart.json for every part (+ reductions, OD, events)")
    p.add_argument("slug")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--only", choices=["guitar", "bass", "drums", "keys", "vocals", "events"],
                   help="rebuild just this part (others untouched; refuses when the part has hand-written "
                        "difficulties unless --force); 'events' = practice sections from analysis/sections.json, "
                        "no part touched")
    g.add_argument("--only-reduce", choices=["guitar", "bass", "drums", "keys"],
                   help="re-run H/M/E reductions of this part from its current Expert; difficulties written by "
                        "`tab apply` or by hand are kept unless --force")
    g.add_argument("--only-overdrive", choices=["guitar", "bass", "drums", "keys", "vocals"],
                   help="re-place this part's overdrive phrases (drums: also the fill lanes) from its current "
                        "chart, joining the other parts' unisons; gems untouched")
    p.add_argument("--force", action="store_true",
                   help="with --only / --only-reduce: overwrite hand-written difficulties too")
    p.set_defaults(func=cmd_chart)

    p = sub.add_parser("stats", help="per-section fun metrics (density, runs, entropy, sync) as a table")
    p.add_argument("slug")
    p.add_argument("--part", choices=["guitar", "bass", "drums", "keys"])
    p.add_argument("--diff", choices=["X", "H", "M", "E"])
    p.set_defaults(func=cmd_stats)
