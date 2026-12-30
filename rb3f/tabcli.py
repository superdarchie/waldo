"""`rb3f tab show|apply` — the text tab interface for AI charters (DESIGN §4)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from rb3f import config
from rb3f.model import Chart
from rb3f.tab import TabError, apply_tab, load_analysis, show


def chart_path(slug: str) -> Path:
    return config.song_dir(slug) / "chart" / "chart.json"


def snapshot(slug: str, chart_file: Path, tag: str) -> Path:
    hist = chart_file.parent / "history"
    hist.mkdir(parents=True, exist_ok=True)
    dst = hist / f"chart_{time.strftime('%Y%m%d_%H%M%S')}_{tag}.json"
    k = 1
    while dst.exists():
        dst = hist / f"chart_{time.strftime('%Y%m%d_%H%M%S')}_{tag}_{k}.json"
        k += 1
    dst.write_bytes(chart_file.read_bytes())
    return dst


def cmd_show(args) -> int:
    cf = chart_path(args.slug)
    if not cf.exists():
        print(f"no chart: {cf}", file=sys.stderr)
        return 1
    if getattr(args, "stats", False):            # alias of `rb3f stats <slug> --part p --diff d`
        from rb3f.chart.cli import stats_table

        if args.part not in ("guitar", "bass", "drums", "keys"):
            print("--stats works for guitar, bass, drums and keys", file=sys.stderr)
            return 2
        print(stats_table(args.slug, args.part, args.diff))
        return 0
    chart = Chart.load(cf)
    an = load_analysis(config.song_dir(args.slug), args.part) if args.analysis else None
    is_vocal = args.part in ("vocals", "harm1", "harm2", "harm3")
    if args.lyrics and not args.out:
        print("--lyrics is only allowed together with --out (lyrics are never printed)", file=sys.stderr)
        return 2
    try:
        text = show(chart, args.part, args.diff, args.bars, an, lyrics=bool(args.lyrics and is_vocal))
    except KeyError as e:
        print(str(e), file=sys.stderr)
        return 1
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({text.count(chr(10))} lines)")
    else:
        sys.stdout.write(text)
    return 0


def cmd_apply(args) -> int:
    cf = chart_path(args.slug)
    if not cf.exists():
        print(f"no chart: {cf}", file=sys.stderr)
        return 1
    chart = Chart.load(cf)
    text = Path(args.file).read_text(encoding="utf-8")
    try:
        new, summary = apply_tab(chart, text)
    except TabError as e:
        print(f"REJECTED ({len(e.errors)} errors); chart unchanged:", file=sys.stderr)
        for err in e.errors:
            print("  " + err, file=sys.stderr)
        return 1
    warnings = summary.pop("warnings", [])
    for k, v in summary.items():
        print(f"{k}: " + ", ".join(f"{a}={b}" for a, b in v.items()))
    for w in warnings:
        print(f"  WARNING: {w}")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    snap = snapshot(args.slug, cf, "pre_tab")
    new.save(cf)
    print(f"applied; snapshot {snap.name}")
    return 0


def register(subparsers) -> None:
    tp = subparsers.add_parser("tab", help="text tab view / apply of chart.json")
    tsub = tp.add_subparsers(dest="tab_cmd")
    s = tsub.add_parser("show", help="print bars of one part/difficulty as a text tab")
    s.add_argument("slug")
    s.add_argument("--part", required=True, choices=["guitar", "bass", "keys", "drums", "vocals", "harm1", "harm2", "harm3"])
    s.add_argument("--diff", default="X", choices=["X", "H", "M", "E"])
    s.add_argument("--bars", default=None, help="e.g. 17-24, 5, 1-4,9-12 (default: all)")
    s.add_argument("--analysis", action="store_true", help="overlay songs/<slug>/analysis/*.json as # comments")
    s.add_argument("--out", default=None, help="write to a file instead of stdout")
    s.add_argument("--lyrics", action="store_true", help="vocals: include lyric text (only with --out)")
    s.add_argument("--stats", action="store_true",
                   help="print the per-section stats table instead (same as `rb3f stats <slug> --part p --diff d`)")
    s.set_defaults(func=cmd_show)
    a = tsub.add_parser("apply", help="replace exactly the bars present in a .rbtab file")
    a.add_argument("slug")
    a.add_argument("file")
    a.add_argument("--dry-run", action="store_true")
    a.set_defaults(func=cmd_apply)
    tp.set_defaults(func=lambda _a: (tp.print_help(), 2)[1])
