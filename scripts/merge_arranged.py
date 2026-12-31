"""Merge per-instrument arranger working copies back into the main song chart.

Each arranger agent edits one part in its own copy of the song (songs/<prefix>_<part>),
so four agents can work at once without overwriting each other. This copies that one
part (all difficulties and its markers) from each copy into songs/<slug>/chart/chart.json,
snapshots the previous chart, and brings the arranger's notes file along. The copy's
`extra.provenance[part]` (who wrote each difficulty) comes with the part; song-level events,
sections and the other parts are always the main chart's.

  python -I scripts/merge_arranged.py where_you_are --prefix wya --parts guitar bass drums keys
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--parts", nargs="+", default=["guitar", "bass", "drums", "keys"])
    a = ap.parse_args()

    main_dir = ROOT / "songs" / a.slug
    chart_path = main_dir / "chart" / "chart.json"
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    hist = main_dir / "chart" / "history"
    hist.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chart_path, hist / f"chart_before_merge_{time.strftime('%Y%m%d_%H%M%S')}.json")

    for part in a.parts:
        src_dir = ROOT / "songs" / f"{a.prefix}_{part}"
        src = json.loads((src_dir / "chart" / "chart.json").read_text(encoding="utf-8"))
        if part not in src.get("parts", {}):
            print(f"  {part}: not present in {src_dir.name}, skipped")
            continue
        # the working copies must share the main chart's timebase
        for key in ("tpq", "tempo_map", "time_signatures"):
            if src.get(key) != chart.get(key):
                raise SystemExit(f"{part}: {key} differs between the working copy and the main chart")
        old = chart["parts"].get(part, {})
        new = src["parts"][part]
        chart["parts"][part] = new
        # who wrote each difficulty (rb3f.provenance): without the copy's records the merged
        # difficulties read as "edited" and `chart --only-reduce` skips them until --force
        prov = ((src.get("extra") or {}).get("provenance") or {}).get(part)
        main_prov = chart.setdefault("extra", {}).setdefault("provenance", {})
        if prov:
            main_prov[part] = prov
        else:
            main_prov.pop(part, None)
        # song-level data (events, sections, tempo map, other parts) is never taken from a copy
        if src.get("events") != chart.get("events") or src.get("sections") != chart.get("sections"):
            print(f"  {part}: the copy's events/sections differ from the main chart; the main chart's are kept")
        n_old = len((old.get("diffs") or {}).get("X", []))
        n_new = len((new.get("diffs") or {}).get("X", []))
        print(f"  {part}: Expert gems {n_old} -> {n_new}")
        notes = src_dir / "chart" / f"notes_{part}.md"
        if notes.exists():
            shutil.copy2(notes, main_dir / "chart" / notes.name)

    chart_path.write_text(json.dumps(chart), encoding="utf-8")
    print("merged into", chart_path)


if __name__ == "__main__":
    main()
