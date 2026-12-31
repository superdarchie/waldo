"""Make one light working copy of a song per instrument, for the arranger agents.

Each arranger edits a single part in its own copy (songs/<prefix>_<part>), so four can work at
once without overwriting each other; scripts/merge_arranged.py brings the parts back.
A copy holds the chart, the analysis and song.json - not the audio, stems or build output.

  python -I scripts/make_arranger_copies.py evil_woman --prefix ew
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
SKIP = {"_vocals_work", "history", "beat_this_raw.npz", "beatgrid.prev.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--parts", nargs="+", default=["guitar", "bass", "drums", "keys"])
    ap.add_argument("--force", action="store_true", help="replace an existing working copy")
    a = ap.parse_args()

    src = ROOT / "songs" / a.slug
    for part in a.parts:
        name = f"{a.prefix}_{part}"
        dst = ROOT / "songs" / name
        if dst.exists():
            if not a.force:
                raise SystemExit(f"{dst} already exists (use --force to replace it)")
            shutil.rmtree(dst)
        for sub in ("analysis", "chart"):
            shutil.copytree(src / sub, dst / sub, ignore=lambda d, names: [n for n in names if n in SKIP])
        (dst / "qa").mkdir()
        song = json.loads((src / "song.json").read_text(encoding="utf-8"))
        song["slug"] = name
        (dst / "song.json").write_text(json.dumps(song, indent=1), encoding="utf-8")
        print("made", dst)


if __name__ == "__main__":
    main()
