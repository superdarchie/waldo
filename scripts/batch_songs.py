"""Run queued songs through the factory stages in sequence.

  python -I scripts/batch_songs.py --through analyze slug1 slug2 ...
  python -I scripts/batch_songs.py --from vocals --through build slug1 slug2 ...

Song details (title, artist, album, year, genre, audio file) come from input/queue_meta.json.
A failed stage is retried once after a pause (the GPU is shared), then the song is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent
STAGES = ["separate", "beats", "analyze", "vocals", "chart", "validate", "build"]


def rb3f(*args: str) -> int:
    r = subprocess.run([sys.executable, "-I", "-m", "rb3f", *args], cwd=str(ROOT))
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slugs", nargs="+")
    ap.add_argument("--from", dest="start", default="separate", choices=STAGES)
    ap.add_argument("--through", default="build", choices=STAGES)
    a = ap.parse_args()
    meta = {m["slug"]: m for m in json.loads((ROOT / "input" / "queue_meta.json").read_text(encoding="utf-8"))}
    stages = STAGES[STAGES.index(a.start):STAGES.index(a.through) + 1]
    summary = {}
    for slug in a.slugs:
        t0 = time.time()
        m = meta[slug]
        if not (ROOT / "songs" / slug / "song.json").exists():
            rc = rb3f("new", m["audio"], "--title", m["title"], "--artist", m["artist"], "--album", m["album"],
                      "--year", str(m["year"]), "--genre", m["genre"], "--slug", slug)
            if rc != 0:
                summary[slug] = "FAILED at new"
                continue
        status = "ok"
        for st in stages:
            print(f"=== [{time.strftime('%H:%M:%S')}] {slug}: {st}", flush=True)
            rc = rb3f(st, slug)
            if rc != 0 and st != "validate":
                print(f"--- {slug}: {st} failed (rc {rc}); retrying once in 90 s", flush=True)
                time.sleep(90)
                rc = rb3f(st, slug)
            if rc != 0:
                status = f"FAILED at {st} (rc {rc})"
                break
        summary[slug] = f"{status} in {time.time() - t0:.0f}s"
        print(f"### {slug}: {summary[slug]}", flush=True)
    print("BATCH SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
