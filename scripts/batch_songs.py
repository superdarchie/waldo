"""Run queued songs through the factory stages in sequence.

  python -I scripts/batch_songs.py --through analyze slug1 slug2 ...
  python -I scripts/batch_songs.py --from vocals --through build slug1 slug2 ...
  python -I scripts/batch_songs.py --from sections --through sections slug1 ...   # one step alone

Stages: separate beats analyze vocals sections chart validate build (`sections` re-runs section
detection with the lyrics of analysis/vocals.json).

Song details (title, artist, album, year, genre, audio file, and optionally vocal_gender
"male"/"female") come from input/queue_meta.json. A stated vocal_gender is passed to `rb3f new`
and, for a song that already exists, written to its song.json as user-stated (the vocals stage
never replaces a stated value). A failed stage is retried once after a pause (the GPU is shared),
then the song is skipped.

Hand-arranged songs (chart/notes_*.md or chart/review.md): `beats` and `chart` are skipped, since
they would rebuild the grid or the chart under the arrangement; `--force-arranged` runs them
(beats with --force-arranged).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)   # data
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
CODE = Path(__file__).resolve().parent.parent          # the checkout this script belongs to
sys.path.insert(0, str(CODE))

# The console lock, the pause flag and the pre-install checks live in the package (this
# checkout's), so that this script, the PS3 scripts and `rb3f` itself share one implementation
# and the same markers under ROOT/tmp (rb3f/consolelock.py).
from rb3f import consolelock, installcheck  # noqa: E402

STAGES = ["separate", "beats", "analyze", "vocals", "sections", "chart", "validate", "build"]
ARRANGED_GUARD = {"beats", "chart"}


def arranged_markers(slug: str) -> list[str]:
    """Same test as rb3f.audio.beats.arranged_markers (kept local: this script runs rb3f in
    subprocesses and does not import the package)."""
    chart = ROOT / "songs" / slug / "chart"
    if not chart.is_dir():
        return []
    return sorted(f"chart/{f.name}" for f in list(chart.glob("notes_*.md")) + list(chart.glob("review.md")))


def stated_gender(m: dict) -> str | None:
    v = str(m.get("vocal_gender") or "").strip().lower()
    if v and v not in ("male", "female"):
        raise SystemExit(f"{m.get('slug')}: vocal_gender must be male or female, not {v!r}")
    return v or None


def write_stated_gender(slug: str, gender: str) -> None:
    """A song that already exists: record the stated gender in its song.json."""
    p = ROOT / "songs" / slug / "song.json"
    song = json.loads(p.read_text(encoding="utf-8"))
    if song.get("vocal_gender") == gender and song.get("vocal_gender_source") == "user":
        return
    song["vocal_gender"], song["vocal_gender_source"] = gender, "user"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(song, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    print(f"--- {slug}: vocal_gender set to {gender} (stated in queue_meta.json)", flush=True)


def rb3f(*args: str) -> int:
    r = subprocess.run([sys.executable, "-I", "-m", "rb3f", *args], cwd=str(ROOT))
    return r.returncode


def install(slug: str) -> str:
    """End-of-song check on the built audio, then folder install. Never installs a failed build.

    Under the console lock and pause flag: check a private copy of the package (validation, the
    package build.json describes, the end-of-song check on its .mogg; rb3f/installcheck.py, shared
    with Songbook and `rb3f deploy`), keep that exact copy as dist/<slug>_vN.pkg and install it.
    ps3_install_folder.py runs as a child and uses this process's lock (RB3F_CONSOLE_LOCK)."""
    import shutil

    from rb3f.build import sha256_file

    pkg = ROOT / "songs" / slug / "dist" / f"{slug}.pkg"
    if not pkg.exists():
        return "built but no pkg found"
    try:
        with consolelock.console_link():
            with installcheck.checked_package(slug, pkg) as (copy, sha):
                n = 1
                while (ROOT / "dist" / f"{slug}_v{n}.pkg").exists():
                    n += 1
                out = ROOT / "dist" / f"{slug}_v{n}.pkg"
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(copy, out)
                if sha256_file(out) != sha:
                    return "built, NOT installed (the copy in dist/ does not match the checked package)"
                for attempt in range(3):
                    r = subprocess.run([sys.executable, "-I", "-u", str(CODE / "scripts" / "ps3_install_folder.py"),
                                        "--pkg", str(out), "--reinstall", "--allow-running"],
                                       capture_output=True, text=True)
                    if r.returncode == 0 and "is on the console" in r.stdout:
                        return f"ok, installed {out.name}"
                    time.sleep(60)          # the console's FTP server handles one transfer at a time
                return "built, install FAILED: " + (r.stdout + r.stderr)[-200:].replace(chr(10), " | ")
    except installcheck.Refused as e:
        return "built, NOT installed (" + "; ".join(e.problems) + ")"
    except consolelock.ConsoleBusy as e:
        return f"built, NOT installed (console link busy: {e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slugs", nargs="+")
    ap.add_argument("--from", dest="start", default="separate", choices=STAGES)
    ap.add_argument("--through", default="build", choices=STAGES)
    ap.add_argument("--install", action="store_true",
                    help="after a successful build, run the end-of-song check and copy the song to the console")
    ap.add_argument("--force-arranged", action="store_true",
                    help="run beats (with --force-arranged) and chart even on hand-arranged songs "
                         "(replaces the arrangement)")
    a = ap.parse_args()
    meta = {m["slug"]: m for m in json.loads((ROOT / "input" / "queue_meta.json").read_text(encoding="utf-8"))}
    if STAGES.index(a.through) < STAGES.index(a.start):
        raise SystemExit("--through comes before --from")
    stages = STAGES[STAGES.index(a.start):STAGES.index(a.through) + 1]
    summary = {}
    for slug in a.slugs:
        t0 = time.time()
        m = meta[slug]
        gender = stated_gender(m)
        if not (ROOT / "songs" / slug / "song.json").exists():
            rc = rb3f("new", m["audio"], "--title", m["title"], "--artist", m["artist"], "--album", m["album"],
                      "--year", str(m["year"]), "--genre", m["genre"], "--slug", slug,
                      *(["--vocal-gender", gender] if gender else []))
            if rc != 0:
                summary[slug] = "FAILED at new"
                continue
        elif gender:
            write_stated_gender(slug, gender)
        status = "ok"
        marks = arranged_markers(slug)
        for st in stages:
            if st in ARRANGED_GUARD and marks and not a.force_arranged:
                print(f"=== [{time.strftime('%H:%M:%S')}] {slug}: {st} skipped: hand-arranged ({', '.join(marks)}); "
                      "use --force-arranged to rebuild it", flush=True)
                continue
            print(f"=== [{time.strftime('%H:%M:%S')}] {slug}: {st}", flush=True)
            extra = ["--force-arranged"] if st == "beats" and marks else []
            rc = rb3f(st, slug, *extra)
            if rc != 0 and st != "validate":
                print(f"--- {slug}: {st} failed (rc {rc}); retrying once in 90 s", flush=True)
                time.sleep(90)
                rc = rb3f(st, slug, *extra)
            if rc != 0:
                status = f"FAILED at {st} (rc {rc})"
                break
        if status == "ok" and a.install and "build" in stages:
            status = install(slug)
        summary[slug] = f"{status} in {time.time() - t0:.0f}s"
        print(f"### {slug}: {summary[slug]}", flush=True)
    print("BATCH SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
