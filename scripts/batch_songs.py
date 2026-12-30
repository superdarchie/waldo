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

ROOT = Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent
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
    """End-of-song check on the built audio, then folder install. Never installs a failed build."""
    import glob
    import shutil
    import tempfile

    pkg = ROOT / "songs" / slug / "dist" / f"{slug}.pkg"
    if not pkg.exists():
        return "built but no pkg found"
    moggs = sorted(glob.glob(str(Path(tempfile.gettempdir()) / "rb3fb" / slug / "onyx" / "gen-*" / "target" / "rb3"
                                 / "rb3-ps3" / "songs" / "*" / "*.mogg")), key=os.path.getmtime)
    if not moggs:
        return "built, NOT installed (built audio not found for the end-of-song check)"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "fix_mogg_end.py"), "inspect", moggs[-1],
                        "--mid", str(ROOT / "songs" / slug / "onyx" / "notes.mid")], capture_output=True, text=True)
    if '"verdict": "OK"' not in r.stdout:
        return "built, NOT installed (end-of-song check failed)"
    n = 1
    while (ROOT / "dist" / f"{slug}_v{n}.pkg").exists():
        n += 1
    out = ROOT / "dist" / f"{slug}_v{n}.pkg"
    shutil.copy2(pkg, out)
    if not take_install_lock():
        return "built, NOT installed (another install held the console link for too long)"
    made_flag = False
    try:
        made_flag = claim_ftp()
        for attempt in range(3):
            r = subprocess.run([sys.executable, "-I", "-u", str(ROOT / "scripts" / "ps3_install_folder.py"), "--pkg",
                                str(out), "--reinstall", "--allow-running"], capture_output=True, text=True)
            if r.returncode == 0 and "is on the console" in r.stdout:
                return f"ok, installed {out.name}"
            time.sleep(60)          # the console's FTP server handles one transfer at a time
        return "built, install FAILED: " + (r.stdout + r.stderr)[-200:].replace(chr(10), " | ")
    finally:
        if made_flag:
            FTP_PAUSE_FLAG.unlink(missing_ok=True)
        try:
            INSTALL_LOCK.rmdir()
        except OSError:
            pass


FTP_PAUSE_FLAG = ROOT / "tmp" / "ps3_ftp_pause.flag"
SCAN_TMP = ROOT / "tmp" / "scan_moggs"
INSTALL_LOCK = ROOT / "tmp" / "ps3_install.lock"


def take_install_lock(give_up_after: int = 1800, stale_after: int = 1200) -> bool:
    """One install at a time: the console's FTP server serves a single transfer.

    The lock is a directory (creating one is atomic). A lock older than `stale_after` seconds is
    taken to be left over from a crashed run and is taken over.
    """
    INSTALL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            INSTALL_LOCK.mkdir()
            return True
        except FileExistsError:
            try:
                if time.time() - INSTALL_LOCK.stat().st_mtime > stale_after:
                    INSTALL_LOCK.rmdir()
                    continue
            except OSError:
                pass
            if time.time() - t0 > give_up_after:
                return False
            time.sleep(5)


def claim_ftp(quiet_seconds: int = 20, give_up_after: int = 600) -> bool:
    """Ask long-running console readers (scripts/ps3_scan_endings.py) to let go of the FTP link.

    The console serves one transfer at a time. Readers finish their current file, then stay off the
    link while the flag file exists; their download folder staying empty for a while means they have.
    Returns True when this call created the flag (and so should remove it afterwards).
    """
    made = not FTP_PAUSE_FLAG.exists()
    FTP_PAUSE_FLAG.parent.mkdir(parents=True, exist_ok=True)
    FTP_PAUSE_FLAG.touch()
    t0 = quiet_since = time.time()
    while time.time() - t0 < give_up_after:
        busy = SCAN_TMP.exists() and any(SCAN_TMP.iterdir())
        if busy:
            quiet_since = time.time()
        elif time.time() - quiet_since >= quiet_seconds:
            break
        time.sleep(5)
    return made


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
