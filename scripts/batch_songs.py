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
        if status == "ok" and a.install and "build" in stages:
            status = install(slug)
        summary[slug] = f"{status} in {time.time() - t0:.0f}s"
        print(f"### {slug}: {summary[slug]}", flush=True)
    print("BATCH SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
