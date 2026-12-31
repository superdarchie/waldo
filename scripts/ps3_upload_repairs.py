"""Upload locally prepared end-of-song repairs to the console, one verified file at a time.

The scan (scripts/ps3_scan_endings.py) leaves, for every defective song, the console's own file
as ps3/scan/<FOLDER>/original.mogg and a repaired copy beside it. This uploads the repaired copy
under a temporary name, reads it back and compares SHA-256, and only then swaps it in. A song is
skipped (never forced) when the file on the console is no longer the one that was scanned, when
the local backup does not match what was recorded, or when the swap is refused (song in use).
Results go to ps3/scan/uploads.json; re-running continues where it stopped.

  python -I scripts/ps3_upload_repairs.py --group A            # same fault as the first repaired song
  python -I scripts/ps3_upload_repairs.py --only FOLDER ...    # named folders, any group
  python -I scripts/ps3_upload_repairs.py --group A --dry-run

Groups: A = no end-of-stream page and audio stops before [end]; B = no end-of-stream page but
audio runs past [end]; C = end-of-stream page present, audio stops before [end].
"""
from __future__ import annotations

import argparse
import ftplib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_songs as bs  # noqa: E402  (install lock + "let go of the FTP link" flag)
from ps3_rb3dx import connect, rsize, sha256, upload, verify_remote  # noqa: E402

ROOT = bs.ROOT
SCAN = ROOT / "ps3" / "scan"
RESULTS = SCAN / "endings.json"
UPLOADS = SCAN / "uploads.json"
TRIES = 3
RETRY_WAIT = 45


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def group_of(e: dict) -> str | None:
    if e.get("status") != "defect":
        return None
    short = (e.get("audio_minus_end") or 0) < 0
    if not e.get("last_page_has_eos"):
        return "A" if short else "B"
    return "C" if short else None


def load_uploads() -> dict:
    return json.loads(UPLOADS.read_text(encoding="utf-8")) if UPLOADS.exists() else {}


def save_uploads(d: dict) -> None:
    tmp = UPLOADS.with_name(UPLOADS.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(UPLOADS)


def check_local(e: dict) -> str | None:
    """Reason this entry cannot be uploaded, or None when everything local is as recorded."""
    rep = e.get("repair") or {}
    if rep.get("status") != "ok" or rep.get("verdict") != "OK":
        return "no verified repair"
    new, old = Path(rep.get("file", "")), Path(e.get("kept", ""))
    if not new.exists() or not old.exists():
        return "local original or repaired file missing"
    if new.stat().st_size != rep.get("bytes") or sha256(new) != rep.get("sha256"):
        return "repaired file differs from what the scan recorded"
    if old.stat().st_size != e.get("remote_size") or sha256(old) != e.get("sha256"):
        return "local backup differs from what the scan recorded"
    return None


def replace_one(e: dict) -> dict:
    """One connection, sequential whole-file transfers. Returns a result record."""
    rep = e["repair"]
    new, remote, tmp = Path(rep["file"]), e["remote"], e["remote"] + ".new"
    f = connect()
    try:
        cur = rsize(f, remote)
        if cur is None:
            return {"status": "skipped", "why": "file not found on console"}
        if cur == rep["bytes"]:
            verify_remote(f, new, remote)
            return {"status": "done", "note": "already on console; content verified"}
        if cur != e["remote_size"]:
            return {"status": "skipped", "why": f"console file changed since the scan ({cur} bytes)"}
        if rsize(f, tmp) is not None:            # left over from an interrupted attempt
            f.delete(tmp)
        upload(f, new, tmp)
        verify_remote(f, new, tmp)
        try:
            f.rename(remote, remote + ".orig")
        except ftplib.all_errors as ex:
            f.delete(tmp)
            return {"status": "busy", "why": f"could not move the original aside (song in use?): {ex}"}
        f.rename(tmp, remote)
        if rsize(f, remote) != rep["bytes"]:
            f.rename(remote, tmp)
            f.rename(remote + ".orig", remote)
            f.delete(tmp)
            return {"status": "failed", "why": "size mismatch after swap; original restored"}
        f.delete(remote + ".orig")
        return {"status": "done"}
    finally:
        try:
            f.quit()
        except ftplib.all_errors:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["A", "B", "C"])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.group and not a.only:
        raise SystemExit("say which songs: --group A|B|C or --only FOLDER ...")

    songs = json.loads(RESULTS.read_text(encoding="utf-8"))["songs"]
    todo = []
    for key, e in sorted(songs.items()):
        g = group_of(e)
        if g is None:
            continue
        if a.only and e["folder"] not in a.only:
            continue
        if a.group and not a.only and g != a.group:
            continue
        todo.append((key, g, e))
    ups = load_uploads()
    pending = [(k, g, e) for k, g, e in todo if ups.get(k, {}).get("status") != "done"]
    total = sum((e.get("repair") or {}).get("bytes", 0) for _, _, e in pending)
    log(f"{len(todo)} selected, {len(todo) - len(pending)} already done, {len(pending)} to upload "
        f"({total / 1e9:.2f} GB)")
    if a.dry_run:
        for k, g, e in pending:
            print(f"  [{g}] {e['folder']}  {e.get('title')} - {e.get('artist')}  ->  {check_local(e) or 'ready'}")
        return
    if a.limit:
        pending = pending[:a.limit]

    counts = {}
    lock = bs.consolelock
    # Hold the "stay off the FTP link" flag for the whole batch: toggling it per file left gaps in
    # which a reader started a transfer, and the console then reset the next upload mid-file.
    # The flag is this run's own (refreshed while held, removed at the end, also on Ctrl+C), and the
    # run stops when the readers do not pause in time.
    try:
        with lock.pause_readers(quiet_seconds=10, give_up_after=300):
            upload_all(pending, counts)
    except lock.ConsoleBusy as ex:           # only the pause itself: per-file waits are handled below
        raise SystemExit(f"console readers did not pause ({ex}); nothing uploaded")
    log("UPLOAD SUMMARY", json.dumps(counts))


def upload_all(pending, counts):
    lock = bs.consolelock
    for i, (key, g, e) in enumerate(pending, 1):
        why = check_local(e)
        if why:
            res = {"status": "skipped", "why": why}
        else:
            res = {"status": "failed", "why": "not attempted"}
            try:
                with lock.install_lock():        # one file per turn, so song installs can interleave
                    for attempt in range(1, TRIES + 1):
                        try:
                            res = replace_one(e)
                            break
                        except (*ftplib.all_errors, RuntimeError) as ex:
                            res = {"status": "failed", "why": f"{type(ex).__name__}: {ex}"[:200]}
                            log(f"   attempt {attempt} failed: {res['why']}")
                            time.sleep(RETRY_WAIT)   # never retry at once: the server serves one transfer
            except lock.ConsoleBusy:
                res = {"status": "failed", "why": "console link busy for too long"}
            time.sleep(12)   # yield: a waiting song install polls every 5 s and must get a turn
        res.update(when=time.strftime("%Y-%m-%d %H:%M:%S"), folder=e["folder"], group=g, remote=e["remote"],
                   new_bytes=(e.get("repair") or {}).get("bytes"),
                   new_sha256=(e.get("repair") or {}).get("sha256"), original_backup=e.get("kept"),
                   original_sha256=e.get("sha256"), original_bytes=e.get("remote_size"))
        ups = load_uploads()
        ups[key] = res
        save_uploads(ups)
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        log(f"{i}/{len(pending)} [{g}] {e['folder']}: {res['status']}"
            + (f" ({res.get('why')})" if res.get("why") else ""))


if __name__ == "__main__":
    main()
