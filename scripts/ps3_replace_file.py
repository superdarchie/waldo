"""Replace one file on the PS3 safely: upload under a temporary name, verify by
read-back SHA-256, then swap it in. The original must already be backed up locally.

  python -I scripts/ps3_replace_file.py --local new.mogg --remote /dev_hdd0/.../x.mogg --backup original.mogg
"""
from __future__ import annotations

import argparse
import ftplib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ps3_rb3dx import connect, consolelock, rsize, sha256, upload, verify_remote  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--backup", required=True, help="local copy of the file currently on the console")
    a = ap.parse_args()
    try:
        with consolelock.console_link():      # the shared console lock + pause flag
            replace(a)
    except consolelock.ConsoleBusy as e:
        raise SystemExit(f"console link busy: {e}; nothing replaced")


def replace(a):
    local, backup = Path(a.local), Path(a.backup)
    f = connect()
    cur = rsize(f, a.remote)
    if cur is None:
        raise SystemExit(f"remote file not found: {a.remote}")
    if cur == local.stat().st_size:
        print("remote already has the new file's size; verifying content")
        verify_remote(f, local, a.remote)
        print("already installed and verified")
        return
    if cur != backup.stat().st_size:
        raise SystemExit(f"backup size {backup.stat().st_size} != file on console {cur}; refusing to replace")
    tmp = a.remote + ".new"
    print(f"uploading {local.name} ({local.stat().st_size / 1e6:.1f} MB)", flush=True)
    upload(f, local, tmp)
    verify_remote(f, local, tmp)
    print("verified: read-back SHA-256 matches", flush=True)
    try:
        f.rename(a.remote, a.remote + ".orig")
    except ftplib.all_errors as e:
        f.delete(tmp)
        raise SystemExit(f"could not move the original aside (is the song playing?): {e}")
    f.rename(tmp, a.remote)
    if rsize(f, a.remote) != local.stat().st_size:
        f.rename(a.remote, tmp)
        f.rename(a.remote + ".orig", a.remote)
        raise SystemExit("post-swap size mismatch; original restored")
    f.delete(a.remote + ".orig")
    f.quit()
    rec = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "remote": a.remote, "new_sha256": sha256(local),
           "new_bytes": local.stat().st_size, "original_backup": str(backup), "original_sha256": sha256(backup),
           "original_bytes": backup.stat().st_size}
    log = local.parent / "replaced.json"
    log.write_text(json.dumps(rec, indent=1))
    print("replaced on console:", a.remote)


if __name__ == "__main__":
    main()
