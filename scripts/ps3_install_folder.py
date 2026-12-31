"""Install a built song on the PS3 by copying its folder over FTP (no package installer).

A song PKG only contains plain files under USRDIR/<FOLDER>/songs/...; placing those files
there by FTP gives the same result as installing the PKG, works whatever the console is
showing (XMB, multiMAN, ...), and never touches the game's own ICON0/PARAM.SFO.
Rock Band 3 must not be running, and picks the song up the next time it starts.

  python -I scripts/ps3_install_folder.py --pkg songs/<slug>/dist/<slug>.pkg [--reinstall]
"""
from __future__ import annotations

import argparse
import ftplib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ps3_pkg import Pkg  # noqa: E402
from ps3_rb3dx import GAME, connect, consolelock, rsize, running_title, sha256, upload, verify_remote  # noqa: E402


def mkdirs(f: ftplib.FTP, path: str) -> None:
    cur = ""
    for part in PurePosixPath(path).parts:
        cur = part if part == "/" else (cur.rstrip("/") + "/" + part)
        if cur == "/":
            continue
        try:
            f.mkd(cur)
        except ftplib.all_errors:
            pass  # exists


def copy_folder(a, items, folder, tmp, held=None, f=None):
    """Upload the song's files one whole file at a time. `held` (the console lock): checked before
    every file, so a lost lock stops the install between files, never in the middle of one."""
    f = f or connect()
    try:
        remote_root = f"{GAME}/USRDIR/{folder}"
        exists = rsize(f, f"{remote_root}/songs/songs.dta") is not None
        if exists and not a.reinstall:
            raise SystemExit(f"{remote_root} is already installed (use --reinstall to overwrite)")
        done = []
        for it in sorted(items, key=lambda x: x["size"]):
            if held is not None:
                try:
                    held.check()
                except consolelock.ConsoleBusy as e:
                    raise SystemExit(f"stopped after {len(done)} of {len(items)} files: {e}")
            local = tmp / it["name"]
            remote = f"{GAME}/{it['name']}"
            mkdirs(f, str(PurePosixPath(remote).parent))
            part = remote + ".part"
            upload(f, local, part)
            verify_remote(f, local, part)
            if rsize(f, remote) is not None:
                f.delete(remote)
            f.rename(part, remote)
            done.append({"remote": remote, "bytes": it["size"], "sha256": sha256(local)})
            print(f"  installed {it['name']} ({it['size']} bytes, verified)", flush=True)
        return done, exists
    finally:
        try:
            f.quit()
        except Exception:  # noqa: BLE001 - a broken connection: just drop it
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--reinstall", action="store_true", help="overwrite an already installed folder")
    ap.add_argument("--allow-running", action="store_true",
                    help="replace files while Rock Band 3 is running (only safe when that song is not being "
                         "played; the song list keeps its cached details until the game rescans)")
    a = ap.parse_args()

    title = running_title()
    print("console is running:", title)
    if "BLUS30463" in title:
        if not a.allow_running:
            raise SystemExit("Rock Band 3 is running - quit it first (or pass --allow-running)")
        print("WARNING: Rock Band 3 is running; replacing the song's files in place")

    pkg = Pkg(a.pkg)
    items = [it for it in pkg.items() if not it["is_dir"] and it["name"].startswith("USRDIR/")]
    folders = {it["name"].split("/")[1] for it in items}
    if len(folders) != 1:
        raise SystemExit(f"expected exactly one song folder in the pkg, found {sorted(folders)}")
    folder = folders.pop()
    tmp = Path(tempfile.mkdtemp(prefix="pkgx_"))
    try:
        pkg.extract(tmp, only=lambda n: n.startswith("USRDIR/"))
        # The shared console lock + pause flag; run by batch_songs.py (which holds them) this uses
        # the parent's lock (RB3F_CONSOLE_LOCK).
        try:
            with consolelock.console_link() as held:
                done, exists = copy_folder(a, items, folder, tmp, held)
        except consolelock.ConsoleBusy as e:
            raise SystemExit(f"console link busy: {e}; nothing installed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "folder": folder, "content_id": pkg.content_id,
           "files": done, "reinstall": bool(exists)}
    out = Path(a.pkg).with_name("installed.json")
    out.write_text(json.dumps(rec, indent=1))
    print(f"song folder {folder} is on the console ({len(done)} files)")


if __name__ == "__main__":
    main()
