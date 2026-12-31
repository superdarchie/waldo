"""Back up the vanilla Rock Band 3 game files on the PS3, then install / roll back
Rock Band 3 Deluxe by placing the files from the official PKG over FTP.

The PKG is never executed; we extract it on the PC and upload exactly the files
it contains, to the same paths the PS3 package installer would write.

  python -I scripts/ps3_rb3dx.py status
  python -I scripts/ps3_rb3dx.py backup
  python -I scripts/ps3_rb3dx.py stage   --pkg tools/rb3dx_dl/<file>.pkg
  python -I scripts/ps3_rb3dx.py install
  python -I scripts/ps3_rb3dx.py rollback
"""
from __future__ import annotations

import argparse
import ftplib
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

GAME = "/dev_hdd0/game/BLUS30463"
SAVE_GLOB_ROOT = "/dev_hdd0/home"
ROOT = Path(__file__).resolve().parent.parent
if os.path.exists("R:/scripts"):          # short drive mapping avoids MAX_PATH problems
    ROOT = Path("R:/")
if os.environ.get("RB3F_TEST_ROOT"):                 # tests only: a private root
    ROOT = Path(os.environ["RB3F_TEST_ROOT"])
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
CODE = Path(__file__).resolve().parent.parent       # this script's own checkout (its rb3f package)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from rb3f import config as _rcfg  # noqa: E402
from rb3f import consolelock  # noqa: E402  (every FTP use takes the shared console lock)

HOST = _rcfg.load_config()["ps3"]["ip"]              # console address from config.yaml
BACKUP = ROOT / "ps3" / "backup_pre_rb3dx"
STAGE = ROOT / "tools" / "rb3dx_stage"
MANIFEST = BACKUP / "manifest.json"

# every file the Deluxe PKG contains, relative to the game folder
DX_FILES = [
    "ICON0.PNG", "ICON1.PAM", "PARAM.SFO", "PIC1.PNG", "PS3LOGO.DAT",
    "USRDIR/band_s.self", "USRDIR/EBOOT.BIN",
    "USRDIR/gen/patch_ps3.hdr", "USRDIR/gen/patch_ps3_0.ark",
]
# vanilla files worth keeping even though the PKG does not replace them
EXTRA_BACKUP = ["PS3UPDFW01.00", "PS3UPDFW01.05"]


def connect() -> ftplib.FTP:
    f = ftplib.FTP()
    f.connect(HOST, 21, timeout=60)
    f.login("anonymous", "")
    f.set_pasv(True)
    f.sendcmd("TYPE I")
    return f


def rsize(f: ftplib.FTP, path: str):
    try:
        return f.size(path)
    except ftplib.all_errors:
        return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def running_title() -> str:
    """What webMAN says is running right now (title id text), '' if unknown."""
    try:
        html = urllib.request.urlopen(f"http://{HOST}/cpursx.ps3", timeout=20).read().decode("latin-1", "replace")
    except Exception as e:  # noqa: BLE001
        return f"(webMAN unreachable: {e})"
    text = re.sub(r"(?s)<script.*?</script>|<style.*?</style>|<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"\[ Exit \]\s*(.*?)\s*CPU:", text)
    free = re.search(r"HDD:\s*([\d.,]+ [GM]B) free", text)
    return f"{m.group(1) if m else '?'} | HDD free: {free.group(1) if free else '?'}"


def download(f: ftplib.FTP, remote: str, local: Path, size: int):
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.exists() and local.stat().st_size == size:
        return "kept"
    tmp = local.with_name(local.name + ".part")
    with open(tmp, "wb") as fh:
        f.retrbinary(f"RETR {remote}", fh.write, blocksize=1 << 16)
    if tmp.stat().st_size != size:
        raise RuntimeError(f"size mismatch downloading {remote}")
    tmp.replace(local)
    return "downloaded"


def list_dir(f: ftplib.FTP, path: str):
    lines: list[str] = []
    f.cwd(path)
    f.retrlines("LIST", lines.append)
    out = []
    for ln in lines:
        p = ln.split(None, 8)
        if len(p) == 9 and p[8] not in (".", ".."):
            out.append((p[0].startswith("d"), int(p[4]), p[8]))
    return out


def cmd_status(_a):
    print("running:", running_title())
    f = connect()
    for rel in DX_FILES + EXTRA_BACKUP:
        print(f"  {rel:32} remote={rsize(f, f'{GAME}/{rel}')}")
    f.quit()
    if MANIFEST.exists():
        m = json.loads(MANIFEST.read_text())
        print("backup manifest:", len(m["files"]), "files,", m.get("created"))


def cmd_backup(_a):
    f = connect()
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "game": GAME, "files": {}, "absent": [],
                "savedata": {}}
    for rel in DX_FILES + EXTRA_BACKUP:
        size = rsize(f, f"{GAME}/{rel}")
        if size is None:
            manifest["absent"].append(rel)
            print(f"  absent on PS3 (nothing to back up): {rel}")
            continue
        local = BACKUP / "BLUS30463" / rel
        how = download(f, f"{GAME}/{rel}", local, size)
        manifest["files"][rel] = {"size": size, "sha256": sha256(local)}
        print(f"  {how:10} {rel} ({size} bytes)")
    # save data for every user that has an RB3 save
    for is_dir, _s, user in list_dir(f, SAVE_GLOB_ROOT):
        if not (is_dir and user.isdigit()):
            continue
        try:
            saves = list_dir(f, f"{SAVE_GLOB_ROOT}/{user}/savedata")
        except ftplib.all_errors:
            continue
        for sd, _sz, name in saves:
            if sd and name.startswith("BLUS30463"):
                rdir = f"{SAVE_GLOB_ROOT}/{user}/savedata/{name}"
                for fd, fsize, fname in list_dir(f, rdir):
                    if fd:
                        continue
                    local = BACKUP / "savedata" / user / name / fname
                    download(f, f"{rdir}/{fname}", local, fsize)
                    manifest["savedata"][f"{user}/{name}/{fname}"] = {"size": fsize, "sha256": sha256(local)}
                print(f"  saved savedata {user}/{name}")
    f.quit()
    BACKUP.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"backup complete -> {BACKUP}  ({len(manifest['files'])} game files, "
          f"{len(manifest['savedata'])} save files)")


def cmd_stage(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ps3_pkg import Pkg  # local helper, same folder

    p = Pkg(a.pkg)
    items = {it["name"]: it for it in p.items() if not it["is_dir"]}
    unexpected = sorted(set(items) - set(DX_FILES))
    missing = sorted(set(DX_FILES) - set(items))
    if unexpected or missing:
        raise SystemExit(f"PKG contents differ from the expected list. unexpected={unexpected} missing={missing}")
    out = STAGE / "BLUS30463"
    p.extract(out)
    info = {"content_id": p.content_id, "pkg": str(a.pkg), "files": {}}
    for rel, it in items.items():
        lp = out / rel
        if lp.stat().st_size != it["size"]:
            raise SystemExit(f"extract size mismatch for {rel}")
        info["files"][rel] = {"size": it["size"], "sha256": sha256(lp)}
    # sanity: file signatures
    checks = {"USRDIR/EBOOT.BIN": b"SCE\0", "USRDIR/band_s.self": b"SCE\0", "ICON0.PNG": b"\x89PNG",
              "PIC1.PNG": b"\x89PNG", "PARAM.SFO": b"\0PSF"}
    for rel, magic in checks.items():
        with open(out / rel, "rb") as fh:
            got = fh.read(len(magic))
        if got != magic:
            raise SystemExit(f"{rel}: unexpected file signature {got!r}")
    (STAGE / "stage.json").write_text(json.dumps(info, indent=1))
    print("staged OK:", json.dumps({k: v["size"] for k, v in info["files"].items()}, indent=1))


def upload(f: ftplib.FTP, local: Path, remote: str):
    size = local.stat().st_size
    t0 = time.time()
    sent = [0, 0.0]

    def cb(block):
        sent[0] += len(block)
        if time.time() - sent[1] > 20:
            sent[1] = time.time()
            print(f"    {remote.rsplit('/', 1)[-1]}: {sent[0] / 1e6:.0f}/{size / 1e6:.0f} MB "
                  f"({sent[0] / max(time.time() - t0, 1e-3) / 1e6:.2f} MB/s)", flush=True)

    with open(local, "rb") as fh:
        f.storbinary(f"STOR {remote}", fh, blocksize=1 << 16, callback=cb)
    got = rsize(f, remote)
    if got != size:
        raise RuntimeError(f"upload size mismatch for {remote}: local {size}, remote {got}")


def verify_remote(f: ftplib.FTP, local: Path, remote: str) -> str:
    """Read the whole remote file back (one normal RETR - the webMAN FTP server does not
    cope with aborted transfers) and compare its SHA-256 with the local file."""
    h = hashlib.sha256()
    n = [0, time.time()]

    def cb(block):
        h.update(block)
        n[0] += len(block)
        if time.time() - n[1] > 20:
            n[1] = time.time()
            print(f"    verifying {remote.rsplit('/', 1)[-1]}: {n[0] / 1e6:.0f} MB read back", flush=True)

    f.retrbinary(f"RETR {remote}", cb, blocksize=1 << 16)
    if h.hexdigest() != sha256(local):
        raise RuntimeError(f"content mismatch after upload: {remote}")
    return h.hexdigest()


def cmd_install(a):
    if not MANIFEST.exists():
        raise SystemExit("no backup manifest - run `backup` first")
    stage_info = json.loads((STAGE / "stage.json").read_text())
    title = running_title()
    print("running:", title)
    if "BLUS30463" in title and not a.force:
        raise SystemExit("Rock Band 3 appears to be running - quit to the XMB first")
    man = json.loads(MANIFEST.read_text())
    f = connect()
    # 0. verify the backup really matches what is on the console right now
    for rel, meta in man["files"].items():
        if rel in EXTRA_BACKUP:
            continue
        cur = rsize(f, f"{GAME}/{rel}")
        staged = stage_info["files"].get(rel, {}).get("size")
        if cur != meta["size"] and cur != staged:
            raise SystemExit(f"{rel}: console has {cur} bytes, backup has {meta['size']} - re-run backup")
    # 1. upload everything under temporary names
    order = sorted(DX_FILES, key=lambda r: (STAGE / "BLUS30463" / r).stat().st_size)
    for rel in order:
        local = STAGE / "BLUS30463" / rel
        remote_tmp = f"{GAME}/{rel}.dxnew"
        if rsize(f, remote_tmp) == local.stat().st_size and a.resume:
            print(f"  already uploaded {rel}")
        else:
            print(f"  uploading {rel} ({local.stat().st_size / 1e6:.1f} MB)", flush=True)
            try:
                upload(f, local, remote_tmp)
            except ftplib.all_errors + (OSError,) as e:
                print("   upload error, reconnecting once:", e)
                f = connect()
                upload(f, local, remote_tmp)
        try:
            verify_remote(f, local, remote_tmp)
        except ftplib.all_errors + (OSError,) as e:
            print("   verify error, reconnecting once:", e)
            f = connect()
            verify_remote(f, local, remote_tmp)
        print("    verified: read-back SHA-256 matches")
    # 2. swap: old -> .vanilla.bak, new -> final name
    swapped = []
    try:
        for rel in order:
            final = f"{GAME}/{rel}"
            if rsize(f, final) is not None:
                f.rename(final, final + ".vanilla.bak")
            f.rename(final + ".dxnew", final)
            swapped.append(rel)
    except ftplib.all_errors as e:
        print("swap failed, rolling the swap back:", e)
        for rel in swapped:
            final = f"{GAME}/{rel}"
            f.rename(final, final + ".dxnew")
            if rsize(f, final + ".vanilla.bak") is not None:
                f.rename(final + ".vanilla.bak", final)
        raise SystemExit("install aborted; console left as it was (uploaded *.dxnew files remain)")
    # 3. final verification, then drop the on-console .bak copies (PC backup remains)
    for rel in order:
        want = stage_info["files"][rel]["size"]
        got = rsize(f, f"{GAME}/{rel}")
        if got != want:
            raise SystemExit(f"post-install size mismatch for {rel}: {got} != {want}  (run rollback)")
    for rel in order:
        bak = f"{GAME}/{rel}.vanilla.bak"
        if rsize(f, bak) is not None:
            f.delete(bak)
    f.quit()
    (BACKUP / "installed.json").write_text(json.dumps(
        {"installed": time.strftime("%Y-%m-%d %H:%M:%S"), "content_id": stage_info["content_id"]}, indent=1))
    print("RB3 Deluxe files are in place:", stage_info["content_id"])


def cmd_rollback(_a):
    man = json.loads(MANIFEST.read_text())
    f = connect()
    for rel, meta in man["files"].items():
        local = BACKUP / "BLUS30463" / rel
        if sha256(local) != meta["sha256"]:
            raise SystemExit(f"backup file damaged: {rel}")
        upload(f, local, f"{GAME}/{rel}.restore")
        final = f"{GAME}/{rel}"
        if rsize(f, final) is not None:
            f.delete(final)
        f.rename(final + ".restore", final)
        print("  restored", rel)
    for rel in man["absent"]:
        if rsize(f, f"{GAME}/{rel}") is not None:
            f.delete(f"{GAME}/{rel}")
            print("  removed", rel)
    f.quit()
    print("rolled back to the backed-up vanilla files")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("backup")
    s = sub.add_parser("stage")
    s.add_argument("--pkg", required=True)
    i = sub.add_parser("install")
    i.add_argument("--force", action="store_true")
    i.add_argument("--resume", action="store_true")
    sub.add_parser("rollback")
    a = ap.parse_args()
    fn = {"status": cmd_status, "backup": cmd_backup, "stage": cmd_stage, "install": cmd_install,
          "rollback": cmd_rollback}[a.cmd]
    if a.cmd == "stage":                  # local only
        return fn(a)
    try:
        with consolelock.console_link():  # waits for other console jobs, pauses the scanners
            fn(a)
    except consolelock.ConsoleBusy as e:
        raise SystemExit(f"console link busy: {e}; nothing was done")


if __name__ == "__main__":
    main()
