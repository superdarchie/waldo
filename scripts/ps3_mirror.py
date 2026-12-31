"""Mirror a directory tree from the PS3 (webMAN/multiMAN FTP) to this PC.

Read-only on the PS3 side. Resumable: files that already exist locally with the
same size are skipped. Writes an inventory JSON of everything it saw.

Usage:
  python -I scripts/ps3_mirror.py --remote /dev_hdd0/game/BLUS30463/USRDIR \
      --local corpus/ps3_raw/USRDIR --exclude "*.mogg" --inventory corpus/ps3_inventory.json
"""
from __future__ import annotations

import argparse
import fnmatch
import ftplib
import json
import sys
import time
from pathlib import Path, PurePosixPath

CODE = Path(__file__).resolve().parent.parent          # this script's own checkout (its rb3f package)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from rb3f import config as rcfg  # noqa: E402
from rb3f import consolelock  # noqa: E402  (holds the shared console lock while it reads)


def connect(host: str, port: int, timeout: float = 30.0) -> ftplib.FTP:
    ftp = ftplib.FTP()
    ftp.connect(host, port, timeout=timeout)
    ftp.login("anonymous", "")
    ftp.set_pasv(True)
    return ftp


def parse_list_line(line: str):
    """Parse a unix-style LIST line -> (is_dir, size, name) or None."""
    parts = line.split(None, 8)
    if len(parts) < 9:
        return None
    perms, size, name = parts[0], parts[4], parts[8]
    if name in (".", ".."):
        return None
    try:
        size_i = int(size)
    except ValueError:
        size_i = -1
    return perms.startswith("d"), size_i, name


class Mirror:
    def __init__(self, host, port, excludes, includes, max_depth, dry_run):
        self.host, self.port = host, port
        self.excludes = excludes
        self.includes = includes
        self.max_depth = max_depth
        self.dry_run = dry_run
        self.ftp = None
        # The install lock while reading; given up between files whenever another console job
        # raises a pause flag or waits for the lock (rb3f/consolelock.py).
        self.session = consolelock.ReaderSession(on_release=self.close)
        self.inventory = []
        self.n_dl = self.n_skip = self.n_excl = self.bytes_dl = 0
        self.errors = []

    def close(self):
        if self.ftp is not None:
            try:
                self.ftp.quit()
            except Exception:
                try:
                    self.ftp.close()
                except Exception:
                    pass
            self.ftp = None

    def conn(self) -> ftplib.FTP:
        self.session.ensure()
        if self.ftp is None:
            self.ftp = connect(self.host, self.port)
        return self.ftp

    def _retry(self, fn, what):
        last = None
        for attempt in range(4):
            try:
                return fn()
            except (ftplib.error_temp, ftplib.error_proto, OSError, EOFError) as e:
                last = e
                time.sleep(1.5 * (attempt + 1))
                try:
                    self.ftp.close()
                except Exception:
                    pass
                self.ftp = None          # reconnected by the next conn()
        self.errors.append(f"{what}: {last!r}")
        return None

    def listdir(self, remote: str):
        def run():
            lines = []
            ftp = self.conn()
            ftp.cwd(remote)
            ftp.retrlines("LIST", lines.append)
            return lines

        lines = self._retry(run, f"LIST {remote}") or []
        out = []
        for ln in lines:
            p = parse_list_line(ln)
            if p:
                out.append(p)
        return out

    def fetch(self, remote: str, local: Path, size: int):
        if local.exists() and local.stat().st_size == size:
            self.n_skip += 1
            return
        if self.dry_run:
            self.n_dl += 1
            self.bytes_dl += max(size, 0)
            return
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".part")

        def run():
            ftp = self.conn()
            with open(tmp, "wb") as f:
                ftp.retrbinary(f"RETR {remote}", f.write, blocksize=1 << 16)
            return True

        ok = self._retry(run, f"RETR {remote}")
        if ok and tmp.exists():
            got = tmp.stat().st_size
            if size >= 0 and got != size:
                self.errors.append(f"SIZE MISMATCH {remote}: expected {size}, got {got}")
                tmp.unlink(missing_ok=True)
                return
            tmp.replace(local)
            self.n_dl += 1
            self.bytes_dl += got

    def wanted(self, name: str) -> bool:
        if any(fnmatch.fnmatch(name.lower(), pat.lower()) for pat in self.excludes):
            return False
        if self.includes:
            return any(fnmatch.fnmatch(name.lower(), pat.lower()) for pat in self.includes)
        return True

    def walk(self, remote: str, local: Path, depth: int = 0):
        entries = self.listdir(remote)
        for is_dir, size, name in entries:
            rpath = str(PurePosixPath(remote) / name)
            if is_dir:
                self.inventory.append({"path": rpath, "dir": True})
                if self.max_depth is None or depth < self.max_depth:
                    self.walk(rpath, local / name, depth + 1)
            else:
                self.inventory.append({"path": rpath, "size": size})
                if self.wanted(name):
                    self.fetch(rpath, local / name, size)
                else:
                    self.n_excl += 1
        if depth <= 1:
            print(f"[{time.strftime('%H:%M:%S')}] {remote}  dl={self.n_dl} skip={self.n_skip} "
                  f"excluded={self.n_excl} MB={self.bytes_dl / 1e6:.1f} errors={len(self.errors)}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=rcfg.load_config()["ps3"]["ip"], help="console address (default: config.yaml)")
    ap.add_argument("--port", type=int, default=21)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--exclude", action="append", default=[], help="glob on file name; repeatable")
    ap.add_argument("--include", action="append", default=[], help="glob on file name; repeatable")
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--inventory", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    m = Mirror(a.host, a.port, a.exclude, a.include, a.max_depth, a.dry_run)
    t0 = time.time()
    try:
        m.walk(a.remote, Path(a.local))
    except consolelock.ConsoleBusy as e:
        m.errors.append(f"console link busy: {e}")
    finally:
        m.session.release()             # closes FTP and gives the lock back
    if a.inventory:
        Path(a.inventory).parent.mkdir(parents=True, exist_ok=True)
        Path(a.inventory).write_text(json.dumps(m.inventory, indent=1), encoding="utf-8")
    total = sum(e.get("size", 0) for e in m.inventory if not e.get("dir"))
    print(f"DONE in {time.time() - t0:.0f}s: downloaded={m.n_dl} skipped={m.n_skip} "
          f"excluded={m.n_excl} bytes={m.bytes_dl} remote_total_bytes={total} errors={len(m.errors)}")
    for e in m.errors[:40]:
        print("ERROR", e)
    sys.exit(1 if m.errors else 0)


if __name__ == "__main__":
    main()
