"""PS3 side of the factory: `rb3f deploy <slug>`, `rb3f library`, and `allocate_song_id()`.

Console = webMAN MOD on the PS3: anonymous FTP on :21 and HTTP on :80.
The webMAN FTP server does not survive aborted transfers, so every transfer here is a whole
file (STOR of the whole pkg, RETR of whole files for read-back) and nothing is ever cancelled
mid-stream.  Patterns follow scripts/ps3_rb3dx.py / scripts/ps3_mirror.py, which are known to
work on this console.

deploy:
  1. read songs/<slug>/dist/build.json (written by `rb3f build`) -> pkg, sha256, USRDIR folder
  2. GET http://<ip>/cpursx.ps3 -> refuse unless the console is on the XMB (no game running)
  3. STOR the pkg to /dev_hdd0/packages/<file>.part, check SIZE, RETR it back and compare the
     full SHA-256, then RNFR/RNTO to /dev_hdd0/packages/<file>
  4. GET http://<ip>/install.ps3/dev_hdd0/packages/<file>   (webMAN installs and deletes it)
  5. poll /dev_hdd0/game/BLUS30463/USRDIR/<FOLDER>/songs/songs.dta until it appears, then check
     it byte-for-byte and every other file's size against the pkg
  6. add/replace the song in corpus/library.json (+ library.csv)

library: walk /dev_hdd0/game/BLUS30463/USRDIR/*/songs/songs.dta, parse every entry, and write
corpus/library.json + corpus/library.csv (existing extra keys such as `mid`/`decrypt` kept).

`deploy` and `library` take the shared console lock and pause flag first (rb3f/consolelock.py,
the same ones scripts/batch_songs.py and the PS3 scripts use; `--wait` seconds, default 1800).
`rb3f deploy` then checks a private copy of the package (rb3f/installcheck.py: validation,
unchanged package, end-of-song check) and installs exactly that copy. `rb3f vocals-ab` installs
(rb3f/vocals/ab.py: `deploy`, or `deploy_rb3_folder` while RB3 Deluxe is open) do the same.

Testing without the console: `--fake DIR` runs the same code against a local directory that
plays the console (DIR/dev_hdd0/...; install.ps3 is simulated by extracting the pkg with
scripts/ps3_pkg.py).  `--dry-run` never connects (deploy) / never writes (library).
"""
from __future__ import annotations

import csv
import ftplib
import hashlib
import io
import json
import re
import secrets
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from . import config, dta

GAME_ID = "BLUS30463"


def log(msg: str) -> None:
    print(f"[ps3] {msg}", flush=True)


class DeployError(RuntimeError):
    pass


# =========================================================================== song ids
def _song_id_range() -> tuple[int, int]:
    r = config.load_config()["song_id"]
    return int(r["min"]), int(r["max"])


def used_song_ids(exclude_slug: str | None = None) -> set[int]:
    used: set[int] = set()
    lib = config.CORPUS / "library.json"
    if lib.exists():
        for row in config.load_json(lib, default=[]):
            sid = row.get("song_id")
            if isinstance(sid, int) or (isinstance(sid, str) and sid.isdigit()):
                used.add(int(sid))
    if config.SONGS.exists():
        for sj in config.SONGS.glob("*/song.json"):
            if exclude_slug and sj.parent.name == exclude_slug:
                continue
            try:
                sid = json.loads(sj.read_text(encoding="utf-8")).get("song_id")
            except (OSError, ValueError):
                continue
            if isinstance(sid, int) or (isinstance(sid, str) and str(sid).isdigit()):
                used.add(int(sid))
    return used


def allocate_song_id(exclude_slug: str | None = None) -> int:
    """Next free numeric song id in the configured range (default 1950000000-1999999999) that
    is in neither corpus/library.json nor any songs/*/song.json."""
    lo, hi = _song_id_range()
    used = {u for u in used_song_ids(exclude_slug) if lo <= u <= hi}
    cand = (max(used) + 1) if used else lo
    if cand <= hi:
        return cand
    for c in range(lo, hi + 1):          # range exhausted at the top: reuse a gap
        if c not in used:
            return c
    raise DeployError("song id range exhausted")


# =========================================================================== console access
def parse_list_line(line: str):
    parts = line.split(None, 8)
    if len(parts) < 9 or parts[8] in (".", ".."):
        return None
    try:
        size = int(parts[4])
    except ValueError:
        size = -1
    return parts[0].startswith("d"), size, parts[8]


class FtpConsole:
    """Real console: webMAN FTP + HTTP. Whole-file transfers only."""

    def __init__(self, ip: str, port: int = 21, timeout: float = 60.0):
        self.ip, self.port, self.timeout = ip, port, timeout
        self.ftp: ftplib.FTP | None = None

    # -- connection
    def _connect(self) -> ftplib.FTP:
        f = ftplib.FTP()
        f.connect(self.ip, self.port, timeout=self.timeout)
        f.login("anonymous", "")
        f.set_pasv(True)
        f.sendcmd("TYPE I")
        return f

    @property
    def f(self) -> ftplib.FTP:
        if self.ftp is None:
            self.ftp = self._connect()
        return self.ftp

    def reconnect(self) -> None:
        try:
            if self.ftp:
                self.ftp.close()
        except Exception:  # noqa: BLE001
            pass
        self.ftp = None

    def close(self) -> None:
        if self.ftp:
            try:
                self.ftp.quit()
            except Exception:  # noqa: BLE001
                pass
            self.ftp = None

    def _retry(self, fn, what: str, tries: int = 3):
        """Retry only idempotent, non-streaming-abort operations (LIST/SIZE/RETR whole)."""
        last = None
        for i in range(tries):
            try:
                return fn()
            except (ftplib.error_temp, ftplib.error_proto, OSError, EOFError) as e:
                last = e
                time.sleep(1.5 * (i + 1))
                self.reconnect()
        raise DeployError(f"{what}: {last!r}")

    # -- file ops
    def size(self, path: str) -> int | None:
        try:
            return self.f.size(path)
        except ftplib.error_perm:
            return None
        except (ftplib.error_temp, OSError, EOFError):
            self.reconnect()
            try:
                return self.f.size(path)
            except ftplib.all_errors:
                return None

    def listdir(self, path: str) -> list[tuple[bool, int, str]]:
        def run():
            lines: list[str] = []
            self.f.cwd(path)
            self.f.retrlines("LIST", lines.append)
            return [p for p in (parse_list_line(ln) for ln in lines) if p]
        try:
            return self._retry(run, f"LIST {path}")
        except DeployError:
            return []

    def exists_dir(self, path: str) -> bool:
        try:
            self.f.cwd(path)
            return True
        except ftplib.error_perm:
            return False

    def mkdir(self, path: str) -> None:
        self.f.mkd(path)

    def read(self, path: str) -> bytes:
        def run():
            buf = io.BytesIO()
            self.f.retrbinary(f"RETR {path}", buf.write, blocksize=1 << 16)
            return buf.getvalue()
        return self._retry(run, f"RETR {path}")

    def sha256(self, path: str, progress: bool = False) -> str:
        def run():
            h = hashlib.sha256()
            n = [0, time.time()]

            def cb(b):
                h.update(b)
                n[0] += len(b)
                if progress and time.time() - n[1] > 15:
                    n[1] = time.time()
                    log(f"  read-back {n[0] / 1e6:.0f} MB")
            self.f.retrbinary(f"RETR {path}", cb, blocksize=1 << 16)
            return h.hexdigest()
        return self._retry(run, f"RETR {path}")

    def upload(self, local: Path, remote: str) -> None:
        size = local.stat().st_size
        t0, sent = time.time(), [0, time.time()]

        def cb(b):
            sent[0] += len(b)
            if time.time() - sent[1] > 15:
                sent[1] = time.time()
                log(f"  upload {sent[0] / 1e6:.0f}/{size / 1e6:.0f} MB "
                    f"({sent[0] / max(time.time() - t0, 1e-3) / 1e6:.2f} MB/s)")
        with open(local, "rb") as fh:          # one whole STOR; never aborted by us
            self.f.storbinary(f"STOR {remote}", fh, blocksize=1 << 16, callback=cb)

    def rename(self, a: str, b: str) -> None:
        self.f.rename(a, b)

    def delete(self, path: str) -> None:
        self.f.delete(path)

    # -- webMAN HTTP
    def http_get(self, path: str, timeout: float = 30.0) -> str:
        url = f"http://{self.ip}{urllib.parse.quote(path)}"
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("latin-1", "replace")


class LocalConsole:
    """A directory that plays the console, for tests and rehearsals.

    <root>/dev_hdd0/... mirrors the PS3 filesystem. `install.ps3` extracts the pkg into
    /dev_hdd0/game/<title id from the content id>/ and deletes it, like webMAN.  The text
    served for cpursx.ps3 is <root>/cpursx.html if present (default: an XMB page)."""

    XMB_PAGE = "<html><body>webMAN MOD [ Exit ] CPU: 50C RSX: 50C HDD: 100.0 GB free</body></html>"

    def __init__(self, root: Path, install_delay_polls: int = 1):
        self.root = Path(root)
        (self.root / "dev_hdd0" / "packages").mkdir(parents=True, exist_ok=True)
        (self.root / "dev_hdd0" / "game" / GAME_ID / "USRDIR").mkdir(parents=True, exist_ok=True)
        self.pending_install: Path | None = None
        self.install_delay_polls = install_delay_polls
        self._polls = 0
        self.http_log: list[str] = []

    def _p(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def size(self, path):
        self._tick()
        p = self._p(path)
        return p.stat().st_size if p.is_file() else None

    def listdir(self, path):
        p = self._p(path)
        if not p.is_dir():
            return []
        return [(c.is_dir(), c.stat().st_size if c.is_file() else 0, c.name) for c in sorted(p.iterdir())]

    def exists_dir(self, path):
        return self._p(path).is_dir()

    def mkdir(self, path):
        self._p(path).mkdir(parents=True)

    def read(self, path):
        return self._p(path).read_bytes()

    def sha256(self, path, progress=False):
        h = hashlib.sha256()
        with open(self._p(path), "rb") as fh:
            for c in iter(lambda: fh.read(1 << 20), b""):
                h.update(c)
        return h.hexdigest()

    def upload(self, local, remote):
        shutil.copyfile(local, self._p(remote))

    def rename(self, a, b):
        self._p(a).replace(self._p(b))

    def delete(self, path):
        self._p(path).unlink()

    def close(self):
        pass

    def http_get(self, path, timeout=30.0):
        self.http_log.append(path)
        if path == "/cpursx.ps3":
            f = self.root / "cpursx.html"
            return f.read_text(encoding="utf-8") if f.exists() else self.XMB_PAGE
        if path.startswith("/install.ps3/"):
            pkg = self._p(path[len("/install.ps3"):])
            if not pkg.is_file():
                return "<html>file not found</html>"
            self.pending_install, self._polls = pkg, 0     # installs "in the background"
            return "<html>Installing package...</html>"
        return "<html></html>"

    def _tick(self):
        if self.pending_install is None:
            return
        self._polls += 1
        if self._polls < self.install_delay_polls:
            return
        P = _pkg_module()
        pkg = P.Pkg(self.pending_install)
        title = pkg.content_id.split("-")[1][:9]
        dest = self.root / "dev_hdd0" / "game" / title
        # like the PS3 installer: items without the overwrite flag (Onyx's ICON0.PNG/PARAM.SFO)
        # never replace an existing file (so RB3 Deluxe's icon/SFO survive a song install)
        for it in pkg.items():
            d = dest / it["name"]
            if it["is_dir"]:
                d.mkdir(parents=True, exist_ok=True)
            elif it["overwrite"] or not d.exists():
                d.parent.mkdir(parents=True, exist_ok=True)
                d.write_bytes(pkg.read_data(it["offset"], it["size"]))
        pkg.f.close()
        self.pending_install.unlink()
        self.pending_install = None


def _pkg_module():
    from .build import load_pkg_module

    return load_pkg_module()


def open_console(args) -> Any:
    """The console (or a --fake directory). Callers hold rb3f.consolelock.console_link() while
    they use a real one; FtpConsole connects on its first operation."""
    if getattr(args, "fake", None):
        return LocalConsole(Path(args.fake))
    cfg = config.load_config()["ps3"]
    return FtpConsole(getattr(args, "ip", None) or cfg["ip"], int(cfg.get("ftp_port", 21)))


# =========================================================================== XMB check
_TITLE_RE = re.compile(r"\b([A-Z]{4}\d{5})\b")


def parse_cpursx(html: str) -> dict:
    """Read the current webMAN status. Only a parsed, empty running_text means XMB."""
    markup = re.sub(r"(?is)<!--.*?-->|<script\b.*?</script>|<style\b.*?</style>", " ", html)
    text = unescape(re.sub(r"<[^>]+>", " ", markup))
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"\[\s*Exit\s*\]\s*(.*?)\s*CPU:", text)
    seg = m.group(1).strip() if m else ""
    tid = _TITLE_RE.search(seg) if seg else None
    # webMAN MOD only emits the Exit action in game. Its home screen marks
    # the memory reading with (XMB). A missing Exit action alone proves nothing.
    home = re.search(r"\bMEM: \d[\d,.' ]* KB \(XMB\) HDD: \d", text)
    has_exit = "/xmb.ps3$exit" in markup.lower()
    if home:
        # Only inspect the status header. A mounted disc can be listed below
        # the readings even when the game isn't running.
        header = text[:home.start()]
        temps = re.search(r"\bCPU: \d+.*?\bRSX: \d+", header)
        conflict = m or has_exit or _TITLE_RE.search(header) or re.search(r"\bpid\s*=", header, re.I)
        parsed = bool(temps and not conflict)
    else:
        # Keep the older empty title slot, but an actual Exit action without
        # a readable game name must never make a console look idle.
        parsed = bool(m and (seg or not has_exit))
    free = re.search(r"HDD:\s*([\d.,]+)\s*([GM]B) free", text)
    free_mb = None
    if free:
        v = float(free.group(1).replace(",", ""))
        free_mb = v * 1024 if free.group(2) == "GB" else v
    return {"parsed": parsed, "running_text": seg,
            "running": tid.group(1) if tid else None, "hdd_free_mb": free_mb}


def check_install_target(con, need_mb: float | None = None, *, allow_rb3: bool = False) -> dict:
    """An approved song-folder transfer can also run with the US game open."""
    try:
        html = con.http_get("/cpursx.ps3", timeout=20)
    except Exception as e:  # noqa: BLE001
        raise DeployError(f"webMAN not reachable at /cpursx.ps3: {e}")
    st = parse_cpursx(html)
    if not st["parsed"]:
        raise DeployError("could not read the running-title line from cpursx.ps3 (unknown webMAN page)")
    if st["running_text"] and not (allow_rb3 and set(_TITLE_RE.findall(st["running_text"])) == {GAME_ID}):
        raise DeployError(f"a game is running ({st['running_text']!r}); quit to the XMB first")
    if need_mb and st["hdd_free_mb"] is not None and st["hdd_free_mb"] < need_mb:
        raise DeployError(f"only {st['hdd_free_mb']:.0f} MB free on the HDD; need ~{need_mb:.0f} MB")
    return st


def check_xmb(con, need_mb: float | None = None) -> dict:
    return check_install_target(con, need_mb)


# =========================================================================== library
TIER_PARTS = (("guitar", "guitar"), ("bass", "bass"), ("drum", "drums"), ("keys", "keys"),
              ("vocals", "vocals"), ("band", "band"))


def rank_to_tier(part: str, rank: int) -> int:
    from .build import TIER_RANKS

    if not rank:
        return 0
    table = TIER_RANKS[{"drum": "drums", "vocal": "vocals"}.get(part, part)]
    return max(i + 1 for i, r in enumerate(table) if rank >= r)


def classify_origin(row: dict) -> str:
    # our songs: deployed by us (slug recorded) or authored under the configured author name.
    # (song_id range alone is not proof: a third-party custom already uses 1962600299.)
    if row.get("slug") or (row.get("author") and row.get("author") == config.load_config().get("author")):
        return "rb3f"
    go = str(row.get("game_origin") or "")
    if go and not go.startswith("ugc"):
        return "harmonix"
    return "custom"


def library_row(entry: dict, folder: str) -> dict:
    row = dta.summarize(entry)
    row["folder"] = folder
    row["tiers"] = {k: rank_to_tier(tp, row["rank"].get(k, 0)) for k, tp in TIER_PARTS}
    row["origin"] = classify_origin(row)
    return row


def rows_from_dta_bytes(raw: bytes, folder: str) -> list[dict]:
    parsed = dta.parse(dta._decode(raw))
    songs = dta.song_entries(parsed)
    meta = {}
    for c in parsed.comments:
        if "=" in c:
            k, _, v = c.partition("=")
            meta[k.strip()] = v.strip()
        elif "Onyx Music Game Toolkit version" in c:
            meta["onyx_version"] = c.rsplit(" ", 1)[-1]
    out = []
    for s in songs:
        s["_comments"] = meta
        out.append(library_row(s, folder))
    return out


def merge_library(old: list[dict], new: list[dict], replace_all: bool) -> list[dict]:
    """Key = (folder, shortname). Extra keys from old rows (mid, decrypt, ...) are kept."""
    idx = {(r.get("folder"), r.get("shortname")): r for r in old}
    out = [] if replace_all else list(old)
    pos = {(r.get("folder"), r.get("shortname")): i for i, r in enumerate(out)}
    for r in new:
        k = (r["folder"], r["shortname"])
        merged = {**idx.get(k, {}), **r}
        if k in pos:
            out[pos[k]] = merged
        else:
            pos[k] = len(out)
            out.append(merged)
    return out


CSV_FIELDS = ["title", "artist", "shortname", "song_id", "G", "B", "D", "K", "vocal_parts",
              "tier_guitar", "tier_bass", "tier_drums", "tier_keys", "tier_vocals", "tier_band",
              "origin", "game_origin", "folder"]


def write_library(rows: list[dict], json_path: Path, csv_path: Path) -> None:
    config.save_json(json_path, rows)
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (str(r.get("artist") or "").lower(), str(r.get("title") or "").lower())):
            rank = r.get("rank") or {}
            tiers = r.get("tiers") or {k: rank_to_tier(tp, rank.get(k, 0)) for k, tp in TIER_PARTS}
            mark = lambda k: "✓" if rank.get(k, 0) else "✗"  # noqa: E731
            w.writerow({"title": r.get("title"), "artist": r.get("artist"), "shortname": r.get("shortname"),
                        "song_id": r.get("song_id"), "G": mark("guitar"), "B": mark("bass"),
                        "D": mark("drum"), "K": mark("keys"), "vocal_parts": r.get("vocal_parts", 0),
                        "tier_guitar": tiers.get("guitar", 0), "tier_bass": tiers.get("bass", 0),
                        "tier_drums": tiers.get("drum", 0), "tier_keys": tiers.get("keys", 0),
                        "tier_vocals": tiers.get("vocals", 0), "tier_band": tiers.get("band", 0),
                        "origin": r.get("origin") or classify_origin(r), "game_origin": r.get("game_origin"),
                        "folder": r.get("folder")})
    tmp.replace(csv_path)


def scan_library(con, usrdir: str, guard=None) -> tuple[list[dict], list[str]]:
    """`guard` (e.g. `Held.check`) runs before each folder: a lost lock stops between files."""
    rows, errors = [], []
    for is_dir, _sz, name in con.listdir(usrdir):
        if not is_dir:
            continue
        if guard:
            guard()
        remote = f"{usrdir}/{name}/songs/songs.dta"
        if con.size(remote) is None:
            continue
        try:
            rows += rows_from_dta_bytes(con.read(remote), name)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{remote}: {e}")
    return rows, errors


def refresh_songbook(con) -> int:
    """Import console metadata only. Background scans must never prune cached songs.

    webMAN may return an empty LIST or a missing SIZE during a connection fault.
    Leave explicit removal of stale entries to a manual full scan.
    """
    usrdir = f"{config.load_config()['ps3']['game_dir']}/USRDIR"
    rows, errors = scan_library(con, usrdir)
    if errors or not rows:
        raise DeployError(f"PS3 scan returned {len(rows)} songs and {len(errors)} read errors")
    path = config.CORPUS / "library.json"
    old = config.load_json(path, default=[])
    merged = merge_library(old, rows, replace_all=False)
    if merged != old:
        write_library(merged, path, path.with_suffix(".csv"))
    log(f"Songbook read {len(rows)} songs from the PS3. Inventory now has {len(merged)} songs.")
    return len(rows)


def _library_paths(args) -> tuple[Path, Path]:
    j = Path(getattr(args, "library_json", None) or (config.CORPUS / "library.json"))
    return j, j.with_suffix(".csv")


def cmd_library(args) -> int:
    jpath, cpath = _library_paths(args)
    usrdir = f"{config.load_config()['ps3']['game_dir']}/USRDIR"
    if args.local:                                  # read-only scan of a local USRDIR mirror
        rows, errors = [], []
        for d in sorted(p for p in Path(args.local).iterdir() if p.is_dir()):
            f = d / "songs" / "songs.dta"
            if f.exists():
                try:
                    rows += rows_from_dta_bytes(f.read_bytes(), d.name)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{f}: {e}")
    else:
        from .consolelock import ConsoleBusy

        try:
            with _console_turn(args) as held:
                con = open_console(args)
                try:
                    rows, errors = scan_library(con, usrdir, guard=held.check if held is not None else None)
                finally:
                    con.close()
        except ConsoleBusy as e:
            log(f"ERROR: {e}; nothing scanned")
            return 1
    old = config.load_json(jpath, default=[]) if jpath.exists() else []
    merged = merge_library(old, rows, replace_all=True)
    old_keys = {(r.get("folder"), r.get("shortname")) for r in old}
    new_keys = {(r["folder"], r["shortname"]) for r in rows}
    log(f"scanned {len(rows)} songs in {len({r['folder'] for r in rows})} folders; "
        f"{len(new_keys - old_keys)} new, {len(old_keys - new_keys)} gone; {len(errors)} errors")
    for e in errors[:20]:
        log("  ERROR " + e)
    if args.dry_run:
        for k in sorted(new_keys - old_keys)[:50]:
            log(f"  + {k[0]} / {k[1]}")
        for k in sorted(old_keys - new_keys)[:50]:
            log(f"  - {k[0]} / {k[1]}")
        log("dry run: library.json / library.csv not written")
        return 0
    write_library(merged, jpath, cpath)
    log(f"wrote {jpath} and {cpath}")
    return 1 if errors else 0


# =========================================================================== deploy
def _record_install(slug, folder, want_dta, lib_path):
    rows = rows_from_dta_bytes(want_dta, folder)
    for r in rows:
        r["deployed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        r["slug"] = slug
    lib = merge_library(config.load_json(lib_path, default=[]), rows, replace_all=False)
    write_library(lib, lib_path, lib_path.with_suffix(".csv"))
    config.mark_stage(slug, "deploy", notes=f"USRDIR/{folder}")
    log(f"library updated: {lib_path}")


def rb3_song_files(info: dict) -> dict:
    """Allow only the five song files from a single Onyx build. Ignore package root files."""
    folder, short = info["folder"], info["shortname"]
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v) for v in (folder, short)):
        raise DeployError("Unexpected RB3 folder or shortname")
    base = f"USRDIR/{folder}/songs"
    expected = {f"{base}/songs.dta", f"{base}/{short}/{short}.mid.edat",
                f"{base}/{short}/{short}.mogg", f"{base}/{short}/gen/{short}.milo_ps3",
                f"{base}/{short}/gen/{short}_keep.png_ps3"}
    files = {name: size for name, size in info["files"].items() if name.startswith("USRDIR/")}
    if set(files) != expected or any(size <= 0 for size in files.values()):
        raise DeployError(f"{folder}: unexpected song files. Use the XMB installer for this layout.")
    return files


def deploy_rb3_folder(info: dict, con, pkg: Path | None = None, guard=None) -> dict:
    """Publish one preflighted new song while RB3 Deluxe is idle. Never run the XMB installer.

    `pkg`: the checked copy to install (rb3f.installcheck.checked_package); default the build's
    own package. `guard` (e.g. `Held.check` of rb3f.consolelock) runs before every console
    operation; when it raises, the install stops there, between whole files, never inside one.
    The song is staged outside the game folder and only renamed into it once every file is
    verified, so a stop leaves nothing in the library."""
    from .build import sha256_file

    settings = config.load_config()["ps3"]
    game = f"/dev_hdd0/game/{GAME_ID}"
    if settings["game_dir"].rstrip("/") != game:
        raise DeployError("Running game and configured PS3 folder differ.")
    slug, folder, short = info["slug"], info["folder"], info["shortname"]
    files = rb3_song_files(info)
    pkg = Path(pkg) if pkg is not None else config.song_dir(slug) / "dist" / f"{slug}.pkg"
    if pkg.name != f"{slug}.pkg" or sha256_file(pkg) != info["sha256"]:
        raise DeployError(f"{slug}: package changed since preflight")
    step = guard or (lambda: None)
    dest = f"{game}/USRDIR/{folder}"
    prefix = f"USRDIR/{folder}/"
    metadata = "songs/songs.dta"
    # Stay on the same filesystem for RNFR/RNTO, outside the library during upload.
    parent = "/dev_hdd0/packages"
    stage = f"{parent}/waldo-{secrets.token_hex(8)}.part"

    def ready():
        step()
        if check_install_target(con, allow_rb3=True)["running"] != GAME_ID:
            raise DeployError("Rock Band 3 closed during the comparison. Retry the install.")
        if con.exists_dir(dest) or con.size(dest) is not None:
            raise DeployError(f"{dest} already exists. Nothing replaced.")

    ready()
    with tempfile.TemporaryDirectory() as tmp:
        p = _pkg_module().Pkg(pkg)
        try:
            entries = [it for it in p.items() if not it["is_dir"] and it["name"] in files]
            if len(entries) != len(files) or {it["name"]: it["size"] for it in entries} != files:
                raise DeployError(f"{slug}: package file list changed")
            for item in entries:
                local = Path(tmp) / item["name"][len(prefix):]
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(p.read_data(item["offset"], item["size"]))
                if local.stat().st_size != item["size"]:
                    raise DeployError(f"{slug}: incomplete song file in package")
        finally:
            p.f.close()
        dta_bytes = (Path(tmp) / metadata).read_bytes()
        rows = rows_from_dta_bytes(dta_bytes, folder)
        if (len(rows) != 1 or rows[0]["shortname"] != short
                or str(rows[0]["song_id"]) != str(info["song_id"])):
            raise DeployError(f"{slug}: package song identity changed")
        step()
        if not con.exists_dir(parent):
            con.mkdir(parent)
        log(f"Staging {slug} outside the game in {stage}")
        for sub in ("", "/songs", f"/songs/{short}", f"/songs/{short}/gen"):
            step()
            con.mkdir(stage + sub)
        for name in sorted(files):
            rel = name[len(prefix):]
            local, remote = Path(tmp) / rel, f"{stage}/{rel}"
            step()
            con.upload(local, remote)
            step()
            if con.size(remote) != files[name] or con.sha256(remote) != sha256_file(local):
                raise DeployError(f"FTP verification failed for {remote}. Song not published.")
        ready()
        con.rename(stage, dest)
    step()
    if (any(con.size(f"{game}/{name}") != size for name, size in files.items())
            or con.read(f"{dest}/{metadata}") != dta_bytes):
        raise DeployError(f"Could not verify {dest} after the FTP rename. Check the console.")
    _record_install(slug, folder, dta_bytes, config.CORPUS / "library.json")
    return {"installed": True, "folder": folder, "song_id": info["song_id"]}


def deploy(slug: str, con=None, dry_run: bool = False, timeout: float = 900.0, poll: float = 5.0,
           library_json: Path | None = None, skip_xmb_check: bool = False, reinstall: bool = False,
           pkg: Path | None = None, expect_sha256: str | None = None, guard=None) -> dict:
    """`pkg` + `expect_sha256`: install exactly this checked copy (rb3f.installcheck.checked_package);
    refused unless both it and build.json still have the checked SHA-256.

    `guard`: called before every console operation (e.g. `Held.check` of rb3f.consolelock); when
    it raises, the install stops there, between whole-file transfers, never in the middle of one."""
    sd = config.song_dir(slug)
    bj = sd / "dist" / "build.json"
    if not bj.exists():
        raise DeployError(f"{bj} not found - run `rb3f build {slug}` first")
    info = config.load_json(bj)
    pkg = Path(pkg) if pkg is not None else sd / "dist" / info["pkg_file"]
    if not pkg.exists():
        raise DeployError(f"{pkg} missing")
    if pkg.name != info["pkg_file"]:
        raise DeployError(f"{pkg.name} is not the package build.json describes")
    from .build import sha256_file

    digest = sha256_file(pkg)
    if digest != info["sha256"]:
        raise DeployError(f"{pkg} does not match build.json (rebuilt?) - re-run build")
    if expect_sha256 is not None and digest != expect_sha256:
        raise DeployError("the package changed since it was checked - run the install again")
    cfg = config.load_config()["ps3"]
    pkg_dir = cfg.get("packages_dir", "/dev_hdd0/packages")
    game_dir = cfg.get("game_dir", f"/dev_hdd0/game/{GAME_ID}")
    folder, short = info["folder"], info["shortname"]
    remote_pkg = f"{pkg_dir}/{pkg.name}"
    remote_tmp = remote_pkg + ".part"
    install_path = f"/{cfg.get('webman_install', 'install.ps3')}{remote_pkg}"
    dta_remote = f"{game_dir}/USRDIR/{folder}/songs/songs.dta"
    lib_path = library_json or (config.CORPUS / "library.json")

    # library-level sanity before touching anything
    lib = config.load_json(lib_path, default=[]) if lib_path.exists() else []
    clash = [r for r in lib if str(r.get("song_id")) == str(info["song_id"]) and r.get("folder") != folder]
    if clash:
        raise DeployError(f"song_id {info['song_id']} already used by {clash[0].get('folder')} "
                          f"({clash[0].get('title')!r})")
    plan = {"pkg": str(pkg), "size": info["pkg_size"], "sha256": info["sha256"], "upload_to": remote_pkg,
            "via": remote_tmp, "install_url": install_path, "expect": dta_remote, "folder": folder,
            "shortname": short, "song_id": info["song_id"], "library": str(lib_path)}
    if dry_run:
        log("dry run - nothing will be sent. Plan:")
        for k, v in plan.items():
            log(f"  {k:10} {v}")
        return plan
    if con is None:
        raise DeployError("no console")
    step = guard or (lambda: None)

    pkg_mod = _pkg_module()
    p = pkg_mod.Pkg(pkg)
    items = {it["name"]: it for it in p.items() if not it["is_dir"]}
    dta_item = items[f"USRDIR/{folder}/songs/songs.dta"]
    want_dta = p.read_data(dta_item["offset"], dta_item["size"])
    p.f.close()

    if not skip_xmb_check:
        st = check_xmb(con, need_mb=info["pkg_size"] * 3 / 1e6 + 50)
        log(f"console on the XMB (HDD free {st['hdd_free_mb']} MB)")
    step()
    if con.size(dta_remote) is not None and not reinstall:
        raise DeployError(f"{dta_remote} already exists (song installed); pass --reinstall to overwrite")
    if not con.exists_dir(pkg_dir):
        con.mkdir(pkg_dir)
    if con.size(remote_pkg) is not None:
        raise DeployError(f"{remote_pkg} already on the console (a previous install pending?) - remove it first")

    # 1. upload under a temporary name, verify size + full read-back hash, then rename
    log(f"uploading {pkg.name} ({info['pkg_size'] / 1e6:.1f} MB) -> {remote_tmp}")
    step()
    con.upload(pkg, remote_tmp)
    step()
    got = con.size(remote_tmp)
    if got != info["pkg_size"]:
        raise DeployError(f"size mismatch after upload: remote {got}, local {info['pkg_size']}")
    step()
    h = con.sha256(remote_tmp, progress=True)
    if h != info["sha256"]:
        raise DeployError(f"read-back SHA-256 mismatch ({h} != {info['sha256']}); {remote_tmp} left on console")
    step()
    con.rename(remote_tmp, remote_pkg)
    log("upload verified (size + full read-back SHA-256)")

    # 2. trigger webMAN install
    step()
    log(f"GET {install_path}")
    try:
        resp = con.http_get(install_path, timeout=120)
        log(f"  webMAN: {re.sub(r'<[^>]+>', ' ', resp).strip()[:120]!r}")
    except Exception as e:  # noqa: BLE001  (install may outlive the HTTP request)
        log(f"  install request did not return cleanly ({e}); polling anyway")

    # 3. poll for the installed songs.dta
    t0 = time.time()
    while True:
        step()
        if con.size(dta_remote) is not None:
            break
        if time.time() - t0 > timeout:
            raise DeployError(f"timed out after {timeout:.0f}s waiting for {dta_remote}")
        time.sleep(poll)
    time.sleep(min(poll, 3))       # let the installer finish writing the remaining files
    deadline = time.time() + timeout
    while True:
        bad = {}
        step()
        for name, it in items.items():
            if not name.startswith("USRDIR/"):
                continue
            rs = con.size(f"{game_dir}/{name}")
            if rs != it["size"]:
                bad[name] = rs
        if not bad:
            break
        if time.time() > deadline:
            raise DeployError(f"installed files incomplete/mismatched: {bad}")
        time.sleep(poll)
    step()
    if con.read(dta_remote) != want_dta:
        raise DeployError("installed songs.dta differs from the one in the pkg")
    log(f"installed: {game_dir}/USRDIR/{folder} ({len([n for n in items if n.startswith('USRDIR/')])} files verified)")
    leftover = con.size(remote_pkg) is not None
    if leftover:
        log(f"note: {remote_pkg} is still on the console (webMAN normally deletes it)")

    # 4. library
    _record_install(slug, folder, want_dta, lib_path)
    return {**plan, "installed": True, "pkg_left_on_console": leftover}


def _console_turn(args):
    """The shared console lock + pause flag (rb3f/consolelock.py) for a real console; a --fake
    directory is not the console and needs neither."""
    import contextlib

    from . import consolelock

    if getattr(args, "fake", None):
        return contextlib.nullcontext()
    wait = float(getattr(args, "wait", 1800))
    if consolelock.install_locked() or consolelock.ftp_paused():
        log(f"another job is using the PS3 link ({consolelock.describe()}); waiting up to {wait:.0f}s for it")
    return consolelock.console_link(wait=wait)


def cmd_deploy(args) -> int:
    """Under the console lock: check a private copy of the package (rb3f/installcheck.py:
    validation, unchanged package, end-of-song check) and install exactly that copy."""
    from .consolelock import ConsoleBusy
    from .installcheck import Refused, checked_package

    try:
        if args.dry_run:
            deploy(args.slug, con=None, dry_run=True, library_json=Path(args.library_json) if args.library_json else None)
            return 0
        with _console_turn(args) as held:
            with checked_package(args.slug) as (copy, sha):
                con = open_console(args)
                try:
                    deploy(args.slug, con=con, dry_run=False, timeout=args.timeout, poll=args.poll,
                           library_json=Path(args.library_json) if args.library_json else None,
                           skip_xmb_check=args.skip_xmb_check, reinstall=args.reinstall, pkg=copy,
                           expect_sha256=sha, guard=held.check if held is not None else None)
                finally:
                    con.close()
    except Refused as e:
        print(f"[ps3] NOT INSTALLED: {'; '.join(e.problems)}", file=sys.stderr)
        return 1
    except (DeployError, ConsoleBusy) as e:
        print(f"[ps3] ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def register(sub) -> None:
    p = sub.add_parser("deploy", help="upload + install a built pkg on the PS3, update library.json")
    p.add_argument("slug")
    p.add_argument("--dry-run", action="store_true", help="print the plan; do not connect")
    p.add_argument("--fake", metavar="DIR", help="use a local directory as a simulated console")
    p.add_argument("--ip", help="console IP (default from config)")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for the install")
    p.add_argument("--poll", type=float, default=5.0)
    p.add_argument("--library-json", help="library.json to update (default corpus/library.json)")
    p.add_argument("--reinstall", action="store_true", help="allow overwriting an installed folder")
    p.add_argument("--skip-xmb-check", action="store_true", help=argparse_suppress())
    p.add_argument("--wait", type=float, default=1800,
                   help="seconds to wait for another job's console lock (tmp/ps3_install.lock)")
    p.set_defaults(func=cmd_deploy)

    q = sub.add_parser("library", help="scan every USRDIR/*/songs/songs.dta into corpus/library.json + .csv")
    q.add_argument("--dry-run", action="store_true", help="scan and report, write nothing")
    q.add_argument("--fake", metavar="DIR", help="scan a simulated console directory")
    q.add_argument("--local", metavar="USRDIR", help="scan a local USRDIR mirror instead of FTP")
    q.add_argument("--ip")
    q.add_argument("--library-json", help="output path (default corpus/library.json; .csv alongside)")
    q.add_argument("--wait", type=float, default=1800,
                   help="seconds to wait for another job's console lock (tmp/ps3_install.lock)")
    q.set_defaults(func=cmd_library)


def argparse_suppress():
    import argparse

    return argparse.SUPPRESS
