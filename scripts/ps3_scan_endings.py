"""Read-only scan of every custom song on the PS3 for the "hangs at the end" mogg defect.

For each custom: download its .mogg (one whole-file RETR, size-checked), run
fix_mogg_end.inspect against the chart's [end] event, record the result, and delete the
local copy unless it is defective (kept as ps3/scan/<FOLDER>/original.mogg: the backup and
the repair input). Nothing on the console is written, renamed or deleted.

  python -I scripts/ps3_scan_endings.py scan            # resumable; results in ps3/scan/endings.json
  python -I scripts/ps3_scan_endings.py scan --retry    # also retry could-not-inspect / failed entries
  python -I scripts/ps3_scan_endings.py repair          # LOCAL ONLY: build ps3/scan/<FOLDER>/repaired.mogg
  python -I scripts/ps3_scan_endings.py report          # summary table (no FTP)

FTP discipline (webMAN MOD breaks otherwise): one connection, one transfer at a time,
whole-file sequential downloads, no REST, no parallelism. On a failed transfer the
connection is closed, we wait >= 30 s, reconnect and retry (3 tries). Transfers run under the
shared console lock (rb3f/consolelock.py); between transfers the lock and the connection are
given up while another console job raises a pause flag or waits for the lock.
"""
from __future__ import annotations

import argparse
import ftplib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)   # data
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
CODE = Path(__file__).resolve().parent.parent          # the checkout this script belongs to
sys.path.insert(0, str(CODE / "scripts"))
sys.path.insert(0, str(CODE))

import fix_mogg_end as fme  # noqa: E402
import ps3_rb3dx as px  # noqa: E402
from rb3f import config as rcfg  # noqa: E402
from rb3f import consolelock  # noqa: E402
from rb3f import dta  # noqa: E402

USRDIR = px.GAME + "/USRDIR"
TMP = ROOT / "tmp" / "scan_moggs"
RUN = TMP / f"run-{os.getpid()}"       # this run's downloads (see clear_downloads)
WORK = ROOT / "tmp"
SCAN = ROOT / "ps3" / "scan"
RESULTS = SCAN / "endings.json"
INVENTORY = ROOT / "corpus" / "ps3_inventory.json"
LIBRARY = ROOT / "corpus" / "library.json"
ONYX = ROOT / "tools" / "onyx" / "onyx.exe"
REPAIRED_BEFORE = {"O463243989THNKSFRTHMMRSFALL"}   # repaired + re-uploaded 2026-12-29
TRIES = 3
RETRY_WAIT = 30
FLAG_POLL = 15
FINAL = {"ok", "defect", "could_not_inspect"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def sha256(p: Path) -> str:
    return px.sha256(p)


# ----------------------------------------------------------------------------- results file
def load_results() -> dict:
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {"songs": {}, "runs": []}


def save_results(res: dict) -> None:
    SCAN.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(RESULTS)


# ----------------------------------------------------------------------------- the one FTP link
class Link:
    """Exactly one FTP connection, opened lazily, under the shared console lock. Lock and
    connection are given up between transfers while another console job raises a pause flag or
    waits for the lock (rb3f.consolelock.ReaderSession)."""

    def __init__(self):
        self.f: ftplib.FTP | None = None
        self.session = consolelock.ReaderSession(on_release=self._disconnect, poll=FLAG_POLL, say=log)

    def _disconnect(self):
        if self.f is not None:
            try:
                self.f.quit()
            except Exception:  # noqa: BLE001
                try:
                    self.f.close()
                except Exception:  # noqa: BLE001
                    pass
            self.f = None

    def close(self):
        """Close the connection and give the console lock back."""
        self.session.release()

    def honour_flag(self):
        self.session.ensure()

    def get(self) -> ftplib.FTP:
        self.honour_flag()
        if self.f is None:
            self.f = px.connect()
        return self.f

    def call(self, what: str, fn):
        last = None
        for attempt in range(1, TRIES + 1):
            try:
                return fn(self.get())
            except consolelock.ConsoleBusy:
                raise                    # the link stayed busy or was taken: stop, do not retry
            except (ftplib.all_errors + (RuntimeError,)) as e:  # all_errors covers OSError/EOFError
                last = e
                log(f"  {what}: try {attempt}/{TRIES} failed: {e!r}; closing connection")
                self.close()
                if attempt < TRIES:
                    time.sleep(RETRY_WAIT)
        raise RuntimeError(f"{what}: failed {TRIES} times: {last!r}")


def remote_size(link: Link, path: str):
    # px.rsize swallows errors (-> None); a NOOP first makes a dead connection raise instead.
    def run(f):
        f.voidcmd("NOOP")
        return px.rsize(f, path)
    return link.call(f"SIZE {path}", run)


def walk_song_folder(link: Link, folder: str) -> list[dict]:
    """LIST <folder>/songs/* -> one dict per song subfolder with mogg/edat names + sizes."""
    base = f"{USRDIR}/{folder}/songs"
    out = []
    top = link.call(f"LIST {base}", lambda f: px.list_dir(f, base))
    for is_dir, _sz, name in top:
        if not is_dir:
            continue
        files = link.call(f"LIST {base}/{name}", lambda f, n=name: px.list_dir(f, f"{base}/{n}"))
        moggs = [(s, n) for d, s, n in files if not d and n.lower().endswith(".mogg")]
        edats = [(s, n) for d, s, n in files if not d and n.lower().endswith(".mid.edat")]
        if moggs:
            out.append({"sub": name, "mogg": moggs[0][1], "mogg_size": moggs[0][0],
                        "edat": edats[0][1] if edats else None, "edat_size": edats[0][0] if edats else None})
    has_dta = any((not d) and n == "songs.dta" for d, _s, n in top)
    for s in out:
        s["has_dta"] = has_dta
    return out


# ----------------------------------------------------------------------------- song list
def rb3f_folders() -> dict[str, dict]:
    out = {}
    for bj in (ROOT / "songs").glob("*/dist/build.json"):
        slug = bj.parent.parent.name
        if slug.startswith("_"):
            continue
        b = json.loads(bj.read_text(encoding="utf-8"))
        if b.get("folder"):
            out[b["folder"]] = {"slug": slug, "shortname": b.get("shortname"),
                                "title": (b.get("dta") or {}).get("name"),
                                "artist": (b.get("dta") or {}).get("artist"),
                                "mogg_rel": next((k for k in b.get("files", {}) if k.endswith(".mogg")), None)}
    return out


def mirror_songs() -> dict[str, dict]:
    inv = json.loads(INVENTORY.read_text(encoding="utf-8"))
    lib = {r["folder"]: r for r in json.loads(LIBRARY.read_text(encoding="utf-8"))}
    out = {}
    for e in inv:
        p = e["path"]
        if e.get("dir") or not p.lower().endswith(".mogg") or not p.startswith(USRDIR + "/"):
            continue
        rel = p[len(USRDIR) + 1:]
        folder, _songs, sub, name = rel.split("/", 3)
        row = lib.get(folder, {})
        mid = ROOT / row["mid"] if row.get("mid") else None
        out[folder] = {"folder": folder, "sub": sub, "remote": p, "mirror_size": e["size"],
                       "title": row.get("title"), "artist": row.get("artist"),
                       "song_length_ms": row.get("song_length_ms"),
                       "mid": str(mid) if mid and mid.exists() else None,
                       "decrypt": row.get("decrypt")}
    return out


def fetch_new_folder_meta(link: Link, folder: str, s: dict) -> dict:
    """A folder on the console that is not in the mirror: get songs.dta + chart (read-only)."""
    d = SCAN / "_new" / folder / "songs"
    meta = {"title": None, "artist": None, "song_length_ms": None, "mid": None, "decrypt": None}
    base = f"{USRDIR}/{folder}/songs"
    try:
        if s.get("has_dta"):
            sz = remote_size(link, f"{base}/songs.dta")
            link.call(f"RETR {base}/songs.dta", lambda f: px.download(f, f"{base}/songs.dta", d / "songs.dta", sz))
            for song in dta.load_songs(d / "songs.dta"):
                r = dta.summarize(song)
                if (r.get("midi_path") or "").split("/")[1:2] == [s["sub"]] or meta["title"] is None:
                    meta.update(title=r.get("title"), artist=r.get("artist"), song_length_ms=r.get("song_length_ms"))
        if s.get("edat"):
            local = d / s["sub"] / s["edat"]
            rp = f"{base}/{s['sub']}/{s['edat']}"
            link.call(f"RETR {rp}", lambda f: px.download(f, rp, local, s["edat_size"]))
            out_mid = SCAN / "_new" / f"{folder}__{s['edat'][:-len('.mid.edat')]}.mid"
            r = subprocess.run([str(ONYX), "unwrap", str(local), "--to", str(out_mid)],
                               capture_output=True, text=True, timeout=180)
            if r.returncode == 0 and out_mid.exists() and out_mid.read_bytes()[:4] == b"MThd":
                meta["mid"], meta["decrypt"] = str(out_mid), "decrypted"
            else:
                meta["decrypt"] = "FAILED: " + (r.stderr or r.stdout)[-200:].replace("\n", " | ")
    except Exception as e:  # noqa: BLE001
        meta["decrypt"] = f"meta fetch failed: {e!r}"
    return meta


# ----------------------------------------------------------------------------- inspection
def verdict_against(info: dict, end: float | None) -> None:
    info["audio_minus_end"] = None if end is None else info["audio_seconds"] - end
    short = end is not None and info["audio_seconds"] < end
    info["will_hang"] = (not info["last_page_has_eos"]) or short
    parts = []
    if not info["last_page_has_eos"]:
        parts.append("no end-of-stream page")
    if short:
        parts.append(f"audio stops {end - info['audio_seconds']:.2f}s before [end]")
    info["verdict"] = "OK" if not parts else "DEFECT: " + ", ".join(parts)


def inspect_one(mogg: Path, song: dict) -> dict:
    hdr = None
    try:
        hdr = fme.mogg_header(mogg)
    except Exception as e:  # noqa: BLE001
        hdr = {"error": repr(e)}
    mid = Path(song["mid"]) if song.get("mid") else None
    try:
        info = fme.inspect(mogg, mid, WORK)
    except Exception as e:  # noqa: BLE001
        with open(mogg, "rb") as fh:
            head = fh.read(16).hex()
        return {"status": "could_not_inspect", "reason": f"{type(e).__name__}: {str(e)[-300:]}",
                "mogg_header": hdr, "first_bytes": head}
    info["chart_end_source"] = "mid [end]" if mid else None
    if mid is None or info.get("chart_end_seconds") is None:
        if song.get("song_length_ms"):
            end = song["song_length_ms"] / 1000.0
            info["chart_end_seconds"] = end
            info["chart_end_source"] = "songs.dta song_length (no decrypted chart)" if mid is None else \
                "songs.dta song_length (no [end] in chart)"
            verdict_against(info, end)
        else:
            info["chart_end_source"] = "none (EOS check only)"
    info["status"] = "ok" if info["verdict"] == "OK" else "defect"
    return info


def defect_dir(folder: str) -> Path:
    return SCAN / folder


# ----------------------------------------------------------------------------- scan
def cmd_scan(a):
    cfg = rcfg.load_config()["ps3"]
    px.HOST = cfg.get("ip", px.HOST)
    if int(cfg.get("ftp_port", 21)) != 21:
        raise SystemExit("ps3_rb3dx.connect() only supports port 21")
    RUN.mkdir(parents=True, exist_ok=True)
    SCAN.mkdir(parents=True, exist_ok=True)
    res = load_results()
    run = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "host": px.HOST}
    res["runs"].append(run)
    save_results(res)

    mirror = mirror_songs()
    built = rb3f_folders()
    link = Link()

    listing = link.call(f"LIST {USRDIR}", lambda f: px.list_dir(f, USRDIR))
    on_console = sorted(n for d, _s, n in listing if d and n != "gen")
    log(f"console USRDIR: {len(on_console)} folders; mirror has {len(mirror)} songs; rb3f builds {len(built)}")
    res["console_folders"] = on_console
    res["gone_from_console"] = sorted(set(mirror) - set(on_console))
    res["not_in_mirror"] = sorted(set(on_console) - set(mirror) - set(built))
    res["rb3f_not_on_console"] = sorted(set(built) - set(on_console))
    save_results(res)

    jobs: list[dict] = []
    for folder in on_console:
        if a.only and folder not in a.only:
            continue
        if folder in built:
            b = built[folder]
            key = f"{folder}/{b['shortname']}"
            size = remote_size(link, f"{USRDIR}/{b['mogg_rel'][len('USRDIR/'):]}") if b.get("mogg_rel") else None
            res["songs"][key] = {"folder": folder, "sub": b["shortname"], "title": b["title"],
                                 "artist": b["artist"], "status": "checked_at_build", "remote_size": size,
                                 "slug": b["slug"]}
            continue
        if folder in mirror:
            jobs.append(dict(mirror[folder], in_mirror=True))
        else:
            for s in walk_song_folder(link, folder):
                jobs.append({"folder": folder, "sub": s["sub"], "remote": f"{USRDIR}/{folder}/songs/{s['sub']}/{s['mogg']}",
                             "mirror_size": None, "in_mirror": False, "_walk": s})
            if not any(j["folder"] == folder for j in jobs):
                res["songs"][f"{folder}/?"] = {"folder": folder, "status": "no_mogg_found"}
    save_results(res)
    if a.limit:
        jobs = jobs[:a.limit]
    log(f"{len(jobs)} songs to consider")

    t_start, bytes_total = time.time(), 0
    for i, song in enumerate(jobs, 1):
        link.honour_flag()                      # between songs only
        folder, key = song["folder"], f"{song['folder']}/{song['sub']}"
        prev = res["songs"].get(key, {})
        try:
            size = remote_size(link, song["remote"])
        except RuntimeError as e:
            res["songs"][key] = dict(prev, folder=folder, sub=song["sub"], status="size_failed", error=str(e))
            save_results(res)
            continue
        if size is None and song.get("in_mirror"):
            # mogg not where the mirror said: look for it
            found = walk_song_folder(link, folder)
            if found:
                s = found[0]
                song["remote"] = f"{USRDIR}/{folder}/songs/{s['sub']}/{s['mogg']}"
                size = remote_size(link, song["remote"])
                song["moved_from_mirror_path"] = True
        if size is None:
            res["songs"][key] = dict(prev, folder=folder, sub=song["sub"], title=song.get("title"),
                                     artist=song.get("artist"), status="missing_on_console", remote=song["remote"])
            save_results(res)
            continue
        if prev.get("remote_size") == size and prev.get("status") in FINAL and not (
                a.retry and prev.get("status") == "could_not_inspect"):
            continue
        if not song.get("in_mirror") and "_walk" in song:
            song.update(fetch_new_folder_meta(link, folder, song["_walk"]))
        entry = {"folder": folder, "sub": song["sub"], "title": song.get("title"), "artist": song.get("artist"),
                 "remote": song["remote"], "remote_size": size, "mirror_size": song.get("mirror_size"),
                 "in_mirror": song.get("in_mirror"), "mid": song.get("mid"), "decrypt": song.get("decrypt"),
                 "scanned": time.strftime("%Y-%m-%d %H:%M:%S")}
        if song.get("moved_from_mirror_path"):
            entry["note"] = "mogg path differs from mirror"
        if song.get("mirror_size") is not None and song["mirror_size"] != size:
            entry["size_changed_since_mirror"] = True
        if folder in REPAIRED_BEFORE:
            entry["previously_repaired"] = True
        local = RUN / f"{folder}__{Path(song['remote']).name}"
        log(f"[{i}/{len(jobs)}] {key} {size / 1e6:.1f} MB")
        t0 = time.time()
        try:
            link.call(f"RETR {song['remote']}", lambda f: px.download(f, song["remote"], local, size))
        except RuntimeError as e:
            entry.update(status="download_failed", error=str(e))
            res["songs"][key] = entry
            save_results(res)
            local.with_name(local.name + ".part").unlink(missing_ok=True)
            continue
        got = local.stat().st_size
        dt = max(time.time() - t0, 1e-3)
        bytes_total += got
        entry.update(downloaded_bytes=got, download_s=round(dt, 1), mb_per_s=round(got / dt / 1e6, 2))
        if got != size:                          # px.download checks this too
            entry.update(status="download_failed", error=f"size mismatch local {got} remote {size}")
            local.unlink(missing_ok=True)
            res["songs"][key] = entry
            save_results(res)
            continue
        info = inspect_one(local, song)
        entry.update(info)
        if entry["status"] == "defect":
            dd = defect_dir(folder)
            dd.mkdir(parents=True, exist_ok=True)
            dest = dd / "original.mogg"
            if dest.exists() and dest.stat().st_size != got:
                dest = dd / f"original_{size}.mogg"
            shutil.move(str(local), str(dest))
            entry["kept"] = str(dest)
            entry["sha256"] = sha256(dest)
        else:
            local.unlink(missing_ok=True)
        res["songs"][key] = entry
        save_results(res)
        el = time.time() - t_start
        log(f"    {entry['status']}: {entry.get('verdict') or entry.get('reason')}  "
            f"({entry['mb_per_s']} MB/s; {bytes_total / 1e9:.2f} GB in {el / 60:.0f} min)")
    link.close()
    run["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    run["bytes"] = bytes_total
    save_results(res)
    summary(res)


# ----------------------------------------------------------------------------- repair (local only)
def cmd_repair(a):
    res = load_results()
    for key, e in sorted(res["songs"].items()):
        if e.get("status") != "defect" or not e.get("kept"):
            continue
        if a.only and e["folder"] not in a.only:
            continue
        orig = Path(e["kept"])
        out = orig.parent / "repaired.mogg"
        if not e.get("mid"):
            e["repair"] = {"status": "skipped", "reason": "no decrypted chart, [end] unknown"}
            save_results(res)
            log(f"{key}: skipped (no chart)")
            continue
        if e.get("repair", {}).get("status") == "ok" and out.exists() and not a.force:
            continue
        log(f"{key}: repairing")
        try:
            r = fme.fix(orig, Path(e["mid"]), out, 3.0, 0.6, WORK)
            chk = fme.inspect(out, Path(e["mid"]), WORK)
            e["repair"] = {"status": "ok" if chk["verdict"] == "OK" else "failed", "file": str(out),
                           "bytes": out.stat().st_size, "sha256": sha256(out), "verdict": chk["verdict"],
                           "audio_seconds": chk["audio_seconds"], "chart_end_seconds": chk["chart_end_seconds"],
                           "eos": chk["last_page_has_eos"], "mogg_version": r["header"]["version"],
                           "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        except (Exception, SystemExit) as ex:  # noqa: BLE001  (fix() raises SystemExit on failed check)
            e["repair"] = {"status": "failed", "reason": f"{type(ex).__name__}: {str(ex)[-300:]}"}
        save_results(res)
        log(f"    {e['repair']['status']}: {e['repair'].get('verdict') or e['repair'].get('reason')}")


# ----------------------------------------------------------------------------- report
def summary(res: dict) -> None:
    from collections import Counter
    songs = res["songs"]
    c = Counter(e.get("status") for e in songs.values())
    print(json.dumps({"songs_found": len(songs), "by_status": c,
                      "not_in_mirror": res.get("not_in_mirror"), "gone_from_console": res.get("gone_from_console"),
                      "rb3f_not_on_console": res.get("rb3f_not_on_console")}, indent=1))
    print("\nDEFECTS")
    for key, e in sorted(songs.items()):
        if e.get("status") == "defect":
            rp = e.get("repair", {})
            print(f"  {e['folder']:30} | {e.get('title')} - {e.get('artist')} | audio {e['audio_seconds']:.2f}s "
                  f"vs end {e['chart_end_seconds'] if e['chart_end_seconds'] is None else round(e['chart_end_seconds'], 2)}"
                  f" | EOS {'yes' if e['last_page_has_eos'] else 'MISSING'} | {e['remote_size']} B | "
                  f"repair {rp.get('status', '-')} {rp.get('verdict', rp.get('reason', ''))}")
    print("\nOTHER (not ok)")
    for key, e in sorted(songs.items()):
        if e.get("status") not in ("ok", "defect", "checked_at_build"):
            print(f"  {key}: {e.get('status')} {e.get('reason') or e.get('error') or ''}")
    odd = [(k, e) for k, e in songs.items() if e.get("size_changed_since_mirror") or e.get("note")
           or e.get("chart_end_source", "mid [end]") not in ("mid [end]", None)]
    if odd:
        print("\nNOTES")
        for k, e in sorted(odd):
            print(f"  {k}: size_changed={e.get('size_changed_since_mirror', False)} mirror={e.get('mirror_size')} "
                  f"now={e.get('remote_size')} {e.get('note', '')} chart_end_source={e.get('chart_end_source')}")


def cmd_report(_a):
    summary(load_results())


def cmd_fetch(a):
    """Read-only: download whole files (remote path relative to USRDIR) to local paths."""
    cfg = rcfg.load_config()["ps3"]
    px.HOST = cfg.get("ip", px.HOST)
    link = Link()
    for rel, loc in zip(a.items[0::2], a.items[1::2]):
        link.honour_flag()
        remote = f"{USRDIR}/{rel.lstrip('/')}"
        local = Path(loc)
        size = remote_size(link, remote)
        if size is None:
            log(f"missing on console: {remote}")
            continue
        link.call(f"RETR {remote}", lambda f: px.download(f, remote, local, size))
        log(f"{remote} -> {local} ({local.stat().st_size} B, remote {size} B, sha256 {sha256(local)})")
    link.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--retry", action="store_true", help="re-inspect could-not-inspect entries")
    s.add_argument("--limit", type=int, default=0, help="only the first N songs (testing)")
    s.add_argument("--only", nargs="*", help="only these folders")
    r = sub.add_parser("repair")
    r.add_argument("--only", nargs="*")
    r.add_argument("--force", action="store_true")
    sub.add_parser("report")
    fe = sub.add_parser("fetch", help="read-only download: REMOTE_REL LOCAL [REMOTE_REL LOCAL ...]")
    fe.add_argument("items", nargs="+")
    a = ap.parse_args()
    if a.cmd == "fetch" and len(a.items) % 2:
        raise SystemExit("fetch needs pairs: REMOTE_REL LOCAL")
    fn = {"scan": cmd_scan, "repair": cmd_repair, "report": cmd_report, "fetch": cmd_fetch}[a.cmd]
    if a.cmd != "scan":
        return fn(a)
    clear_downloads()                       # what interrupted scans left behind
    try:
        fn(a)
    except consolelock.ConsoleBusy as e:
        raise SystemExit(f"scan stopped: {e}. Results so far are saved; run it again later to continue.")
    finally:
        shutil.rmtree(RUN, ignore_errors=True)


def clear_downloads() -> None:
    """Remove downloads that no running scan owns. Each scan downloads into its own
    tmp/scan_moggs/run-<pid>/ (defective files are moved to ps3/scan/<FOLDER>/ first, anything
    left is a temp copy): a run folder whose process is gone is removed, a running scan's is never
    touched, and loose files from older versions go once nothing has written them for a minute."""
    if not TMP.is_dir():
        return
    now = time.time()
    for f in TMP.iterdir():
        try:
            if f.is_dir() and f.name.startswith("run-") and f.name[4:].isdigit():
                if consolelock._process(int(f.name[4:]))[0] is False:
                    shutil.rmtree(f, ignore_errors=True)
            elif f.is_file() and now - f.stat().st_mtime >= consolelock.READER_FILE_FRESH:
                f.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
