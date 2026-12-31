"""Loopback-only link between the signed-in Songbook tab and a home factory."""
from __future__ import annotations

import re
import threading
import time

from flask import abort, jsonify, request

from rb3f import build, config, playtests, ps3

ORIGIN = "https://waldo-songbook.unhurriedheron2048.chatgpt.site"
ID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")


def console():
    settings = config.load_config()["ps3"]
    return ps3.FtpConsole(settings["ip"], settings["ftp_port"])


def probe():
    con = console()
    try:
        info = ps3.parse_cpursx(con.http_get("/cpursx.ps3", timeout=4))
        if not info["parsed"]:
            return "Unrecognized webMAN response"
        return "Game running" if info["running_text"] else "At XMB"
    except (OSError, ValueError):
        return "Not reachable"
    finally:
        con.close()


def install(client, row):
    """Never accept a path, IP, install URL, or package from the remote caller."""
    slug = config.slugify(row["title"], row["artist"])
    sd = config.song_dir(slug)
    con = None
    try:
        song = config.load_song(slug)
        qa = config.load_json(sd / "qa/report.json")
        package = config.load_json(sd / "dist/build.json")
        if not (qa.get("ok") is True and qa.get("errors") == [] and not build.qa_hard_errors(qa)
                and package.get("magma") == "require" and package.get("slug") == slug
                and package.get("pkg_file") == f"{slug}.pkg"
                and package.get("shortname") == row["shortname"] and row["shortname"]
                and all(song.get(k, "").casefold() == row[k].casefold() for k in ("title", "artist") if row[k])
                and all(song["stages"][k]["done"] for k in ("validate", "build"))):
            raise ValueError("Review validation and rebuild before installing.")
        con = console()
        result = ps3.deploy(slug, con=con)
        if not result.get("installed"):
            raise ps3.DeployError("Installation could not be confirmed")
        status, summary = "Installed", "Verified installed files and song metadata on the PS3."
    except Exception as exc:
        status = "Install failed"
        summary = ("Check QA and rebuild." if isinstance(exc, (ValueError, KeyError, FileNotFoundError))
                   else "Check webMAN, XMB and the factory log. Existing packages are never overwritten.")
        print(f"[songbook] {slug}: {type(exc).__name__}: {exc}")
    finally:
        if con:
            con.close()
    client.set_status(row["row_id"], status, summary, expected=row)


def register(app, client, allow_install, library):
    """Only the specific hosted origin can use a paired tab, and it still needs the local key."""
    lock = threading.Lock()
    checked, state = float("-inf"), "Checking"
    cursor = 0
    scan_due = 0
    scanning = threading.Event()
    refreshed = threading.Event()
    scan_status = ""

    def scan():
        nonlocal scan_due, scan_status
        con = None
        try:
            con = console()
            ps3.refresh_songbook(con)
            scan_status = "Library synced"
            scan_due = time.monotonic() + 1800
            refreshed.set()
        except Exception as exc:
            scan_status = "Check webMAN FTP and the RB3 game folder. Retrying in two minutes."
            print(f"[songbook] PS3 scan: {exc}. Keeping the saved library.", flush=True)
            scan_due = time.monotonic() + 120
        finally:
            if con:
                con.close()
            scanning.clear()
            lock.release()

    @app.after_request
    def cors(response):
        if request.path.startswith("/api/link") and request.headers.get("Origin") == ORIGIN:
            response.headers.update({"Access-Control-Allow-Origin": ORIGIN, "Vary": "Origin",
                                     "Access-Control-Allow-Headers": "Authorization, Content-Type",
                                     "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                                     "Access-Control-Allow-Private-Network": "true"})
        return response

    @app.post("/api/link/playtests")
    def import_flags():
        try:
            playtests.add(request.get_json(force=True, silent=True), remote=True)
        except ValueError:
            abort(400, "Invalid playtest batch.")
        return jsonify(ok=True)

    @app.get("/api/link")
    def report():
        nonlocal checked, state, cursor, scan_due
        if not lock.locked() and time.monotonic() - checked > 45:
            state = probe()
            checked = time.monotonic()
            if state != "At XMB":
                scan_due = 0
        # A large console scan can take minutes. Keep reporting the cached library
        # and serialize FTP with package deployment, including the inventory write.
        if state == "At XMB" and time.monotonic() >= scan_due and lock.acquire(blocking=False):
            scanning.set()
            threading.Thread(target=scan, name="ps3-library", daemon=False).start()
        rows = []
        for row in client.read_queue():
            if ID.fullmatch(row["cloud_id"]):
                item = {k: row[k] for k in ("cloud_id", "status", "shortname", "reference", "qa_summary")}
                if item["status"] == "Error":
                    item["qa_summary"] = "The factory stopped. Check the local queue for details."
                rows.append(item)
        # Rotate through history so the API's snapshot limit never blocks new imports.
        # Each batch is repeated on later cycles if a report fails in transit.
        if cursor >= len(rows):
            cursor = 0
        batch = rows[cursor:cursor + 500]
        cursor += len(batch)
        result = {"rows": batch, "console": state, "allow_install": allow_install, "busy": lock.locked(),
                  "inventory": "Reading PS3 song metadata…" if scanning.is_set() else scan_status}
        if request.args.get("library") or refreshed.is_set():
            result["playtest_cursor"] = playtests.cursor()
            refreshed.clear()
            songs = library()
            for item in songs:
                item.pop("cover", None)
            # A fresh checkout or offline console is not an authoritative empty library.
            if songs:
                result["songs"] = songs
        return jsonify(result)

    @app.post("/api/link/install/<cloud_id>")
    def deploy(cloud_id):
        if not allow_install or not ID.fullmatch(cloud_id) or not lock.acquire(blocking=False):
            abort(409, "PS3 installation is unavailable.")
        try:
            row = next((r for r in client.read_queue() if r["cloud_id"] == cloud_id), None)
            if not row or row["mode"] == "Media" or row["status"] not in ("Built", "Install failed"):
                abort(409, "Only completed packages can be installed.")
            client.set_status(row["row_id"], "Deploying", "Checking PS3 and package", expected=row)
            def run():
                try:
                    install(client, row)
                finally:
                    refreshed.set()
                    lock.release()
            threading.Thread(target=run, name="ps3-install", daemon=False).start()
        except Exception:
            lock.release()
            raise
        return jsonify(started=True)
