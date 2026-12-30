"""Loopback-only link between the signed-in Songbook tab and a home factory."""
from __future__ import annotations

import re
import threading
import time

from flask import abort, jsonify, request

from rb3f import build, config, ps3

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

    @app.after_request
    def cors(response):
        if request.path.startswith("/api/link") and request.headers.get("Origin") == ORIGIN:
            response.headers.update({"Access-Control-Allow-Origin": ORIGIN, "Vary": "Origin",
                                     "Access-Control-Allow-Headers": "Authorization, Content-Type",
                                     "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                                     "Access-Control-Allow-Private-Network": "true"})
        return response

    @app.get("/api/link")
    def report():
        nonlocal checked, state, cursor
        if not lock.locked() and time.monotonic() - checked > 45:
            state = probe()
            checked = time.monotonic()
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
        result = {"rows": batch, "console": state, "allow_install": allow_install}
        if request.args.get("library"):
            result["songs"] = library()
            for item in result["songs"]:
                item.pop("cover", None)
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
                    lock.release()
            threading.Thread(target=run, name="ps3-install", daemon=False).start()
        except Exception:
            lock.release()
            raise
        return jsonify(started=True)
