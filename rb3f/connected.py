"""Loopback-only link between the signed-in Songbook tab and a home factory.

Trust boundary: the paired tab runs a page served by the hosted site and holds the pairing
token, so everything arriving here counts as coming from the hosted side. It may hand over
requests and uploads, read a minimal status snapshot, and *ask* for an install. It cannot
install: installs are approved and run on this PC with `rb3f sheets approve` (rb3f.approvals).
"""
from __future__ import annotations

import math
import re
import threading
import time

from flask import abort, jsonify, request

from rb3f import approvals, config, consolelock, playtests, ps3, sheets

ORIGIN = "https://waldo-songbook.unhurriedheron2048.chatgpt.site"
ID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")

# What the hosted page may know about a song: enough to list, filter and rank it. Never a path,
# folder, shortname, song ID, author, original recording, lyric text or lyric source.
HOSTED_SONG_FIELDS = ("title", "artist", "album", "year", "genre", "state", "vocal_parts", "harmony",
                      "busiest", "solo_parts", "seconds", "difficulty", "sections", "stats", "pace",
                      "cover", "preview")
# Vocal playtests (rb3f.playtests), sent only when well-formed: `play_id`, the opaque keyed hash a
# flag is filed under (it cannot be turned back into a folder, shortname or song ID); `revision`,
# a hash of the vocal notes' timing and pitch (no lyrics), so a flag on an older chart is marked;
# `quality`, the local vocal check's numbers the playtest panel shows: pitch match, seconds of
# singing without a note, seconds of talkies, and up to six song times (whole seconds) to check.
HOSTED_PLAYTEST_FIELDS = ("play_id", "revision", "quality")
HOSTED_QUALITY_FIELDS = ("octave_folded_voiced_recall", "voiced_without_note_s", "talky_s", "review_times")
# A playtest flag as it crosses the link in either direction (the hosted row id `id` only when it
# is synced down to this PC: rb3f.playtests.add(remote=True)).
PLAYTEST_FLAG_FIELDS = ("id", "song", "at_s", "part", "issue", "revision")
# Keys of every answer on /api/link*.
LINK_KEYS = ("rows", "console", "allow_install", "busy", "inventory", "songs", "playtest_cursor",
             "pending", "added", "rejected", "ok", "error")
PLAY_ID = re.compile(r"[0-9a-f]{24}")
REVISION = re.compile(r"[0-9a-f]{16}")
# Request state shown on the hosted page, by status. Factory notes reach it only when they are
# one of the fixed, path-free notes in sheets.PUBLIC_NOTES / approvals.PUBLIC_NOTES.
STATUS_NOTES = {
    "Queued": "Waiting for the factory.",
    "Needs audio": "Waiting for a recording. Attach your file, or ask the owner to add it to the music folder.",
    "Separating": "Working on it.", "Analyzing": "Working on it.", "Charting": "Working on it.",
    "Building": "Working on it.",
    "QA Failed": "The chart needs work before it can be built. The owner will review it.",
    "QA Passed": "Working on it.",
    "Built": "Built on the factory computer.",
    "Deploying": approvals.INSTALLING,
    "Installed": "On the PS3.",
    "Install failed": approvals.FAILED,
    "Error": "The factory stopped. The owner will check it.",
    "Exported": "MP3 ready on the factory computer.",
}
PUBLIC_NOTES = sheets.PUBLIC_NOTES | approvals.PUBLIC_NOTES
REJECTED = "The factory could not accept this request or its files. Check the file type and try again."


def console():
    return approvals.console()


def probe():
    """webMAN's HTTP status page only (no FTP)."""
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


def _number(value) -> bool:
    return value is None or (type(value) in (int, float) and math.isfinite(value))


def hosted_quality(quality) -> dict | None:
    if not isinstance(quality, dict):
        return None
    out = {k: quality.get(k) for k in HOSTED_QUALITY_FIELDS[:-1]}
    times = quality.get("review_times") or []
    if not all(_number(v) for v in out.values()) or not isinstance(times, list):
        return None
    out["review_times"] = [t for t in times if type(t) is int and 0 <= t <= 86400][:6]
    return out


def hosted_song(record: dict) -> dict:
    song = {k: record.get(k) for k in HOSTED_SONG_FIELDS}
    # Tokens only. Never forward a slug, file name or arbitrary URL.
    for kind in ("cover", "preview"):
        if not isinstance(song[kind], str) or not PLAY_ID.fullmatch(song[kind]):
            song[kind] = None
    if isinstance(record.get("play_id"), str) and PLAY_ID.fullmatch(record["play_id"]):
        song["play_id"] = record["play_id"]
        if isinstance(record.get("revision"), str) and REVISION.fullmatch(record["revision"]):
            song["revision"] = record["revision"]
        quality = hosted_quality(record.get("quality"))
        if quality is not None:
            song["quality"] = quality
    return song


def hosted_row(row: dict, waiting: dict) -> dict:
    """One request's state for the hosted page. `shortname` and `reference` stay empty: the
    deployed worker still expects both keys."""
    status = row["status"]
    note = row["qa_summary"] if row["qa_summary"] in PUBLIC_NOTES else STATUS_NOTES.get(status, "")
    if row["cloud_id"] in waiting and status in approvals.INSTALLABLE:
        note = approvals.WAITING
    return {"cloud_id": row["cloud_id"], "status": status, "qa_summary": note, "shortname": "", "reference": ""}


def _rejected_path():
    return consolelock.tmp_dir() / "songbook" / "rejected.json"


def reject(cloud_id: str) -> None:
    """Remember a hosted request this factory refused, so the hosted side hears of it (and drops
    its copy of the upload) instead of offering it again forever. Kept for a week."""
    path = _rejected_path()
    data = config.load_json(path, default={})
    now = time.time()
    data = {k: v for k, v in data.items() if now - v < 7 * 86400} if isinstance(data, dict) else {}
    data[cloud_id] = now
    config.save_json(path, data)


def rejected() -> list[str]:
    data = config.load_json(_rejected_path(), default={})
    return [k for k in data if ID.fullmatch(k)] if isinstance(data, dict) else []


def register(app, client, library):
    """Only the specific hosted origin can use a paired tab, and it still needs the local key."""
    scan_guard = threading.Lock()
    checked, state = float("-inf"), "Checking"
    cursor = 0
    scan_due = 0
    scanning = threading.Event()
    refreshed = threading.Event()
    scan_status = ""
    BUSY = "The PS3 link is busy with another job. Trying again in two minutes."

    def scan():
        """Background inventory read: polite to every other console job (rb3f.consolelock)."""
        nonlocal scan_due, scan_status
        try:
            with consolelock.polite_read() as held:
                con = console()
                try:
                    ps3.refresh_songbook(consolelock.PoliteConsole(con, held))
                finally:
                    con.close()
            scan_status = "Library synced"
            scan_due = time.monotonic() + 1800
            refreshed.set()
        except consolelock.ConsoleBusy:
            scan_status = BUSY
            scan_due = time.monotonic() + 120
        except Exception as exc:  # noqa: BLE001
            scan_status = "Check webMAN FTP and the RB3 game folder. Retrying in two minutes."
            print(f"[songbook] PS3 scan: {type(exc).__name__}: {exc}. Keeping the saved library.", flush=True)
            scan_due = time.monotonic() + 120
        finally:
            scanning.clear()
            scan_guard.release()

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
        nonlocal checked, state, cursor, scan_due, scan_status
        if not scanning.is_set() and time.monotonic() - checked > 45:
            state = probe()
            checked = time.monotonic()
            if state != "At XMB":
                scan_due = 0
        # A console scan can take minutes. It runs in the background and gives way to every
        # other console job: never while the install lock is held or the pause flag is up.
        if state == "At XMB" and not scanning.is_set() and time.monotonic() >= scan_due:
            if consolelock.ftp_paused() or consolelock.install_locked() or consolelock.waiters():
                scan_status, scan_due = BUSY, time.monotonic() + 120
            elif scan_guard.acquire(blocking=False):
                scanning.set()
                # not a daemon: quitting must never cut a whole-file transfer short
                threading.Thread(target=scan, name="ps3-library", daemon=False).start()
        waiting = approvals.pending()
        rows = [hosted_row(row, waiting) for row in client.read_queue() if ID.fullmatch(row["cloud_id"])]
        known = {r["cloud_id"] for r in rows}
        rows += [{"cloud_id": k, "status": "Error", "qa_summary": REJECTED, "shortname": "", "reference": ""}
                 for k in rejected() if k not in known]
        # Rotate through history so the API's snapshot limit never blocks new imports.
        # Each batch is repeated on later cycles if a report fails in transit.
        if cursor >= len(rows):
            cursor = 0
        batch = rows[cursor:cursor + 500]
        cursor += len(batch)
        # allow_install tells the hosted page it may *ask* for installs; each one still waits
        # for the owner's approval on this PC (rb3f.approvals)
        result = {"rows": batch, "console": state, "allow_install": True,
                  "busy": scanning.is_set() or consolelock.install_locked(),
                  "inventory": "Reading PS3 song metadata…" if scanning.is_set() else scan_status}
        if request.args.get("library") or refreshed.is_set():
            result["playtest_cursor"] = playtests.cursor()
            refreshed.clear()
            songs = [hosted_song(item) for item in library()]
            # A fresh checkout or offline console is not an authoritative empty library.
            if songs:
                result["songs"] = songs
        return jsonify(result)

    @app.post("/api/link/install/<cloud_id>")
    def install_request(cloud_id):
        """Record that the hosted page asked for this install. Never touches the console."""
        if not ID.fullmatch(cloud_id):
            abort(400, "Invalid request identifier.")
        row = next((r for r in client.read_queue() if r["cloud_id"] == cloud_id), None)
        if row is None:
            abort(409, "Only completed packages can be installed.")
        try:
            slug = approvals.resolve(row)
        except approvals.Refused as e:
            print(f"[songbook] install request for row {row['row_id']} refused: {e}", flush=True)
            abort(409, "Only completed, validated packages built by this factory can be installed.")
        if approvals.request(row, slug):
            print(f"[songbook] Install requested from Songbook: {row['title']} - {row['artist']} (queue row "
                  f"{row['row_id']}). To install it, run on this PC:  rb3f sheets approve {row['row_id']}", flush=True)
        return jsonify(pending=True), 202
