"""Songbook installs: requested from the hosted page, approved and carried out on this PC only.

The hosted Songbook (and anything holding the pairing token) can only *ask*: the paired tab's
`POST /api/link/install/<id>` records a pending request in tmp/songbook/installs.json and never
touches the console. The owner approves one request at a time on the factory PC with
`rb3f sheets approve [ROW]`, a separate local command that reads that file and the local
queue, shows what will be installed and asks for "yes". Only that command opens the console:
under the shared console lock it checks a private copy of the package (rb3f.installcheck) and
installs exactly that copy. No HTTP route of the local server can install anything, an approval
is used once, and a request expires after two hours.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from rb3f import config, consolelock, installcheck, ps3

INSTALLABLE = ("Built", "Install failed")
EXPIRES = 2 * 3600          # seconds; the hosted page says a request is valid for two hours
# Notes without paths or names; the hosted page shows exactly these (rb3f.connected).
WAITING = "Waiting for the owner to approve the install on the factory computer."
CONSOLE_BUSY = "The PS3 was busy with another job. Ask again later."
REFUSED = "This package cannot be installed. The owner will check it."
DECLINED = "The owner did not approve this install."
INSTALLING = "Installing on the PS3."
INSTALLED = "Verified installed files and song metadata on the PS3."
FAILED = "The install did not finish. The owner will check the console."
PUBLIC_NOTES = {WAITING, CONSOLE_BUSY, REFUSED, DECLINED, INSTALLING, INSTALLED, FAILED}


class Refused(Exception):
    """This request cannot be installed (the reason stays on this PC)."""


def _path() -> Path:
    return consolelock.tmp_dir() / "songbook" / "installs.json"


def _lock():
    from filelock import FileLock

    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path) + ".lock", timeout=15)


def _load() -> tuple[dict, bool]:
    """(state, stamped): requests from before timestamps existed count as just arrived."""
    try:
        data = config.load_json(_path(), default={})
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    if "pending" not in data:                       # first format: the pending map itself
        data = {"pending": data, "refused": {}}
    data.setdefault("refused", {})
    now, stamped = time.time(), False
    for item in data["pending"].values():
        if isinstance(item, dict) and not isinstance(item.get("at"), (int, float)):
            item["at"], stamped = now, True
    data["pending"] = {k: v for k, v in data["pending"].items()
                       if isinstance(v, dict) and now - float(v["at"]) < EXPIRES}
    return data, stamped


def _update(fn) -> bool:
    with _lock():
        data, _ = _load()
        changed = fn(data)
        config.save_json(_path(), data)
        return bool(changed)


def pending() -> dict:
    """cloud_id -> {row_id, title, artist, slug, requested, at}; expired requests are left out."""
    with _lock():
        data, stamped = _load()
        if stamped:
            config.save_json(_path(), data)
        return data["pending"]


def discard(cloud_id: str) -> None:
    _update(lambda d: d["pending"].pop(cloud_id, None) is not None)


def remember_refusal(slug: str, sha256: str | None) -> None:
    """Answer requests for this exact package (the one that was checked) with the same refusal,
    until the song is rebuilt. Only for refusals that would repeat (rb3f.installcheck.Refused
    `deterministic`); a temporary failure is never remembered."""
    if sha256:
        _update(lambda d: d["refused"].__setitem__(slug, sha256))


def resolve(row: dict) -> str:
    """The songs/ project this factory built for a queue row. Raises Refused.

    Nothing from the hosted side names it: the row's Shortname was written by this factory
    when it built (or linked) the song, and it must match exactly one songs/*/dist/build.json
    whose song.json has the row's title and artist."""
    from rb3f.catalog import _key

    if row.get("mode") == "Media" or row.get("status") not in INSTALLABLE or not row.get("shortname"):
        raise Refused("not a completed package")
    hits = []
    for path in sorted(config.SONGS.glob("*/dist/build.json")):
        slug = path.parents[1].name
        try:
            build = config.load_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(build, dict) and build.get("shortname") == row["shortname"] and build.get("slug") == slug:
            hits.append(slug)
    if len(hits) != 1:
        raise Refused(f"{len(hits)} factory builds have shortname {row['shortname']!r}")
    slug = hits[0]
    song = config.load_song(slug)
    if any(_key(song.get(k)) != _key(row.get(k)) for k in ("title", "artist") if row.get(k)):
        raise Refused(f"songs/{slug} is a different song")
    build = config.load_json(config.song_dir(slug) / "dist" / "build.json")
    if build.get("magma") != "require":
        raise Refused(f"songs/{slug} was not built with Magma checks")
    with _lock():
        refused = _load()[0]["refused"].get(slug)
    if refused and refused == build.get("sha256"):
        raise Refused(f"songs/{slug}: this build already failed the pre-install checks; rebuild it")
    problems = installcheck.qa_problems(slug) + installcheck.package_problems(slug, verify_hash=False)
    if problems:
        raise Refused("; ".join(problems))
    return slug


def request(row: dict, slug: str) -> bool:
    """Record a pending install request. True when it is new."""
    def add(data):
        if row["cloud_id"] in data["pending"]:
            return False
        data["pending"][row["cloud_id"]] = {"row_id": row["row_id"], "title": row["title"], "artist": row["artist"],
                                            "slug": slug, "requested": time.strftime("%Y-%m-%d %H:%M"),
                                            "at": time.time()}
        return True
    return _update(add)


def console():
    settings = config.load_config()["ps3"]
    return ps3.FtpConsole(settings["ip"], int(settings.get("ftp_port", 21)))


def install(client, row: dict, slug: str, *, wait: float = 600, quiet_seconds: float = 20, con_factory=None,
            say=print) -> str:
    """Install one approved request. Returns installed | refused | busy | failed.

    Under the console lock and pause flag (rb3f.consolelock): copy the package, check the copy
    (validation, unchanged package, end-of-song check), then rb3f.ps3.deploy installs exactly that
    copy (it also requires the XMB and never replaces an installed song). The approval is used up
    once the console is ours; when the console stays busy it is kept for another try."""
    rid = row["row_id"]
    got_link = False
    try:
        with consolelock.console_link(wait=wait, quiet_seconds=quiet_seconds) as held:
            got_link = True
            discard(row["cloud_id"])
            try:
                with installcheck.checked_package(slug) as (copy, sha):
                    client.set_status(rid, "Deploying", INSTALLING, expected=row)
                    con = (con_factory or console)()
                    try:
                        result = ps3.deploy(slug, con=con, pkg=copy, expect_sha256=sha, guard=held.check)
                    finally:
                        con.close()
            except installcheck.Refused as e:
                if e.deterministic:
                    remember_refusal(slug, e.sha256)
                client.set_status(rid, "Install failed", REFUSED, expected=row)
                say(f"[songbook] not installed: {e}")
                return "refused"
        if not result.get("installed"):
            raise ps3.DeployError("installation could not be confirmed")
    except consolelock.ConsoleBusy as exc:
        if got_link:                                 # the lock was lost part-way: stopped between files
            say(f"[songbook] install stopped: {exc}")
            client.set_status(rid, "Install failed", FAILED, expected=row)
            return "failed"
        say(f"[songbook] {exc}; the request stays pending. Approve it again later.")
        return "busy"
    except Exception as exc:  # noqa: BLE001 - reported locally, generic text in the queue
        say(f"[songbook] install failed: {type(exc).__name__}: {exc}")
        client.set_status(rid, "Install failed", FAILED, expected=row)
        return "failed"
    client.set_status(rid, "Installed", INSTALLED, expected=row)
    say(f"[songbook] installed songs/{slug}")
    return "installed"


def _left(item: dict) -> str:
    minutes = max(0, int((float(item.get("at", 0)) + EXPIRES - time.time()) // 60))
    return f"expires in {minutes // 60} h {minutes % 60:02d} min"


def approve(client, row_id: int | None = None, *, yes: bool = False, decline: bool = False, wait: float = 600,
            quiet_seconds: float = 20, ask=input, say=print, con_factory=None) -> int:
    """`rb3f sheets approve`: list pending requests, approve and run one (by queue row), or
    decline one."""
    waiting = pending()
    queue = {r["row_id"]: r for r in client.read_queue()}
    if row_id is None:
        if not waiting:
            say("No Songbook install requests are waiting.")
            return 0
        say("Install requests waiting for your approval (queue row: song):")
        for item in sorted(waiting.values(), key=lambda e: e["row_id"]):
            say(f"  {item['row_id']:>4}: {item['title']} - {item['artist']}  (asked {item['requested']}, {_left(item)})")
        if yes or decline or not sys.stdin or not sys.stdin.isatty():
            say("Run `rb3f sheets approve ROW` to install one (`--decline ROW` to refuse it).")
            return 0
        try:
            answer = ask("Row to install (Enter to quit): ").strip()
        except EOFError:
            answer = ""
        if not answer.isdigit():
            return 0
        row_id = int(answer)
    cloud_id, item = next(((k, v) for k, v in waiting.items() if v["row_id"] == row_id), (None, None))
    row = queue.get(row_id)
    if item is None:
        say(f"Row {row_id} has no install request waiting (requests expire after two hours).")
        return 1
    if row is None or row["cloud_id"] != cloud_id:
        discard(cloud_id)
        say(f"Row {row_id} changed since the request; it was dropped. Ask again from Songbook.")
        return 1
    if decline:
        discard(cloud_id)
        client.set_status(row_id, row["status"], DECLINED, expected=row)
        say(f"Declined: {row['title']} - {row['artist']}.")
        return 0
    try:
        slug = resolve(row)
        if slug != item["slug"]:
            raise Refused("the package changed since the request")
    except Refused as e:
        discard(cloud_id)
        client.set_status(row_id, "Install failed", REFUSED, expected=row)
        say(f"Not installable: {e}")
        return 1
    if not yes:
        try:
            reply = ask(f"Install '{row['title']}' by '{row['artist']}' (songs/{slug}) on the PS3 now? "
                        "Leave the console on the XMB. Type yes: ")
        except EOFError:
            reply = ""
        if reply.strip().lower() != "yes":
            say("Not installed. The request is still waiting (`--decline` refuses it).")
            return 1
    outcome = install(client, row, slug, wait=wait, quiet_seconds=quiet_seconds, say=say, con_factory=con_factory)
    return 0 if outcome == "installed" else 1
