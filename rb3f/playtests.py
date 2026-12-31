"""Household vocal playtests. Only bounded timestamps and enumerated choices cross the link."""
from __future__ import annotations

from contextlib import closing
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from rb3f import config

PARTS = ("vocals", "harm1", "harm2", "harm3")
ISSUES = ("great", "early", "late", "pitch", "missing", "talky", "handoff", "harmony", "breath")
COLUMNS = ("song", "at_s", "part", "issue", "revision")


def identity(row):
    keys = ("folder", "shortname") if row.get("shortname") else ("artist", "title", "album", "song_id")
    raw = json.dumps([row.get(k) for k in keys], ensure_ascii=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _stamp(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


@lru_cache(maxsize=512)
def _quality(chart, stamp, files):
    from rb3f.model import Chart
    from rb3f.vocals.check import vocals_hash

    revision = vocals_hash(Chart.load(chart))
    summary = {"revision": revision}
    for path, modified in sorted(files, key=lambda x: -x[1]):
        if not modified or modified < stamp:
            continue
        report = config.load_json(path)
        if report.get("source") != "chart" or report.get("chart_vocals_hash") != revision:
            continue
        metrics = report.get("playability", {})
        fields = ("octave_folded_voiced_recall", "voiced_without_note_s", "talky_s", "voiced_s")
        if not all(k in metrics for k in fields):
            continue
        numbers = {k: metrics[k] for k in fields}
        if not all(v is None or type(v) in (float, int) and math.isfinite(v) for v in numbers.values()):
            continue
        if not numbers["voiced_s"]:
            continue
        times = [t for t in report.get("comparison_times", []) if type(t) is int and 0 <= t <= 86400]
        times.extend(int(w["t0"]) for w in report.get("windows", []) if w.get("flags"))
        summary["quality"] = dict(numbers, review_times=list(dict.fromkeys(times))[:6])
        break
    return summary


def phone_fields(row):
    fields = {"play_id": identity(row)}
    slug = row.get("slug")
    if slug and Path(slug).name == slug and slug != "..":
        root = config.song_dir(slug)
        cp = root / "chart/chart.json"
        try:
            if cp.is_file() and cp.resolve().is_relative_to(config.SONGS.resolve()):
                files = (root / "qa/vocals/check.json", root / "qa/vocals_compare/current/check.json")
                fields.update(_quality(cp, _stamp(cp), tuple((p, _stamp(p)) for p in files)))
        except (OSError, ValueError, KeyError, AttributeError, TypeError, OverflowError):
            # An old or partially written check must not block the library sync.
            pass
    return fields


def valid(row, seconds=None):
    return (isinstance(row, dict) and isinstance(row.get("song"), str)
            and re.fullmatch("[a-f0-9]{24}", row["song"]) is not None
            and isinstance(row.get("revision"), str) and re.fullmatch("(?:[a-f0-9]{16})?", row["revision"]) is not None
            and row.get("part") in PARTS and row.get("issue") in ISSUES
            and type(row.get("at_s")) is int and 0 <= row["at_s"] <= min(seconds or 86400, 86400))


def _path():
    return config.CORPUS / "playtests.sqlite3"


def _open():
    config.CORPUS.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(_path())
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS flags
                (id INTEGER PRIMARY KEY, remote INTEGER UNIQUE, song TEXT, at_s INTEGER,
                 part TEXT, issue TEXT, revision TEXT)""")
    return db


def add(rows, *, remote=False):
    allowed = set(COLUMNS) | ({"id"} if remote else set())
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("Invalid batch")
    values = []
    for row in rows:
        if not valid(row) or set(row) != allowed:
            raise ValueError("Invalid playtest")
        key = row.get("id")
        if remote and (type(key) is not int or not 0 < key <= 2**53 - 1):
            raise ValueError("Invalid remote identifier")
        values.append((key, *(row[k] for k in COLUMNS)))
    with closing(_open()) as db, db:
        db.executemany("""INSERT INTO flags(remote,song,at_s,part,issue,revision)
                          VALUES(?,?,?,?,?,?) ON CONFLICT(remote) DO NOTHING""", values)


def cursor():
    if not _path().exists():
        return 0
    with closing(_open()) as db:
        return db.execute("SELECT COALESCE(MAX(remote),0) FROM flags").fetchone()[0]


def history(key):
    if not _path().exists():
        return []
    with closing(_open()) as db:
        return [dict(r) for r in db.execute(
            "SELECT at_s,part,issue,revision FROM flags WHERE song=? ORDER BY id DESC LIMIT 100", (key,))]


def for_song(song):
    build = config.load_json(song / "dist/build.json", default={})
    return history(identity({"shortname": build.get("shortname") or song.name, "folder": build.get("folder")}))
