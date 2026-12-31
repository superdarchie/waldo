"""One song index for Sheets and the mobile library. No console access or lyric text."""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rb3f import config, dta
from rb3f.model import Chart, VocalPart

PARTS = ("guitar", "bass", "drums", "keys", "vocals")
RANK_KEYS = ("guitar", "bass", "drum", "keys", "vocals")
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- difficulty tiers
# One place for the rank -> 0-6 tier conversion. Lower bounds of tiers 0..6 (Warmup ..
# Impossible), from the [CUSTPROJ] table in research/rb3_authoring_reference.md section 8
# (the two published sets conflict; this one was read directly from its page). Keys has no
# published cutoffs, so it reuses the guitar table (documented approximation). Rank 0 = part absent.
TIER_CUTOFFS = {
    "guitar": [1, 145, 194, 247, 301, 354, 406],
    "bass": [1, 166, 220, 259, 298, 349, 401],
    "drum": [1, 133, 169, 208, 294, 349, 401],
    "vocals": [1, 139, 180, 220, 259, 298, 373],
    "keys": [1, 145, 194, 247, 301, 354, 406],
}


def rank_to_tier(rank, instrument: str) -> int | None:
    """0-6 difficulty tier for a raw rank number, or None if the part is absent (rank 0)."""
    try:
        rank = int(rank or 0)
    except (TypeError, ValueError):
        return None
    if rank <= 0:
        return None
    return sum(1 for c in TIER_CUTOFFS[instrument][1:] if rank >= c)


def _pace(notes, tm, seconds: float) -> dict:
    """Time distinct attacks using the real tempo map. Release gaps include internal rests,
    exclude the intro/outro and stay zero while *any* previous sustain is sounding."""
    ends = {}
    for note in notes:
        ends[note.tick] = max(ends.get(note.tick, note.tick), note.tick + getattr(note, "dur", 0))
    ticks = sorted(ends)
    times = [tm.tick_to_sec(t) for t in ticks]
    released = ticks[0]
    idle = 0.0
    for tick, t in zip(ticks, times):
        if tick > released:
            idle += t - tm.tick_to_sec(released)
        released = max(released, ends[tick])

    def peak(width):
        # Sliding half-open windows. Round away tempo integration noise at the far edge.
        left = count = first = 0
        for right, time in enumerate(times):
            while time - times[left] >= width - 1e-8:
                left += 1
            if right - left + 1 > count:
                count, first = right - left + 1, left
        return count, round(times[first], 3)

    n = len(times)
    run, at = peak(5)
    return {"nps": round(n / seconds, 2) if seconds > 0 else None,
            "idle_ms": round(1000 * idle / (n - 1)) if n > 1 else None,
            "burst": peak(1)[0], "run_nps": run / 5, "at_s": at}


def chart_stats(chart: Chart) -> dict:
    """Count Expert onsets (one per chord), distinct shapes/pitches and solos."""
    parts, pace = {}, {}
    tm = chart.tempo()
    start = chart.events.music_start or 0
    end = chart.events.music_end or chart.events.end or chart.last_content_tick()
    seconds = tm.tick_to_sec(end) - tm.tick_to_sec(start)
    for name in PARTS:
        part = chart.parts.get(name)
        if not part:
            continue
        if isinstance(part, VocalPart):
            notes = part.notes
            levels = {"X": notes}  # Solo vocals use the same chart at both difficulties.
            shapes = {n.pitch for n in notes if n.pitch is not None and not set(n.flags) & {"#", "^"}}
        else:
            levels = part.diffs
            notes = part.diffs.get("X", [])
            shapes = {g.lanes for g in notes}
        measured = {k: _pace(levels[k], tm, seconds) for k in ("X", "H") if levels.get(k)}
        if measured:
            pace[name] = measured
        if notes:
            parts[name] = {"notes": len(notes), "unique": len(shapes),
                           "nps": round(len(notes) / seconds, 2) if seconds > 0 else None,
                           "solos": len(getattr(part, "solos", []))}
    voices = sum(bool(getattr(chart.parts.get(k), "notes", [])) for k in ("vocals", "harm2", "harm3"))
    return {"stats": parts, "pace": pace, "vocal_parts": voices, "sections": len(chart.sections),
            "seconds": round(seconds) if seconds > 0 else None}


@lru_cache(maxsize=1024)
def _stats(path: Path, mtime_ns: int, size: int) -> dict:
    # Cache only counts, never the chart, and invalidate on edits.
    try:
        if path.suffix == ".mid":
            from rb3f.midi_io import read_midi
            return chart_stats(read_midi(path))
        return chart_stats(Chart.load(path))
    except Exception as e:
        log.warning("Cannot read chart %s (%s)", path.name, type(e).__name__)
        return {}


def enrich(row: dict) -> dict:

    rec = dict(row)
    paths = []
    slug = rec.get("slug")
    if slug and Path(slug).name == slug and slug != "..":
        paths.append(config.song_dir(slug) / "chart" / "chart.json")
    if rec.get("mid"):
        paths.append(config.CORPUS / "mid" / Path(rec["mid"]).name)
    # A fresh metadata scan may not have a mid field yet. Use an existing, unambiguous
    # local chart if available. Never fetch console assets or infer speeds from ranks.
    if rec.get("folder") and rec.get("shortname"):
        filename = f"{rec['folder']}__{rec['shortname']}.mid"
        if Path(filename).name == filename and ":" not in filename and "\\" not in filename:
            paths.append(config.CORPUS / "mid" / filename)
    for path in paths:
        if path.is_file():
            info = path.stat()
            metrics = _stats(path, info.st_mtime_ns, info.st_size)
            if metrics:
                rec.update(metrics)
                break
    rank = rec.get("rank") or {}
    tiers = {name: rank_to_tier(rank.get(key), key) for name, key in zip(PARTS, RANK_KEYS)}
    stats = rec.get("stats", {})
    if rec.get("vocal_parts") is None:
        rec["vocal_parts"] = int(tiers["vocals"] is not None)
    rec["harmony"] = int(rec["vocal_parts"]) >= 2
    rec["difficulty"] = tiers
    rec["seconds"] = rec.get("seconds") or round((rec.get("song_length_ms") or 0) / 1000) or None
    # The busiest part is a chart statistic, not a guess about the loudest stem.
    peak = max((p["notes"] for p in stats.values()), default=0)
    rec["busiest"] = [name for name, part in stats.items() if part["notes"] == peak]
    rec["solo_parts"] = [name for name, part in stats.items() if part["solos"]]
    return rec


def built_record(slug: str, song: dict, build: dict) -> dict:
    """Use the actual packaged DTA for ranks and harmony count."""
    metadata = dta.summarize(build.get("dta") or {})
    for key in ("title", "artist", "album", "year", "genre", "author", "song_id"):
        metadata[key] = metadata.get(key) or song.get(key)
    return {**metadata, "slug": slug, "shortname": build.get("shortname") or slug,
            "song_id": build.get("song_id") or metadata["song_id"], "folder": build.get("folder"),
            "state": "Built", "lyrics_source": song.get("lyrics_source"), "origin": "rb3f"}


# --------------------------------------------------------------------------- one song, one folder
def _key(text) -> str:
    """Case-, accent- and punctuation-insensitive form of a title or artist."""
    text = "".join(c for c in unicodedata.normalize("NFKD", str(text or "")).casefold()
                   if not unicodedata.combining(c))
    return " ".join(re.sub(r"[\W_]+", " ", text.replace("&", " and ")).split())


def _matches(rec: dict, title: str, artist: str) -> bool:
    return _key(rec.get("title")) == _key(title) and (not _key(artist) or _key(rec.get("artist")) == _key(artist))


def factory_songs(title: str, artist: str = "") -> list[str]:
    """Slugs of the songs/ projects for this title (and artist, when one is given)."""
    if not _key(title):
        return []
    hits = []
    for path in sorted(config.SONGS.glob("*/song.json")):
        try:
            song = config.load_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(song, dict) and _matches(song, title, artist):
            hits.append(path.parent.name)
    return hits


def console_songs(title: str, artist: str = "") -> list[dict]:
    """Entries of the console inventory (corpus/library.json) for this title (and artist)."""
    if not _key(title):
        return []
    rows = config.load_json(config.CORPUS / "library.json", default=[])
    return [r for r in rows if isinstance(r, dict) and _matches(r, title, artist)]


_DEVICE_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def safe_slug(slug: str) -> str:
    """Windows device names (con, nul, com1, ...) are not usable as folder names."""
    return slug + "_song" if slug.lower() in _DEVICE_NAMES else slug


def unique_slug(title: str, artist: str = "") -> str:
    """A songs/ folder name nobody uses yet. Two songs that slugify alike never share a folder."""
    base = safe_slug(config.slugify(title, artist))
    if not config.song_dir(base).exists():
        return base
    for n in range(2, 10000):
        slug = f"{base[:34]}_{n}"
        if not config.song_dir(slug).exists():
            return slug
    raise RuntimeError("no free song folder name")


def arranged(slug: str) -> bool:
    """Hand-arranged (chart/notes_*.md or chart/review.md): same test as rb3f.audio.beats.arranged_markers."""
    chart = config.song_dir(slug) / "chart"
    return chart.is_dir() and bool(list(chart.glob("notes_*.md")) or list(chart.glob("review.md")))


@dataclass
class Link:
    """What a request for a song that may already exist turns into (see `link_request`)."""
    kind: str               # built | console | resume | busy | ambiguous
    slug: str | None = None
    shortname: str = ""
    installed: bool = False


def link_request(title: str, artist: str = "") -> Link | None:
    """Tie a request to the song it names when that song already exists. None: a new song.

    * built - a songs/ project with a complete, validated build: no stage runs again.
    * resume - a project an earlier queue request created that has not finished (no
      hand-arranging): the pipeline continues from its first unfinished stage.
    * busy - any other project (made by hand, hand-arranged, or the owner's work in progress):
      nothing runs; the request waits until the owner finishes it.
    * console - not a project here but already in the console inventory.
    * ambiguous - a title-only request that fits several songs.
    A request never creates a second folder for an existing song, so it never gets a second
    song ID either (IDs come only from rb3f.ps3.allocate_song_id() at build time).
    """
    from rb3f import installcheck

    slugs = factory_songs(title, artist)
    if len(slugs) > 1:
        return Link("ambiguous")
    console = console_songs(title, artist)
    if console:
        if not _key(artist):
            artists = {_key(r.get("artist")) for r in console}
            if slugs:
                artists.add(_key(config.load_song(slugs[0]).get("artist")))
            if len(artists) > 1:
                return Link("ambiguous")
        # Avoid resuming an older project if another copy is already installed.
        return Link("console", installed=True, shortname=console[0].get("shortname") or "")
    if slugs:
        slug = slugs[0]
        if not installcheck.qa_problems(slug) and not installcheck.package_problems(slug, verify_hash=False):
            build = config.load_json(config.song_dir(slug) / "dist" / "build.json")
            installed = {(r.get("folder"), r.get("shortname"))
                         for r in config.load_json(config.CORPUS / "library.json", default=[]) if isinstance(r, dict)}
            short = build.get("shortname") or ""
            return Link("built", slug, short, (build.get("folder"), short) in installed)
        song = config.load_song(slug)
        if song.get("request_origin") == "queue" and not arranged(slug):
            return Link("resume", slug)
        return Link("busy", slug)
    return None


def records() -> list[dict]:
    """Include packages made outside the queue. Prefer console metadata after installation."""
    rows = [dict(r, state="Installed") for r in config.load_json(config.CORPUS / "library.json", default=[])]
    installed = {(r.get("folder"), r.get("shortname")): r for r in rows}
    for path in sorted(config.SONGS.glob("*/dist/build.json")):
        slug = path.parents[1].name
        try:
            build = config.load_json(path)
            song = config.load_song(slug)
            row = built_record(slug, song, build)
        except (OSError, ValueError, TypeError, AttributeError) as e:
            log.warning("Cannot read build for %s (%s)", slug, type(e).__name__)
            continue
        existing = installed.get((row["folder"], row["shortname"]))
        if existing is not None:
            existing.update(slug=slug, origin="rb3f", lyrics_source=row["lyrics_source"])
        else:
            rows.append(row)
    return [enrich(r) for r in rows]
