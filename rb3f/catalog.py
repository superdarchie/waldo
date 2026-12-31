"""One song index for Sheets and the mobile library. No console access or lyric text."""
from __future__ import annotations

import logging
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


def chart_stats(chart: Chart) -> dict:
    """Count Expert onsets (one per chord), distinct shapes/pitches and solos."""
    parts = {}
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
            shapes = {n.pitch for n in notes if n.pitch is not None and not set(n.flags) & {"#", "^"}}
        else:
            notes = part.diffs.get("X", [])
            shapes = {g.lanes for g in notes}
        if notes:
            parts[name] = {"notes": len(notes), "unique": len(shapes),
                           "nps": round(len(notes) / seconds, 2) if seconds > 0 else None,
                           "solos": len(getattr(part, "solos", []))}
    voices = sum(bool(getattr(chart.parts.get(k), "notes", [])) for k in ("vocals", "harm2", "harm3"))
    return {"stats": parts, "vocal_parts": voices, "sections": len(chart.sections),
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
