"""Bounded, on-demand previews and thumbnails from Waldo projects.

Only opaque selectors from the current library can reach this adapter. No remote
paths, time offsets, external media, tags or full recordings cross the link.
"""
from __future__ import annotations

import hashlib
import io
import logging
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

from PIL import Image

from rb3f import config

log = logging.getLogger(__name__)
LIMIT = 12 * 1024 * 1024


def _safe(path: Path) -> bool:
    return (path.is_file() and not path.is_symlink()
            and path.resolve().is_relative_to(config.SONGS.resolve()))


def _picture(source):
    import mutagen

    audio = mutagen.File(source)
    tags = getattr(audio, "tags", None) or {}
    pictures = getattr(audio, "pictures", None) or [tags[k] for k in tags if str(k).startswith("APIC:")]
    if pictures:
        return next((p for p in pictures if p.type == 3), pictures[0]).data
    if tags.get("covr"):
        return bytes(tags["covr"][0])
    return None


@lru_cache(maxsize=256)
def _thumb(files):
    for path, _, _, embedded in files:
        try:
            if not _safe(path):
                continue
            if embedded:
                data = _picture(path)
            else:
                with path.open("rb") as file:
                    data = file.read(LIMIT + 1)
            if not data or len(data) > LIMIT:
                continue
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as im:
                if im.width * im.height > 24000000:
                    continue
                im.thumbnail((320, 320))
                buf = io.BytesIO()
                im.convert("RGB").save(buf, "JPEG", quality=84)
                return buf.getvalue()
        except Exception as exc:
            # Bad tags or art must not stop the Onyx fallback or queue sync.
            log.debug("Skipping artwork (%s)", type(exc).__name__)
    return None


@lru_cache(maxsize=32)
def _clip(files):
    path = files[0][0]
    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    length = min(15, duration / 2)
    if length < 0.5:
        return None
    cmd = [config.ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
           "-f", "wav", "-ss", str(duration / 3), "-i", str(path), "-t", str(length),
           "-map", "0:a:0", "-map_metadata", "-1", "-vn", "-ac", "2", "-ar", "44100",
           "-af", f"afade=t=in:d=0.15,afade=t=out:st={length - 0.4}:d=0.4",
           "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"]
    return subprocess.run(cmd, capture_output=True, timeout=15, check=True).stdout


class LibraryMedia:
    def __init__(self):
        self.assets = {}

    def describe(self, row, item):
        slug = row.get("slug")
        if not slug or Path(slug).name != slug or slug in (".", ".."):
            return
        root = config.song_dir(slug)
        try:
            song = config.load_song(slug)
            sources = [p for p in (root / "audio").glob("source.*") if _safe(p)]
            cover = root / "onyx/cover.png"
            artwork = [(p, True) for p in sources]
            if song.get("cover"):
                artwork.insert(0, (cover, False))
            else:
                artwork.append((cover, False))
            waves = [(root / "audio" / name, False) for name in ("decoded.wav", "mix.wav")]
            for kind, candidates in (("cover", artwork), ("preview", waves)):
                files = []
                for path, embedded in candidates:
                    if _safe(path):
                        st = path.stat()
                        files.append((path, st.st_size, st.st_mtime_ns, embedded))
                        if kind == "preview":
                            break
                if not files:
                    continue
                revision = (item["play_id"], kind, [(p.name, *meta) for p, *meta in files])
                token = hashlib.sha256(repr(revision).encode()).hexdigest()[:24]
                self.assets[kind, token] = tuple(files)
                item[kind] = token
        except (ValueError, OSError, RuntimeError):
            log.debug("Media not available for this project")

    def read(self, kind, token):
        files = self.assets.get((kind, token))
        if not files:
            return None
        try:
            for path, size, mtime, _ in files:
                stat = path.stat()
                if not _safe(path) or (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                    return None
            return _thumb(files) if kind == "cover" else _clip(files)
        except (OSError, RuntimeError, EOFError, ValueError, wave.Error, subprocess.SubprocessError) as exc:
            log.warning("Cannot prepare %s (%s)", kind, type(exc).__name__)
            return None
