"""Files that come with a recording (lyrics, an uploaded cover) and local MP3 export."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from rb3f import config

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".mp4", ".mkv", ".mov", ".webm"}
MODES = ("Song", "Song + MP3", "Media")


UPLOAD_MANIFEST = "upload.json"     # written by the factory (rb3f.mobile) into each upload folder


def sidecars(src: Path) -> dict:
    """Lyrics the owner keeps next to a recording. Prefer per-track files (`Track.lyrics.txt`,
    `Track.txt`); a plain `lyrics.txt` counts only when it is the folder's one recording, so a
    shared folder's lyrics.txt never leaks to other tracks.

    Images next to a recording are never picked up: in a music library they are album
    artwork. A cover is used only when given explicitly (`rb3f new --cover`, or a file a
    requester uploaded as the cover through Songbook, see `uploaded_cover`)."""
    lyrics = [src.with_suffix(".lyrics.txt"), src.with_suffix(".txt")]
    shared = src.with_name("lyrics.txt")
    if shared.is_file() and not any(f != src and f.suffix.lower() in AUDIO_EXTS for f in src.parent.iterdir()):
        lyrics.append(shared)
    return {"lyrics": next((str(p) for p in lyrics if p.is_file()), None)}


def uploaded_cover(src: Path) -> str | None:
    """The cover a requester explicitly uploaded with this recording through Songbook, if any.

    Only a folder the factory itself created for an upload (input/mobile/<random>/) with the
    factory's manifest naming its own re-encoded cover.png counts; nothing else is trusted."""
    try:
        folder = Path(src).parent
        if folder.parent.resolve() != (config.INPUT / "mobile").resolve() or not Path(src).name.startswith("track."):
            return None
        manifest = config.load_json(folder / UPLOAD_MANIFEST, default={})
    except (OSError, ValueError):
        return None
    cover = folder / "cover.png"
    return str(cover) if isinstance(manifest, dict) and manifest.get("cover") == cover.name and cover.is_file() else None


def export_mp3(src: Path, title: str, artist: str) -> Path:
    """Keep the original for charting. Publish only complete MP3 files."""
    dest = config.DIST / "media"
    dest.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    with src.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    out = dest / f"{config.slugify(title, artist)}-{digest.hexdigest()[:12]}.mp3"
    if out.is_file():
        return out
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / "audio.mp3"
        if src.suffix.lower() == ".mp3":
            from mutagen.mp3 import MP3

            MP3(src)  # reject corrupt uploads before marking them exported
            shutil.copyfile(src, path)
        else:
            cmd = [config.ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
                   "-i", str(src), "-map", "0:a:0", "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(path)]
            if subprocess.run(cmd, capture_output=True).returncode:
                raise ValueError("Cannot convert this file to MP3. Check that it has an audio track.")
        os.replace(path, out)
    return out


def embedded_lyrics(src: Path) -> str:
    """Read plain lyrics supplied in the owner's ID3, MP4 or Vorbis tags, if present."""
    import mutagen

    try:
        media = mutagen.File(str(src))
        tags = getattr(media, "tags", None)
        if tags:
            for name in tags.keys():
                if name.startswith("USLT:") or name.lower() in ("lyrics", "unsyncedlyrics", "©lyr"):
                    value = tags[name]
                    if isinstance(value, list):
                        value = value[0]
                    text = getattr(value, "text", value)
                    if isinstance(text, str) and text.strip():
                        return text.strip()
    except (mutagen.MutagenError, OSError, IndexError, ValueError):
        pass
    return ""
