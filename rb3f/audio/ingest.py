"""`rb3f new`: create songs/<slug>/ from a local media file."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from rb3f import config
from rb3f.audio import SR, Paths


def decode_to_wav(src: Path, dst: Path, sr: int = SR) -> None:
    """Decode any audio/video container to 16-bit stereo WAV at `sr` (first audio stream)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    cmd = [config.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        raise SystemExit(f"ffmpeg could not decode {src}:\n{r.stderr.strip()[-2000:]}")
    tmp.replace(dst)


def new_song(media: str, title: str, artist: str, album: str | None = None, year: int | None = None,
             genre: str | None = None, cover: str | None = None, lyrics: str | None = None,
             slug: str | None = None, force: bool = False) -> str:
    src = Path(media)
    if not src.is_file():
        raise SystemExit(f"input file not found: {src} (input must be a local file)")
    slug = slug or config.slugify(title, artist)
    p = Paths(slug)
    if (p.root / "song.json").exists() and not force:
        raise SystemExit(f"songs/{slug} already exists (use --force to re-ingest)")
    p.audio.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower() or ".bin"
    dst = p.audio / f"source{ext}"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    decode_to_wav(dst, p.decoded)

    cover_rel = None
    if cover:
        c = Path(cover)
        if not c.is_file():
            raise SystemExit(f"cover not found: {c}")
        shutil.copy2(c, p.root / f"cover{c.suffix.lower()}")
        cover_rel = f"cover{c.suffix.lower()}"
    lyrics_source = "none"
    if lyrics:
        lp = Path(lyrics)
        if not lp.is_file():
            raise SystemExit(f"lyrics file not found: {lp}")
        shutil.copy2(lp, p.root / "lyrics.txt")
        lyrics_source = "file"
    else:
        # convention: lyrics.txt next to the audio file
        side = src.with_name("lyrics.txt")
        if side.is_file():
            shutil.copy2(side, p.root / "lyrics.txt")
            lyrics_source = "file"

    import soundfile as sf

    info = sf.info(str(p.decoded))
    song = config.load_json(p.root / "song.json", default={}) if (p.root / "song.json").exists() else {}
    song.update({
        "slug": slug, "title": title, "artist": artist, "album": album, "year": year,
        "genre": genre, "sub_genre": song.get("sub_genre"), "vocal_gender": song.get("vocal_gender"),
        "song_id": song.get("song_id"), "author": song.get("author") or config.load_config().get("author"),
        "source_file": f"audio/source{ext}", "source_name": src.name, "cover": cover_rel,
        "lyrics_source": lyrics_source, "source_duration": round(info.frames / info.samplerate, 3),
        "stages": song.get("stages", {}),
    })
    config.save_json(p.root / "song.json", song)
    config.mark_stage(slug, "new", f"decoded {song['source_duration']} s to audio/decoded.wav")
    print(f"created songs/{slug} ({song['source_duration']:.1f} s)")
    return slug
