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
    # -protocol_whitelist file: a crafted upload (playlist, concat script) cannot make ffmpeg open
    # a network or other non-file input.
    cmd = [config.ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-protocol_whitelist", "file", "-i", str(src),
           "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        raise SystemExit(f"ffmpeg could not decode {src}:\n{r.stderr.strip()[-2000:]}")
    tmp.replace(dst)


VOCAL_GENDERS = ("male", "female")


def set_vocal_gender(song: dict, value: str | None) -> bool:
    """Record a user-stated lead-singer gender in a song.json dict. `vocal_gender_source: "user"`
    marks it as stated: `rb3f vocals` keeps a set value (it only writes `vocal_gender_suggested`)
    and `rb3f validate` reports a value that was guessed instead. Returns True when changed."""
    v = (value or "").strip().lower()
    if v not in VOCAL_GENDERS:
        if v:
            raise SystemExit(f"vocal gender must be one of {', '.join(VOCAL_GENDERS)}, not {value!r}")
        return False
    changed = song.get("vocal_gender") != v or song.get("vocal_gender_source") != "user"
    song["vocal_gender"] = v
    song["vocal_gender_source"] = "user"
    return changed


def new_song(media: str, title: str, artist: str, album: str | None = None, year: int | None = None,
             genre: str | None = None, cover: str | None = None, lyrics: str | None = None,
             slug: str | None = None, force: bool = False, vocal_gender: str | None = None) -> str:
    src = Path(media)
    if not src.is_file():
        raise SystemExit(f"input file not found: {src} (input must be a local file)")
    from rb3f.catalog import safe_slug

    slug = safe_slug(slug or config.slugify(title, artist))     # never a Windows device name
    p = Paths(slug)
    if (p.root / "song.json").exists() and not force:
        raise SystemExit(f"songs/{slug} already exists (use --force to re-ingest)")
    p.audio.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower() or ".bin"
    dst = p.audio / f"source{ext}"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    decode_to_wav(dst, p.decoded)

    from rb3f.intake import embedded_lyrics, sidecars

    # Lyrics: --lyrics, else a per-track file next to the audio (or a lyrics.txt that is alone
    # with this one recording), else the file's own plain lyrics tag. Cover: only --cover (an
    # image next to the audio is album artwork, never adopted; see rb3f.intake.sidecars).
    lyrics = lyrics or sidecars(src)["lyrics"]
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
    elif text := embedded_lyrics(src):
        (p.root / "lyrics.txt").write_text(text, encoding="utf-8")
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
    if vocal_gender:
        set_vocal_gender(song, vocal_gender)
    config.save_json(p.root / "song.json", song)
    config.mark_stage(slug, "new", f"decoded {song['source_duration']} s to audio/decoded.wav")
    print(f"created songs/{slug} ({song['source_duration']:.1f} s)")
    return slug
