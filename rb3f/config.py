"""Shared paths, config and small file helpers for the RB3 custom factory."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import yaml


def _project_root(checkout: Path, alias: Path) -> Path:
    """Use the short Windows drive only while it maps to this exact factory."""
    try:
        if alias.is_absolute() and alias.samefile(checkout):
            return alias
    except OSError:
        # The optional subst drive can be absent or still point at an old location.
        pass
    return checkout


ROOT = _project_root(Path(__file__).resolve().parent.parent, Path("R:/"))

SONGS = ROOT / "songs"
CORPUS = ROOT / "corpus"
INPUT = ROOT / "input"
DIST = ROOT / "dist"
TOOLS = ROOT / "tools"
ONYX = TOOLS / "onyx" / "onyx.exe"
CONFIG_FILE = ROOT / "config.yaml"

DEFAULTS: dict[str, Any] = {
    "ps3": {"ip": "10.0.0.246", "ftp_port": 21, "game_dir": "/dev_hdd0/game/BLUS30463",
            "packages_dir": "/dev_hdd0/packages", "webman_install": "install.ps3"},
    "song_id": {"min": 1950000000, "max": 1999999999},
    "audio": {"sample_rate": 44100, "min_lead_in_sec": 3.0, "tail_silence_sec": 4.0},
    "author": "RB3 Custom Factory",
    "music_library": [],          # folders searched for a queued song's audio file
    "drive_folder_id": "",        # optional shared folder of user-provided files
    "google_sheets": {"enabled": False, "spreadsheet_id": "", "credentials_file": "credentials/google_service_account.json",
                      "library_tab": "Library", "queue_tab": "Request Queue"},
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config() -> dict:
    if CONFIG_FILE.exists():
        return _merge(DEFAULTS, yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {})
    return dict(DEFAULTS)


def ffmpeg_exe() -> str:
    """Path to an ffmpeg binary (bundled with the imageio-ffmpeg wheel)."""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def slugify(title: str, artist: str = "") -> str:
    s = re.sub(r"[^a-z0-9]+", "", f"{title}".lower())
    a = re.sub(r"[^a-z0-9]+", "", f"{artist}".lower())
    return (f"{s}_{a}" if a else s)[:40] or "song"


def song_dir(slug: str) -> Path:
    return SONGS / slug


def load_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        if default is not None:
            return default
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(path: str | Path, obj: Any, indent: int | None = 1) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def load_song(slug: str) -> dict:
    return load_json(song_dir(slug) / "song.json")


def save_song(slug: str, song: dict) -> None:
    save_json(song_dir(slug) / "song.json", song)


def mark_stage(slug: str, stage: str, notes: str = "", done: bool = True) -> None:
    song = load_song(slug)
    song.setdefault("stages", {})[stage] = {"done": done, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "notes": notes}
    save_song(slug, song)
