"""`rb3f build <slug>`: songs/<slug>/ -> Onyx project (songs/<slug>/onyx/) -> PS3 .pkg.

Recipe established by experiment (see docs/BUILD_NOTES.md):

  * The Onyx project is song.yml + notes.mid + cover.png in songs/<slug>/onyx/, with the
    stems referenced as ../stems/<name>.wav (so the folder is a valid Onyx project in place).
  * Onyx canonicalises paths, which resolves the R: `subst` drive to the real 180-char path,
    and its gen/ tree then exceeds MAX_PATH ("openBinaryTempFile: invalid argument").  So the
    build itself runs on a mirror of onyx/ + stems/ under a short real directory
    (%TEMP%/rb3fb/<slug>/), and the .pkg is copied back.
  * PS3 package: `onyx debug song.yml gen/target/rb3/rb3-ps3.pkg` (hidden command; `onyx build`
    only makes Xbox CONs). Output lands in <yml dir>/gen-<exe mtime>-<yml mtime>/target/rb3/.
  * After the build we open the pkg, check the RB3 layout, parse songs.dta, check the mogg is
    type 0x0B, that the .mid.edat header is right (`check_edat_header`: NPD magic, licence 3,
    content ID UP8802-BLUS30463_00-<FOLDER>) and that it decrypts with the folder-name key (`onyx unwrap`), and
    record folder / shortname / content id / sha256 in songs/<slug>/dist/build.json, which
    `rb3f deploy` reads to know which USRDIR folder the install will create.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from . import config, dta

STEMS = ("drums", "bass", "guitar", "keys", "vocals", "backing")
# MIDI track -> (Onyx part name, stem name)
PART_TRACKS = {"PART DRUMS": ("drums", "drums"), "PART BASS": ("bass", "bass"),
               "PART GUITAR": ("guitar", "guitar"), "PART KEYS": ("keys", "keys"),
               "PART VOCALS": ("vocal", "vocals"), "HARM1": ("vocal", "vocals")}
SILENT_PEAK_DBFS = -60.0

# Tier (1-7) -> rank, measured from Onyx 20261111 output (docs/BUILD_NOTES.md §5).
TIER_RANKS = {
    "guitar": [1, 139, 176, 221, 267, 333, 409],
    "bass":   [1, 135, 181, 228, 293, 364, 436],
    "drums":  [1, 124, 151, 178, 242, 345, 448],
    "keys":   [1, 153, 211, 269, 327, 385, 443],
    "vocals": [1, 132, 175, 218, 279, 353, 427],
    "band":   [1, 163, 215, 243, 267, 292, 345],
}
# crude expert-density -> tier thresholds (gems or vocal notes per second of active chart)
_DENSITY_TIERS = {"guitar": [1.0, 2.0, 3.0, 4.0, 5.5, 7.5], "bass": [1.0, 2.0, 3.0, 4.0, 5.5, 7.5],
                  "keys": [1.0, 2.0, 3.0, 4.0, 5.5, 7.5], "drums": [2.0, 3.0, 4.0, 5.5, 7.0, 9.0],
                  "vocals": [0.8, 1.2, 1.8, 2.4, 3.0, 4.0]}
EXPERT_RANGE = {"drums": range(96, 101), "guitar": range(96, 101), "bass": range(96, 101),
                "keys": range(96, 101)}


class BuildError(RuntimeError):
    pass


# --------------------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pkg_module():
    """scripts/ps3_pkg.py is a standalone script; load it as a module."""
    # this checkout's script, not the data root's (they differ in a worktree)
    path = Path(__file__).resolve().parent.parent / "scripts" / "ps3_pkg.py"
    spec = importlib.util.spec_from_file_location("rb3f_ps3_pkg", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def work_root() -> Path:
    """Short *real* directory for Onyx builds (see module docstring)."""
    cfg = config.load_config().get("build", {}) or {}
    base = Path(cfg.get("work_dir") or (Path(tempfile.gettempdir()) / "rb3fb"))
    return base


def qa_hard_errors(report: Any) -> list[str]:
    """Hard errors from qa/report.json, tolerant of a few plausible shapes."""
    if not isinstance(report, dict):
        return []
    out: list[str] = []
    for key in ("hard_errors", "errors", "hard"):
        v = report.get(key)
        if isinstance(v, list):
            out += [x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)[:200] for x in v]
        elif isinstance(v, int) and v > 0:
            out.append(f"{v} hard errors ({key})")
    summ = report.get("summary")
    if isinstance(summ, dict):
        for key in ("hard_errors", "hard", "errors"):
            v = summ.get(key)
            if isinstance(v, int) and v > 0 and not out:
                out.append(f"{v} hard errors (summary.{key})")
    items = report.get("issues") or report.get("findings")
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict) and str(it.get("level", it.get("severity", ""))).lower() in ("hard", "error"):
                out.append(str(it.get("message") or it.get("rule") or it)[:200])
    if report.get("ok") is False and not out:
        out.append("report says ok=false")
    return out


# --------------------------------------------------------------------------- MIDI inspection
def midi_summary(path: Path) -> dict:
    """Track names, expert gem density per part, vocal note count/span, harmony count."""
    import mido

    mf = mido.MidiFile(path)
    if mf.ticks_per_beat != 480:
        raise BuildError(f"{path}: {mf.ticks_per_beat} ticks per quarter (RB3 requires 480)")
    tempo_events = []
    for tr in mf.tracks[:1]:
        t = 0
        for e in tr:
            t += e.time
            if e.type == "set_tempo":
                tempo_events.append((t, e.tempo))
    if not tempo_events or tempo_events[0][0] != 0:
        tempo_events.insert(0, (0, 500000))

    def secs(tick: int) -> float:
        s, last_t, last_tempo = 0.0, 0, tempo_events[0][1]
        for tt, tempo in tempo_events:
            if tt > tick:
                break
            s += (tt - last_t) * last_tempo / 480 / 1e6
            last_t, last_tempo = tt, tempo
        return s + (tick - last_t) * last_tempo / 480 / 1e6

    tracks: dict[str, dict] = {}
    for tr in mf.tracks:
        name = tr.name or ""
        t = 0
        starts: list[tuple[int, int]] = []
        texts = []
        for e in tr:
            t += e.time
            if e.type == "note_on" and e.velocity > 0:
                starts.append((t, e.note))
            elif e.type in ("text", "lyrics"):
                texts.append((t, e.text))
        tracks[name] = {"notes": starts, "texts": texts}

    out = {"tracks": list(tracks), "parts": {}, "harmonies": 0, "first_gem_s": None, "end_s": None}
    for name, tinfo in tracks.items():
        if name == "EVENTS":
            for t, txt in tinfo["texts"]:
                if txt.strip() == "[end]":
                    out["end_s"] = secs(t)
        if name in ("HARM1", "HARM2", "HARM3"):
            out["harmonies"] = max(out["harmonies"], int(name[-1]))
    for name, (part, _stem) in PART_TRACKS.items():
        if name not in tracks:
            continue
        key = "vocals" if part == "vocal" else part
        if key == "vocals":
            notes = [t for t, n in tracks[name]["notes"] if 36 <= n <= 84]
        else:
            notes = sorted({t for t, n in tracks[name]["notes"] if n in EXPERT_RANGE[key]})
        if not notes:
            continue
        span = max(secs(notes[-1]) - secs(notes[0]), 1.0)
        prev = out["parts"].get(key)
        if prev and prev["count"] >= len(notes):
            continue
        out["parts"][key] = {"track": name, "count": len(notes), "nps": round(len(notes) / span, 3),
                             "first_s": round(secs(notes[0]), 3)}
        fg = secs(notes[0])
        out["first_gem_s"] = fg if out["first_gem_s"] is None else min(out["first_gem_s"], fg)
    return out


def estimate_tier(part: str, nps: float) -> int:
    return 1 + sum(nps > th for th in _DENSITY_TIERS[part])


# --------------------------------------------------------------------------- audio
def stem_info(path: Path) -> dict:
    import numpy as np
    import soundfile as sf

    info = sf.info(str(path))
    peak = 0.0
    for block in sf.blocks(str(path), blocksize=1 << 18, dtype="float32", always_2d=True):
        peak = max(peak, float(np.abs(block).max()) if block.size else 0.0)
    return {"path": str(path), "channels": info.channels, "rate": info.samplerate,
            "seconds": info.frames / info.samplerate,
            "peak_dbfs": round(20 * math.log10(peak), 1) if peak > 0 else -999.0}


# --------------------------------------------------------------------------- cover
def _font(size: int, bold: bool = True):
    from PIL import ImageFont

    cands = [config.TOOLS / "onyx" / "onyx-resources" / "fonts" / "Saira-SemiBold.ttf",
             Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
             Path("C:/Windows/Fonts/bahnschrift.ttf")]
    for c in cands:
        if c.exists():
            try:
                return ImageFont.truetype(str(c), size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _wrap(draw, text: str, font, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_cover(title: str, artist: str, out: Path, size: int = 512) -> Path:
    """Original typographic cover: seeded gradient + geometric pattern + title/artist text."""
    import colorsys
    import random

    from PIL import Image, ImageDraw, ImageFilter

    seed = int(hashlib.sha1(f"{title}\0{artist}".encode("utf-8")).hexdigest()[:8], 16)
    rnd = random.Random(seed)
    h1 = rnd.random()
    h2 = (h1 + 0.25 + rnd.random() * 0.3) % 1.0
    c1 = tuple(int(255 * v) for v in colorsys.hsv_to_rgb(h1, 0.75, 0.55))
    c2 = tuple(int(255 * v) for v in colorsys.hsv_to_rgb(h2, 0.85, 0.20))
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            f = min(1.0, max(0.0, (x * 0.35 + y * 0.65) / size))
            px[x, y] = tuple(int(c1[i] * (1 - f) + c2[i] * f) for i in range(3))
    over = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    style = rnd.randrange(3)
    for _ in range(14):
        a = rnd.randrange(18, 60)
        col = (255, 255, 255, a) if rnd.random() < 0.6 else (*c1, a + 40)
        cx, cy, r = rnd.randrange(size), rnd.randrange(size), rnd.randrange(30, 220)
        if style == 0:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=rnd.randrange(2, 9))
        elif style == 1:
            d.line([(cx - r, cy + r), (cx + r, cy - r)], fill=col, width=rnd.randrange(3, 24))
        else:
            d.rectangle([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], outline=col, width=rnd.randrange(2, 8))
    over = over.filter(ImageFilter.GaussianBlur(0.6))
    img = Image.alpha_composite(img.convert("RGBA"), over)
    d = ImageDraw.Draw(img)
    margin = 36
    # title: biggest size whose wrapped lines fit in 3 lines
    for fs in range(78, 20, -4):
        f = _font(fs)
        lines = _wrap(d, title.upper(), f, size - 2 * margin)
        if len(lines) <= 3 and all(d.textlength(ln, font=f) <= size - 2 * margin for ln in lines):
            break
    y = size - margin - 40 - len(lines) * int(fs * 1.08)
    d.rectangle([margin, y - 18, margin + 70, y - 12], fill=(255, 255, 255, 230))
    for ln in lines:
        d.text((margin + 2, y + 2), ln, font=f, fill=(0, 0, 0, 120))
        d.text((margin, y), ln, font=f, fill=(255, 255, 255, 255))
        y += int(fs * 1.08)
    fa = _font(26, bold=False)
    d.text((margin, size - margin - 30), artist, font=fa, fill=(235, 235, 235, 255))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, "PNG")
    return out


# --------------------------------------------------------------------------- project
def _difficulty(spec: Any) -> dict | None:
    if spec is None:
        return None
    if isinstance(spec, int):
        return {"tier": max(1, min(7, spec))}
    if isinstance(spec, dict) and ("rank" in spec or "tier" in spec):
        return {"rank": int(spec["rank"])} if "rank" in spec else {"tier": int(spec["tier"])}
    raise BuildError(f"bad difficulty spec {spec!r} (int tier 1-7, {{'tier': n}} or {{'rank': n}})")


def make_song_yml(song: dict, mid: dict, stems: dict[str, dict], cover_rel: str | None,
                  magma: str = "require") -> tuple[dict, list[str]]:
    """Build the song.yml dict. `stems` maps stem name -> stem_info (only usable stems)."""
    notes: list[str] = []
    present = mid["parts"]                       # keys: drums bass guitar keys vocals
    md: dict[str, Any] = {"title": song["title"], "artist": song["artist"]}
    for k_json, k_yml in (("album", "album"), ("genre", "genre"), ("sub_genre", "subgenre"),
                          ("year", "year"), ("author", "author"), ("track_number", "track-number"),
                          ("rating", "rating"), ("loading_phrase", "loading-phrase")):
        v = song.get(k_json)
        if v not in (None, ""):
            md[k_yml] = v
    md.setdefault("author", config.load_config().get("author"))
    md.setdefault("rating", "Supervision Recommended")
    if song.get("preview_start") is not None:
        md["preview-start"] = song["preview_start"]
        if song.get("preview_end") is not None:
            md["preview-end"] = song["preview_end"]
    if cover_rel:
        md["file-album-art"] = cover_rel
    diff_cfg = song.get("difficulty") or {}
    tiers = {}
    parts_yml: dict[str, Any] = {}
    for part in ("drums", "bass", "guitar", "keys", "vocals"):
        if part not in present:
            continue
        d = _difficulty(diff_cfg.get(part))
        if d is None:
            t = estimate_tier(part, present[part]["nps"])
            d = {"tier": t}
            notes.append(f"{part}: tier {t} estimated from {present[part]['nps']} expert notes/s")
        tiers[part] = d
        if part == "drums":
            parts_yml["drums"] = {"drums": {"mode": "pro", "kicks": 1, "difficulty": d}}
        elif part == "vocals":
            voc: dict[str, Any] = {"count": max(1, min(3, mid["harmonies"] or 1)), "difficulty": d}
            if song.get("vocal_gender") in ("male", "female"):
                voc["gender"] = song["vocal_gender"]
            parts_yml["vocal"] = {"vocal": voc}
        else:
            g: dict[str, Any] = {"difficulty": d}
            if song.get("hopo_threshold"):
                g["hopo-threshold"] = int(song["hopo_threshold"])
            parts_yml[part] = {"grybo": g}
    band = _difficulty(diff_cfg.get("band"))
    if band is None and tiers:
        vals = [v.get("tier") or _rank_to_tier(p, v["rank"]) for p, v in tiers.items()]
        band = {"tier": int(round(sum(vals) / len(vals)))}
    if band:
        md["difficulty"] = band

    audio: dict[str, Any] = {}
    plan_parts: dict[str, Any] = {}
    backing_mix: list[str] = []
    for stem, info in stems.items():
        audio[stem] = {"file-path": f"../stems/{stem}.wav", "channels": info["channels"]}
    for part, stem in (("drums", "drums"), ("bass", "bass"), ("guitar", "guitar"), ("keys", "keys"),
                       ("vocals", "vocals")):
        if stem not in stems:
            continue
        if part in present:
            plan_parts["vocal" if part == "vocals" else part] = stem
        else:
            backing_mix.append(stem)       # audible but not charted -> goes in the backing track
            notes.append(f"stem {stem} has no chart part; mixed into backing")
    if "backing" in stems:
        backing_mix.insert(0, "backing")
    plan: dict[str, Any] = {"parts": plan_parts}
    if len(backing_mix) == 1:
        plan["song"] = backing_mix[0]
    elif backing_mix:
        plan["song"] = {"mix": backing_mix}
    y = {
        "metadata": md,
        "audio": audio,
        "plans": {"main": plan},
        "parts": parts_yml,
        "targets": {"rb3": {"game": "rb3", "song-id": int(song["song_id"]), "magma": magma}},
    }
    return y, notes


def _rank_to_tier(part: str, rank: int) -> int:
    table = TIER_RANKS["vocals" if part == "vocal" else part]
    return max(i + 1 for i, r in enumerate(table) if rank >= r)


def find_midi(sd: Path, onyx_dir: Path, midi_override: str | None) -> Path:
    """Produce onyx/notes.mid: from --midi, else chart/chart.json via midi_io, else existing."""
    target = onyx_dir / "notes.mid"
    if midi_override:
        src = Path(midi_override)
        if src.resolve() != target.resolve():
            shutil.copy2(src, target)
        return target
    chart = sd / "chart" / "chart.json"
    if chart.exists():
        try:
            from .model import Chart  # type: ignore
            from .midi_io import write_midi  # type: ignore
        except ImportError as e:
            if target.exists():
                log(f"WARNING: chart.json present but midi_io unavailable ({e}); using existing onyx/notes.mid")
                return target
            raise BuildError(f"chart/chart.json exists but rb3f.model/midi_io cannot be imported: {e}")
        write_midi(Chart.load(chart), target)
        log(f"wrote {target} from chart/chart.json")
        return target
    if target.exists():
        return target
    raise BuildError(f"no chart: need {chart} or {target}")


def _sync(src: Path, dst: Path) -> None:
    """Copy if missing/different (size or mtime); preserve mtime so Onyx's cache keys stay stable."""
    if dst.exists():
        s, d = src.stat(), dst.stat()
        if s.st_size == d.st_size and int(s.st_mtime) == int(d.st_mtime):
            return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def run_onyx(args: list[str], cwd: Path, logf: Path | None = None, timeout: int = 1800) -> subprocess.CompletedProcess:
    r = subprocess.run([str(config.ONYX), *args], cwd=str(cwd), capture_output=True, text=True,
                       errors="replace", timeout=timeout)
    if logf:
        logf.write_text(f"$ onyx {' '.join(args)}\n(cwd {cwd})\n{r.stdout}\n--- stderr ---\n{r.stderr}",
                        encoding="utf-8")
    return r


def magma_messages(text: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        if re.search(r"\b(ERROR|WARNING): MIDI Compiler", ln) or ln.startswith("Warning:"):
            out.append(re.sub(r"[a-z]:/\S+/magma/notes\.mid ", "", ln.strip()))
    return out


# --------------------------------------------------------------------------- pkg inspection
EDAT_MAGIC = b"NPD\x00"
EDAT_LICENSE = 3          # big-endian u32 at bytes 8-12; Onyx's good builds write 3


def edat_content_id(folder: str) -> str:
    return f"UP8802-BLUS30463_00-{folder}"


def check_edat_header(header: bytes, folder: str) -> list[str]:
    """Problems in the NPD header of a `.mid.edat` (empty list = fine).

    Layout, read from pkgs our pipeline built that the game loads (where_you_are, evil_woman,
    uprising, test_starman): bytes 0-4 magic `NPD\\0`, 4-8 version (2), 8-12 licence type (3,
    big-endian), 12-16 app type, 0x10-0x40 content ID `UP8802-BLUS30463_00-<FOLDER>`, NUL-padded.
    A known build-tool failure writes licence 0 and an empty content ID; the game then says
    "Unable to load song, skipping..."."""
    out = []
    if len(header) < 0x40:
        return [f"edat header is only {len(header)} bytes"]
    if header[:4] != EDAT_MAGIC:
        out.append(f"edat magic {header[:4]!r}, expected {EDAT_MAGIC!r}")
    lic = int.from_bytes(header[8:12], "big")
    if lic != EDAT_LICENSE:
        out.append(f"edat licence type {lic}, expected {EDAT_LICENSE}")
    cid = header[0x10:0x40].rstrip(b"\x00").decode("latin-1", "replace")
    want = edat_content_id(folder)
    if cid != want:
        out.append(f"edat content ID {cid!r}, expected {want!r}" + (" (empty)" if not cid else ""))
    return out


def inspect_pkg(pkg_path: Path, verify_dir: Path | None = None) -> dict:
    """Check the RB3 PS3 layout inside a pkg, parse songs.dta, check mogg + edat round-trip."""
    P = load_pkg_module()
    p = P.Pkg(pkg_path)
    items = [it for it in p.items()]
    names = [it["name"] for it in items]
    folders = sorted({n.split("/")[1] for n in names if n.startswith("USRDIR/") and n.split("/")[1]})
    if len(folders) != 1:
        raise BuildError(f"expected exactly one USRDIR folder in {pkg_path.name}, got {folders}")
    folder = folders[0]
    dta_name = f"USRDIR/{folder}/songs/songs.dta"
    if dta_name not in names:
        raise BuildError(f"{dta_name} missing from pkg")
    raw = p.read_data(next(it for it in items if it["name"] == dta_name)["offset"],
                      next(it for it in items if it["name"] == dta_name)["size"])
    songs = dta.song_entries(dta.parse(dta._decode(raw)))
    if len(songs) != 1:
        raise BuildError(f"songs.dta has {len(songs)} entries")
    s = songs[0]
    short = s["shortname"]
    base = f"USRDIR/{folder}/songs/{short}"
    need = [f"{base}/{short}.mid.edat", f"{base}/{short}.mogg", f"{base}/gen/{short}.milo_ps3",
            f"{base}/gen/{short}_keep.png_ps3"]
    missing = [n for n in need if n not in names]
    if missing:
        raise BuildError(f"pkg is missing {missing}")
    mogg_it = next(it for it in items if it["name"] == need[1])
    mogg_type = p.read_data(mogg_it["offset"], 1)[0]
    result = {"pkg": str(pkg_path), "pkg_size": pkg_path.stat().st_size, "sha256": sha256_file(pkg_path),
              "content_id_header": p.content_id, "folder": folder, "shortname": short,
              "content_id": f"UP8802-BLUS30463_00-{folder}",
              "installed_dta": f"/dev_hdd0/game/BLUS30463/USRDIR/{folder}/songs/songs.dta",
              "song_id": s.get("song_id"), "mogg_type": mogg_type, "files": {n: it["size"] for n, it in
                                                                           zip(names, items) if not it["is_dir"]},
              "dta": {k: v for k, v in s.items() if not k.startswith("_")}}
    if mogg_type != 0x0B:
        raise BuildError(f"mogg type byte 0x{mogg_type:02X}; PS3 RB3 needs 0x0B")
    edat_it = next(i for i in items if i["name"] == need[0])
    bad = check_edat_header(p.read_data(edat_it["offset"], min(0x80, edat_it["size"])), folder)
    if bad:
        raise BuildError(f"{short}.mid.edat header is wrong (the game would skip the song with \"Unable to load "
                         f"song\"): " + "; ".join(bad) + ". Rebuild; if it repeats, the Onyx edat step is failing "
                         "on this machine")
    result["edat_header"] = "ok"
    if verify_dir is not None:
        if verify_dir.exists():
            shutil.rmtree(verify_dir)
        # keep the USRDIR/<FOLDER>/songs/<short>/ path: unwrap derives the klic from the folder name
        edat = verify_dir / need[0]
        edat.parent.mkdir(parents=True, exist_ok=True)
        it = next(i for i in items if i["name"] == need[0])
        edat.write_bytes(p.read_data(it["offset"], it["size"]))
        out_mid = verify_dir / "roundtrip.mid"
        r = run_onyx(["unwrap", str(edat), "--to", str(out_mid)], cwd=verify_dir)
        if r.returncode != 0 or not out_mid.exists() or out_mid.read_bytes()[:4] != b"MThd":
            raise BuildError(f"edat round-trip failed: {r.stdout[-400:]} {r.stderr[-400:]}")
        import mido

        result["roundtrip_tracks"] = [t.name for t in mido.MidiFile(out_mid).tracks]
    return result


# --------------------------------------------------------------------------- main build
def build(slug: str, force: bool = False, magma: str = "require", midi: str | None = None,
          project_only: bool = False, copy_to_dist: bool = True) -> dict:
    sd = config.song_dir(slug)
    if not (sd / "song.json").exists():
        raise BuildError(f"{sd / 'song.json'} not found")
    song = config.load_song(slug)
    for k in ("title", "artist"):
        if not song.get(k):
            raise BuildError(f"song.json has no {k}")

    rep = sd / "qa" / "report.json"
    if rep.exists():
        hard = qa_hard_errors(config.load_json(rep))
        if hard and not force:
            raise BuildError(f"qa/report.json has {len(hard)} hard error(s), e.g. {hard[:3]} "
                             f"(fix them, re-run validate, or pass --force)")
        if hard:
            log(f"WARNING: building despite {len(hard)} QA hard error(s) (--force)")
    else:
        log("WARNING: no qa/report.json (validate has not run)")

    if not song.get("song_id"):
        from .ps3 import allocate_song_id

        song["song_id"] = allocate_song_id(exclude_slug=slug)
        config.save_song(slug, song)
        log(f"allocated song_id {song['song_id']}")

    onyx_dir = sd / "onyx"
    onyx_dir.mkdir(parents=True, exist_ok=True)
    mid_path = find_midi(sd, onyx_dir, midi)
    mid = midi_summary(mid_path)
    if not mid["parts"]:
        raise BuildError(f"{mid_path} has no playable parts (tracks: {mid['tracks']})")
    if mid["first_gem_s"] is not None and mid["first_gem_s"] < 2.5:
        log(f"WARNING: first gem at {mid['first_gem_s']:.2f}s (< 2.5s); Onyx will pad the song by 1 s")

    stems: dict[str, dict] = {}
    for st in STEMS:
        p = sd / "stems" / f"{st}.wav"
        if not p.exists():
            continue
        info = stem_info(p)
        if info["peak_dbfs"] < SILENT_PEAK_DBFS:
            log(f"stem {st} is silent (peak {info['peak_dbfs']} dBFS); omitted (Onyx adds a silent mono channel)")
            continue
        stems[st] = info
    if not stems:
        raise BuildError("no usable stems in stems/*.wav")
    lengths = {k: round(v["seconds"], 2) for k, v in stems.items()}
    if max(lengths.values()) - min(lengths.values()) > 0.05:
        log(f"WARNING: stems differ in length: {lengths}")
    if mid["end_s"] and max(lengths.values()) < mid["end_s"]:
        log(f"WARNING: audio ({max(lengths.values()):.1f}s) is shorter than [end] ({mid['end_s']:.1f}s)")

    cover_src = song.get("cover")
    cover = onyx_dir / "cover.png"
    if cover_src and Path(cover_src if Path(cover_src).is_absolute() else sd / cover_src).exists():
        from PIL import Image

        src = Path(cover_src if Path(cover_src).is_absolute() else sd / cover_src)
        im = Image.open(src).convert("RGB")
        side = min(im.size)
        im = im.crop(((im.width - side) // 2, (im.height - side) // 2,
                      (im.width - side) // 2 + side, (im.height - side) // 2 + side)).resize((512, 512))
        im.save(cover, "PNG")
    elif not cover.exists():
        make_cover(song["title"], song["artist"], cover)
        log("generated typographic cover onyx/cover.png")

    y, notes = make_song_yml(song, mid, stems, "cover.png", magma=magma)
    for n in notes:
        log(n)
    text = "# generated by rb3f build - edit song.json / chart, not this file\n" + \
        yaml.safe_dump(y, sort_keys=False, allow_unicode=True)
    yml = onyx_dir / "song.yml"
    if not yml.exists() or yml.read_text(encoding="utf-8") != text:
        yml.write_text(text, encoding="utf-8")
    if project_only:
        log(f"project written to {onyx_dir}")
        return {"project": str(onyx_dir)}

    # ---- mirror to a short real path and run Onyx
    w = work_root() / slug
    (w / "onyx").mkdir(parents=True, exist_ok=True)
    (w / "stems").mkdir(parents=True, exist_ok=True)
    for f in ("song.yml", "notes.mid", "cover.png"):
        _sync(onyx_dir / f, w / "onyx" / f)
    # the chart this package is built from; the end-of-song check compares it (rb3f/installcheck.py)
    built_mid = w / "onyx" / "notes.mid"
    built_mid_sha = sha256_file(built_mid) if built_mid.is_file() else None
    for st in stems:
        _sync(sd / "stems" / f"{st}.wav", w / "stems" / f"{st}.wav")
    # stale gen-* dirs (different exe/yml mtime) are dead weight
    keep = f"gen-{int(config.ONYX.stat().st_mtime)}-{int((w / 'onyx' / 'song.yml').stat().st_mtime)}"
    for g in (w / "onyx").glob("gen-*"):
        if g.name != keep:
            shutil.rmtree(g, ignore_errors=True)
    t0 = time.time()
    logf = sd / "dist" / "build.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    log(f"onyx debug song.yml gen/target/rb3/rb3-ps3.pkg  (in {w / 'onyx'})")
    r = run_onyx(["debug", "song.yml", "gen/target/rb3/rb3-ps3.pkg"], cwd=w / "onyx", logf=logf)
    dt = time.time() - t0
    msgs = magma_messages(r.stdout + "\n" + r.stderr)
    for m in msgs:
        log("  " + m)
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-12:])
        raise BuildError(f"Onyx failed (exit {r.returncode}) after {dt:.1f}s; see {logf}\n{tail}")
    m = re.search(r"Done! Created files:\s*\n(.+rb3-ps3\.pkg)", r.stdout)
    built = (w / "onyx" / m.group(1).strip()) if m else None
    if not built or not built.exists():
        cands = sorted((w / "onyx").glob("gen-*/target/rb3/rb3-ps3.pkg"), key=lambda p: p.stat().st_mtime)
        if not cands:
            raise BuildError("Onyx reported success but no rb3-ps3.pkg was found")
        built = cands[-1]
    log(f"Onyx finished in {dt:.1f}s")

    dist = sd / "dist"
    out_pkg = dist / f"{slug}.pkg"
    shutil.copy2(built, out_pkg)
    info = inspect_pkg(out_pkg, verify_dir=w / "verify")
    info.update({"slug": slug, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "build_seconds": round(dt, 1),
                 "onyx": str(config.ONYX), "magma": magma, "magma_messages": msgs, "notes": notes,
                 "pkg_file": out_pkg.name, "notes_mid_sha256": built_mid_sha})
    # sanity: what Onyx made of our metadata
    d = info["dta"]
    if str(d.get("song_id")) != str(song["song_id"]):
        raise BuildError(f"songs.dta song_id {d.get('song_id')} != song.json {song['song_id']}")
    if song.get("genre") and d.get("genre") != song["genre"]:
        log(f"WARNING: genre {song['genre']!r} became {d.get('genre')!r} in songs.dta")
    if song.get("sub_genre") and d.get("sub_genre") != f"subgenre_{song['sub_genre']}":
        log(f"WARNING: sub_genre {song['sub_genre']!r} became {d.get('sub_genre')!r} (not valid for genre?)")
    if copy_to_dist:
        config.DIST.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pkg, config.DIST / out_pkg.name)
        info["dist_copy"] = str(config.DIST / out_pkg.name)
    config.save_json(dist / "build.json", info)
    config.mark_stage(slug, "build", notes=f"{out_pkg.name} folder={info['folder']} {dt:.0f}s")
    log(f"OK {out_pkg} ({info['pkg_size'] / 1e6:.1f} MB) -> USRDIR/{info['folder']} "
        f"shortname={info['shortname']} song_id={d.get('song_id')}")
    return info


def _cmd(args) -> int:
    try:
        build(args.slug, force=args.force, magma=args.magma, midi=args.midi,
              project_only=args.project_only, copy_to_dist=not args.no_dist)
    except BuildError as e:
        print(f"[build] ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def register(sub) -> None:
    p = sub.add_parser("build", help="Onyx project + PS3 pkg for a song")
    p.add_argument("slug")
    p.add_argument("--force", action="store_true", help="build even if qa/report.json has hard errors")
    p.add_argument("--magma", choices=["require", "try"], default="require",
                   help="require (default): Magma errors fail the build; try: fall back to a black venue "
                        "(changes the console folder name!)")
    p.add_argument("--midi", help="use this notes.mid instead of chart/chart.json")
    p.add_argument("--project-only", action="store_true", help="write songs/<slug>/onyx/ and stop")
    p.add_argument("--no-dist", action="store_true", help="do not copy the pkg to R:/dist/")
    p.set_defaults(func=_cmd)
