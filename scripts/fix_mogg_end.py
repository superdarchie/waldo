"""Find and repair Rock Band .mogg files that make a song hang at the end on PS3.

Cause (seen on songs converted with Onyx older than 20261111): the Ogg Vorbis stream
inside the .mogg was written without its final end-of-stream page, so the audio is cut
short and unterminated. When the chart's [end] event lies after the point where the
audio stops, the game never reaches it and the song never finishes.

  python -I scripts/fix_mogg_end.py inspect song.mogg [--mid song.mid]
  python -I scripts/fix_mogg_end.py fix song.mogg --mid song.mid --out fixed.mogg

`fix` decodes the audio, fades the cut, pads silence until the audio outlasts [end] by
a margin, re-encodes with a proper end-of-stream page, and re-wraps it as a 0x0B mogg.
The original file is never modified.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
ONYX = ROOT / "tools" / "onyx" / "onyx.exe"


def run_onyx(args: list[str], cwd: Path) -> None:
    r = subprocess.run([str(ONYX), *args], cwd=str(cwd), capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"onyx {' '.join(args)} failed: {(r.stderr or r.stdout)[-400:]}")


def mogg_header(path: Path) -> dict:
    with open(path, "rb") as f:
        head = f.read(20)
        ver, off, map_ver, chunk, n = struct.unpack("<IIIII", head)
        last = (0, 0)
        if 0 < n < 100000:
            f.seek(20 + 8 * (n - 1))
            last = struct.unpack("<II", f.read(8))
    return {"version": ver, "ogg_offset": off, "chunk": chunk, "entries": n, "last_seek_sample": last[1]}


def ogg_end_info(ogg: Path) -> dict:
    """Walk the Ogg pages; report end-of-stream flag and the final timestamp."""
    data = ogg.read_bytes()
    i = data.find(b"\x01vorbis")
    channels = data[i + 11]
    rate = struct.unpack("<I", data[i + 12:i + 16])[0]
    pos, n_pages, n_eos, last_gran, last_flags, junk = 0, 0, 0, 0, 0, 0
    while pos + 27 <= len(data):
        if data[pos:pos + 4] != b"OggS":
            nxt = data.find(b"OggS", pos + 1)
            junk += (nxt if nxt >= 0 else len(data)) - pos
            if nxt < 0:
                break
            pos = nxt
            continue
        flags = data[pos + 5]
        gran, _serial, _seq, _crc, nseg = struct.unpack("<qIIIB", data[pos + 6:pos + 27])
        body = sum(data[pos + 27:pos + 27 + nseg])
        n_pages += 1
        n_eos += 1 if flags & 4 else 0
        if gran >= 0:
            last_gran = gran
        last_flags = flags
        pos += 27 + nseg + body
    return {"channels": channels, "rate": rate, "pages": n_pages, "eos_pages": n_eos,
            "last_page_has_eos": bool(last_flags & 4), "audio_seconds": last_gran / rate,
            "junk_bytes": junk}


def midi_end_seconds(mid: Path) -> float | None:
    import mido

    m = mido.MidiFile(str(mid))
    tempos, t = [], 0
    for msg in m.tracks[0]:
        t += msg.time
        if msg.type == "set_tempo":
            tempos.append((t, msg.tempo))
    end_tick = None
    for tr in m.tracks:
        if tr.name != "EVENTS":
            continue
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type in ("text", "marker", "lyrics") and msg.text.strip() == "[end]":
                end_tick = t
    if end_tick is None:
        return None
    sec, last, cur = 0.0, 0, 500000
    for tt, tempo in tempos:
        if tt >= end_tick:
            break
        sec += (tt - last) * cur / 1e6 / m.ticks_per_beat
        last, cur = tt, tempo
    return sec + (end_tick - last) * cur / 1e6 / m.ticks_per_beat


def inspect(mogg: Path, mid: Path | None, work: Path | None = None) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="moggfix_", dir=str(work) if work else None))
    try:
        shutil.copy2(mogg, tmp / "in.mogg")
        run_onyx(["unwrap", "in.mogg", "--to", "in.ogg"], tmp)
        info = ogg_end_info(tmp / "in.ogg")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    info["mogg"] = mogg_header(mogg)
    end = midi_end_seconds(mid) if mid else None
    info["chart_end_seconds"] = end
    info["audio_minus_end"] = None if end is None else info["audio_seconds"] - end
    info["will_hang"] = (not info["last_page_has_eos"]) or (end is not None and info["audio_seconds"] < end)
    info["verdict"] = ("OK" if not info["will_hang"] else
                       "DEFECT: " + ", ".join(x for x in [
                           "" if info["last_page_has_eos"] else "no end-of-stream page",
                           "" if end is None or info["audio_seconds"] >= end else
                           f"audio stops {end - info['audio_seconds']:.2f}s before [end]"] if x))
    return info


def fix(mogg: Path, mid: Path, out: Path, margin: float, quality: float, work: Path | None = None) -> dict:
    end = midi_end_seconds(mid)
    if end is None:
        raise SystemExit("no [end] event found in the MIDI")
    tmp = Path(tempfile.mkdtemp(prefix="moggfix_", dir=str(work) if work else None))
    try:
        shutil.copy2(mogg, tmp / "in.mogg")
        run_onyx(["unwrap", "in.mogg", "--to", "in.ogg"], tmp)
        before = ogg_end_info(tmp / "in.ogg")
        with sf.SoundFile(str(tmp / "in.ogg")) as src:
            rate, ch, frames = src.samplerate, src.channels, src.frames
            target = int(round((max(frames / rate, end) + margin) * rate))
            fade = int(0.03 * rate)
            with sf.SoundFile(str(tmp / "out.ogg"), "w", samplerate=rate, channels=ch, format="OGG",
                              subtype="VORBIS", compression_level=1.0 - quality) as dst:
                done = 0
                block = rate * 2
                while done < frames:
                    buf = src.read(min(block, frames - done), dtype="float32", always_2d=True)
                    if len(buf) == 0:
                        break
                    lo, hi = done, done + len(buf)
                    if hi > frames - fade:                      # fade the truncated tail to silence
                        idx = np.arange(max(lo, frames - fade), hi)
                        gain = np.clip((frames - idx) / fade, 0.0, 1.0).astype("float32")
                        buf[idx - lo] *= gain[:, None]
                    dst.write(buf)
                    done = hi
                pad = target - done
                silence = np.zeros((block, ch), dtype="float32")
                while pad > 0:
                    n = min(block, pad)
                    dst.write(silence[:n])
                    pad -= n
        run_onyx(["mogg", "out.ogg", "--to", "plain.mogg"], tmp)
        run_onyx(["encrypt-mogg-rb1", "plain.mogg", "--to", "enc.mogg"], tmp)
        run_onyx(["unwrap", "enc.mogg", "--to", "check.ogg"], tmp)
        after = ogg_end_info(tmp / "check.ogg")
        ok = (after["last_page_has_eos"] and after["channels"] == before["channels"]
              and after["rate"] == before["rate"] and after["audio_seconds"] >= end + margin - 0.1)
        if not ok:
            raise SystemExit(f"repaired file failed verification: {after}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp / "enc.mogg", out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"chart_end_seconds": end, "before": before, "after": after, "out": str(out),
            "out_bytes": out.stat().st_size, "in_bytes": mogg.stat().st_size, "header": mogg_header(out)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("mogg")
    i.add_argument("--mid")
    f = sub.add_parser("fix")
    f.add_argument("mogg")
    f.add_argument("--mid", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--margin", type=float, default=3.0, help="seconds of audio to keep after [end]")
    f.add_argument("--quality", type=float, default=0.6, help="Vorbis quality 0-1")
    a = ap.parse_args()
    work = ROOT / "tmp"
    work.mkdir(exist_ok=True)
    if a.cmd == "inspect":
        res = inspect(Path(a.mogg), Path(a.mid) if a.mid else None, work)
    else:
        res = fix(Path(a.mogg), Path(a.mid), Path(a.out), a.margin, a.quality, work)
    print(json.dumps(res, indent=1))
    sys.exit(0)


if __name__ == "__main__":
    main()
