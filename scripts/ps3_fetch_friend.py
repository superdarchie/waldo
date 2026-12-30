"""Read-only: mirror whole custom-song folders from the PS3 for reference, decrypt the chart,
decode a stereo mixdown, and write a facts-only summary (no lyric text).

  python -I scripts/ps3_fetch_friend.py FOLDER [FOLDER ...]            # -> corpus/friend/<FOLDER>/
  python -I scripts/ps3_fetch_friend.py --no-fetch FOLDER ...          # redo decrypt/summary only

Console discipline: takes the install lock (batch_songs.take_install_lock) for the transfers,
one FTP connection, whole-file sequential RETR, size-checked. If the pause flag appears, the
connection is closed and the lock released until the flag is gone. Nothing is written to the PS3.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import batch_songs as bs  # noqa: E402
import fix_mogg_end as fme  # noqa: E402
import ps3_rb3dx as px  # noqa: E402
from rb3f import config as rcfg  # noqa: E402
from rb3f import dta  # noqa: E402

USRDIR = px.GAME + "/USRDIR"
OUT = ROOT / "corpus" / "friend"
ONYX = ROOT / "tools" / "onyx" / "onyx.exe"
FLAG = bs.FTP_PAUSE_FLAG


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Console:
    """Install lock + one FTP connection, both given up while the pause flag exists."""

    def __init__(self):
        self.f = None
        self.locked = False

    def _close(self):
        if self.f is not None:
            try:
                self.f.quit()
            except Exception:  # noqa: BLE001
                try:
                    self.f.close()
                except Exception:  # noqa: BLE001
                    pass
            self.f = None

    def release(self):
        self._close()
        if self.locked:
            try:
                bs.INSTALL_LOCK.rmdir()
            except OSError:
                pass
            self.locked = False

    def get(self):
        while True:
            if FLAG.exists():
                if self.f or self.locked:
                    log("pause flag present: closing FTP, releasing install lock")
                self.release()
                while FLAG.exists():
                    time.sleep(15)
                log("pause flag gone")
            if not self.locked:
                if not bs.take_install_lock():
                    raise SystemExit("install lock busy for too long; nothing fetched")
                self.locked = True
                if FLAG.exists():
                    continue
            if self.f is None:
                self.f = px.connect()
            return self.f

    def call(self, what, fn, tries=3):
        last = None
        for i in range(1, tries + 1):
            try:
                return fn(self.get())
            except (px.ftplib.all_errors + (RuntimeError,)) as e:
                last = e
                log(f"  {what}: try {i}/{tries} failed: {e!r}")
                self._close()
                if i < tries:
                    time.sleep(30)
        raise RuntimeError(f"{what}: {last!r}")


def walk(con: Console, remote: str) -> list[tuple[str, int]]:
    out = []
    for is_dir, size, name in con.call(f"LIST {remote}", lambda f: px.list_dir(f, remote)):
        if is_dir:
            out += walk(con, f"{remote}/{name}")
        else:
            out.append((f"{remote}/{name}", size))
    return out


def fetch_folder(con: Console, folder: str) -> list[dict]:
    base = f"{USRDIR}/{folder}"
    files = walk(con, f"{base}/songs")
    got = []
    for remote, size in files:
        local = OUT / folder / remote[len(base) + 1:]
        if FLAG.exists():
            con.release()
        con.call(f"RETR {remote}", lambda f, r=remote, l=local, s=size: px.download(f, r, l, s))
        n = local.stat().st_size
        if n != size:
            raise RuntimeError(f"size mismatch {remote}: {n} != {size}")
        got.append({"remote": remote, "local": str(local), "bytes": n, "sha256": px.sha256(local)})
        log(f"  {remote[len(base) + 1:]} {n} B")
    return got


# ----------------------------------------------------------------------------- local processing
def onyx(args, cwd):
    r = subprocess.run([str(ONYX), *args], cwd=str(cwd), capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout)[-300:])


def mixdown(mogg: Path, song: dict, out_wav: Path) -> dict:
    import numpy as np
    import soundfile as sf
    tmp = Path(tempfile.mkdtemp(prefix="friend_", dir=str(ROOT / "tmp")))
    try:
        shutil.copy2(mogg, tmp / "in.mogg")
        onyx(["unwrap", "in.mogg", "--to", "in.ogg"], tmp)
        with sf.SoundFile(str(tmp / "in.ogg")) as src:
            ch, rate = src.channels, src.samplerate
            pans = list(song.get("pans") or [])
            vols = list(song.get("vols") or [])
            crowd = set(song.get("crowd_channels") or [])
            pans = (pans + [0.0] * ch)[:ch]
            vols = (vols + [0.0] * ch)[:ch]
            gl = np.array([0.0 if i in crowd else 10 ** (vols[i] / 20) * min(1.0, 1.0 - pans[i]) for i in range(ch)])
            gr = np.array([0.0 if i in crowd else 10 ** (vols[i] / 20) * min(1.0, 1.0 + pans[i]) for i in range(ch)])
            parts, peak = [], 0.0
            while True:
                buf = src.read(rate * 10, dtype="float32", always_2d=True)
                if not len(buf):
                    break
                st = np.stack([buf @ gl, buf @ gr], axis=1).astype("float32")
                peak = max(peak, float(np.abs(st).max()))
                parts.append(st)
        mix = np.concatenate(parts) if parts else np.zeros((0, 2), "float32")
        gain = 0.98 / peak if peak > 0.98 else 1.0
        sf.write(str(out_wav), mix * gain, rate, subtype="PCM_16")
        return {"channels_in": ch, "rate": rate, "seconds": len(mix) / rate, "normalise_gain": round(gain, 4),
                "crowd_channels_excluded": sorted(crowd)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def tempo_map(m):
    tempos, t = [], 0
    for msg in m.tracks[0]:
        t += msg.time
        if msg.type == "set_tempo":
            tempos.append((t, msg.tempo))
    if not tempos or tempos[0][0] != 0:
        tempos.insert(0, (0, 500000))
    ppq = m.ticks_per_beat

    def sec(tick):
        s, last, cur = 0.0, 0, 500000
        for tt, tp in tempos:
            if tt > tick:
                break
            s += (tt - last) * cur / 1e6 / ppq
            last, cur = tt, tp
        return s + (tick - last) * cur / 1e6 / ppq
    return tempos, sec


def vocal_stats(tr, sec) -> dict:
    """Counts only: never returns lyric text."""
    t, on, notes, lyr = 0, {}, [], {}
    phrases, phrases2, perc, perc_hidden, od = 0, 0, 0, 0, 0
    for msg in tr:
        t += msg.time
        if msg.type in ("lyrics", "text") and not msg.text.startswith("["):
            lyr[t] = msg.text
        if msg.type == "note_on" and msg.velocity > 0:
            n = msg.note
            if n == 105:
                phrases += 1
            elif n == 106:
                phrases2 += 1
            elif n == 96:
                perc += 1
            elif n == 97:
                perc_hidden += 1
            elif n == 116:
                od += 1
            elif 36 <= n <= 84:
                on[n] = t
        elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and 36 <= msg.note <= 84:
            st = on.pop(msg.note, None)
            if st is not None:
                notes.append((st, t, msg.note))
    notes.sort()
    texts = [lyr.get(st) for st, _e, _n in notes]
    with_lyric = [x for x in texts if x is not None]
    plus = sum(1 for x in with_lyric if x.strip() == "+")
    talky = sum(1 for x in with_lyric if x.rstrip().endswith(("#", "^")))
    nonpitched_hash = sum(1 for x in with_lyric if x.rstrip().endswith("#"))
    pitches = [n for _s, _e, n in notes]
    return {"notes": len(notes), "phrases_105": phrases, "phrases_106": phrases2,
            "percussion_96": perc, "percussion_hidden_97": perc_hidden, "overdrive_116": od,
            "talky_notes": talky, "talky_hash": nonpitched_hash, "talky_caret": talky - nonpitched_hash,
            "notes_without_lyric": len(notes) - len(with_lyric),
            "plus_share": round(plus / len(notes), 4) if notes else None,
            "pitch_min": min(pitches) if pitches else None, "pitch_max": max(pitches) if pitches else None,
            "first_note_s": round(sec(notes[0][0]), 3) if notes else None,
            "last_note_end_s": round(sec(notes[-1][1]), 3) if notes else None,
            "_starts_s": [sec(s) for s, _e, _n in notes]}


def chart_summary(mid: Path) -> dict:
    import bisect
    import mido
    m = mido.MidiFile(str(mid))
    tempos, sec = tempo_map(m)
    names = [tr.name for tr in m.tracks]
    out = {"midi_type": m.type, "ppq": m.ticks_per_beat, "tracks": names,
           "tempo_events": sum(1 for msg in m.tracks[0] if msg.type == "set_tempo"),
           "constant_tempo": len({tp for _t, tp in tempos}) == 1,
           "bpm_min": round(min(6e7 / tp for _t, tp in tempos), 2),
           "bpm_max": round(max(6e7 / tp for _t, tp in tempos), 2),
           "time_signatures": sum(1 for msg in m.tracks[0] if msg.type == "time_signature")}
    for tr in m.tracks:
        if tr.name == "EVENTS":
            t = 0
            for msg in tr:
                t += msg.time
                if msg.is_meta and getattr(msg, "text", "").strip() == "[end]":
                    out["end_s"], out["end_event_type"] = round(sec(t), 3), msg.type
    vox = {}
    for tr in m.tracks:
        if tr.name in ("PART VOCALS", "HARM1", "HARM2", "HARM3"):
            vox[tr.name] = vocal_stats(tr, sec)
    base = vox.get("PART VOCALS", {}).get("_starts_s", [])
    for name, v in vox.items():
        if name.startswith("HARM") and base:
            st = v["_starts_s"]
            near = 0
            for s in st:
                i = bisect.bisect_left(base, s)
                if any(0 <= j < len(base) and abs(base[j] - s) <= 0.030 for j in (i - 1, i)):
                    near += 1
            v["share_starting_within_30ms_of_PART_VOCALS"] = round(near / len(st), 4) if st else None
    for v in vox.values():
        v.pop("_starts_s", None)
    out["vocals"] = vox
    return out


def summarise(folder: str, fetched: list[dict] | None) -> dict:
    fd = OUT / folder
    dta_p = fd / "songs" / "songs.dta"
    raw = dta_p.read_bytes()
    entries = dta.load_songs(dta_p)
    s = entries[0]
    sys.path.insert(0, str(ROOT / "scripts"))
    from ps3_loadcheck import song_dict
    sg = song_dict(s)
    sub = (sg.get("name") or "").split("/")[1]
    basef = (sg.get("name") or "").split("/")[2]
    edat = fd / "songs" / sub / f"{basef}.mid.edat"
    mogg = fd / "songs" / sub / f"{basef}.mogg"
    summ = {"folder": folder, "title": s.get("name"), "artist": s.get("artist"), "author": s.get("author"),
            "songs_in_dta": len(entries), "shortname": s.get("shortname"), "song_id": s.get("song_id"),
            "vocal_parts": sg.get("vocal_parts"), "vocal_gender": s.get("vocal_gender"),
            "song_length_ms": s.get("song_length"), "rank": s.get("rank"),
            "dta_tracks": sg.get("tracks"), "channels_in_dta": len(sg.get("pans") or []),
            "crowd_channels": sg.get("crowd_channels"),
            "tool_hints": {"dta_comments": [c.strip() for c in dta.parse_file(dta_p).comments][:20],
                           "version": s.get("version"), "format": s.get("format"),
                           "game_origin": s.get("game_origin"), "encoding": s.get("encoding"),
                           "anim_tempo": s.get("anim_tempo"), "has_tracks_count": "tracks_count" in sg,
                           "loading_phrase_present": "loading_phrase" in s,
                           "shortname_style": "o<hash>_..." if str(s.get("shortname", "")).startswith("o") and
                           "_" in str(s.get("shortname", "")) else "other"},
            "dta_bytes": len(raw)}
    if fetched is not None:
        summ["files"] = fetched
    # chart
    notes = fd / "notes.mid"
    if not (notes.exists() and notes.read_bytes()[:4] == b"MThd"):
        try:
            onyx(["unwrap", str(edat), "--to", str(notes)], fd)
        except RuntimeError as e:
            summ["chart_decrypt"] = f"FAILED: {e}"
    if notes.exists() and notes.read_bytes()[:4] == b"MThd":
        summ["chart_decrypt"] = "decrypted"
        summ["chart"] = chart_summary(notes)
    # audio: ending check + mixdown
    try:
        info = fme.inspect(mogg, notes if notes.exists() else None, ROOT / "tmp")
        info["status"] = "ok" if info["verdict"] == "OK" else "defect"
        summ["ending"] = info
    except Exception as e:  # noqa: BLE001
        summ["ending"] = {"status": "could_not_inspect", "reason": repr(e)[-300:]}
    try:
        summ["mix"] = mixdown(mogg, sg, fd / "mix.wav")
        summ["mix"]["file"] = str(fd / "mix.wav")
    except Exception as e:  # noqa: BLE001
        summ["mix"] = {"error": repr(e)[-300:]}
    (fd / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    px.HOST = rcfg.load_config()["ps3"].get("ip", px.HOST)
    fetched = {}
    if not a.no_fetch:
        con = Console()
        try:
            present = {n for d, _s, n in con.call(f"LIST {USRDIR}", lambda f: px.list_dir(f, USRDIR)) if d}
            missing = [x for x in a.folders if x not in present]
            if missing:
                raise SystemExit(f"not on the console: {missing}")
            for folder in a.folders:
                log(f"{folder}")
                fetched[folder] = fetch_folder(con, folder)
                (OUT / folder / "fetched.json").write_text(json.dumps(fetched[folder], indent=1), encoding="utf-8")
        finally:
            con.release()
        log("console released")
    for folder in a.folders:
        fj = OUT / folder / "fetched.json"
        f = fetched.get(folder) or (json.loads(fj.read_text(encoding="utf-8")) if fj.exists() else None)
        s = summarise(folder, f)
        log(f"{folder}: summary written ({s.get('chart_decrypt')}, ending {s['ending'].get('verdict', s['ending'].get('status'))})")


if __name__ == "__main__":
    main()
