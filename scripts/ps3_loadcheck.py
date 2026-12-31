"""Audit every custom on the console for faults that can stop a song from LOADING.

Works offline from the local mirror (corpus/ps3_raw, corpus/ps3_inventory.json, corpus/mid)
plus what ps3_scan_endings.py recorded in ps3/scan/endings.json (mogg type, channel count).
No FTP. Writes ps3/scan/loadcheck.json and prints a ranked table.

  python -I scripts/ps3_loadcheck.py            # audit + table
  python -I scripts/ps3_loadcheck.py --json     # also dump every song's checks

Severity (how likely the fault is to stop the song loading):
  1 critical  audio the PS3 cannot decrypt, chart that cannot be decrypted, missing/empty
              required file, channel lists that disagree with the audio
  2 high      structural problems the game must resolve at load (missing instrument track for
              a ranked part, missing [end], declared encoding the bytes do not match)
  3 medium    library problems that do not stop loading but hide songs / lose scores
              (non-numeric or duplicate song_id), path case mismatches
  4 low       differences from the working majority with no known load effect
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
sys.path.insert(0, str(ROOT))
from rb3f import dta  # noqa: E402

RAW = ROOT / "corpus" / "ps3_raw" / "USRDIR"
INVENTORY = ROOT / "corpus" / "ps3_inventory.json"
LIBRARY = ROOT / "corpus" / "library.json"
ENDINGS = ROOT / "ps3" / "scan" / "endings.json"
OUT = ROOT / "ps3" / "scan" / "loadcheck.json"
SCAN = ROOT / "ps3" / "scan"
ONYX = ROOT / "tools" / "onyx" / "onyx.exe"
USRDIR = "/dev_hdd0/game/BLUS30463/USRDIR"
SEV = {1: "critical", 2: "high", 3: "medium", 4: "low"}
RANK_TRACK = {"drum": ["PART DRUMS"], "guitar": ["PART GUITAR"], "bass": ["PART BASS"], "keys": ["PART KEYS"],
              "vocals": ["PART VOCALS"], "real_keys": ["PART REAL_KEYS_X"],
              "real_guitar": ["PART REAL_GUITAR", "PART REAL_GUITAR_22"],
              "real_bass": ["PART REAL_BASS", "PART REAL_BASS_22"]}
PLACEHOLDER_MASK = bytes(range(16))


def song_dict(s: dict) -> dict:
    """`song` sub-entry as a dict even when a nameless list (tracks_count) broke the dict form."""
    sg = s.get("song")
    if isinstance(sg, dict):
        return sg
    out = {}
    for item in sg or []:
        if isinstance(item, list) and item and isinstance(item[0], str):
            out[item[0]] = item[1] if len(item) == 2 else item[1:]
        elif isinstance(item, list) and len(item) == 1 and isinstance(item[0], list):
            out["_nameless_list"] = item[0]
    return out


def mid_facts(mid: Path) -> dict:
    import mido
    try:
        m = mido.MidiFile(str(mid))
    except Exception as e:  # noqa: BLE001
        return {"error": f"mido: {e!r}"}
    names, end_tick, end_type, last_note, n_tempo = [], None, None, {}, 0
    for i, tr in enumerate(m.tracks):
        names.append(tr.name)
        t = 0
        for msg in tr:
            t += msg.time
            if i == 0 and msg.type == "set_tempo":
                n_tempo += 1
            if tr.name == "EVENTS" and msg.type in ("text", "marker", "lyrics") and msg.text.strip() == "[end]":
                end_tick, end_type = t, msg.type
            if msg.type == "note_on" and msg.velocity > 0:
                last_note[tr.name] = t
    after = sorted(n for n, t in last_note.items() if end_tick is not None and t > end_tick)
    return {"tracks": names, "end_tick": end_tick, "end_type": end_type, "tempos": n_tempo, "ppq": m.ticks_per_beat,
            "notes_after_end": after, "type": m.type}


def mogg_crypto(mogg: Path) -> dict:
    """Header type + whether Onyx's fix-mogg (bad C3 keymask repair) would change the file."""
    with open(mogg, "rb") as fh:
        head = fh.read(20)
        ver, off, _mv, _ch, n = struct.unpack("<5I", head)
        fh.seek(0)
        hdr = fh.read(off)
    tail = hdr[20 + 8 * n:]
    info = {"version": ver, "tail_len": len(tail), "placeholder_keymask": PLACEHOLDER_MASK in tail}
    if ver >= 0x0C:
        tmp = Path(tempfile.mkdtemp(prefix="lc_", dir=str(ROOT / "tmp")))
        try:
            shutil.copy2(mogg, tmp / "in.mogg")
            r = subprocess.run([str(ONYX), "fix-mogg", "in.mogg", "--to", "out.mogg"], cwd=str(tmp),
                               capture_output=True, text=True, timeout=300)
            if r.returncode == 0 and (tmp / "out.mogg").exists():
                a, b = (tmp / "in.mogg").read_bytes()[:off], (tmp / "out.mogg").read_bytes()[:off]
                info["onyx_fix_mogg_changes_bytes"] = sum(x != y for x, y in zip(a, b))
            else:
                info["onyx_fix_mogg_error"] = (r.stderr or r.stdout)[-200:]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--extra-root", help="also check folders under this dir (layout <FOLDER>/songs/..., "
                                         "chart <FOLDER>/notes.mid, audio facts in <FOLDER>/summary.json "
                                         "'ending'); writes <dir>/loadcheck.json for those folders only")
    a = ap.parse_args()

    inv = json.loads(INVENTORY.read_text(encoding="utf-8"))
    files = {e["path"]: e.get("size") for e in inv if not e.get("dir")}
    dirs = {e["path"] for e in inv if e.get("dir")}
    lib = {r["folder"]: r for r in json.loads(LIBRARY.read_text(encoding="utf-8"))}
    end = json.loads(ENDINGS.read_text(encoding="utf-8")) if ENDINGS.exists() else {"songs": {}}
    scan_by_folder = {e["folder"]: e for e in end["songs"].values()}

    def load_tree(root: Path, extra: bool) -> list[dict]:
        out = []
        for folder in sorted(p.name for p in root.iterdir() if p.is_dir()):
            d = root / folder / "songs" / "songs.dta"
            if not d.exists():
                continue
            raw = d.read_bytes()
            try:
                entries = dta.load_songs(d)
            except Exception as e:  # noqa: BLE001
                out.append({"folder": folder, "parse_error": repr(e), "raw": raw, "root": root, "extra": extra})
                continue
            for s in entries:
                out.append({"folder": folder, "dta": s, "raw": raw, "n_in_dta": len(entries), "root": root,
                            "extra": extra})
        return out

    songs = load_tree(RAW, False)
    extras: list[dict] = []
    if a.extra_root:
        er = Path(a.extra_root)
        extras = load_tree(er, True)
        for s in extras:                     # local files of the extra folders, in console path form
            for p in (er / s["folder"]).rglob("*"):
                rel = p.relative_to(er).as_posix()
                if not rel.startswith(f"{s['folder']}/songs"):
                    continue
                rp = f"{USRDIR}/{rel}"
                if p.is_dir():
                    dirs.add(rp)
                else:
                    files[rp] = p.stat().st_size
            sj = er / s["folder"] / "summary.json"
            if sj.exists():
                scan_by_folder[s["folder"]] = json.loads(sj.read_text(encoding="utf-8")).get("ending") or {}
            s["mid"] = str(er / s["folder"] / "notes.mid")

    # song ids across mirror + rb3f builds
    ids = collections.defaultdict(list)
    for s in songs:
        if "dta" in s:
            ids[repr(s["dta"].get("song_id"))].append(s["folder"])
    for bj in (ROOT / "songs").glob("*/dist/build.json"):
        b = json.loads(bj.read_text(encoding="utf-8"))
        if b.get("folder") and scan_by_folder.get(b["folder"], {}).get("status") == "checked_at_build":
            ids[repr(b.get("song_id"))].append(b["folder"])

    # majority field sets (for the 'missing vs working majority' check)
    n_ok = len(songs)
    top_cnt = collections.Counter(k for s in songs if "dta" in s for k in s["dta"] if not k.startswith("_"))
    sub_cnt = collections.Counter(k for s in songs if "dta" in s for k in song_dict(s["dta"]))
    common_top = {k for k, c in top_cnt.items() if c >= 0.95 * n_ok}
    common_sub = {k for k, c in sub_cnt.items() if c >= 0.95 * n_ok and not k.startswith("_")}

    for s in extras:
        if "dta" in s:
            ids[repr(s["dta"].get("song_id"))].append(s["folder"])

    results = {}
    for s in songs + extras:
        folder = s["folder"]
        flags: list[tuple[int, str, str]] = []

        def flag(sev, code, msg):
            flags.append((sev, code, msg))

        if "parse_error" in s:
            flag(1, "dta_parse", f"songs.dta does not parse: {s['parse_error']}")
            results[folder] = {"folder": folder, "flags": flags}
            continue
        t = s["dta"]
        sg = song_dict(t)
        short = t.get("shortname")
        name = sg.get("name") or ""
        parts = name.split("/")
        sub, base = (parts[1], parts[2]) if len(parts) == 3 and parts[0] == "songs" else (None, None)
        scan = scan_by_folder.get(folder, {})
        row = lib.get(folder, {})
        entry = {"folder": folder, "shortname": short, "title": t.get("name"), "artist": t.get("artist"),
                 "song_name_path": name, "mogg_version": (scan.get("mogg") or {}).get("version"),
                 "channels": scan.get("channels"), "song_id": t.get("song_id")}

        # --- files / naming
        if s["n_in_dta"] > 1:
            flag(4, "multi_song_dta", f"{s['n_in_dta']} songs in one songs.dta")
        if sub is None:
            flag(1, "song_name_malformed", f"song name path is not songs/<dir>/<base>: {name!r}")
        else:
            base_dir = f"{USRDIR}/{folder}/songs/{sub}"
            if base_dir not in dirs:
                ci = [p for p in dirs if p.lower() == base_dir.lower()]
                flag(1 if not ci else 3, "song_dir_missing" if not ci else "song_dir_case",
                     f"songs/{sub} not on console" + (f" (case differs: {ci[0].rsplit('/', 1)[-1]})" if ci else ""))
            need = {"mogg": f"{base_dir}/{base}.mogg", "chart": f"{base_dir}/{base}.mid.edat",
                    "milo": f"{base_dir}/gen/{base}.milo_ps3"}
            if t.get("album_art") == 1:
                need["album art"] = f"{base_dir}/gen/{base}_keep.png_ps3"
            for what, p in need.items():
                sz = files.get(p)
                if sz is None:
                    ci = [q for q in files if q.lower() == p.lower()]
                    sev = 3 if ci else (2 if what == "album art" else 1)
                    flag(sev, f"{what.replace(' ', '_')}_missing",
                         f"{what} file {p.rsplit('/', 1)[-1]} " + ("only with different case" if ci else "missing"))
                elif sz == 0:
                    flag(1, f"{what.replace(' ', '_')}_empty", f"{what} file is zero bytes")
            lp = s["root"] / folder / "songs" / sub
            edat = lp / f"{base}.mid.edat"
            if edat.exists():
                h = edat.read_bytes()[:0x40]
                _ver, lic, _typ = struct.unpack(">III", h[4:16])
                cid = h[0x10:0x40].rstrip(b"\0").decode("ascii", "replace")
                entry["edat"] = {"magic": h[:4].hex(), "license": lic, "content_id": cid}
                if h[:4] != b"NPD\0":
                    flag(1, "edat_header", f"chart file is not an NPD edat (magic {h[:4].hex()})")
                elif lic != 3 or cid != f"UP8802-BLUS30463_00-{folder}":
                    flag(1, "edat_header", f"chart edat licence {lic} / content id {cid!r} (all working customs: "
                                           f"licence 3, content id UP8802-BLUS30463_00-<folder>)")
            milo = lp / "gen" / f"{base}.milo_ps3"
            if milo.exists() and milo.read_bytes()[:4] != bytes.fromhex("afdebeca"):
                flag(2, "milo_header", f"milo magic {milo.read_bytes()[:4].hex()} (all others afdebeca)")
            if short != sub:
                sev = 4
                flag(sev, "shortname_ne_dir",
                     f"DTA key {short!r} differs from song folder {sub!r}" + (" (case only)" if
                                                                              str(short).lower() == sub.lower() else ""))
            if base != sub:
                flag(4, "base_ne_dir", f"file base {base!r} differs from song folder {sub!r}")
            for nm, lim in ((folder, 27), (sub, 26)):
                if len(nm) > lim:
                    flag(4, "name_long", f"{nm!r} is {len(nm)} chars (Onyx convention <= {lim})")

        # --- audio container
        v = entry["mogg_version"]
        if v is None and scan.get("status") not in (None, "checked_at_build"):
            flag(2, "audio_not_inspected", f"scan status {scan.get('status')}")
        elif v is not None and v != 11:
            msg = f"mogg type 0x{v:02X} (every other custom on this console is 0x0B)"
            orig = SCAN / folder / "original.mogg"
            if s.get("extra") and sub:
                orig = s["root"] / folder / "songs" / sub / f"{base}.mogg"
            if orig.exists():
                c = mogg_crypto(orig)
                entry["mogg_crypto"] = c
                if c.get("placeholder_keymask"):
                    msg += "; header carries the placeholder keymask 00 01 02 .. 0F"
                if c.get("onyx_fix_mogg_changes_bytes"):
                    msg += f"; Onyx fix-mogg (bad C3 keymask repair) rewrites {c['onyx_fix_mogg_changes_bytes']} header bytes"
            flag(1, "mogg_encryption", msg)

        # --- channels vs dta
        ch = entry["channels"]
        if ch:
            for key in ("pans", "vols", "cores"):
                lst = sg.get(key)
                if not isinstance(lst, list):
                    flag(1, f"{key}_missing", f"song.{key} missing")
                elif len(lst) != ch:
                    flag(1, "channel_count", f"len({key})={len(lst)} but audio has {ch} channels")
            idx = [i for v2 in (sg.get("tracks") or {}).values() if isinstance(v2, list) for i in v2]
            idx += list(sg.get("crowd_channels") or [])
            bad = [i for i in idx if not isinstance(i, int) or i >= ch or i < 0]
            if bad:
                flag(1, "track_index_range", f"track/crowd channel indices {bad} outside 0..{ch - 1}")
            tc = sg.get("tracks_count") or sg.get("_nameless_list")
            if isinstance(tc, list) and all(isinstance(x, int) for x in tc) and sum(tc) != ch:
                flag(2, "tracks_count", f"tracks_count sums to {sum(tc)} but audio has {ch} channels")
            if "_nameless_list" in sg:
                flag(4, "nameless_tracks_count", "tracks_count written as an unnamed list (Starman has this and plays)")

        # --- chart
        mid = Path(s["mid"]) if s.get("mid") else (ROOT / row["mid"] if row.get("mid") else None)
        if not mid or not mid.exists():
            flag(1, "chart_undecryptable",
                 f"chart .mid.edat does not decrypt with this folder's key ({str(row.get('decrypt'))[:80]})")
        else:
            mf = mid_facts(mid)
            entry["chart"] = {k: mf.get(k) for k in ("end_tick", "end_type", "tempos", "ppq", "notes_after_end", "type")}
            if "error" in mf:
                flag(1, "chart_unreadable", mf["error"])
            else:
                tn = set(mf["tracks"])
                if "EVENTS" not in tn:
                    flag(2, "no_events_track", "no EVENTS track")
                elif mf["end_tick"] is None:
                    flag(2, "no_end_event", "EVENTS has no [end]")
                elif mf["end_type"] != "text":
                    flag(4, "end_event_type", f"[end] is a {mf['end_type']} meta event, not text "
                                              "(no known load effect; not reported failing elsewhere)")
                if "BEAT" not in tn:
                    flag(2, "no_beat_track", "no BEAT track")
                if mf["tempos"] == 0:
                    flag(4, "no_tempo", "no tempo events (defaults to 120 BPM)")
                if mf["notes_after_end"]:
                    flag(4, "notes_after_end", f"notes after [end] in {', '.join(mf['notes_after_end'])}")
                for inst, rank in (t.get("rank") or {}).items():
                    if isinstance(rank, int) and rank > 0 and inst in RANK_TRACK:
                        if not any(x in tn for x in RANK_TRACK[inst]):
                            flag(2, "ranked_part_no_track", f"rank {inst}={rank} but no {RANK_TRACK[inst][0]} track")
                vp = sg.get("vocal_parts")
                if isinstance(vp, int) and vp >= 2:
                    miss = [f"HARM{i}" for i in range(1, vp + 1) if f"HARM{i}" not in tn]
                    if miss:
                        flag(2, "harmony_tracks", f"vocal_parts {vp} but missing {', '.join(miss)}")
                sl = t.get("song_length")
                se = scan.get("chart_end_seconds")
                if isinstance(sl, int) and se and abs(sl / 1000 - se) > 30:
                    flag(4, "song_length_vs_end", f"song_length {sl / 1000:.1f}s vs [end] {se:.1f}s")

        # --- ids
        sid = t.get("song_id")
        if not isinstance(sid, int):
            flag(3, "song_id_non_numeric", f"song_id {sid!r} is not numeric")
        dup = [f for f in ids[repr(sid)] if f != folder]
        if dup:
            flag(3, "song_id_duplicate", f"song_id {sid!r} also used by {', '.join(dup)}")

        # --- dta fields vs working majority
        for k in sorted(common_top - set(t)):
            flag(4, "dta_field_missing", f"'{k}' missing (present in >=95% of customs)")
        for k in sorted(common_sub - set(sg)):
            flag(4, "dta_song_field_missing", f"song.'{k}' missing (present in >=95% of customs)")
        if t.get("version") != 30:
            flag(4, "dta_version", f"version {t.get('version')} (troubleshoot guide: version 1 + format 10 breaks venue animations)")
        if t.get("rating") == 4:
            flag(3, "rating_unrated", "rating 4 (Unrated) is greyed out by default parental control")
        enc = t.get("encoding")
        rawb = s["raw"]
        if enc == "utf8":
            try:
                rawb.decode("utf-8")
            except UnicodeDecodeError as e:
                flag(2, "encoding_invalid", f"declares utf8 but bytes are not valid UTF-8 ({e.reason} at {e.start})")
        elif any(b >= 0x80 for b in rawb):
            try:
                rawb.decode("utf-8")
                if any(b >= 0xC2 for b in rawb):
                    flag(4, "encoding_mojibake", "declares latin1 but non-ASCII text is UTF-8 (shows garbled)")
            except UnicodeDecodeError:
                pass
        entry["flags"] = [{"severity": sv, "level": SEV[sv], "code": c, "detail": m} for sv, c, m in sorted(flags)]
        entry["worst"] = min((sv for sv, _c, _m in flags), default=None)
        results[folder] = entry

    # rb3f builds (not in the mirror): checked at build, only id clashes apply
    for f, e in scan_by_folder.items():
        if e.get("status") == "checked_at_build" and f not in results:
            results[f] = {"folder": f, "title": e.get("title"), "artist": e.get("artist"),
                          "checked_at_build": True, "flags": [], "worst": None}

    out_path = OUT
    if extras:                                   # extra folders only; the library files are left alone
        results = {s["folder"]: results[s["folder"]] for s in extras}
        out_path = Path(a.extra_root) / "loadcheck.json"
    counts = collections.Counter((fl["level"], fl["code"]) for r in results.values() for fl in r["flags"])
    out = {"made_by": "scripts/ps3_loadcheck.py", "songs": results,
           "counts_by_reason": {f"{lv}:{c}": n for (lv, c), n in sorted(counts.items())},
           "songs_by_worst": dict(collections.Counter(SEV.get(r["worst"], "clean") for r in results.values()))}
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    # merge a compact summary into endings.json so both audits report together
    if ENDINGS.exists() and not extras:
        for key, e in end["songs"].items():
            r = results.get(e["folder"])
            if r is not None:
                e["loadcheck"] = {"worst": SEV.get(r["worst"], "clean"),
                                  "codes": sorted({fl["code"] for fl in r["flags"] if fl["severity"] <= 3})}
        end["loadcheck_file"] = str(OUT)
        tmp = ENDINGS.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(end, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ENDINGS)

    print(json.dumps({"songs": len(results), "by_worst": out["songs_by_worst"]}, indent=1))
    print("\ncounts by reason:")
    for k, n in out["counts_by_reason"].items():
        print(f"  {n:4}  {k}")
    print("\nflagged songs (critical..medium), ranked:")
    for r in sorted(results.values(), key=lambda r: (r["worst"] or 9, r["folder"])):
        if r["worst"] and r["worst"] <= 3:
            det = "; ".join(f"[{fl['level']}] {fl['detail']}" for fl in r["flags"] if fl["severity"] <= 3)
            print(f"  {SEV[r['worst']]:8} {r['folder']:28} {r.get('title')} - {r.get('artist')}: {det}")
    if a.json:
        print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
