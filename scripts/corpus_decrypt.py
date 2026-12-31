"""Decrypt every mirrored PS3 chart (.mid.edat -> .mid) with Onyx and build corpus/library.json.

  python -I scripts/corpus_decrypt.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = (Path(os.environ["RB3F_TEST_ROOT"]) if os.environ.get("RB3F_TEST_ROOT")   # tests only: a private root
        else Path("R:/") if os.path.exists("R:/scripts") else Path(__file__).resolve().parent.parent)
if os.environ.get("RB3F_TEST_ROOT"):
    os.write(2, f"[{Path(__file__).name}] RB3F_TEST_ROOT is set: data root {ROOT} (tests only)\n".encode())
sys.path.insert(0, str(ROOT))
from rb3f import dta  # noqa: E402

RAW = ROOT / "corpus" / "ps3_raw" / "USRDIR"
OUT = ROOT / "corpus" / "mid"
ONYX = ROOT / "tools" / "onyx" / "onyx.exe"


def decrypt(edat: Path, out_mid: Path) -> str:
    if out_mid.exists() and out_mid.stat().st_size > 100:
        return "kept"
    r = subprocess.run([str(ONYX), "unwrap", str(edat), "--to", str(out_mid)],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not out_mid.exists():
        return "FAILED: " + (r.stderr or r.stdout)[-300:].replace("\n", " | ")
    with open(out_mid, "rb") as fh:
        if fh.read(4) != b"MThd":
            out_mid.unlink()
            return "FAILED: output is not a MIDI file"
    return "decrypted"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    library = []
    for folder in sorted(p for p in RAW.iterdir() if p.is_dir()):
        dta_path = folder / "songs" / "songs.dta"
        if not dta_path.exists():
            continue
        try:
            songs = dta.load_songs(dta_path)
        except Exception as e:  # noqa: BLE001
            print(f"DTA parse failed {folder.name}: {e!r}")
            continue
        for s in songs:
            row = dta.summarize(s)
            row["folder"] = folder.name
            mp = row.get("midi_path") or ""
            # ("name" "songs/<short>/<short>") -> <folder>/songs/<short>/<short>.mid.edat
            edat = folder / (mp + ".mid.edat") if mp else None
            if edat is None or not edat.exists():
                cands = list((folder / "songs").glob("*/*.mid.edat"))
                edat = cands[0] if len(cands) == 1 else None
            if edat is None:
                row["mid"] = None
                row["decrypt"] = "no edat found"
            else:
                out_mid = OUT / f"{folder.name}__{edat.name[:-len('.mid.edat')]}.mid"
                row["mid"] = str(out_mid.relative_to(ROOT)).replace("\\", "/")
                jobs.append((row, edat, out_mid))
            library.append(row)

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda j: decrypt(j[1], j[2]), jobs))
    n_ok = 0
    for (row, edat, _o), res in zip(jobs, results):
        row["decrypt"] = res
        if res.startswith("FAILED"):
            row["mid"] = None
            print(f"{row['folder']}: {res}")
        else:
            n_ok += 1
    (ROOT / "corpus" / "library.json").write_text(json.dumps(library, indent=1), encoding="utf-8")
    print(f"songs in library: {len(library)}; charts decrypted: {n_ok}; failed: {len(jobs) - n_ok}")
    ids = {}
    for r in library:
        ids.setdefault(r.get("song_id"), []).append(r["folder"])
    dups = {k: v for k, v in ids.items() if len(v) > 1}
    print("duplicate song_ids:", json.dumps(dups) if dups else "none")
    non_numeric = [r["folder"] for r in library if not isinstance(r.get("song_id"), int)]
    print("non-numeric song_ids:", non_numeric if non_numeric else "none")


if __name__ == "__main__":
    main()
