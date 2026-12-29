"""Test-material prep (not part of the pipeline): RB multitrack .mogg -> plain stereo mixdown + truth stems.

python -I -m rb3f.audio.testprep   -> corpus/audio_tests/<slug>/{mix.wav, truth_<inst>.wav, layout.json}
The mixdown applies songs.dta pans/vols (crowd channels excluded) and is what the pipeline
ingests "as if the user dropped it in"; truth stems use the same gains (for SDR evaluation).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from rb3f import config, dta

TESTS = {
    "test_mess": ("O285625156MESSNOAHKAHAN", "o285625156_mess_noahkahan", "Mess", "Noah Kahan"),
    "test_starman": ("O610443DAVIDBOWIESTARMAN", "davidbowiestarman", "Starman", "David Bowie"),
    "test_yourewelcome": ("O780098DWAYNETHEROCKJOHNSON", "dpyourewelcome", "You're Welcome", "Dwayne Johnson"),
}
OUT = config.CORPUS / "audio_tests"


def _song_info(dta_path: Path) -> dict:
    s = dta.load_songs(dta_path)[0]
    inner = s["song"]
    if isinstance(inner, list):
        d = {}
        for item in inner:
            if isinstance(item, dict):
                d.update(item)
        inner = d
    return inner


def layout(folder: str) -> dict:
    parsed = dta.parse_file(config.CORPUS / "ps3_raw" / "USRDIR" / folder / "songs" / "songs.dta")

    def find(node, key):
        if isinstance(node, list):
            if node and str(node[0]) == key and not isinstance(node[0], list):
                return node[1:]
            for x in node:
                r = find(x, key)
                if r is not None:
                    return r
        return None

    e = parsed.entries[0]
    tracks = {}
    for t in find(e, "tracks")[0]:
        if isinstance(t, list) and len(t) >= 2:
            chans = t[1] if isinstance(t[1], list) else [t[1]]
            tracks[str(t[0])] = [int(c) for c in chans]
    pans = [float(v) for v in find(e, "pans")[0]]
    vols = [float(v) for v in find(e, "vols")[0]]
    crowd = find(e, "crowd_channels")
    crowd = [int(c) for c in crowd] if crowd else []
    return {"tracks": tracks, "pans": pans, "vols": vols, "crowd": crowd}


def prep(slug: str) -> Path:
    import soundfile as sf
    import soxr

    folder, short, title, artist = TESTS[slug]
    d = OUT / slug
    d.mkdir(parents=True, exist_ok=True)
    mogg = config.CORPUS / "ps3_raw" / "USRDIR" / folder / "songs" / short / f"{short}.mogg"
    ogg = OUT / f"{short}.ogg"
    if not ogg.exists():
        subprocess.run([str(config.ONYX), "unwrap", str(mogg), "--to", str(ogg)], check=True, capture_output=True)
    x, sr = sf.read(str(ogg), dtype="float32", always_2d=True)
    lay = layout(folder)
    nch = x.shape[1]
    gains = np.zeros((nch, 2), np.float32)
    for c in range(nch):
        if c in lay["crowd"]:
            continue
        pan = lay["pans"][c] if c < len(lay["pans"]) else 0.0
        g = 10 ** ((lay["vols"][c] if c < len(lay["vols"]) else 0.0) / 20)
        gains[c] = [g * min(1.0, 1 - pan), g * min(1.0, 1 + pan)]
    owner = {c: inst for inst, chans in lay["tracks"].items() for c in chans}
    groups = {}
    for c in range(nch):
        if c in lay["crowd"]:
            continue
        groups.setdefault(owner.get(c, "backing"), []).append(c)
    stems = {inst: x[:, cs] @ gains[cs] for inst, cs in groups.items()}
    mix = sum(stems.values())
    peak = float(np.abs(mix).max())
    scale = 0.95 / peak if peak > 0.95 else 1.0
    if sr != 44100:
        mix = soxr.resample(mix, sr, 44100)
        stems = {k: soxr.resample(v, sr, 44100) for k, v in stems.items()}
    sf.write(str(d / "mix.wav"), (mix * scale).astype(np.float32), 44100, subtype="PCM_16")
    for k, v in stems.items():
        sf.write(str(d / f"truth_{k}.wav"), (v * scale).astype(np.float32), 44100, subtype="FLOAT")
    config.save_json(d / "layout.json", {**lay, "groups": groups, "scale": scale, "source_sr": sr,
                                         "title": title, "artist": artist, "folder": folder, "short": short})
    print(f"{slug}: {nch} ch, groups {{{', '.join(f'{k}:{v}' for k, v in groups.items())}}}, scale {scale:.3f}")
    return d / "mix.wav"


if __name__ == "__main__":
    import sys

    for s in (sys.argv[1:] or TESTS):
        prep(s)
