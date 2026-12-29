"""Synthetic song folders for the chart / validate / run tests (no audio models needed).

`make_song(songs_dir, slug, kit="kit")` writes song.json and analysis/{beatgrid, sections,
drums, notes_guitar/bass/keys}.json for a 120 BPM 4/4 song with a 2-bar count-in, a verse /
chorus form and a detector-noisy drum groove (missed hits, jitter, ghost detections, fills at
section ends). `kit="percussion"` produces perc_low/mid/high hits instead.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

BPM = 120.0
SPB = 60.0 / BPM
FORM = [("intro", 4, 0, 0.3), ("verse", 8, 1, 0.4), ("chorus", 8, 2, 0.9), ("verse", 8, 1, 0.45),
        ("chorus", 8, 2, 0.95), ("bridge", 8, 3, 0.6), ("chorus", 8, 2, 1.0), ("outro", 4, 4, 0.5)]
COUNT_IN_BARS = 2


def _t(bar: int, beat: float) -> float:
    return ((bar - 1) * 4 + (beat - 1)) * SPB


def make_song(songs_dir, slug: str = "synth_song", kit: str = "kit", seed: int = 1, with_notes: bool = True) -> Path:
    rnd = random.Random(seed)
    root = Path(songs_dir) / slug
    an = root / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    music_bars = sum(f[1] for f in FORM)
    first = COUNT_IN_BARS + 1
    last_bar = first + music_bars - 1
    total_bars = last_bar + 6
    beats = []
    for bar in range(1, total_bars + 1):
        for b in range(1, 5):
            beats.append({"t": round(_t(bar, b), 6), "bar": bar, "beat": b, "synthetic": bar < first or bar > last_bar})
    music_start = _t(first, 1)
    music_end = _t(last_bar + 1, 1) + 0.5
    duration = music_end + 5.0
    (an / "beatgrid.json").write_text(json.dumps({
        "duration": duration, "pad_seconds": music_start, "tail_silence": 4.0, "beats": beats,
        "time_signatures": [{"bar": 1, "num": 4, "den": 4}], "music_start": music_start, "music_end": music_end,
        "confidence": {"overall": 0.95, "low_spans": []}}))
    secs, bar = [], first
    for label, n, group, energy in FORM:
        secs.append({"t0": round(_t(bar, 1), 4), "t1": round(_t(bar + n, 1), 4), "label": label, "group": group,
                     "energy": energy, "bar0": bar, "bars": n})
        bar += n
    (an / "sections.json").write_text(json.dumps({"sections": secs}))

    hits = []

    def hit(t, cls, vel):
        if rnd.random() < 0.06:              # missed detection
            return
        hits.append({"t": round(t + rnd.gauss(0, 0.012), 4), "cls": cls, "vel": round(vel, 3)})

    for s in secs:
        b0, n = s["bar0"], s["bars"]
        for b in range(b0, b0 + n):
            fill = (b == b0 + n - 1) and s["label"] != "outro"
            if kit == "kit":
                if b == b0:
                    hit(_t(b, 1), "crash", 0.9)
                for k in range(8):
                    beat = 1 + k / 2
                    if fill and beat >= 3:
                        continue
                    cls = "ride" if s["label"] == "chorus" else "hihat_closed"
                    if not (b == b0 and k == 0):
                        hit(_t(b, beat), cls, 0.6 if k % 2 == 0 else 0.4)
                for beat in (1, 3, 3.5) if s["label"] == "chorus" else (1, 3):
                    if not (fill and beat > 3):
                        hit(_t(b, beat), "kick", 0.85)
                for beat in (2, 4):
                    if not (fill and beat == 4):
                        hit(_t(b, beat), "snare", 0.9)
                if fill:
                    for k, cls in enumerate(["tom_high", "tom_high", "tom_mid", "tom_mid", "tom_low", "tom_low"]):
                        hit(_t(b, 3 + k / 4 + 0.5), cls, 0.8)
                if rnd.random() < 0.3:        # ghost detection
                    hits.append({"t": round(_t(b, 2.75), 4), "cls": "snare", "vel": 0.2})
            elif kit == "logdrum":
                # low drum pulse on every 8th (accent on 1), off-beat mid log-drum figures,
                # a few high clicks: the "where_you_are" shape
                for k in range(8):
                    hit(_t(b, 1 + k / 2), "perc_low", 0.9 if k == 0 else 0.4)
                for beat in (1.75, 4.5, 4.75):
                    hit(_t(b, beat), "perc_mid", 0.5)
                if b % 4 == 0:
                    hit(_t(b, 1.5), "perc_high", 0.6)
            else:
                for k in range(16):
                    beat = 1 + k / 4
                    hit(_t(b, beat), "perc_high", 0.5 + 0.3 * (k % 4 == 0))
                for beat in (1, 2.5, 3):
                    hit(_t(b, beat), "perc_low", 0.8)
                for beat in (2, 4):
                    hit(_t(b, beat), "perc_mid", 0.75)
                if fill:
                    for k in range(4):
                        hit(_t(b, 3 + k / 4), "perc_mid", 0.6)
    hits.sort(key=lambda h: h["t"])
    (an / "drums.json").write_text(json.dumps({"hits": hits, "kit": "kit" if kit == "kit" else "percussion", "classes": sorted({h["cls"] for h in hits}),
                                               "class_map_note": "synthetic"}))
    if with_notes:
        scale = {"guitar": [64, 67, 69, 71, 74], "bass": [40, 43, 45, 47, 50], "keys": [72, 76, 79, 81, 84]}
        for part, pitches in scale.items():
            notes, onsets = [], []
            for s in secs:
                for b in range(s["bar0"], s["bar0"] + s["bars"]):
                    step = 0.5 if part != "keys" else 1.0
                    k = 0
                    beat = 1.0
                    while beat < 5:
                        t = _t(b, beat)
                        p = pitches[(k + s["group"]) % len(pitches)]
                        notes.append({"t": round(t, 4), "dur": step * SPB * 0.9, "pitch": p, "vel": 0.7})
                        onsets.append({"t": round(t + rnd.gauss(0, 0.008), 4), "strength": 0.8})
                        beat += step
                        k += 1
            (an / f"notes_{part}.json").write_text(json.dumps({"stem": part, "notes": notes, "onsets": onsets,
                                                               "polyphony_hint": "mono"}))
    (root / "song.json").write_text(json.dumps({
        "slug": slug, "title": "Synthetic Song", "artist": "Test Band", "album": None, "year": 2026,
        "genre": "rock", "sub_genre": "rock", "vocal_gender": "male", "song_id": None,
        "author": "RB3 Custom Factory", "source_file": "audio/source.wav", "cover": None, "lyrics_source": "none",
        "stages": {}}, indent=1))
    return root


def test_fixture_builds(tmp_path):
    root = make_song(tmp_path, "fx")
    bg = json.loads((root / "analysis" / "beatgrid.json").read_text())
    assert bg["beats"][0]["t"] == 0.0
    assert (root / "analysis" / "drums.json").exists()
