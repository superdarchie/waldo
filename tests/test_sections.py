"""Section detection (rb3f/audio/sections.py) on synthetic inputs: boundary snapping, phrase
lengths, labelling by repetition / role, numbering, neutral fallback, and the I/O wrapper."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rb3f.audio import sections as S

# ----------------------------------------------------------------------------- synthetic songs
MAT = {  # material -> (drums dB, bass dB, guitar dB, keys dB, vocal, backing, loudness dB)
    "intro": (-95, -95, -20, -24, 0.0, 0.0, -24),
    "verse": (-20, -22, -24, -30, 1.0, 0.0, -20),
    "chorus": (-17, -19, -18, -22, 1.0, 1.0, -15),
    "stop": (-95, -95, -95, -40, 0.0, 0.0, -30),
    "solo": (-20, -22, -12, -30, 0.0, 0.0, -17),
    "outro": (-95, -30, -22, -26, 0.0, 0.0, -26),
}


def make_song(plan, first_bar=3, seed=0, chord_material=None, noise=0.05, bar_sec=2.0):
    """plan: [(material, bars)]. Chords repeat on a 4-bar cycle per material (or per
    chord_material[material] when given, to make two materials share their harmony)."""
    rng = np.random.default_rng(seed)
    chord_material = chord_material or {}
    templates = {}
    rows = []
    for mat, nb in plan:
        cm = chord_material.get(mat, mat)
        if cm not in templates:
            templates[cm] = rng.random((4, 24)) ** 3
        for k in range(nb):
            rows.append((mat, cm, k))
    n = len(rows)
    chroma = np.array([templates[cm][k % 4] for _m, cm, k in rows]) + noise * rng.random((n, 24))
    mf_t = {m: rng.normal(0, 1, 13) for m in MAT}
    mfcc = np.array([mf_t[m] for m, _c, _k in rows]) + noise * rng.normal(0, 1, (n, 13))
    stems = {name: np.array([MAT[m][i] for m, _c, _k in rows], float) + rng.normal(0, 0.5, n)
             for i, name in enumerate(("drums", "bass", "guitar", "keys"))}
    voc = np.array([MAT[m][4] for m, _c, _k in rows], float)
    back = np.array([MAT[m][5] for m, _c, _k in rows], float)
    stems["vocals"] = np.where(voc > 0, -20.0, -90.0) + rng.normal(0, 0.5, n)
    stems["vocals_backing"] = np.where(back > 0, -24.0, -90.0) + rng.normal(0, 0.5, n)
    rms = np.array([MAT[m][6] for m, _c, _k in rows], float) + rng.normal(0, 0.3, n)
    pat_t = {m: rng.random(16) for m in MAT}
    pat = np.array([pat_t[m] for m, _c, _k in rows]) + noise * rng.random((n, 16))
    bars = np.arange(first_bar, first_bar + n)
    t0 = (bars - first_bar) * bar_sec + 4.0
    F = S.BarFeatures(bars=bars, t0=t0, t1=t0 + bar_sec, chroma=chroma, mfcc=mfcc, rms_db=rms, stems=stems,
                      drum_pat=pat, voc=voc, voc_back=back, words=None, grid_conf=1.0, voc_lead=voc.copy())
    return F, rows


POP = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("solo", 8), ("chorus", 8),
       ("outro", 4)]


def starts(plan, first_bar=3):
    out, b = [], first_bar
    for _m, nb in plan:
        out.append(b)
        b += nb
    return out


def base(prc: str) -> str:
    import re

    return re.sub(r"(_\d+[a-z]?|_[a-z])$", "", prc[4:])


# ----------------------------------------------------------------------------- DP / snapping
def test_dp_prefers_8_bar_phrases_on_flat_evidence():
    rng = np.random.default_rng(1)
    b = 0.2 + 0.05 * rng.random(32)
    segs = S.dp_segment(b)
    assert [e - s for s, e in segs] == [8, 8, 8, 8]


def test_dp_follows_strong_evidence_off_the_grid():
    # verse 0-8, a 3-bar stop 8-11, chorus 11-19, verse 19-27: strong changes at 8, 11, 19
    b = np.full(27, 0.15)
    b[[8, 11, 19]] = 1.0
    cuts = [s for s, _e in S.dp_segment(b)]
    assert {8, 11, 19} <= set(cuts), cuts


def test_dp_does_not_cut_on_weak_bumps():
    b = np.full(24, 0.1)
    b[[5, 13, 19]] = 0.35                # weak, off-phrase bumps
    b[[8, 16]] = 0.9
    cuts = [s for s, _e in S.dp_segment(b)][1:]
    assert cuts == [8, 16]


def test_boundaries_snap_to_section_bars():
    F, _ = make_song(POP)
    res = S.segment_features(F)
    got = [s["bar0"] for s in res["sections"]]
    want = starts(POP)
    for w in want:
        assert any(abs(g - w) == 0 for g in got), (w, got)
    # bars are only labelled, never renumbered: contiguous cover of the input bars
    secs = res["sections"]
    assert secs[0]["bar0"] == F.bars[0]
    assert secs[-1]["bar0"] + secs[-1]["bars"] == F.bars[-1] + 1
    for a, b in zip(secs, secs[1:]):
        assert a["bar0"] + a["bars"] == b["bar0"]
        assert a["t1"] == pytest.approx(b["t0"])


def test_section_lengths_follow_phrases():
    F, _ = make_song(POP)
    lens = [s["bars"] for s in S.segment_features(F)["sections"]]
    assert all(L % 4 == 0 for L in lens), lens


# ----------------------------------------------------------------------------- labels
def test_labels_by_repetition_and_role():
    F, _ = make_song(POP)
    res = S.segment_features(F)
    labs = [s["label"] for s in res["sections"]]
    assert labs == ["intro", "verse", "chorus", "verse", "chorus", "solo", "chorus", "outro"], labs
    prc = [s["prc"] for s in res["sections"]]
    assert prc == ["prc_intro", "prc_verse_1", "prc_chorus_1", "prc_verse_2", "prc_chorus_2", "prc_gtr_solo",
                   "prc_chorus_3", "prc_outro"]
    assert not res["fallback"]
    assert all(0.0 <= s["confidence"] <= 1.0 for s in res["sections"])
    # repeats of the same material share a group id
    g = {s["prc"]: s["group"] for s in res["sections"]}
    assert g["prc_chorus_1"] == g["prc_chorus_2"] == g["prc_chorus_3"]
    assert g["prc_verse_1"] == g["prc_verse_2"] != g["prc_chorus_1"]


def test_prechorus_and_break():
    plan = [("intro", 4), ("verse", 8), ("stop", 2), ("chorus", 8), ("verse", 8), ("stop", 2), ("chorus", 8),
            ("outro", 4)]
    F, rows = make_song(plan)
    # the stop bars carry a sung pickup line: a prechorus
    for k, (m, _c, _k) in enumerate(rows):
        if m == "stop":
            F.voc[k] = 1.0
            F.voc_lead[k] = 1.0
    labs = [(s["bar0"], s["label"]) for s in S.segment_features(F)["sections"]]
    st = starts(plan)
    assert (st[2], "prechorus") in labs and (st[5], "prechorus") in labs, labs


def test_instrumental_stop_without_vocals_is_a_break():
    plan = [("intro", 4), ("verse", 8), ("chorus", 8), ("stop", 4), ("verse", 8), ("chorus", 8), ("outro", 4)]
    F, _ = make_song(plan)
    labs = {s["bar0"]: s["label"] for s in S.segment_features(F)["sections"]}
    assert labs.get(starts(plan)[3]) == "break", labs


def test_lyrics_separate_verse_from_chorus_over_the_same_music():
    """Verse and chorus share chords, timbre and level; only the words tell them apart."""
    plan = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("outro", 4)]
    F, rows = make_song(plan, chord_material={"chorus": "verse"})
    F.mfcc[:] = F.mfcc[[0 if m == "intro" else 4 for m, _c, _k in rows]]
    F.rms_db[:] = -20.0
    F.voc_back[:] = 0.0
    F.stems = {k: np.where(np.array([m in ("verse", "chorus") for m, _c, _k in rows]), -20.0, v)
               for k, v in F.stems.items()}
    hook = ["hook%d" % i for i in range(12)]
    words, verse_no = [], 0
    for m, _c, j in rows:
        if m == "chorus":
            words.append(hook[j:j + 3])               # the same words every chorus
        elif m == "verse":
            if j == 0:
                verse_no += 1
            words.append(["v%d_%d_%d" % (verse_no, j, x) for x in range(3)])
        else:
            words.append([])
    F.words = words
    labs = [(s["bar0"], s["label"]) for s in S.segment_features(F)["sections"]]
    st = starts(plan)
    assert (st[1], "verse") in labs and (st[3], "verse") in labs, labs
    assert (st[2], "chorus") in labs and (st[4], "chorus") in labs, labs


def test_intro_exists_when_the_song_has_one():
    F, _ = make_song(POP)
    secs = S.segment_features(F)["sections"]
    assert secs[0]["label"] == "intro" and secs[0]["prc"] == "prc_intro"


def test_no_intro_when_vocals_start_at_once():
    plan = [("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("outro", 4)]
    F, _ = make_song(plan)
    assert S.segment_features(F)["sections"][0]["label"] == "verse"


# ----------------------------------------------------------------------------- names
def test_number_sections_and_vocabulary():
    names = S._valid_names()
    labels = ["intro", "intro", "verse", "verse", "chorus", "verse", "chorus", "chorus", "solo", "outro"]
    cont = [False, True, False, True, False, False, False, False, False, False]
    got = S.number_sections(labels, cont)
    assert got == ["prc_intro_a", "prc_intro_b", "prc_verse_1a", "prc_verse_1b", "prc_chorus_1", "prc_verse_2",
                   "prc_chorus_2", "prc_chorus_3", "prc_gtr_solo", "prc_outro"]
    if names:
        assert all(n in names for n in got)


def test_number_sections_past_nine_stays_unique_and_valid():
    labels = ["chorus", "verse"] * 12
    got = S.number_sections(labels)
    ch = [n for n in got if n.startswith("prc_chorus")]
    assert ch[:9] == [f"prc_chorus_{i}" for i in range(1, 10)]
    assert ch[9:12] == ["prc_chorus_9b", "prc_chorus_9c", "prc_chorus_9d"]    # as events.py does
    names = S._valid_names()
    if names:
        assert all(n in names for n in got)


def test_neutral_names_by_material():
    assert S.neutral_names([3, 3, 5, 3, 7]) == ["prc_a1", "prc_a2", "prc_b1", "prc_a3", "prc_c1"]


def test_split_run_uses_harmonix_lengths():
    assert S.split_run([4, 4, 4, 4]) == [0, 2]          # 16 -> 8 + 8
    assert S.split_run([4, 4, 4]) == [0]                # 12 stays one section
    assert S.split_run([8, 8, 8]) == [0, 1, 2]
    assert S.split_run([3, 4, 4, 4, 4, 4, 2]) != [0]    # 25 bars is never one section


def test_cap_runs_and_fold_tail():
    secs = [{"s": i * 4, "e": i * 4 + 4, "label": "intro", "phrases": [i * 4], "groups": [0], "confs": [0.8],
             "cont": i > 0} for i in range(7)]
    out = S.cap_runs(secs)
    assert len(out) == S.RUN_CAPACITY["intro"] and out[0]["s"] == 0 and out[-1]["e"] == 28
    tail = [{"s": 0, "e": 8, "label": "outro", "phrases": [0], "groups": [1], "confs": [0.8], "cont": False},
            {"s": 8, "e": 10, "label": "outro", "phrases": [8], "groups": [2], "confs": [0.7], "cont": True}]
    out = S.fold_tail(tail)
    assert len(out) == 1 and out[0]["e"] == 10


# ----------------------------------------------------------------------------- fallback / confidence
def test_forced_fallback_is_a_neutral_8_bar_grid_aligned_to_the_phrases():
    plan = [("intro", 6), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("outro", 4)]
    F, _ = make_song(plan)
    res = S.segment_features(F, force_fallback=True)
    assert res["fallback"]
    secs = res["sections"]
    assert secs[0]["label"] == "intro"
    inner = [s for s in secs if s["label"] not in ("intro", "outro")]
    assert inner and all(s["label"] == "section" and s["neutral"] for s in inner)
    assert all(s["prc"].startswith("prc_") and s["prc"][4] in "abcdefghijk" for s in inner)
    # grid lines sit on the song's own phrase starts (bar 9 = 3 + 6), not on bar 3 + 8k
    phase = {(s["bar0"] - 9) % 8 for s in inner}
    assert phase == {0}, [s["bar0"] for s in secs]
    names = S._valid_names()
    if names:
        assert all(s["prc"] in names for s in secs)


def test_low_confidence_song_falls_back(monkeypatch):
    rng = np.random.default_rng(3)
    n = 48
    bars = np.arange(1, n + 1)
    t0 = bars * 2.0
    F = S.BarFeatures(bars=bars, t0=t0, t1=t0 + 2.0, chroma=rng.random((n, 24)), mfcc=rng.normal(0, 1, (n, 13)),
                      rms_db=rng.normal(-20, 1, n), stems={"drums": rng.normal(-20, 1, n)},
                      drum_pat=rng.random((n, 16)), voc=(rng.random(n) > 0.5).astype(float), voc_back=None,
                      words=None, grid_conf=0.3)
    structured = S.segment_features(make_song(POP)[0])["confidence"]
    res = S.segment_features(F)
    assert res["confidence"] < structured
    monkeypatch.setattr(S, "FALLBACK_BELOW", 1.01)
    res = S.segment_features(F)
    assert res["fallback"] and all(s["neutral"] or s["label"] in ("intro", "outro") for s in res["sections"])


def test_low_confidence_section_gets_a_neutral_label(monkeypatch):
    monkeypatch.setattr(S, "NEUTRAL_BELOW", 0.99)
    F, _ = make_song(POP)
    secs = S.segment_features(F)["sections"]
    inner = [s for s in secs if s["label"] not in ("intro", "outro")]
    assert all(s["label"] == "section" and s["neutral"] and s["prc"][4] in "abcdefghijk" for s in inner)
    # same material -> same letter
    by_group = {}
    for s in inner:
        by_group.setdefault(s["group"], set()).add(s["prc"][4])
    assert all(len(v) == 1 for v in by_group.values())


def test_tiny_input():
    F, _ = make_song([("verse", 3)])
    res = S.segment_features(F)
    assert len(res["sections"]) == 1 and res["sections"][0]["neutral"]


# ----------------------------------------------------------------------------- I/O wrapper
class _FakePaths:
    def __init__(self, root):
        self.root = root
        self.mix = root / "mix.wav"
        self.analysis = root / "analysis"
        self.beatgrid = self.analysis / "beatgrid.json"

    def stem(self, name):
        return self.root / f"{name}.wav"


def test_segment_reads_audio_and_keeps_old_keys(tmp_path):
    import soundfile as sf

    sr = 22050
    bpm = 120.0
    beat = 60.0 / bpm
    n_bars = 24
    dur = n_bars * 4 * beat + 2.0
    t = np.arange(int(dur * sr)) / sr
    plan = ["a"] * 8 + ["b"] * 8 + ["a"] * 8
    freq = {"a": (220.0, 277.2, 329.6), "b": (196.0, 246.9, 293.7)}
    keys = np.zeros_like(t)
    drums = np.zeros_like(t)
    vocals = np.zeros_like(t)
    for i, p in enumerate(plan):
        a, b = int(i * 4 * beat * sr), int((i + 1) * 4 * beat * sr)
        seg = t[a:b]
        keys[a:b] = sum(0.1 * np.sin(2 * np.pi * f * seg) for f in freq[p])
        for q in range(4):
            c = a + int(q * beat * sr)
            drums[c:c + 800] += 0.3 * np.random.default_rng(i * 4 + q).normal(0, 1, 800)
        if p == "b":
            vocals[a:b] = 0.1 * np.sin(2 * np.pi * 440 * seg)
    mix = keys + drums + vocals
    for name, x in (("mix", mix), ("keys", keys), ("drums", drums), ("vocals", vocals)):
        sf.write(str(tmp_path / f"{name}.wav"), x.astype(np.float32), sr)
    beats = [{"t": round(k * beat, 4), "bar": k // 4 + 1, "beat": k % 4 + 1, "synthetic": False}
             for k in range(n_bars * 4 + 4)]
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "beatgrid.json").write_text(json.dumps({"confidence": {"overall": 0.95}}))
    spans = [[8 * 4 * beat, 16 * 4 * beat]]
    secs = S.segment(_FakePaths(tmp_path), beats, 0.0, n_bars * 4 * beat, spans)
    assert secs and all({"t0", "t1", "label", "group", "energy", "bar0", "bars", "vocal_ratio", "confidence",
                         "prc", "phrases", "neutral"} <= set(s) for s in secs)
    assert secs[0]["bar0"] == 1 and sum(s["bars"] for s in secs) == n_bars
    assert 9 in [s["bar0"] for s in secs] and 17 in [s["bar0"] for s in secs]
    assert all(s["label"] in S.ROLE_LABELS for s in secs)
