"""Five-lane Expert baseline on a small synthetic analysis fixture: hard rules, motif stamping
consistency, determinism, bass/keys behaviour, lane-shape helpers."""
import json
import random
from collections import defaultdict

import pytest

from rb3f.chart import lanes as L
from rb3f.chart.five_common import check_rules
from rb3f.chart.fivelane import build_expert
from rb3f.timing import TempoMap

BPM = 120.0
SPB = 60.0 / BPM            # seconds per beat
BARS = 43
FIRST = 3                   # music starts at bar 3 (t = 4 s)


def _t(bar, beat):
    return ((bar - 1) * 4 + beat) * SPB


def _make_song(root, keys_stem="piano", seed=0):
    rnd = random.Random(seed)
    a = root / "analysis"
    a.mkdir(parents=True)
    beats = [{"t": round(i * SPB, 4), "bar": i // 4 + 1, "beat": i % 4 + 1, "synthetic": i < 8}
             for i in range((BARS + 4) * 4)]
    dur = _t(BARS + 2, 0)
    (a / "beatgrid.json").write_text(json.dumps({
        "duration": dur, "pad_seconds": 4.0, "tail_silence": 4.0, "beats": beats,
        "time_signatures": [{"bar": 1, "num": 4, "den": 4}], "music_start": _t(FIRST, 0),
        "music_end": _t(BARS, 0), "confidence": {"overall": 0.9, "low_spans": []}}))
    secs = []
    plan = [("intro", 0, 4), ("verse", 1, 8), ("chorus", 2, 8), ("verse", 1, 8), ("chorus", 2, 8), ("outro", 3, 4)]
    bar = FIRST
    for lab, grp, n in plan:
        secs.append({"t0": _t(bar, 0), "t1": _t(bar + n, 0), "label": lab, "group": grp,
                     "energy": 0.9 if lab == "chorus" else 0.5})
        bar += n
    (a / "sections.json").write_text(json.dumps({"sections": secs}))
    prog = [("C", 48), ("G", 43), ("A", 45), ("F", 41)]
    chords = []
    for b in range(FIRST, BARS):
        lab, _r = prog[(b - FIRST) % 4]
        chords.append({"t0": _t(b, 0), "t1": _t(b + 1, 0), "label": lab if lab != "A" else "Am"})
    (a / "chords.json").write_text(json.dumps({"key": "C major", "chords": chords}))
    third = {"C": 4, "G": 4, "A": 3, "F": 4}
    g_notes, g_on, b_notes, b_on, k_notes, k_on = [], [], [], [], [], []
    riff = [(0, 0), (0.5, 3), (1, 5), (1.5, 7), (2, 5), (2.5, 3), (3, 0)]       # (beat, interval)
    for b in range(FIRST, BARS):
        lab, r = prog[(b - FIRST) % 4]
        sec = next(s for s in secs if s["t0"] <= _t(b, 0) < s["t1"])
        for k in range(8):                        # bass: eighth-note roots
            t = _t(b, k * 0.5) + rnd.uniform(-0.01, 0.01)
            p = r - 12 + (12 if k == 6 else 0)
            b_notes.append({"t": round(t, 4), "dur": 0.2, "pitch": p, "vel": 0.8 if k % 2 == 0 else 0.6})
            b_on.append({"t": round(t, 4), "strength": 0.9 if k % 2 == 0 else 0.5})
        if sec["label"] in ("verse", "intro", "outro"):
            for beat, iv in riff:                     # guitar riff (single notes, repeated figure)
                if b == FIRST + 9 and beat == 1.5:
                    continue                          # one detector miss inside the riff
                t = _t(b, beat) + rnd.uniform(-0.012, 0.012)
                g_notes.append({"t": round(t, 4), "dur": 0.2, "pitch": r + 12 + iv, "vel": 0.7})
                g_on.append({"t": round(t, 4), "strength": 0.7})
        else:                                         # chorus: strummed chords on eighths
            for k in range(8):
                t = _t(b, k * 0.5) + rnd.uniform(-0.01, 0.01)
                vel = 0.9 if k in (0, 3, 4, 6) else 0.45
                for iv in (0, 7, 12, third[lab] + 12):
                    g_notes.append({"t": round(t, 4), "dur": 0.22, "pitch": r + iv, "vel": vel})
                g_on.append({"t": round(t, 4), "strength": vel})
        # keys: half-note pads + a counter melody on beats 2 and 4
        for beat in (0, 2):
            t = _t(b, beat)
            for iv in (12, 16 if third[lab] == 4 else 15, 19):
                k_notes.append({"t": round(t, 4), "dur": 1.8 * SPB, "pitch": r + iv, "vel": 0.6})
            k_on.append({"t": round(t, 4), "strength": 0.6})
        for beat, iv in ((1, 24), (3, 26)):
            t = _t(b, beat)
            k_notes.append({"t": round(t, 4), "dur": 0.3, "pitch": r + iv, "vel": 0.7})
            k_on.append({"t": round(t, 4), "strength": 0.7})
    # a weak spurious detection the thinning must drop
    g_notes.append({"t": _t(FIRST + 2, 3.25), "dur": 0.05, "pitch": 90, "vel": 0.05})
    for part, notes, ons, stem, poly in (("guitar", g_notes, g_on, "guitar", "poly"), ("bass", b_notes, b_on, "bass", "mono"),
                                         ("keys", k_notes, k_on, keys_stem, "poly")):
        (a / f"notes_{part}.json").write_text(json.dumps({"stem": stem, "notes": notes, "onsets": ons,
                                                          "polyphony_hint": poly}))
    routing = {"guitar": {"stem": "guitar", "fallback": False, "why": "test"},
               "bass": {"stem": "bass", "fallback": False, "why": "test"},
               "keys": {"stem": keys_stem, "fallback": keys_stem != "piano", "why": "test"}}
    (a / "stems.json").write_text(json.dumps({"stems": {}, "routing": routing}))
    bg = json.loads((a / "beatgrid.json").read_text())
    return str(root), TempoMap.from_beatgrid(bg)


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    return _make_song(tmp_path_factory.mktemp("five") / "song")


@pytest.mark.parametrize("part", ["guitar", "bass", "keys"])
def test_expert_hard_rules(song, part):
    slug, tm = song
    r = build_expert(slug, part, tm)
    X = r["X"]
    assert len(X) > 50
    assert check_rules(X, "X", part) == []
    assert min(tm.tick_to_sec(g[0]) for g in X) >= 2.5
    for a, b in zip(X, X[1:]):
        assert b[0] > a[0]
        if a[1]:
            assert b[0] - (a[0] + a[1]) >= 120          # 1/16 of air after a sustain
    for k in ("solos", "trills", "tremolos", "report"):
        assert k in r
    rep = r["report"]
    assert "motifs" in rep and "onset_matched_share" in rep and "fallbacks" in rep and "sections" in rep


def test_bass_single_notes(song):
    slug, tm = song
    X = build_expert(slug, "bass", tm)["X"]
    assert all(len(g[2]) == 1 for g in X)
    # the octave jump on the 7th eighth is a lane jump of at least two
    jumps = [abs("GRYBO".index(b[2]) - "GRYBO".index(a[2])) for a, b in zip(X, X[1:])
             if tm.bar_beat(b[0])[1] == 4 and tm.bar_beat(b[0])[2] == 0]
    assert jumps and max(jumps) >= 2


def test_deterministic(song):
    slug, tm = song
    for part in ("guitar", "keys"):
        assert build_expert(slug, part, tm)["X"] == build_expert(slug, part, tm)["X"]


def test_motif_stamping_consistent(song):
    slug, tm = song
    X = build_expert(slug, "guitar", tm)["X"]
    by_bar = defaultdict(list)
    for g in X:
        b = tm.bar_of(g[0])
        by_bar[b].append((g[0] - tm.bar_start_tick(b), g[2]))
    # verse riff bars (first verse = bars 7..14, second = 23..30) on the same chord (C) match
    c_bars = [b for b in list(range(7, 15)) + list(range(23, 31)) if (b - FIRST) % 4 == 0]
    pats = {tuple(by_bar[b]) for b in c_bars}
    assert len(pats) == 1, pats
    # the bar with the detector miss got the missing slot back from the motif
    rhythm = [tuple(t for t, _ in by_bar[b]) for b in range(7, 15)]
    assert len(set(rhythm)) == 1


def test_riff_contour(song):
    """Riff 0,3,5,7,5,3,0: lanes rise then fall, same pitch -> same lane inside the bar."""
    slug, tm = song
    X = build_expert(slug, "guitar", tm)["X"]
    bar = [g for g in X if tm.bar_of(g[0]) == 7]
    idx = ["GRYBO".index(g[2][0]) for g in bar]
    assert len(idx) == 7
    assert idx[0] < idx[1] < idx[2] < idx[3] and idx[3] > idx[4] > idx[5] > idx[6]
    assert idx[0] == idx[6] and idx[1] == idx[5] and idx[2] == idx[4]


def test_chorus_has_chords_and_moves(song):
    slug, tm = song
    r = build_expert(slug, "guitar", tm)
    X = r["X"]
    ch = [g for g in X if 15 <= tm.bar_of(g[0]) < 23]
    assert sum(len(g[2]) > 1 for g in ch) / len(ch) > 0.3
    runs, cur = [], 1
    for a, b in zip(ch, ch[1:]):
        cur = cur + 1 if a[2] == b[2] else 1
        runs.append(cur)
    assert max(runs) <= 7
    secs = {s["label"]: s for s in r["report"]["sections"]}
    assert secs["chorus"]["lanes_used"] >= secs["verse"]["lanes_used"]


def test_keys_not_copy_of_guitar_from_same_stem(tmp_path):
    slug, tm = _make_song(tmp_path / "s2", keys_stem="guitar")
    g = build_expert(slug, "guitar", tm)["X"]
    k = build_expert(slug, "keys", tm)
    assert "counter-line" in k["report"].get("keys_mode", "")
    same = len({(x[0], x[2]) for x in g} & {(x[0], x[2]) for x in k["X"]})
    assert same < 0.5 * len(k["X"])


def test_rank_map_and_wrap_preserve_direction():
    m = L.rank_map([60, 62, 64, 62, 60], 5, 0.5)
    assert m[60] < m[62] < m[64]
    seq = list(range(48, 72, 2)) + list(range(72, 48, -2))       # long scale up and down
    lanes = L.wrap_lanes(seq, 0.5)
    assert all(0 <= x <= 4 for x in lanes)
    ups = sum(1 for (a, b), (la, lb) in zip(zip(seq, seq[1:]), zip(lanes, lanes[1:])) if (b > a) == (lb > la) and lb != la)
    assert ups >= 0.75 * (len(seq) - 1)


def test_missing_analysis_gives_empty_part(tmp_path):
    slug, tm = _make_song(tmp_path / "s3")
    (tmp_path / "s3" / "analysis" / "notes_keys.json").unlink()
    r = build_expert(slug, "keys", tm)
    assert r["X"] == [] and r["report"]["fallbacks"]
