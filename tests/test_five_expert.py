"""Five-lane Expert baseline on a small synthetic analysis fixture: hard rules, motif stamping
consistency, determinism, bass/keys behaviour, lane-shape helpers."""
import json
import random
from collections import Counter, defaultdict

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


def test_missing_analysis_gives_orchestrated_part(tmp_path):
    """No notes for keys: every role plays - the part is orchestrated from other sources where
    the band plays, and the report says so (nothing comes from the keys stem)."""
    slug, tm = _make_song(tmp_path / "s3")
    (tmp_path / "s3" / "analysis" / "notes_keys.json").unlink()
    r = build_expert(slug, "keys", tm)
    assert r["report"]["fallbacks"]
    assert r["X"] and check_rules(r["X"], "X", "keys") == []
    assert r["report"]["sources"] and all(s["orchestrated"] for s in r["report"]["sources"])
    old = FL.PARAMS["orchestrate"]
    try:
        FL.PARAMS["orchestrate"] = False
        assert build_expert(slug, "keys", tm)["X"] == []
    finally:
        FL.PARAMS["orchestrate"] = old


# ----------------------------------------------------------------------------- audio-aware behaviour
import numpy as np  # noqa: E402

from rb3f.chart import five_events as FE  # noqa: E402
from rb3f.chart import five_orch as OR  # noqa: E402
from rb3f.chart import fivelane as FL  # noqa: E402

SR = 11025


def _write_wav(path, x):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), SR)


def _add_audio(root, silent_bars=(), mix_until=None):
    """Stems with a noise burst at every transcribed note (none in `silent_bars` of the guitar
    stem) and a mix that plays until `mix_until` seconds."""
    import json as _j

    a = root / "analysis"
    bg = _j.loads((a / "beatgrid.json").read_text())
    n = int(bg["duration"] * SR) + SR
    rnd = np.random.default_rng(0)
    for part in ("guitar", "bass", "keys"):
        nj = _j.loads((a / f"notes_{part}.json").read_text())
        x = np.zeros(n)
        for nt in nj["notes"]:
            bar = int(nt["t"] / (4 * SPB)) + 1
            if part == "guitar" and bar in silent_bars:
                continue
            i0 = int(nt["t"] * SR)
            k = int(min(0.25, nt["dur"]) * SR)
            x[i0:i0 + k] += 0.2 * rnd.standard_normal(len(x[i0:i0 + k])) * np.exp(-np.arange(len(x[i0:i0 + k])) / (0.1 * SR))
        _write_wav(root / "stems" / f"{part}.wav", x)
        nj["stem_file"] = f"stems/{part}.wav"
        (a / f"notes_{part}.json").write_text(_j.dumps(nj))
    mix = np.zeros(n)
    t0, t1 = int(bg["music_start"] * SR), int((mix_until or bg["music_end"]) * SR)
    mix[t0:t1] = 0.1 * rnd.standard_normal(t1 - t0)
    _write_wav(root / "audio" / "mix.wav", mix)


def test_silent_stem_gated_and_orchestrated(tmp_path):
    slug, tm = _make_song(tmp_path / "a1")
    _add_audio(tmp_path / "a1", silent_bars=range(23, 31))
    old = FL.PARAMS["orchestrate"]
    try:
        FL.PARAMS["orchestrate"] = False
        r = build_expert(slug, "guitar", tm)
        assert r["report"]["silence"]["silent"] > 20
        assert not [g for g in r["X"] if 24 <= tm.bar_of(g[0]) <= 30]          # nothing from noise (23.1: tail of 22)
        FL.PARAMS["orchestrate"] = True
        r = build_expert(slug, "guitar", tm)
    finally:
        FL.PARAMS["orchestrate"] = old
    gap = [g for g in r["X"] if 24 <= tm.bar_of(g[0]) <= 30]
    assert len(gap) >= 8                                                        # the band plays: a figure
    src = r["report"]["sources"]
    orch = [s for s in src if s["orchestrated"]]
    assert orch and all(s["from"].startswith(("stem:", "double:", "comp:")) for s in orch)
    assert any(s["bars"][0] <= 24 and s["bars"][1] >= 30 for s in orch)
    assert not any(s["orchestrated"] for s in src if s["bars"][1] < 23)
    assert check_rules(r["X"], "X", "guitar") == []
    # lighter than the real verse figure (7 notes a bar)
    per_bar = Counter(tm.bar_of(g[0]) for g in gap)
    assert max(per_bar.values()) <= 6


def test_nothing_after_music_end(tmp_path):
    slug, tm = _make_song(tmp_path / "a2")
    p = tmp_path / "a2" / "analysis" / "beatgrid.json"
    bg = json.loads(p.read_text())
    bg["music_end"] = _t(38, 0)
    p.write_text(json.dumps(bg))
    _add_audio(tmp_path / "a2", mix_until=_t(38, 0))
    for part in ("guitar", "bass", "keys"):
        X = build_expert(slug, part, tm)["X"]
        assert X and max(tm.tick_to_sec(g[0] + g[1]) for g in X) <= _t(38, 0) + 1e-6


def test_fade_gate_drops_notes_in_a_faded_mix(tmp_path):
    slug, tm = _make_song(tmp_path / "a3")
    _add_audio(tmp_path / "a3", mix_until=_t(36, 0))         # the record has faded from bar 36
    r = build_expert(slug, "bass", tm)
    assert r["report"]["silence"]["fade"] > 0
    assert max(tm.bar_of(g[0]) for g in r["X"]) <= 36


def test_one_lane_per_pitch_for_a_three_pitch_line():
    seqs = [[45, 50, 52, 50, 45, 52, 53, 52], [45, 45, 50, 52, 55, 52, 50], [48, 52, 55, 52, 48]] * 4
    m = L.fit_monotone(seqs, {}, 5, 3, 0.5)
    assert m is not None
    ps = sorted(m)
    assert all(m[a] <= m[b] for a, b in zip(ps, ps[1:]))           # higher pitch never further left
    assert len({m[p] for p in ps}) == 5 and m[45] == 0            # 6 pitches on 5 lanes: one merge
    merged = [(a, b) for a, b in zip(ps, ps[1:]) if m[a] == m[b]]
    assert merged == [(52, 53)] or merged == [(53, 55)]           # the rarely-adjacent pair merges


def test_fit_monotone_refuses_heavy_flattening():
    seq = [[60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]] * 3
    assert L.fit_monotone(seq, {}, 5, 2, 0.5) is None


def test_sticky_windows_keep_lanes_when_the_range_fits():
    phr = [[60, 62, 64], [62, 64, 65], [60, 64, 67], [70, 72, 74, 76, 77]]
    out = L.sticky_windows(phr, {}, 0.5, None, 2)
    lane = {}
    for ps, ls in zip(phr[:3], out[:3]):
        for p, l in zip(ps, ls):
            lane.setdefault(p, set()).add(l)
    assert all(len(v) == 1 for v in lane.values())                # same pitch, same lane
    for ps, ls in zip(phr, out):
        for (a, b), (la, lb) in zip(zip(ps, ps[1:]), zip(ls, ls[1:])):
            assert (b > a) == (lb > la) or b == a                 # contour inside a phrase


def test_stable_lanes_on_the_fixture_bass(song):
    slug, tm = song
    r = build_expert(slug, "bass", tm)
    assert r["report"]["pitch_lane_stability"] >= 0.95


def test_swing_decision_from_offbeat_ratio():
    trip = np.array([0.0, 0.667, 0.0, 0.66, 0.01, 0.67, 0.0, 0.665] * 3)
    st = FE.offbeat_stats(trip)
    assert st["ratio"] > 0.6 and FE.swing_decision(st) == "t"
    straight = np.array([0.0, 0.55, 0.0, 0.54, 0.0, 0.52, 0.0, 0.5] * 3)
    assert FE.swing_decision(FE.offbeat_stats(straight)) == "s"
    assert FE.swing_decision(FE.offbeat_stats(np.array([0.0, 0.6, 0.0]))) is None   # too few


def test_quantise_swung_part_onto_triplets_and_corrects_lag():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)], end_tick=40 * 1920)
    ev = []
    for b in range(3, 20):
        for beat in range(4):
            t0 = tm.tick_to_sec(tm.bar_start_tick(b) + beat * 480)
            ev.append(FE.Event(t0 + 0.04, [(40, 0.8)], 0.8, 0.8, 0.1))           # on the beat, 40 ms late
            ev.append(FE.Event(t0 + 0.04 + 0.6667 * 0.5, [(52, 0.6)], 0.6, 0.6, 0.1))
    rep = {}
    q = FE.quantise(ev, tm, [{"t0": 0.0, "t1": 999.0, "label": "verse", "group": 1}], report=rep)
    assert rep["swing"]["lag_beats"] > 0.05
    pos = Counter(round((e.tick % 480) / 480, 2) for e in q)
    assert set(pos) == {0.0, 0.67}
    # the same part played straight stays on the straight 8th
    ev2 = [FE.Event(e.t - (0.6667 - 0.5) * 0.5 if k % 2 else e.t, e.pitches, e.strength, e.onset, e.held)
           for k, e in enumerate(ev)]
    q2 = FE.quantise(ev2, tm, [{"t0": 0.0, "t1": 999.0, "label": "verse", "group": 1}])
    assert {round((e.tick % 480) / 480, 2) for e in q2} == {0.0, 0.5}


def test_hold_end_cuts_a_decaying_note(tmp_path):
    t = np.arange(0, 4, 1 / SR)
    x = np.zeros_like(t)
    seg = (t >= 1.0) & (t < 3.0)
    x[seg] = 0.5 * np.sin(2 * np.pi * 110 * t[seg]) * np.exp(-(t[seg] - 1.0) / 0.15)   # decays ~29 dB/s
    _write_wav(tmp_path / "s.wav", x)
    g = FL.AudioGate(tmp_path / "s.wav")
    end = g.hold_end(1.0, 3.0)
    assert 1.15 < end < 1.6                       # -12 dB after ~0.2-0.4 s, not the 2 s the note "lasts"


def test_sustain_caps_respect_hold_air_and_music_end():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)], end_tick=40 * 1920)
    gems = [[3840, 0, "G", ""], [3840 + 1920, 0, "R", ""], [3840 + 2400, 0, "Y", ""]]
    evs = [FE.Event(0, [(40, 1)], 1, 1, 2), FE.Event(0, [(41, 1)], 1, 1, 2), FE.Event(0, [(42, 1)], 1, 1, 2)]
    for e, h in zip(evs, (1920, 300, 1920)):
        e.extra = {"held_ticks": h}
    caps = FL._sustain_caps(gems, evs, tm, end_tick=3840 + 2400 + 600)
    assert caps[0] == 1920 - 120                  # held a bar: 1/16 of air before the next gem
    assert caps[1] == 0                           # held 300 ticks: below the 0.625-beat minimum
    assert caps[2] == 600 - 600 % 120 and caps[2] <= 600         # cut at the music end


def test_chord_root_from_its_own_pitches():
    assert FL.chord_root_pc({5, 9, 0}, 5, 9) == 5          # F A C labelled Am -> F
    assert FL.chord_root_pc({9, 0, 4}, 0, None) == 9        # first inversion A minor -> A
    assert FL.chord_root_pc({4, 11}, 4, None) == 4          # power chord E5


def test_busy_well_evidenced_part_is_not_thinned_to_the_corpus_median():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)], end_tick=40 * 1920)
    secs = FL.Sections({"sections": [{"t0": 4.0, "t1": 64.0, "label": "verse", "group": 1, "energy": 0.5}]},
                       tm, 40 * 1920)
    ev = []
    for k in range(int(60 / 0.25)):              # 4 events a second, every one with a clear onset
        e = FE.Event(4.0 + 0.25 * k, [(60, 0.8)], 0.8, 0.8, 0.1)
        e.tick = tm.sec_to_tick(e.t)
        ev.append(e)
    rep = {}
    kept = FL._thin(ev, "keys", tm, secs, rep)
    assert len(kept) / 60 >= 3.0                 # keys corpus p50 is 1.67 notes/s


def test_attack_time_precedes_flux_peak_and_gate_notes():
    from rb3f.audio import transcribe as TR

    env = np.array([0.0, 0.0, 0.1, 0.4, 0.8, 1.0, 0.6, 0.2, 0.0])
    f = TR._attack_frames(env, np.array([5]))[0]
    assert 2.0 < f < 4.0                         # 30 % of the rise, before the peak at frame 5
    t = np.arange(0, 10, 0.01)
    db = np.where((t > 2) & (t < 5), -20.0, -100.0)
    notes = [{"t": 3.0, "dur": 0.2, "pitch": 60, "vel": 0.5}, {"t": 7.0, "dur": 0.2, "pitch": 60, "vel": 0.5}]
    kept, n = TR.gate_notes(notes, t, db)
    assert n == 1 and kept[0]["t"] == 3.0
    assert TR.silent_spans(t, db)[0][0] < 2.1


def test_orchestration_gap_finder_and_comping():
    assert OR.gaps({1, 2, 9}, list(range(1, 12)), 5) == [(3, 8)]
    assert OR.gaps({1, 2}, list(range(1, 6)), 5) == []
    h = OR.Harmony({"chords": [{"t0": 0, "t1": 10, "label": "Am"}, {"t0": 10, "t1": 20, "label": "F#"}]})
    assert h.voicing("keys", 1.0) == [57, 60, 64] and h.voicing("bass", 11.0) == [30]
    assert h.voicing("guitar", 11.0) == [42, 49]


def test_long_pedal_becomes_root_octave_short_pedal_stays():
    class E:
        def __init__(self, tick, mp):
            self.tick, self.extra, self.strength = tick, {"mp": mp}, 0.5

    tm = TempoMap([(0, 120.0)], [(0, 4, 4)], end_tick=40 * 1920)
    short = [E(3840 + 240 * k, 40) for k in range(20)]
    assert L.break_long_runs(short, ["R"] * 20, 7, 24, tm, 3) == ["R"] * 20      # one pitch, one lane
    long_ = [E(3840 + 240 * k, 40) for k in range(30)]
    out = L.break_long_runs(long_, ["R"] * 30, 7, 24, tm, 3)
    assert set(out) == {"R", "O"} and all((o == "O") == (k % 2 == 1) for k, o in enumerate(out))
    merged = [E(3840 + 240 * k, 40 if k % 3 else 41) for k in range(12)]
    out = L.break_long_runs(merged, ["Y"] * 12, 7, 24, tm, 2)
    assert all((o == "B") == (k % 3 == 0) for k, o in enumerate(out))          # the higher pitch moves right
