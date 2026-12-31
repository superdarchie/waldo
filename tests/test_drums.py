"""Drums Expert baseline + reductions (synthetic fixtures; corpus checks when available)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline_fixture import make_song  # noqa: E402

from rb3f import config  # noqa: E402
from rb3f.chart import drums as D  # noqa: E402
from rb3f.chart import reduce_drums as R  # noqa: E402
from rb3f.timing import TempoMap  # noqa: E402


def _load(root):
    an = root / "analysis"
    return {k: json.loads((an / f"{k}.json").read_text()) for k in ("beatgrid", "sections", "drums")}


def _build(tmp_path, kit="kit"):
    root = make_song(tmp_path, f"d_{kit}", kit=kit)
    a = _load(root)
    tm = TempoMap.from_beatgrid(a["beatgrid"])
    res = D.build_expert("", tm, drums_json=a["drums"], sections_json=a["sections"], beatgrid=a["beatgrid"])
    return tm, res, a


def test_kit_expert_lanes_and_limbs(tmp_path):
    tm, res, a = _build(tmp_path)
    X = res["X"]
    assert len(X) > 300
    lanes = "".join(g[1] for g in X)
    for c in "KRYBG":
        assert c in lanes
    assert "y" in lanes and "g" in lanes          # toms from the fills (pro tom markers)
    for t, ln in X:
        assert len([c for c in ln if c != "K"]) <= 2
        assert not any(c in ln and c.lower() in ln for c in "YBG")
        assert tm.tick_to_sec(t) >= 3.0
    # crash + kick on every section downbeat
    for s in a["sections"]["sections"]:
        t = tm.bar_start_tick(s["bar0"])
        g = dict((t0, ln) for t0, ln in X).get(t, "")
        assert "G" in g and "K" in g, (s["label"], g)


def test_regularised_groove_is_consistent(tmp_path, monkeypatch):
    tm, res, _a = _build(tmp_path)
    reg = D.groove_regularity(res["X"], tm)
    for k in ("REG_MATCH", "REG_NOISY", "REG_SURE"):
        monkeypatch.setattr(D, k, 9.0)            # regularisation off
    _tm, raw, _ = _build(tmp_path / "raw")
    raw_reg = D.groove_regularity(raw["X"], tm)
    assert reg >= 0.5 and reg > raw_reg + 0.3, (reg, raw_reg)   # detector noise removed
    assert res["report"]["fill_bars"], "the tom fills should be reported"
    # every fill bar really holds toms
    by_bar = {}
    for t, ln in res["X"]:
        by_bar.setdefault(tm.bar_of(t), "")
        by_bar[tm.bar_of(t)] += ln
    assert all(any(c in by_bar.get(b, "") for c in "ybgR") for b in res["report"]["fill_bars"])


def test_percussion_mapping(tmp_path):
    tm, res, _a = _build(tmp_path, "percussion")
    lanes = "".join(g[1] for g in res["X"])
    assert lanes.count("K") > 50 and lanes.count("R") > 50 and lanes.count("Y") > 100
    assert lanes.count("G") <= 12                  # crashes only on real accents / section starts
    # dense shaker -> 8th-note pulse on yellow, never 16ths at 120 BPM
    for t, ln in res["X"]:
        if "Y" in ln:
            assert tm.metric_level(t) in ("downbeat", "beat", "8th"), tm.bar_beat(t)


def test_reductions_obey_limb_rules(tmp_path):
    from rb3f.tab import drum_shape_error

    tm, res, a = _build(tmp_path)
    red = R.reduce_all(res["X"], tm, sections=a["sections"]["sections"], fill_bars=res["report"]["fill_bars"])
    xt = {t for t, _ in res["X"]}
    sizes = [len(res["X"])] + [len(red[d]) for d in "HME"]
    assert sizes == sorted(sizes, reverse=True)
    for d in "HME":
        for t, ln in red[d]:
            assert t in xt
            assert drum_shape_error(d, ln) is None, (d, t, ln)
    # Easy: verse = kick/snare, chorus = hands only
    E = dict((t, ln) for t, ln in red["E"])
    secs = a["sections"]["sections"]
    verse = next(s for s in secs if s["label"] == "verse")
    chorus = next(s for s in secs if s["label"] == "chorus")

    def lanes_in(s):            # the section's groove bars (its last bar is the fill)
        t0, t1 = tm.bar_start_tick(s["bar0"]), tm.bar_start_tick(s["bar0"] + s["bars"] - 1)
        return "".join(ln for t, ln in E.items() if t0 <= t < t1)
    assert "K" in lanes_in(verse) and "Y" not in lanes_in(verse)
    assert "K" not in lanes_in(chorus)


def test_score_against():
    s = R.score_against([[0, "K"], [480, "R"]], [[0, "K"], [480, "RY"], [960, "K"]])
    assert s["K"]["p"] == 1.0 and s["K"]["r"] == 0.5
    assert s["R"]["f1"] == 1.0


@pytest.mark.real_data   # reads the factory's real files (read-only)
@pytest.mark.skipif(not ((config.CORPUS / "library.json").is_file() and (config.CORPUS / "mid").is_dir()),
                    reason="private corpus not in this checkout")   # it reads config.CORPUS, not R:
def test_reducer_on_a_few_corpus_charts():
    res = R.evaluate_corpus(limit=5)
    assert res["charts"] == 5
    for d in "HME":
        assert res[d]["f1_median"]["*"] >= 0.8, res[d]
        assert not res[d]["violations"], res[d]["violations"]


def test_resolve_crossovers_after_deleting_gems():
    """Regression: the loop used a stale tick list after deleting hat-only gems (KeyError)."""
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    gems = {0: "Y", 240: "b", 480: "Y", 720: "b", 960: "Y", 1200: "g", 1440: "Y"}
    fixed = D.resolve_crossovers(gems, tm)
    assert fixed >= 1
    assert all(gems[t] in ("b", "g") for t in (240, 720, 1200))
    assert all(v for v in gems.values())


def test_low_drum_pulse_becomes_a_kit_groove(tmp_path):
    """Dense perc_low (log-drum pulse) must not chart as an all-kick part."""
    from rb3f.validate import longest_run
    from rb3f.model import DrumGem

    tm, res, _a = _build(tmp_path, "logdrum")
    assert res["report"]["percussion_plan"]["low_dense"]
    lanes = res["report"]["lanes"]
    assert lanes.get("R", 0) > 0.5 * lanes["K"] and lanes.get("Y", 0) > 0.5 * lanes["K"]
    assert lanes.get("b", 0) + lanes.get("g", 0) > 0          # mid figures on toms
    run, _ = longest_run([DrumGem(t, ln) for t, ln in res["X"]])
    assert run <= 8, run
    # backbeat: snare on beats 2 and 4 of most bars
    back = sum(1 for t, ln in res["X"] if "R" in ln and tm.bar_beat(t)[1] in (2, 4) and tm.bar_beat(t)[2] == 0)
    assert back > 40


def test_keep_ticks_survive_every_difficulty(tmp_path):
    from rb3f.tab import drum_shape_error

    tm, res, a = _build(tmp_path)
    X = res["X"]
    plain = R.reduce_all(X, tm, sections=a["sections"]["sections"])
    e_ticks = {t for t, _ in plain["E"]}
    keep = [t for t, ln in X if t not in e_ticks and tm.bar_beat(t)[2] == 0][:6]
    assert keep
    red = R.reduce_all(X, tm, sections=a["sections"]["sections"], keep_ticks=keep)
    for d in "HME":
        got = dict((t, ln) for t, ln in red[d])
        for t in keep:
            assert t in got, (d, t)
            assert drum_shape_error(d, got[t]) is None


# ============================================================================ piece-stem evidence
BPM = 120.0
BEAT = 60.0 / BPM            # 0.5 s; bar 1 starts at 0 s, bar b at 2 * (b - 1) s


def _bt(bar, beat, frac=0.0):
    return (bar - 1) * 4 * BEAT + (beat - 1 + frac) * BEAT


def _so(peaks: dict, levels: dict, dur=40.0):
    """Synthetic `stem_onsets`: {stem: [(t, strength)]}, {stem: rms dB}."""
    n = int(dur * 20)
    return {"version": 1, "hop_s": 0.0058, "rms_rate": 20,
            "stems": {k: sorted([round(t, 4), s] for t, s in v) for k, v in peaks.items()},
            "scale": {k: max([s for _t, s in v] or [1.0]) for k, v in peaks.items()},
            "rms_db": {k: [levels.get(k, -90.0)] * n for k in peaks}}


def _rock(bars=range(3, 13), pulse="ride", crash_bar=3, swung=False, bleed_only=False):
    """Detector hits (kick 1+3, snare 2+4, no cymbals) and stem attacks for a groove."""
    hits, pk = [], {n: [] for n in ("kick", "snare", "toms", "hh", "ride", "crash")}
    off = 2 / 3 if swung else 0.5
    for b in bars:
        for beat in range(1, 5):
            t = _bt(b, beat)
            cls = "kick" if beat in (1, 3) else "snare"
            hits.append({"t": t, "cls": cls, "vel": 0.9})
            pk[cls].append((t, 10.0))
            pk["toms"].append((t, 0.3))                       # kick/snare bleed in the tom stem
            if bleed_only:
                pk[pulse].append((t, 0.3))                     # cymbal stem only carries drum bleed
            else:
                pk[pulse].append((t, 1.0))
                pk[pulse].append((_bt(b, beat, off), 1.0))
            pk["hh" if pulse == "ride" else "ride"].append((_bt(b, beat, off), 0.05))
    pk["crash"].append((_bt(crash_bar, 1), 3.0))
    lv = {"kick": -20, "snare": -20, "toms": -45, pulse: -40, "crash": -40,
          ("hh" if pulse == "ride" else "ride"): -75}
    return hits, _so(pk, lv)


def _expert(hits, so, sections=((3, 10),), tm=None):
    tm = tm or TempoMap([(0, BPM)], [(0, 4, 4)])
    sj = {"sections": [{"bar0": b0, "bars": n, "label": "verse", "t0": _bt(b0, 1), "t1": _bt(b0 + n, 1)}
                       for b0, n in sections]}
    res = D.build_expert("", tm, drums_json={"kit": "kit", "hits": hits}, sections_json=sj, beatgrid={},
                         stem_onsets=so)
    return tm, res


def test_refine_relabels_ringing_crash_and_drops_tom_bleed():
    from rb3f.audio import drums as AD

    so = _so({"crash": [(2.0, 3.0)], "ride": [(2.0, 0.4), (2.5, 1.0), (3.0, 1.0)], "hh": [(2.5, 0.1)],
              "kick": [(3.0, 10.0), (4.0, 10.0)], "snare": [], "toms": [(3.0, 0.4), (4.0, 0.4), (4.25, 1.0)]},
             {"crash": -40, "ride": -40, "kick": -20, "toms": -40})
    hits = [{"t": 2.0, "cls": "crash", "vel": 0.9},          # crash with its own attack
            {"t": 2.5, "cls": "crash", "vel": 0.6},          # the crash ringing over a ride hit
            {"t": 3.0, "cls": "kick", "vel": 0.9}, {"t": 3.0, "cls": "tom_low", "vel": 0.4},   # bleed
            {"t": 4.0, "cls": "kick", "vel": 0.9},
            {"t": 4.25, "cls": "tom_mid", "vel": 0.8}]       # a tom on its own
    out, info = AD.refine_kit_hits(hits, so)
    cls = {(h["t"], h["cls"]) for h in out}
    assert (2.0, "crash") in cls and (2.5, "ride") in cls
    assert not any(t == 3.0 and c.startswith("tom") for t, c in cls)
    assert any(t == 4.25 and c.startswith("tom") for t, c in cls)
    assert info["changes"]["tom_bleed_dropped"] == 1
    # no evidence: unchanged
    assert AD.refine_kit_hits(hits, None)[0] == hits


def test_tom_pitch_one_drum_stays_one_lane():
    import numpy as np

    from rb3f.audio import drums as AD

    one = np.array([88, 92, 95, 100, 105, 112, 90, 98] * 3, float)        # ~4 semitones: one drum
    assert len(set(AD._pitch_clusters(one))) == 1
    two = np.array([90, 92, 95, 180, 185, 190] * 3, float)                 # an octave apart
    assert len(set(AD._pitch_clusters(two))) == 2


def test_pulse_recovered_from_ride_stem_and_crash_from_crash_stem():
    hits, so = _rock()
    tm, res = _expert(hits, so)
    X = dict((t, ln) for t, ln in res["X"])
    for b in range(4, 13):
        for k in range(8):
            t = tm.bar_start_tick(b) + 240 * k
            assert "B" in X.get(t, ""), (b, k, X.get(t))
    assert "G" in X[tm.bar_start_tick(3)] and "K" in X[tm.bar_start_tick(3)]
    assert sum("G" in ln for ln in X.values()) == 1          # no crash without a crash attack
    assert res["report"]["pulse"]["3"]["lane"] == "B"


def test_no_pulse_invented_without_evidence():
    # the cymbal stem only carries bleed of the kick/snare (uprising): nothing stamped
    hits, so = _rock(bleed_only=True)
    _tm, res = _expert(hits, so)
    lanes = res["report"]["lanes"]
    assert not lanes.get("B") and not lanes.get("Y")
    assert res["report"]["pulse_stamped"]["bars"] == 0
    # a quiet hh stem (30+ dB under the kit) is not a played hi-hat either
    hits, so = _rock(pulse="hh")
    so["rms_db"]["hh"] = [-75.0] * len(so["rms_db"]["hh"])
    _tm, res = _expert(hits, so)
    assert not res["report"]["lanes"].get("Y")


def test_swing_measured_from_hits_snaps_offbeats_to_triplet():
    tm = TempoMap([(0, BPM)], [(0, 4, 4)])
    hits = []
    for b in range(3, 11):
        for beat in range(1, 5):
            hits.append({"t": _bt(b, beat), "cls": "kick" if beat % 2 else "snare", "vel": 0.9})
            hits.append({"t": _bt(b, beat, 0.62), "cls": "tom_low", "vel": 0.8})   # swung off-beat
    secs = D.section_bars({"sections": [{"bar0": 3, "bars": 8, "label": "verse", "t0": 0, "t1": 1}]}, tm)
    sw = D.swing_by_section(hits, tm, secs)
    assert 0.6 <= sw[3] <= 0.64
    _tm, res = _expert(hits, None, ((3, 8),), tm)
    offs = {(t - tm.beat_start(t)) for t, ln in res["X"] if "g" in ln}
    assert offs == {320}, offs                                # 2/3 of the beat, not the 8th
    # straight 16th syncopation played early (0.70-0.74) is not a swing
    hits2 = [h for h in hits if h["cls"] != "tom_low"] + \
            [{"t": _bt(b, beat, 0.72), "cls": "kick", "vel": 0.9} for b in range(3, 11) for beat in (1, 3)]
    assert D.swing_by_section(hits2, tm, secs)[3] < D.SWING_RATIO


def test_tom_groove_is_not_a_fill_but_new_toms_are():
    g = {(0, "K"): 1, (320, "g"): 1, (480, "K"): 1, (480, "R"): 1, (800, "g"): 1}
    assert not D.is_fill_pattern(dict(g), g)                       # the floor-tom shuffle itself
    desc = {(0, "K"): 1, (320, "y"): 1, (480, "K"): 1, (480, "R"): 1, (800, "b"): 1}
    assert D.is_fill_pattern(desc, g)                              # descending toms over it
    bleed = dict(g)
    bleed[(0, "g")] = 1                                            # a tom that comes with the kick
    bleed[(480, "g")] = 1
    assert not D.fill_deviation(bleed, g)
    # regularisation keeps the descending-tom bar as played (it scores F1 0.8 vs the groove)
    pats = {b: dict(g) for b in range(1, 9)}
    pats[8] = desc
    reg, info = D.regularise_section(list(range(1, 9)), pats, {b: 1920 for b in pats})
    assert reg[8] == desc and 8 in info["kept"]


# ============================================================================ reducer
def _bars_of(gems, tm, bars):
    out = {}
    for b in bars:
        s0, s1 = tm.bar_start_tick(b), tm.bar_end_tick(b)
        out[b] = tuple((t - s0, ln) for t, ln in gems if s0 <= t < s1)
    return out


def test_local_tempo_keeps_identical_bars_identical():
    # beat-tracked map flipping 125.0 / 130.4 BPM from beat to beat across the 130 BPM threshold
    tempos = [(480 * i, 125.0 if i % 2 == 0 else 130.4) for i in range(64)]
    tm = TempoMap(tempos, [(0, 4, 4)])
    fig = [(0, "KY"), (240, "Y"), (480, "RY"), (720, "Y"), (960, "KY"), (1200, "Y"), (1440, "RY"), (1680, "Y")]
    X = [[tm.bar_start_tick(b) + o, ln] for b in range(2, 14) for o, ln in fig]
    cx = R._Ctx(tm)
    assert all(126 < cx.bpm(t) < 129 for t, _ in X)
    red = R.reduce_all(X, tm, sections=[[0, "prc_verse_1"]])
    for d in "HME":
        bars = _bars_of(red[d], tm, range(3, 13))
        assert len(set(bars.values())) == 1, (d, set(bars.values()))


def test_shuffle_tom_groove_keeps_its_identity():
    """uprising: kick every beat, snare 2+4, floor tom on the swung off-beat, no cymbals."""
    tm = TempoMap([(0, 128.0)], [(0, 4, 4)])
    fig = [(0, "K"), (320, "g"), (480, "KR"), (800, "g"), (960, "K"), (1280, "g"), (1440, "KR"), (1760, "g")]
    X = [[tm.bar_start_tick(b) + o, ln] for b in range(3, 15) for o, ln in fig]
    red = R.reduce_all(X, tm, sections=[[tm.bar_start_tick(3), "prc_chorus_1"]], fill_bars=[])
    H, M, E = (dict(map(tuple, red[d])) for d in "HME")
    b0 = tm.bar_start_tick(6)
    # Hard: four on the floor stays (no hat/ride: the kick is the pulse)
    assert all("K" in H[b0 + o] for o in (0, 480, 960, 1440))
    # Medium: swing survives after beats 1 and 3, the floor tom is not folded
    assert M.get(b0 + 320) == "g" and M.get(b0 + 1280) == "g"
    assert "K" in M[b0] and "R" in M[b0 + 480]
    # Easy: kick/snare (hands only would leave the snare alone)
    assert [E.get(b0 + o) for o in (0, 480, 960, 1440)] == ["K", "R", "K", "R"]
    # Medium differs from Easy
    assert _bars_of(red["M"], tm, [6]) != _bars_of(red["E"], tm, [6])


def test_four_on_the_floor_with_hats_follows_the_corpus():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    fig = [(0, "KY"), (240, "Y"), (480, "KRY"), (720, "Y"), (960, "KY"), (1200, "Y"), (1440, "KRY"), (1680, "Y")]
    X = [[tm.bar_start_tick(b) + o, ln] for b in range(3, 11) for o, ln in fig]
    H = dict(map(tuple, R.reduce_all(X, tm)["H"]))
    b0 = tm.bar_start_tick(5)
    assert "K" not in H[b0 + 480]                        # Harmonix keeps it in 11 % of such hits
    H2 = dict(map(tuple, R.reduce_all(X, tm, fill_bars=[]) ["H"]))
    assert H2 == H
    old = R.HARD_FOTF_MODE
    try:
        R.HARD_FOTF_MODE = "runs"
        H3 = dict(map(tuple, R.reduce_all(X, tm)["H"]))
        assert "K" in H3[b0 + 480]
    finally:
        R.HARD_FOTF_MODE = old


def test_same_expert_figure_reduces_the_same_and_keeps_its_crash():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    groove = [(0, "KB"), (240, "B"), (480, "RB"), (720, "B"), (960, "KB"), (1200, "B"), (1440, "RB"), (1680, "B")]
    crash = [(0, "KG")] + groove[1:]
    X = []
    for b in range(3, 15):
        X += [[tm.bar_start_tick(b) + o, ln] for o, ln in (crash if b % 2 else groove)]
    # a section boundary in the middle used to flip the Easy mode for a run of bars
    secs = [[tm.bar_start_tick(3), "prc_verse_1"], [tm.bar_start_tick(9), "prc_verse_2"]]
    red = R.reduce_all(X, tm, sections=secs)
    for d in "HME":
        bars = _bars_of(red[d], tm, range(3, 15))
        assert len({v for b, v in bars.items() if b % 2 == 0}) == 1, d
        assert len({v for b, v in bars.items() if b % 2 == 1}) == 1, d
        assert all(any("G" in ln for _o, ln in v) for b, v in bars.items() if b % 2 == 1), d


def test_no_bar_or_phrase_left_with_one_gem():
    tm = TempoMap([(0, 150.0)], [(0, 4, 4)])
    # sparse bars: a kick and a 16th-later hat (Easy spacing alone would leave one gem)
    X = []
    for b in range(3, 9):
        s = tm.bar_start_tick(b)
        X += [[s, "K"], [s + 960, "R"], [s + 1080, "Y"]]
    od = [[tm.bar_start_tick(5), 1920]]
    red = R.reduce_all(X, tm, sections=[[0, "prc_chorus_1"]], od_spans=od)
    for d in "HME":
        for b in range(3, 9):
            n = sum(1 for t, _ in red[d] if tm.bar_of(t) == b)
            assert n >= 2, (d, b, n)


def test_fill_ending_on_the_last_gem_is_rejected():
    """Magma rejected a lane ending on the part's last gem (you_get_what_you_give 141-142.1):
    the activation gem itself does not count as a gem after the fill."""
    from rb3f import validate as V
    from rb3f.model import DrumGem, DrumPart, Span

    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    gems = [DrumGem(tm.bar_start_tick(b) + o, "KY" if o == 0 else "Y") for b in range(3, 10) for o in (0, 480, 960)]
    end = tm.bar_start_tick(10)
    gems.append(DrumGem(end, "KG"))                                         # the final hit
    part = DrumPart()
    part.diffs = {d: list(gems) for d in "XHME"}
    part.fills = [Span(tm.bar_start_tick(9), end - tm.bar_start_tick(9))]

    def errors(p):
        issues = V.Issues(tm, "full")
        V.check_drums(p, tm, issues, None, "full")
        return [i for i in issues.errors if i["rule"] == "fill_no_gem_after"]

    assert {i["diff"] for i in errors(part)} == set("XHME")
    for d in "XHME":                                                        # one more gem after it
        part.diffs[d] = part.diffs[d] + [DrumGem(end + 960, "K")]
    assert not errors(part)


def test_reducer_keeps_a_gem_after_every_fill_end():
    tm = TempoMap([(0, 150.0)], [(0, 4, 4)])
    X = [[tm.bar_start_tick(b) + o, "KY" if o == 0 else "Y"] for b in range(3, 10) for o in (0, 240, 480, 720)]
    end = tm.bar_start_tick(10)
    X += [[end, "KG"], [end + 120, "R"]]                  # activation gem, then a 16th-later snare
    red = R.reduce_all(X, tm, sections=[[0, "prc_chorus_1"]], keep_ticks=[end])
    for d in "HME":
        ts = [t for t, _ in red[d]]
        assert end in ts and any(t > end for t in ts), (d, ts[-3:])


def test_percussion_path_keeps_its_settings(tmp_path):
    tm, res, _a = _build(tmp_path, "percussion")
    assert res["report"]["regularise"] == "legacy" and not res["report"]["stem_evidence"]
    assert "swing" not in res["report"]


def test_easy_never_empties_a_bar_medium_plays():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    X = [[1920 * 4 + 480 * k, "K"] for k in range(16)]              # 4 bars of kick only
    red = R.reduce_all(X, tm, sections=[[0, "prc_chorus_1"]])
    bars_m = {tm.bar_of(t) for t, _ in red["M"]}
    bars_e = {tm.bar_of(t) for t, _ in red["E"]}
    assert bars_m and bars_m <= bars_e


def test_hits_after_music_end_are_dropped():
    """A click in the dead air after a fade must not become a drum gem; a hit just past the
    estimated end is kept (the validator warns about it)."""
    from rb3f.chart.drums import cut_after_music_end
    from rb3f.chart.five_qa import MUSIC_END_GRACE_S
    hits = [{"t": 10.0, "cls": "kick"}, {"t": 163.5, "cls": "snare"},
            {"t": 163.72 + MUSIC_END_GRACE_S / 2, "cls": "crash"}, {"t": 165.3, "cls": "snare"}]
    kept, dropped = cut_after_music_end(hits, 163.72)
    assert dropped == 1 and [h["t"] for h in kept] == [h["t"] for h in hits[:3]]
    assert cut_after_music_end(hits, None) == (hits, 0)
