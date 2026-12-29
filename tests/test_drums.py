"""Drums Expert baseline + reductions (synthetic fixtures; corpus checks when available)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline_fixture import make_song  # noqa: E402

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


@pytest.mark.skipif(not Path("R:/corpus/mid").exists(), reason="corpus not available")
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


def test_easy_never_empties_a_bar_medium_plays():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    X = [[1920 * 4 + 480 * k, "K"] for k in range(16)]              # 4 bars of kick only
    red = R.reduce_all(X, tm, sections=[[0, "prc_chorus_1"]])
    bars_m = {tm.bar_of(t) for t, _ in red["M"]}
    bars_e = {tm.bar_of(t) for t, _ in red["E"]}
    assert bars_m and bars_m <= bars_e
