"""Validator: hard rules with locations, metrics, corpus behaviour."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline_fixture import make_song  # noqa: E402

from rb3f import config  # noqa: E402
from rb3f import validate as V  # noqa: E402
from rb3f.model import DrumGem, FiveGem, Span, VocalNote, VocalPart  # noqa: E402


@pytest.fixture()
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "vsong")
    from rb3f.chart.pipeline import build_chart

    build_chart("vsong", log=lambda *a: None)
    from rb3f.model import Chart

    return Chart.load(tmp_path / "vsong" / "chart" / "chart.json")


def _add_vocals(ch):
    tm = ch.tempo()
    notes, phrases = [], []
    for bar in range(8, 40, 2):
        t0 = tm.bar_start_tick(bar)
        ns = [VocalNote(t0 + k * 480, 400, 60 + k, ("La" if k == 0 else "la"), "") for k in range(4)]
        notes += ns
        phrases.append(Span(t0 - 10, 4 * 480))
    ch.parts["vocals"] = VocalPart(notes=notes, phrases=phrases, overdrive=[phrases[2]])
    return ch


def rules(rep, level="errors"):
    return {it["rule"] for it in rep[level]}


def test_pipeline_chart_is_clean(built):
    ch = _add_vocals(built)
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[])
    assert not rep["errors"], rep["errors"][:5]
    m = rep["metrics"]
    assert m["drums"]["X"]["longest_run"] >= 1 and "lane_entropy" in m["guitar"]["X"]
    assert m["drums"]["X"]["motif_consistency"] is not None


def test_detects_errors_with_locations(built):
    ch = _add_vocals(built)
    tm = ch.tempo()
    g = ch.parts["guitar"]
    g.diffs["E"].append(FiveGem(tm.bar_start_tick(20) + 240, 0, "GR", ""))       # chord on Easy
    g.diffs["E"].sort(key=lambda x: x.tick)
    ch.parts["drums"].diffs["E"].append(DrumGem(tm.bar_start_tick(21) + 240, "KR"))  # kick + pad on Easy
    ch.parts["drums"].diffs["E"].sort(key=lambda x: x.tick)
    ch.parts["bass"].diffs["X"].insert(0, FiveGem(tm.sec_to_tick(1.0), 0, "G", ""))  # gem at 1 s
    od = ch.parts["drums"].overdrive[0]
    ch.parts["drums"].fills.append(Span(od.tick, 480))                               # fill on overdrive
    ch.sections.append([tm.bar_start_tick(30), "prc_not_a_real_section"])
    ch.sort()
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[])
    r = rules(rep)
    for want in ("five_chord_easy", "drum_easy_kick_pad", "early_gem", "fill_overlaps_od", "section_name"):
        assert want in r, (want, r)
    it = next(i for i in rep["errors"] if i["rule"] == "five_chord_easy")
    assert it["part"] == "guitar" and it["diff"] == "E" and it["at"].startswith("20.1")
    # lyric text never appears in messages
    assert not any("la" in i["msg"].lower().split() for i in rep["errors"] + rep["warnings"])


def test_audio_tail_and_song_id(built):
    ch = _add_vocals(built)
    end_s = ch.tempo().tick_to_sec(ch.events.end)
    rep = V.validate_chart(ch, mode="full", song={"song_id": 123}, audio_sec=end_s + 1.0,
                           library=[{"song_id": 123, "folder": "X"}])
    assert {"audio_tail", "song_id"} <= rules(rep)


def test_corpus_mode_downgrades_style_rules(built):
    ch = _add_vocals(built)
    tm = ch.tempo()
    ch.parts["guitar"].diffs["E"].append(FiveGem(tm.bar_start_tick(20) + 240, 0, "GR", ""))
    ch.sort()
    rep = V.validate_chart(ch, mode="corpus", metrics=False)
    assert "five_chord_easy" not in rules(rep) and "five_chord_easy" in rules(rep, "warnings")


def test_report_written(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "vs2")
    from rb3f.chart.pipeline import build_chart

    build_chart("vs2", log=lambda *a: None)
    rep = V.validate("vs2")
    assert (tmp_path / "vs2" / "qa" / "report.json").exists()
    assert set(rep) >= {"errors", "warnings", "metrics", "summary"}
    # no vocals module yet -> the missing part is a hard error, so the build is blocked
    assert "part_missing" in rules(rep) or "vocals" in rep["metrics"]


@pytest.mark.real_data   # reads the factory's real files (read-only)
@pytest.mark.skipif(not ((config.CORPUS / "library.json").is_file() and (config.CORPUS / "mid").is_dir()),
                    reason="private corpus not in this checkout")   # it reads config.CORPUS, not R:
def test_harmonix_charts_pass():
    import json

    from rb3f.midi_io import read_midi

    lib = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
    hx = [r for r in lib if r.get("author") == "Harmonix" and r.get("mid")][:6]
    for r in hx:
        p = config.ROOT / r["mid"]
        rep = V.validate_chart(read_midi(p), mode="corpus", midi_path=p, metrics=False)
        assert not rep["errors"], (p.name, rep["errors"][:3])


def test_fill_needs_a_gem_after_it_on_every_difficulty(built):
    """Magma: "No gems after drum fill at [..] for easy difficulty"."""
    ch = _add_vocals(built)
    tm = ch.tempo()
    d = ch.parts["drums"]
    assert d.fills
    f = d.fills[-1]
    e = f.tick + f.dur
    d.diffs["E"] = [g for g in d.diffs["E"] if g.tick < e - 10]          # nothing after the fill
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[])
    it = [i for i in rep["errors"] if i["rule"] == "fill_no_gem_after"]
    assert it and it[0]["diff"] == "E" and it[0]["part"] == "drums"
    # hard in corpus mode too (it is a Magma rule, not a house rule)
    rep = V.validate_chart(ch, mode="corpus", metrics=False)
    assert "fill_no_gem_after" in rules(rep)


def test_fill_end_gem_missing_on_one_difficulty(built):
    ch = _add_vocals(built)
    d = ch.parts["drums"]
    f = d.fills[0]
    e = f.tick + f.dur
    d.diffs["M"] = [g for g in d.diffs["M"] if abs(g.tick - e) > 10]
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[])
    assert any(i["rule"] == "fill_no_end_gem" and i["diff"] == "M" for i in rep["errors"])


# ----------------------------------------------------------------------------- five_qa rules
import numpy as np  # noqa: E402

from rb3f.chart import five_qa  # noqa: E402


def test_gem_after_music_end_is_an_error(built):
    ch = _add_vocals(built)
    tm = ch.tempo()
    last = max(g.tick for g in ch.parts["guitar"].diffs["X"])
    me = tm.tick_to_sec(last) - 0.5
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[],
                           analysis={"onsets": {}, "music_end": me})
    errs = [e for e in rep["errors"] if e["rule"] == "five_after_music_end"]
    assert errs and {e["part"] for e in errs} >= {"guitar"}
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[],
                           analysis={"onsets": {}, "music_end": tm.tick_to_sec(last) + 1})
    assert "five_after_music_end" not in rules(rep)


def test_silent_stem_warning_skips_orchestrated_bars(built):
    ch = _add_vocals(built)
    tm = ch.tempo()
    t = np.arange(0, 200, 0.01)
    s0, s1 = tm.tick_to_sec(tm.bar_start_tick(12)), tm.tick_to_sec(tm.bar_start_tick(16))
    db = np.where((t >= s0) & (t < s1), -110.0, -20.0)
    lv = {"guitar": (t, db, -65.0)}
    an = {"onsets": {}, "stem_levels": lv}
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[], analysis=an)
    w = [x for x in rep["warnings"] if x["rule"] == "five_silent_stem" and x["part"] == "guitar"]
    assert w and all(tm.bar_of(x["tick"]) in range(12, 16) for x in w)
    an["orchestrated"] = {"guitar": [[tm.bar_start_tick(12), tm.bar_start_tick(16)]]}
    rep = V.validate_chart(ch, mode="full", song={"song_id": 1990000001}, audio_sec=121.5, library=[], analysis=an)
    assert not [x for x in rep["warnings"] if x["rule"] == "five_silent_stem" and x["part"] == "guitar"]


def test_long_rest_and_low_presence(built):
    ch = _add_vocals(built)
    tm = ch.tempo()
    g = ch.parts["bass"]
    lo, hi = tm.bar_start_tick(8), tm.bar_start_tick(40)
    for d in "XHME":
        g.diffs[d] = [x for x in g.diffs[d] if not lo <= x.tick < hi]
    rep = V.validate_chart(ch, mode="corpus", metrics=False)
    w = {(x["rule"], x["part"]) for x in rep["warnings"]}
    assert ("fun_long_rest", "bass") in w and ("fun_low_presence", "bass") in w
    assert ("fun_long_rest", "guitar") not in w and ("fun_low_presence", "drums") not in w
    pr = five_qa.presence(ch, tm)
    assert pr["bass"]["longest_rest_bars"] >= 30 and pr["guitar"]["presence"] > 0.8


def test_thin_overdrive_phrase_warns(built):
    ch = _add_vocals(built)
    tm = ch.tempo()
    g = ch.parts["guitar"]
    od = g.overdrive[0]
    keep = [x for x in g.diffs["E"] if od.tick <= x.tick < od.tick + od.dur][:1]
    g.diffs["E"] = [x for x in g.diffs["E"] if not od.tick <= x.tick < od.tick + od.dur] + \
        [FiveGem(k.tick, 0, k.lanes, k.flags) for k in keep]
    g.diffs["E"].sort(key=lambda x: x.tick)
    rep = V.validate_chart(ch, mode="corpus", metrics=False)
    assert any(x["rule"] == "od_thin" and x["part"] == "guitar" and x["diff"] == "E" for x in rep["warnings"])


def test_sync_allows_late_onsets_and_skips_silent_gems():
    from rb3f.timing import TempoMap

    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    gems = [FiveGem(1920 + 480 * k, 0, "G", "") for k in range(40)]
    late = [tm.tick_to_sec(g.tick) + 0.075 for g in gems]          # a slow attack, detected 75 ms late
    assert V.sync_error(gems, tm, late)["no_onset_share"] == 1.0  # the symmetric 60 ms window misses all
    se = five_qa.sync_error(gems, tm, late)
    assert se["no_onset_share"] == 0.0 and 70 < se["median_signed_ms"] < 80
    early = [tm.tick_to_sec(g.tick) - 0.07 for g in gems]
    assert five_qa.sync_error(gems, tm, early)["no_onset_share"] == 1.0
    se = five_qa.sync_error(gems, tm, late, silent=[k < 10 for k in range(40)])
    assert se["gems"] == 30 and se["silent_skipped"] == 10
