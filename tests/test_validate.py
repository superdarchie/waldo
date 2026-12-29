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


@pytest.mark.skipif(not Path("R:/corpus/mid").exists(), reason="corpus not available")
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
