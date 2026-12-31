"""chart / stats / run on a synthetic song folder (no audio models)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline_fixture import make_song  # noqa: E402

from rb3f import config  # noqa: E402
from rb3f.model import Chart  # noqa: E402


@pytest.fixture()
def song(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "psong")
    return tmp_path / "psong"


def test_chart_builds_everything(song):
    from rb3f.chart.pipeline import build_chart
    from rb3f.validate import valid_section_names

    rep = build_chart("psong", log=lambda *a: None)
    ch = Chart.load(song / "chart" / "chart.json")
    for p in ("guitar", "bass", "drums", "keys"):
        assert p in ch.parts
        for d in "XHME":
            assert ch.parts[p].diffs[d], (p, d)
        assert ch.parts[p].overdrive, p
    tm = ch.tempo()
    ev = ch.events
    assert ev.music_start < ev.music_end < ev.end
    assert ch.last_content_tick() < ev.end
    bg = json.loads((song / "analysis" / "beatgrid.json").read_text())
    assert bg["duration"] - tm.tick_to_sec(ev.end) >= 2.0
    names = valid_section_names()
    assert ch.sections and all(n in names for _t, n in ch.sections)
    assert [n for _t, n in ch.sections][:3] == ["prc_intro", "prc_verse_1", "prc_chorus_1"]
    # unisons: identical spans on guitar, bass and drums
    g = {(s.tick, s.dur) for s in ch.parts["guitar"].overdrive}
    b = {(s.tick, s.dur) for s in ch.parts["bass"].overdrive}
    dr = {(s.tick, s.dur) for s in ch.parts["drums"].overdrive}
    assert g & b & dr
    # fills end on a bar line with a gem there and never touch overdrive
    for f in ch.parts["drums"].fills:
        e = f.tick + f.dur
        assert tm.bar_start_tick(tm.bar_of(e)) == e
        for d in "XHME":                      # Magma: a gem after every fill on every difficulty
            assert e in {gm.tick for gm in ch.parts["drums"].diffs[d]}, d
        for o in ch.parts["drums"].overdrive:
            assert not (o.tick <= e and f.tick <= o.tick + o.dur)
    # nothing in the last 8 bars
    last_bar = tm.bar_of(ch.last_content_tick())
    for p in ("guitar", "bass", "drums", "keys"):
        assert all(tm.bar_of(s.tick) <= last_bar - 8 for s in ch.parts[p].overdrive)
    assert rep["events"]["end"] == ev.end


def test_only_and_only_reduce_leave_other_parts(song):
    from rb3f.chart.pipeline import build_chart

    build_chart("psong", log=lambda *a: None)
    cf = song / "chart" / "chart.json"
    a = Chart.load(cf)
    build_chart("psong", only="drums", log=lambda *a: None)
    b = Chart.load(cf)
    for p in ("guitar", "bass", "keys"):
        assert a.parts[p].to_json() == b.parts[p].to_json()
    assert b.sections == a.sections
    # arranger edit on Expert drums, then re-reduce
    b.parts["drums"].diffs["X"] = [g for g in b.parts["drums"].diffs["X"] if "B" not in g.lanes]
    b.save(cf)
    build_chart("psong", only_reduce="drums", log=lambda *a: None)
    c = Chart.load(cf)
    assert c.parts["drums"].diffs["X"] == b.parts["drums"].diffs["X"]
    assert not any("B" in g.lanes for d in "HME" for g in c.parts["drums"].diffs[d])
    assert c.parts["guitar"].to_json() == a.parts["guitar"].to_json()
    assert len(list((song / "chart" / "history").glob("chart_*.json"))) >= 2


def test_stats_table(song):
    from rb3f.chart.cli import stats_table
    from rb3f.chart.pipeline import build_chart

    build_chart("psong", log=lambda *a: None)
    txt = stats_table("psong", "drums")
    assert "chorus_1" in txt and "nps" in txt


def test_run_records_stages_and_stops(song):
    from rb3f import runner

    out = runner.run("psong", start="chart", through="validate", quiet=True)
    st = json.loads((song / "song.json").read_text())["stages"]
    assert st["chart"]["done"] is True
    # no vocals module yet -> validate fails on the missing part and the run stops there
    if not out["ok"]:
        assert out["failed"] == "validate" and st["validate"]["done"] is False
    assert "build" not in out["stages"]


def test_run_request_protocol(song, monkeypatch):
    from rb3f import runner

    s = json.loads((song / "song.json").read_text())
    for k in ("new", "separate", "beats", "analyze"):
        s["stages"][k] = {"done": True, "at": "2026-01-01 00:00:00", "notes": ""}
    s["request_origin"] = "queue"          # only the queue's own unfinished projects are continued
    (song / "song.json").write_text(json.dumps(s))
    monkeypatch.setattr(config, "slugify", lambda t, a="": "psong")
    calls = []
    res = runner.run_request("Synthetic Song", "Test Band", str(song / "song.json"), None,
                             lambda status, note="": calls.append((status, note)))
    assert set(res) >= {"ok", "slug", "shortname", "qa_summary"}
    assert res["slug"] == "psong"
    assert calls and calls[0][0] in ("Analyzing", "Charting")
    if not res["ok"]:
        assert res["status"] in ("QA Failed", "Error")
        assert calls[-1][0] == res["status"]


def test_run_request_accepts_sheets_row(song, monkeypatch):
    from rb3f import runner

    s = json.loads((song / "song.json").read_text())
    for k in ("new", "separate", "beats", "analyze", "vocals", "chart"):
        s["stages"][k] = {"done": True, "at": "2026-01-01 00:00:00", "notes": ""}
    s["request_origin"] = "queue"
    (song / "song.json").write_text(json.dumps(s))
    monkeypatch.setattr(config, "slugify", lambda t, a="": "psong")
    seen = []
    monkeypatch.setattr(runner, "run", lambda slug, start=None, through=None, quiet=False, progress=None:
                        seen.append((slug, start, through)) or {"ok": False, "failed": "validate", "stages": {}})
    res = runner.run_request({"title": "Synthetic Song", "artist": "Test Band", "audio_path": "x.wav",
                              "target_vocals": 2, "row_id": 5, "notes": "", "progress": lambda *a: None})
    assert seen == [("psong", "validate", "build")]          # resumes at the first unfinished stage
    assert res["status"] == "QA Failed" and res["ok"] is False
    assert json.loads((song / "song.json").read_text())["target_vocals"] == 2
