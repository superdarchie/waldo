"""Cross-module wiring of the 2026-12-30 integration pass (sections, overdrive, fills, music
end, vocal gender, runner, merge)."""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline_fixture import make_song  # noqa: E402

from rb3f import config  # noqa: E402
from rb3f import validate as V  # noqa: E402
from rb3f.model import Chart, DrumGem, FiveGem, Span  # noqa: E402
from rb3f.timing import TempoMap  # noqa: E402

DEV = Path(__file__).resolve().parent.parent


@pytest.fixture()
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "isong")
    from rb3f.chart.pipeline import build_chart

    build_chart("isong", log=lambda *a: None)
    return Chart.load(tmp_path / "isong" / "chart" / "chart.json")


def _tm():
    return TempoMap([[0, 120.0]], [[0, 4, 4]])


# ----------------------------------------------------------------------------- 1. practice names
def test_make_sections_uses_prc_names_without_renumbering():
    from rb3f.chart.events import make_sections

    tm = _tm()
    secs = [{"t0": 0, "t1": 1, "label": "intro", "group": 0, "bar0": 3, "bars": 4, "prc": "prc_intro"},
            {"t0": 0, "t1": 1, "label": "verse", "group": 1, "bar0": 7, "bars": 8, "prc": "prc_verse_1a"},
            {"t0": 0, "t1": 1, "label": "verse", "group": 1, "bar0": 15, "bars": 16, "prc": "prc_verse_1b"},
            {"t0": 0, "t1": 1, "label": "section", "group": 4, "bar0": 31, "bars": 8, "prc": "prc_a1",
             "neutral": True}]
    out = make_sections(secs, tm)
    assert [n for _t, n in out] == ["prc_intro", "prc_verse_1a", "prc_verse_1b", "prc_a1"]   # 16 bars not split
    assert out[2][0] == tm.bar_start_tick(15)


def test_make_sections_old_files_and_neutral_labels():
    from rb3f.chart.events import make_sections

    tm = _tm()
    old = [{"t0": 0, "t1": 1, "label": "intro", "group": 0, "bar0": 3, "bars": 4},
           {"t0": 0, "t1": 1, "label": "verse", "group": 1, "bar0": 7, "bars": 16},
           {"t0": 0, "t1": 1, "label": "section", "group": 5, "bar0": 23, "bars": 8},
           {"t0": 0, "t1": 1, "label": "section", "group": 6, "bar0": 31, "bars": 8},
           {"t0": 0, "t1": 1, "label": "section", "group": 5, "bar0": 39, "bars": 8}]
    names = [n for _t, n in make_sections(old, tm)]
    assert names[:3] == ["prc_intro", "prc_verse_1a", "prc_verse_1b"]      # old naming kept (16 -> 8 + 8)
    assert names[3:] == ["prc_a1", "prc_b1", "prc_a2"]                       # not "verse"


# ----------------------------------------------------------------------------- 3. arc only over confident sections
def test_flat_arc_only_over_confident_sections(built):
    ch = built
    tm = ch.tempo()
    secs = sorted(ch.sections)
    # name the sections so that a chorus is far sparser than the verse
    ch.sections = [[secs[0][0], "prc_verse_1"], [tm.bar_start_tick(20), "prc_chorus_1"]]
    g = ch.parts["guitar"]
    lo = tm.bar_start_tick(20)
    g.diffs["X"] = [x for x in g.diffs["X"] if x.tick < lo or (x.tick - lo) % 1920 == 0]
    an = {"onsets": {}}
    rep = V.validate_chart(ch, mode="full", song={}, audio_sec=121.5, library=[], analysis=an)
    assert any(w["rule"] == "fun_flat_arc" and w["part"] == "guitar" for w in rep["warnings"])
    an["section_confidence"] = [(0, lo, 0.9, False), (lo, 10 ** 9, 0.4, False)]     # chorus not confident
    rep = V.validate_chart(ch, mode="full", song={}, audio_sec=121.5, library=[], analysis=an)
    assert not any(w["rule"] == "fun_flat_arc" for w in rep["warnings"])
    assert any(i["rule"] == "fun_flat_arc_skipped" for i in rep["info"])


# ----------------------------------------------------------------------------- 7. overdrive rules
def test_od_without_gem_is_an_error_and_partial_unison_warns(built):
    ch = built
    g, b = ch.parts["guitar"], ch.parts["bass"]
    s = g.overdrive[0]
    g.diffs["E"] = [x for x in g.diffs["E"] if not s.tick <= x.tick < s.tick + s.dur]
    b.overdrive = [Span(s.tick + 480, s.dur)] + [o for o in b.overdrive if abs(o.tick - s.tick) > 4 * 1920]
    rep = V.validate_chart(ch, mode="full", song={}, audio_sec=121.5, library=[])
    assert any(e["rule"] == "od_no_gem" and e["diff"] == "E" for e in rep["errors"])
    assert any(w["rule"] == "od_partial_unison" for w in rep["warnings"])


def test_overdrive_avoids_thin_and_orchestrated_bars(built):
    from rb3f.chart import overdrive as od

    ch = built
    tm = ch.tempo()
    for p in ("guitar", "bass", "drums", "keys"):
        part = ch.parts[p]
        for d in part.diffs:
            part.diffs[d] = [x for x in part.diffs[d] if tm.bar_of(x.tick) % 2 == 0 or x.tick % 1920 == 0]
    od.place_overdrive(ch, tm)
    for p in ("guitar", "bass", "drums", "keys"):
        X = [x.tick for x in ch.parts[p].diffs["X"]]
        for s in ch.parts[p].overdrive:
            assert sum(s.tick <= t < s.tick + s.dur for t in X) >= od.MIN_X_GEMS, (p, tm.bar_of(s.tick))
    # orchestrated bars lose to stem bars within the search window, thin bars to rich ones
    tiers = od.bar_tiers(ch.parts["keys"], tm, orchestrated={10})
    assert tiers[10] >= 2
    cands = {9: 5, 10: 6, 11: 5}
    assert od._pick(cands, 10, set(), 3, 1, {9: 1, 10: 2, 11: 0}) == 11
    assert od._pick(cands, 10, set(), 3, 1, {9: 0, 10: 2, 11: 1}) == 9
    assert od._pick({10: 6}, 10, set(), 3, 1, {10: 2}) == 10           # nothing else: filler is allowed
    before = {tm.bar_of(s.tick) for s in ch.parts["keys"].overdrive}
    od.place_overdrive(ch, tm, parts=["keys"], keep=["guitar", "bass", "drums"], orchestrated={"keys": before})
    after = {tm.bar_of(s.tick) for s in ch.parts["keys"].overdrive}
    assert len(after & before) < len(before)


# ----------------------------------------------------------------------------- 8. thin phrases filled
def test_pipeline_fills_thin_five_lane_phrases(built):
    from rb3f.chart.five_qa import OD_MIN_GEMS

    ch = built
    for p in ("guitar", "bass", "keys"):
        part = ch.parts[p]
        X = part.diffs["X"]
        for s in part.overdrive:
            nx = sum(s.tick <= g.tick < s.tick + s.dur for g in X)
            for d, n in OD_MIN_GEMS.items():
                gs = [g for g in part.diffs[d] if s.tick <= g.tick < s.tick + s.dur]
                parent = {"H": X, "M": part.diffs["H"], "E": part.diffs["M"]}[d]
                np_ = sum(s.tick <= g.tick < s.tick + s.dur for g in parent)
                assert len(gs) >= min(n, np_) or any(g.dur >= 480 for g in gs), (p, d, nx, len(gs))


# ----------------------------------------------------------------------------- 13. fill lanes
def test_fill_lanes_need_a_later_gem_and_avoid_the_last_two_bars(built):
    from rb3f.chart import overdrive as od

    ch = built
    tm = ch.tempo()
    d = ch.parts["drums"]
    od.place_fills(ch, tm, require_all_diffs=True)
    bars_with = sorted({tm.bar_of(g.tick) for g in d.diffs["X"]})
    for f in d.fills:
        e = f.tick + f.dur
        assert tm.bar_of(e - 1) not in bars_with[-2:]
        for k in "XHME":
            assert any(g.tick > e + 10 for g in d.diffs[k])
    # a fill whose only later gem is gone is dropped
    if d.fills:
        e = d.fills[-1].tick + d.fills[-1].dur
        d.diffs["E"] = [g for g in d.diffs["E"] if g.tick <= e + 10]
        assert d.fills[-1].tick in od.drop_unsupported_fills(ch)


# ----------------------------------------------------------------------------- 11. music end
def test_music_end_grace_needs_an_attack(built):
    ch = built
    tm = ch.tempo()
    last = max(g.tick for g in ch.parts["guitar"].diffs["X"])
    s = tm.tick_to_sec(last)
    me = s - 0.3
    an = {"onsets": {}, "music_end": me, "attacks": {"guitar": [s + 0.01]}}
    rep = V.validate_chart(ch, mode="full", song={}, audio_sec=121.5, library=[], analysis=an)
    errs = [e for e in rep["errors"] if e["rule"] == "five_after_music_end" and e["part"] == "guitar"
            and e["tick"] == last]
    assert not errs and any(w["rule"] == "five_near_music_end" for w in rep["warnings"])
    an["attacks"] = {"guitar": []}                                    # no attack: an error again
    rep = V.validate_chart(ch, mode="full", song={}, audio_sec=121.5, library=[], analysis=an)
    assert any(e["rule"] == "five_after_music_end" and e["tick"] == last for e in rep["errors"])
    an = {"onsets": {}, "music_end": s - 2.0, "attacks": {"guitar": [s]}}     # seconds after the fade
    rep = V.validate_chart(ch, mode="full", song={}, audio_sec=121.5, library=[], analysis=an)
    assert any(e["rule"] == "five_after_music_end" and e["tick"] == last for e in rep["errors"])


# ----------------------------------------------------------------------------- 10. stale orchestration
def test_orchestration_bookkeeping_goes_stale_after_an_expert_edit(built):
    from rb3f.chart import five_qa

    ch = built
    assert five_qa.orchestration_current(ch, "guitar")
    g = ch.parts["guitar"]
    g.diffs["X"] = g.diffs["X"][1:]
    assert not five_qa.orchestration_current(ch, "guitar")


# ----------------------------------------------------------------------------- 15. vocal gender
def test_vocal_gender_stated_and_guessed(built, tmp_path):
    from rb3f.audio.ingest import set_vocal_gender
    from rb3f.model import VocalNote, VocalPart

    ch = built
    tm = ch.tempo()
    t0 = tm.bar_start_tick(10)
    ch.parts["vocals"] = VocalPart(notes=[VocalNote(t0, 400, 60, "La", "")], phrases=[Span(t0 - 10, 960)],
                                   overdrive=[Span(t0 - 10, 960)])
    guessed = {"vocal_gender": "female", "vocal_gender_suggested": "female"}
    rep = V.validate_chart(ch, mode="full", song=guessed, audio_sec=121.5, library=[])
    assert any(w["rule"] == "vocal_gender_guessed" and "female" in w["msg"] for w in rep["warnings"])
    song = dict(guessed)
    assert set_vocal_gender(song, "male") and song["vocal_gender_source"] == "user"
    rep = V.validate_chart(ch, mode="full", song=song, audio_sec=121.5, library=[])
    assert not any(w["rule"] == "vocal_gender_guessed" for w in rep["warnings"])
    assert any(i["rule"] == "vocal_gender_stated" for i in rep["info"])


def test_queue_vocal_gender_column(tmp_path):
    from rb3f.queue_local import LocalBackend
    from rb3f.sheets import SheetClient

    q = tmp_path / "queue.csv"
    q.write_text("Song Title,Artist,Audio File (optional),Target Vocals,Notes,Status,QA Summary,Shortname,Updated\n"
                 "Old Song,Old Band,,Auto,,Queued,,,\n", encoding="utf-8-sig")         # a queue from before
    c = SheetClient(LocalBackend({"Library": tmp_path / "lib.csv", "Request Queue": q}))
    assert c.read_queue()[0]["vocal_gender"] == ""
    c.ensure_layout()                         # adds the column at the end; old rows keep their data
    c.add_request("New Song", "New Band", vocal_gender="male")
    rows = c.read_queue()
    assert rows[0]["title"] == "Old Song" and rows[0]["status"] == "Queued"
    assert rows[1]["vocal_gender"] == "male"
    seen = []
    from rb3f import sheets

    sheets.process_pending(c, process_request=lambda req: seen.append(req) or {"ok": False},
                           say=lambda *a: None, dirs=[tmp_path])
    assert not seen                            # no audio here: rows become "Needs audio"


# ----------------------------------------------------------------------------- 16. runner and batch
def test_stage_order_and_arranged_guard(tmp_path, monkeypatch):
    from rb3f import runner

    assert runner.STAGES == ["separate", "beats", "analyze", "vocals", "sections", "chart", "validate", "build"]
    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "arr")
    (tmp_path / "arr" / "chart").mkdir(exist_ok=True)
    (tmp_path / "arr" / "chart" / "notes_bass.md").write_text("x", encoding="utf-8")
    calls = []
    monkeypatch.setattr(runner, "run_stage", lambda slug, stage, extra=None, quiet=False:
                        calls.append((stage, extra)) or (True, "ok"))
    out = runner.run("arr", start="beats", through="validate")
    assert [c[0] for c in calls] == ["analyze", "vocals", "sections", "validate"]
    assert out["stages"]["beats"]["note"].startswith("skipped") and out["stages"]["chart"]["note"].startswith("skipped")
    calls.clear()
    runner.run("arr", start="beats", through="chart", force_arranged=True)
    assert calls[0] == ("beats", ["--force-arranged"]) and calls[-1][0] == "chart"


def test_sections_subcommand_registered():
    ap = __import__("rb3f.runner", fromlist=["_parser"])._parser()
    a = ap.parse_args(["sections", "x"])
    assert a.func.__name__ == "cmd_sections"
    a = ap.parse_args(["new", "f.wav", "--title", "t", "--artist", "a", "--vocal-gender", "male"])
    assert a.vocal_gender == "male"


def test_batch_script_stages_and_markers(tmp_path, monkeypatch):
    mod = runpy.run_path(str(DEV / "scripts" / "batch_songs.py"))
    assert mod["STAGES"].index("sections") == mod["STAGES"].index("vocals") + 1
    assert mod["stated_gender"]({"vocal_gender": "Male"}) == "male" and mod["stated_gender"]({}) is None


# ----------------------------------------------------------------------------- 4. solo markers
def test_tidy_solos_merges_and_skips_orchestrated():
    from rb3f.chart.pipeline import tidy_solos
    from rb3f.model import FivePart

    tm = _tm()
    p = FivePart()
    p.solos = [Span(tm.bar_start_tick(10), 4 * 1920 - 240), Span(tm.bar_start_tick(14), 3 * 1920),
               Span(tm.bar_start_tick(30), 1920 * 2)]
    prep = {}
    tidy_solos(p, [{"bars": [30, 31], "orchestrated": True}], tm, prep)
    assert [(tm.bar_of(s.tick), s.dur) for s in p.solos] == [(10, 7 * 1920)]
    assert prep["solos_dropped_orchestrated"] == [30]


# ----------------------------------------------------------------------------- dev checkout reads config.SONGS
def test_five_lane_reads_the_configured_songs_folder(tmp_path, monkeypatch):
    from rb3f.chart.five_events import song_dir

    monkeypatch.setattr(config, "SONGS", tmp_path)
    assert song_dir("abc") == tmp_path / "abc"


# ----------------------------------------------------------------------------- 5. merge keeps provenance
def test_merge_carries_provenance(tmp_path, monkeypatch):
    from rb3f import provenance

    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "msong")
    from rb3f.chart.pipeline import build_chart

    build_chart("msong", log=lambda *a: None)
    main = tmp_path / "msong"
    copy = tmp_path / "mc_bass"
    (copy / "chart").mkdir(parents=True)
    ch = Chart.load(main / "chart" / "chart.json")
    ch.parts["bass"].diffs["H"] = ch.parts["bass"].diffs["H"][1:]
    provenance.record(ch, "bass", ["H"], "tab")
    ch.events.end += 1920                                  # song-level change in the copy: ignored
    ch.save(copy / "chart" / "chart.json")
    mod = runpy.run_path(str(DEV / "scripts" / "merge_arranged.py"))
    mod["main"].__globals__["ROOT"] = tmp_path.parent
    monkeypatch.setattr(sys, "argv", ["merge", "msong", "--prefix", "mc", "--parts", "bass"])
    # the script resolves ROOT / "songs"; point it at a folder that has our songs dir
    root = tmp_path.parent / "mroot"
    (root / "songs").mkdir(parents=True)
    import shutil

    shutil.copytree(main, root / "songs" / "msong")
    shutil.copytree(copy, root / "songs" / "mc_bass")
    mod["main"].__globals__["ROOT"] = root
    mod["main"]()
    merged = Chart.load(root / "songs" / "msong" / "chart" / "chart.json")
    cf = root / "songs" / "msong" / "chart" / "chart.json"
    assert provenance.status(merged, "bass", "H", cf) == "tab"
    assert provenance.status(merged, "bass", "M", cf) == "reducer"
    assert merged.events.end == Chart.load(main / "chart" / "chart.json").events.end


def test_sparse_part_still_gets_overdrive_threshold():
    """A part with about two notes a bar must still be eligible for overdrive phrases."""
    from rb3f.chart.overdrive import MIN_X_GEMS, min_x_gems
    assert min_x_gems({b: 2 for b in range(1, 40)}) == 2
    assert min_x_gems({b: 1 for b in range(1, 40)}) == 1
    assert min_x_gems({b: 8 for b in range(1, 40)}) == MIN_X_GEMS
    assert min_x_gems({}) == MIN_X_GEMS
