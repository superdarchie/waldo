"""`rb3f marks` (overdrive / unison / fill / solo / lane markers) and the per-part chart runs
that place or protect them (`--only-overdrive`, `--only events`, `--only-reduce` guards)."""
from __future__ import annotations

import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline_fixture import make_song  # noqa: E402

from rb3f import config  # noqa: E402
from rb3f.marks import apply_marks, make_unison, parse_tick, show, unison_report  # noqa: E402
from rb3f.model import Chart, DrumGem, DrumPart, Events, FiveGem, FivePart, Span, VocalNote, VocalPart  # noqa: E402
from rb3f.tab import TabError  # noqa: E402
from rb3f.timing import TempoMap  # noqa: E402

BAR = 1920


def bar(n: int) -> int:
    return (n - 1) * BAR


def make_chart() -> Chart:
    """24 bars at 120 BPM; guitar/bass/drums play bars 3-22 (8ths), keys bars 3-12."""
    ch = Chart.empty(TempoMap([(0, 120.0)], [(0, 4, 4)]))
    ch.events = Events(music_start=bar(3), music_end=bar(23), end=bar(24))
    ch.sections = [[bar(3), "prc_verse_1"]]
    for name, last in (("guitar", 22), ("bass", 22), ("keys", 12)):
        p = FivePart()
        for d in "XHME":
            step = {"X": 240, "H": 480, "M": 960, "E": 1920}[d]
            p.diffs[d] = [FiveGem(t, 0, "G" if (t // step) % 2 else "R", "s" if d in "ME" else "")
                          for t in range(bar(3), bar(last + 1), step)]
        ch.parts[name] = p
    dr = DrumPart()
    for d in "XHME":
        step = {"X": 240, "H": 480, "M": 960, "E": 1920}[d]
        dr.diffs[d] = [DrumGem(t, "K" if (t // step) % 2 == 0 else "R") for t in range(bar(3), bar(23), step)]
    ch.parts["drums"] = dr
    for name in ("guitar", "bass", "drums"):
        ch.parts[name].overdrive = [Span(bar(6), BAR), Span(bar(14), BAR)]
    ch.parts["guitar"].solos = [Span(bar(9), 2 * BAR)]
    dr.fills = [Span(bar(10), BAR)]
    v = VocalPart(phrases=[Span(bar(5), 2 * BAR), Span(bar(8), 2 * BAR)],
                  notes=[VocalNote(bar(5) + 480, 240, 60, "la"), VocalNote(bar(8) + 480, 240, 62, "la")])
    v.overdrive = [Span(bar(5), 2 * BAR)]
    ch.parts["vocals"] = v
    return ch


def test_show_lists_markers_with_counts():
    txt = show(make_chart())
    assert "@marks guitar" in txt and "@marks drums" in txt and "@marks vocals" in txt
    assert "od 6.1 - 7.1" in txt
    line = [ln for ln in txt.splitlines() if ln.startswith("od 6.1 - 7.1")][0]
    assert "gems X 8 H 4 M 2 E 1" in line and "unison" in line
    assert "fill 10.1 - 11.1" in txt and "activation gem on every difficulty" in txt
    assert "trill none" in txt and "tremolo none" in txt
    assert "# unisons: 6.1-7.1 guitar+bass+drums" in txt


def test_show_apply_identity():
    ch = make_chart()
    new, summ = apply_marks(ch, show(ch))
    assert new.to_json() == ch.to_json()
    one, _ = apply_marks(ch, show(ch, ["drums"]))
    assert one.to_json() == ch.to_json()


def test_positions():
    tm = make_chart().tempo()
    assert parse_tick(tm, "6.1") == bar(6)
    assert parse_tick(tm, "6.5") == bar(7)            # end of bar 6
    assert parse_tick(tm, "6.2.5") == bar(6) + 720
    assert parse_tick(tm, "t12345") == 12345
    with pytest.raises(ValueError):
        parse_tick(tm, "6.6")


def test_apply_replaces_only_kinds_present():
    ch = make_chart()
    new, _ = apply_marks(ch, "@marks guitar\nsolo 17.1 - 19.1\ntremolo 4.1 - 4.3 v45\n")
    g = new.parts["guitar"]
    assert g.solos == [Span(bar(17), 2 * BAR)]
    assert g.tremolos == [Span(bar(4), 960, 45)]
    assert g.overdrive == ch.parts["guitar"].overdrive          # od not in the block: untouched
    new, _ = apply_marks(ch, "@marks guitar\nsolo none\n")
    assert new.parts["guitar"].solos == []


@pytest.mark.parametrize("text,needle", [
    ("@marks keys\nod 16.1 - 17.1\n", "no gem on X H M E"),                    # keys rest there
    ("@marks guitar\nod 6.1 - 7.1\nod 6.3 - 8.1\n", "overlaps"),               # same-kind overlap
    ("@marks guitar\nod 6.1 - 7.1\nod 14.1 - 15.3\n", "a unison needs identical spans"),
    ("@marks drums\nfill 5.1 - 6.1\n", "touches drum od"),                     # ends where od starts
    ("@marks drums\nfill 11.1 - 11.3\n", "must end on a bar line"),
    ("@marks drums\nfill 22.1 - 23.1\n", "activation note"),                   # no gem at 23.1
    ("@marks drums\nod 10.1 - 11.1\n", "overlaps or touches"),                 # od onto the existing fill
    ("@marks vocals\nod 5.1 - 6.1\n", "not exactly a phrase marker"),
    ("@marks guitar\nfill 5.1 - 6.1\n", "has no 'fill' markers"),
    ("@marks guitar\nod 23.1 - 25.1\n", "past [end]"),
    ("@part guitar X\n6 | G | . | . | . |\n", "use `rb3f tab apply`"),
])
def test_apply_rejects(text, needle):
    ch = make_chart()
    before = ch.to_json()
    with pytest.raises(TabError) as e:
        apply_marks(ch, text)
    assert needle in str(e.value), e.value.errors
    assert ch.to_json() == before


def test_lenient_unison_for_arranger_copies():
    ch = make_chart()
    new, summ = apply_marks(ch, "@marks guitar\nod 6.1 - 7.1\nod 14.1 - 15.3\n", lenient_unison=True)
    assert Span(bar(14), BAR + 960) in new.parts["guitar"].overdrive
    assert any("identical spans" in w for w in summ["warnings"])


def test_partial_unison_warning_and_vocals_mirror_harm1():
    ch = make_chart()
    new, summ = apply_marks(ch, "@marks guitar\nod 6.1 - 7.1\nod 18.1 - 19.1\n@marks bass\nod 6.1 - 7.1\n"
                                "od 14.1 - 15.1\nod 18.1 - 19.1\n")
    assert any("partial unison" in w for w in summ["warnings"])
    ch.parts["harm1"] = VocalPart(phrases=list(ch.parts["vocals"].phrases), notes=list(ch.parts["vocals"].notes))
    new, _ = apply_marks(ch, "@marks vocals\nod 8.1 - 10.1\n")
    assert new.parts["vocals"].overdrive == [Span(bar(8), 2 * BAR)] == new.parts["harm1"].overdrive


def test_unison_helper_counts_and_applies():
    ch = make_chart()
    rep = unison_report(ch, bar(18), bar(19))
    assert "guitar gems X 8 H 4 M 2 E 1" in rep and "keys   gems X 0" in rep and "empty on X H M E" in rep
    new, res = make_unison(ch, bar(18), bar(19), ["guitar", "bass", "drums"])
    for q in ("guitar", "bass", "drums"):
        assert Span(bar(18), BAR) in new.parts[q].overdrive
    new, res = make_unison(ch, bar(14), bar(16), ["guitar", "bass", "drums"])     # replaces 14.1-15.1
    assert res["replaced"]["guitar"] == ["14.1-15.1"]
    assert Span(bar(14), BAR) not in new.parts["drums"].overdrive
    with pytest.raises(TabError):                     # keys rest there
        make_unison(ch, bar(18), bar(19), ["guitar", "keys"])


def test_marks_cli(tmp_path, capsys):
    from rb3f.cli import main

    slug = "_pytest_" + uuid.uuid4().hex[:8]
    sd = config.song_dir(slug)
    try:
        make_chart().save(sd / "chart" / "chart.json")
        assert main(["marks", "show", slug, "--part", "guitar"]) == 0
        assert "od 6.1 - 7.1" in capsys.readouterr().out
        f = tmp_path / "m.txt"
        f.write_text("@marks guitar\nsolo 17.1 - 19.1\n", encoding="utf-8")
        assert main(["marks", "apply", slug, str(f)]) == 0
        assert Chart.load(sd / "chart" / "chart.json").parts["guitar"].solos == [Span(bar(17), 2 * BAR)]
        assert list((sd / "chart" / "history").glob("*pre_marks*.json"))
        f.write_text("@marks keys\nod 16.1 - 17.1\n", encoding="utf-8")
        assert main(["marks", "apply", slug, str(f)]) == 1
        assert main(["marks", "unison", slug, "18.1", "19.1", "--parts", "guitar,bass,drums"]) == 0
        assert "drums  gems X 8" in capsys.readouterr().out
        assert main(["marks", "unison", slug, "18.1", "19.1", "--parts", "guitar,bass,drums", "--apply"]) == 0
        ch = Chart.load(sd / "chart" / "chart.json")
        assert Span(bar(18), BAR) in ch.parts["bass"].overdrive
        assert main(["tab", "show", slug, "--part", "guitar", "--stats"]) == 0      # alias of rb3f stats
    finally:
        shutil.rmtree(sd, ignore_errors=True)


# ============================================================================ chart runs
@pytest.fixture()
def song(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SONGS", tmp_path)
    make_song(tmp_path, "msong")
    from rb3f.chart.pipeline import build_chart

    build_chart("msong", log=lambda *a: None)
    return tmp_path / "msong"


def _load(song):
    return Chart.load(song / "chart" / "chart.json")


def test_full_run_records_provenance(song):
    from rb3f import provenance

    ch = _load(song)
    for p in ("guitar", "bass", "drums", "keys"):
        assert provenance.status(ch, p, "X") == "generator"
        for d in "HME":
            assert provenance.status(ch, p, d) == "reducer"


def test_only_reduce_keeps_length_events_and_other_parts(song):
    from rb3f.chart.pipeline import build_chart
    from rb3f.tab import n_bars

    cf = song / "chart" / "chart.json"
    a = _load(song)
    tm = a.tempo()
    # the arranger deletes the guitar's last bars on Expert (what shortened a song by a bar)
    last = tm.bar_of(a.parts["guitar"].diffs["X"][-1].tick)
    a.parts["guitar"].diffs["X"] = [g for g in a.parts["guitar"].diffs["X"] if tm.bar_of(g.tick) < last - 6]
    for q in ("bass", "keys", "drums"):
        a.parts[q].diffs = {d: [g for g in a.parts[q].diffs[d] if tm.bar_of(g.tick) < last - 6] for d in "XHME"}
    a.save(cf)
    build_chart("msong", only_reduce="guitar", log=lambda *x: None)
    b = _load(song)
    assert b.events.to_json() == a.events.to_json()
    assert n_bars(b, b.tempo()) == n_bars(a, tm)
    assert b.sections == a.sections
    for q in ("bass", "keys", "drums"):
        assert b.parts[q].to_json() == a.parts[q].to_json()
    assert b.parts["guitar"].overdrive == a.parts["guitar"].overdrive


def test_only_reduce_skips_hand_written(song):
    from rb3f.chart.pipeline import ChartError, build_chart
    from rb3f.tab import apply_tab

    cf = song / "chart" / "chart.json"
    ch = _load(song)
    hand, _ = apply_tab(ch, "@part guitar M\n8 | G! | . | R! | . |\n")
    hand.parts["guitar"].diffs["X"] = [g for g in hand.parts["guitar"].diffs["X"] if g.lanes != "O"]
    hand.save(cf)
    logs = []
    build_chart("msong", only_reduce="guitar", log=logs.append)
    after = _load(song)
    assert after.parts["guitar"].diffs["M"] == hand.parts["guitar"].diffs["M"]       # kept
    assert not any("O" in g.lanes for g in after.parts["guitar"].diffs["H"])           # re-reduced from X
    assert any("kept hand-written M (tab)" in x for x in logs)
    rep = json.loads((song / "chart" / "chart_report.json").read_text())
    assert rep["only_reduce"]["written"] == ["H", "E"] and rep["only_reduce"]["kept_hand_written"] == {"M": "tab"}
    with pytest.raises(ChartError):                    # --only would overwrite it
        build_chart("msong", only="guitar", log=lambda *x: None)
    build_chart("msong", only_reduce="guitar", force=True, log=lambda *x: None)
    forced = _load(song)
    assert forced.parts["guitar"].diffs["M"] != hand.parts["guitar"].diffs["M"]


def test_only_reduce_protects_script_edits_seen_in_history(song):
    """Charts written before provenance records existed: classified from chart/history/."""
    from rb3f.chart.pipeline import build_chart
    from rb3f.tabcli import snapshot

    cf = song / "chart" / "chart.json"
    ch = _load(song)
    ch.extra.pop("provenance", None)
    ch.save(cf)
    snapshot("msong", cf, "before_review_fix")          # a reviewer's own script snapshot
    ch.parts["bass"].diffs["E"] = ch.parts["bass"].diffs["E"][::2]
    ch.save(cf)
    logs = []
    build_chart("msong", only_reduce="bass", log=logs.append)
    assert _load(song).parts["bass"].diffs["E"] == ch.parts["bass"].diffs["E"]
    assert any("kept hand-written E (edited)" in x for x in logs)


def test_only_overdrive_and_only_events(song):
    from rb3f.chart.pipeline import build_chart

    a = _load(song)
    rep = build_chart("msong", only_overdrive="bass", log=lambda *x: None)
    b = _load(song)
    assert b.parts["bass"].overdrive and rep["overdrive_reruns"][-1]["part"] == "bass"
    for q in ("guitar", "drums", "keys"):
        assert b.parts[q].to_json() == a.parts[q].to_json()
    assert b.parts["bass"].diffs == a.parts["bass"].diffs and b.events.to_json() == a.events.to_json()
    # drums: phrases and fill lanes re-placed from the current Expert; gems untouched
    build_chart("msong", only_overdrive="drums", log=lambda *x: None)
    c = _load(song)
    assert c.parts["drums"].diffs == a.parts["drums"].diffs
    tm = c.tempo()
    for f in c.parts["drums"].fills:
        e = f.tick + f.dur
        assert tm.bar_start_tick(tm.bar_of(e)) == e
        assert all(e in {g.tick for g in c.parts["drums"].diffs[d]} for d in "XHME")
        assert all(not (o.tick <= e and f.tick <= o.tick + o.dur) for o in c.parts["drums"].overdrive)
    # events: sections from sections.json, nothing else
    c.sections = c.sections[:1]
    c.save(song / "chart" / "chart.json")
    build_chart("msong", only="events", log=lambda *x: None)
    d = _load(song)
    assert d.sections == a.sections
    for q in ("guitar", "bass", "drums", "keys"):
        assert d.parts[q].to_json() == c.parts[q].to_json()
    assert d.events.to_json() == a.events.to_json()


def test_replaced_part_joins_kept_unisons_with_identical_spans():
    """--only / --only-overdrive: a re-placed part joins the other parts' unisons with the very
    same (here two-bar) span, never an overlapping one-bar phrase."""
    from rb3f.chart.overdrive import place_overdrive
    from rb3f.marks import check

    ch = make_chart()
    for q in ("bass", "drums"):
        ch.parts[q].overdrive = [Span(bar(6), 2 * BAR), Span(bar(14), BAR)]
    ch.parts["guitar"].overdrive = []
    tm = ch.tempo()
    place_overdrive(ch, tm, parts=["guitar"], keep=["bass", "drums", "keys"])
    g = ch.parts["guitar"].overdrive
    assert Span(bar(6), 2 * BAR) in g and Span(bar(14), BAR) in g
    errs, _w = check(ch, tm, {"guitar": {"od": {(s.tick, s.dur) for s in g}}})
    assert errs == []
