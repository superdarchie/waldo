import shutil
import uuid

import pytest

from rb3f import config
from rb3f.model import Chart, DrumGem, DrumPart, Events, FiveGem, FivePart, Span, VocalNote, VocalPart
from rb3f.tab import TabError, apply_tab, show
from rb3f.timing import TempoMap

BAR = 1920


def make_chart():
    ch = Chart.empty(TempoMap([(0, 120.0)], [(0, 4, 4)]))
    ch.events = Events(music_start=2 * BAR, music_end=10 * BAR, end=12 * BAR)
    ch.sections = [[0, "prc_intro"], [4 * BAR, "prc_verse_1"]]
    g = FivePart()
    b3 = 2 * BAR
    g.diffs["X"] = [FiveGem(b3, 0, "G"), FiveGem(b3 + 240, 0, "GY", "h"), FiveGem(b3 + 480, 600, "R"),
                    FiveGem(b3 + 1440, 0, "B", "s"),
                    FiveGem(3 * BAR + 1440, 900, "O"),        # sustain crossing into bar 5
                    FiveGem(4 * BAR + 960, 0, "Y")]
    g.diffs["H"] = [FiveGem(b3, 0, "G"), FiveGem(b3 + 480, 600, "R")]
    g.diffs["M"] = [FiveGem(b3, 0, "G")]
    g.diffs["E"] = [FiveGem(b3, 0, "G")]
    ch.parts["guitar"] = g
    d = DrumPart()
    d.diffs["X"] = [DrumGem(b3, "KG"), DrumGem(b3 + 240, "Y"), DrumGem(b3 + 480, "Ry"), DrumGem(b3 + 720, "Y")]
    for k in "HME":
        d.diffs[k] = [DrumGem(b3, "K"), DrumGem(b3 + 480, "R")]
    ch.parts["drums"] = d
    v = VocalPart(phrases=[Span(b3, 1800)],
                  notes=[VocalNote(b3, 240, 60, "La", ""), VocalNote(b3 + 480, 240, 62, "la-", ""),
                         VocalNote(b3 + 960, 200, None, "ta", "#")])
    ch.parts["vocals"] = v
    return ch


def same(a: Chart, b: Chart):
    return a.to_json() == b.to_json()


def test_show_format():
    ch = make_chart()
    txt = show(ch, "guitar", "X", "3-5")
    lines = [ln for ln in txt.splitlines() if not ln.startswith("#")]
    assert lines[0] == "@part guitar X"
    assert lines[1] == "3 | G GY^ | R | - | B! |"      # beats use the coarsest exact grid
    assert lines[2] == "4 | . | . | . | O |"
    assert lines[3] == "5 | - | . | Y | . |"


@pytest.mark.parametrize("part,diff", [("guitar", "X"), ("guitar", "H"), ("guitar", "E"), ("drums", "X"),
                                       ("drums", "M"), ("vocals", "X")])
def test_round_trip_identity(part, diff):
    ch = make_chart()
    for lyr in (False, True):
        txt = show(ch, part, diff, lyrics=lyr)
        new, _ = apply_tab(ch, txt)
        assert same(new, ch)


def test_round_trip_offgrid_and_exact_sustain():
    ch = make_chart()
    ch.parts["guitar"].diffs["X"].append(FiveGem(6 * BAR + 37, 333, "B"))   # off any grid
    ch.parts["guitar"].diffs["X"].append(FiveGem(6 * BAR + 45, 0, "G"))     # collides with it
    ch.sort()
    txt = show(ch, "guitar", "X", "7")
    new, _ = apply_tab(ch, txt)
    assert same(new, ch)


def test_apply_replaces_only_present_bars():
    ch = make_chart()
    new, summ = apply_tab(ch, "@part guitar X\n4 | Y . | . | . | . |\n")
    x = new.parts["guitar"].diffs["X"]
    assert FiveGem(3 * BAR, 0, "Y") in x
    assert all(g.tick != 3 * BAR + 1440 for g in x)          # old O removed
    assert FiveGem(2 * BAR + 240, 0, "GY", "h") in x          # bar 3 untouched
    assert FiveGem(4 * BAR + 960, 0, "Y") in x                # bar 5 untouched
    assert new.parts["guitar"].diffs["H"] == ch.parts["guitar"].diffs["H"]
    assert ch.parts["guitar"].diffs["X"][4].lanes == "O"      # original object not mutated


def test_triplets_and_sixteenths():
    ch = make_chart()
    new, _ = apply_tab(ch, "@part guitar X\n6 | G R Y | G . R . | B B B B B B | . |\n")
    x = [g for g in new.parts["guitar"].diffs["X"] if 5 * BAR <= g.tick < 6 * BAR]
    ticks = [g.tick - 5 * BAR for g in x]
    assert ticks == [0, 160, 320, 480, 720, 960, 1040, 1120, 1200, 1280, 1360]


def test_sustains_and_gap():
    ch = make_chart()
    # 8th-note sustain running into the next gem -> 1/16 gap; sustain to an empty slot -> exact
    new, _ = apply_tab(ch, "@part guitar X\n6 | G - | R . | Y - - - | - . . . |\n")
    x = {g.tick - 5 * BAR: g for g in new.parts["guitar"].diffs["X"] if 5 * BAR <= g.tick < 6 * BAR}
    assert x[0].dur == 480 - 120
    assert x[480].dur == 0
    assert x[960].dur == 1560 - 960
    # too-short tail is dropped
    new, _ = apply_tab(ch, "@part guitar X\n6 | G - R . | . | . | . |\n")
    x = {g.tick - 5 * BAR: g for g in new.parts["guitar"].diffs["X"] if 5 * BAR <= g.tick < 6 * BAR}
    assert x[0].dur == 0


def test_sustain_across_bars_and_tail_edit():
    ch = make_chart()
    new, _ = apply_tab(ch, "@part guitar X\n7 | G - | - - | - - | - - |\n8 | - - | . | . | . |\n")
    g = [g for g in new.parts["guitar"].diffs["X"] if g.tick == 6 * BAR][0]
    assert g.dur == BAR + 480          # through the end of the last "-" slot
    # editing only bar 5: cut the sustain coming from bar 4
    new, _ = apply_tab(ch, "@part guitar X\n5 | . | . | Y | . |\n")
    o = [g for g in new.parts["guitar"].diffs["X"] if g.tick == 3 * BAR + 1440][0]
    assert o.dur == 480                # cut at the bar line
    # extend it instead
    new, _ = apply_tab(ch, "@part guitar X\n5 | - | - | - | . |\n")
    o = [g for g in new.parts["guitar"].diffs["X"] if g.tick == 3 * BAR + 1440][0]
    assert o.dur == 4 * BAR + 1440 - (3 * BAR + 1440)
    assert all(g.tick != 4 * BAR + 960 for g in new.parts["guitar"].diffs["X"])


@pytest.mark.parametrize("text", [
    "@part guitar X\n6 | G | . | . |\n",                       # 3 beats in 4/4
    "@part guitar X\n6 | G . . . . | . | . | . |\n",           # 5 tokens
    "@part guitar X\n6 | Q | . | . | . |\n",                   # bad lane
    "@part guitar X\n6 | GG | . | . | . |\n",                  # duplicate lane
    "@part guitar E\n6 | GR | . | . | . |\n",                  # chord on Easy
    "@part guitar M\n6 | G^ | . | . | . |\n",                  # forced HOPO on Medium
    "@part guitar H\n6 | GO | . | . | . |\n",                  # GO on Hard
    "@part guitar X\n6 | GYO | . | . | . |\n",                 # 3-note with G and O
    "@part guitar X\n6 | G . - . | . | . | . |\n",             # dangling sustain
    "@part guitar X\n99 | G | . | . | . |\n",                  # bar outside song
    "@part guitar X\n6 | G | . | . | . |\n6 | G | . | . | . |\n",   # repeated bar
    "@part drums X\n6 | K - | . | . | . |\n",                  # sustain on drums
    "@part drums E\n6 | KR | . | . | . |\n",                   # kick + pad on Easy
    "@part drums M\n6 | KRY | . | . | . |\n",                  # 3 limbs on Medium
    "@part drums X\n6 | RYB | . | . | . |\n",                  # 3 pads
    "@part drums X\n6 | Yy | . | . | . |\n",                   # cymbal + tom on one pad
    "@part bass X\n6 | G | . | . | . |\n",                     # no such part
    "6 | G | . | . | . |\n",                                   # no @part
])
def test_rejects_malformed(text):
    ch = make_chart()
    before = ch.to_json()
    with pytest.raises(TabError):
        apply_tab(ch, text)
    assert ch.to_json() == before


def test_whole_file_rejected_on_one_error():
    ch = make_chart()
    with pytest.raises(TabError):
        apply_tab(ch, "@part guitar X\n6 | G | . | . | . |\n7 | G | . | . |\n")


def test_drums_edit():
    ch = make_chart()
    new, _ = apply_tab(ch, "@part drums X\n6 | KY Y | RY Y | Kg Y | Rb . |\n")
    x = [g for g in new.parts["drums"].diffs["X"] if 5 * BAR <= g.tick < 6 * BAR]
    assert [g.lanes for g in x] == ["KY", "Y", "RY", "Y", "Kg", "Y", "Rb"]


def test_vocals_list_form():
    ch = make_chart()
    txt = show(ch, "vocals", lyrics=True)
    assert '@phrase 3.1 - 3.4.75' in txt
    assert '3 | 1.00 0.50 C4 "La" | 2.00 0.50 D4 "la-" | 3.00 0.42 - "ta#" |' in txt
    masked = show(ch, "vocals")
    assert '"La"' not in masked and '"~"' in masked
    new, _ = apply_tab(ch, '@part vocals\n@phrase 3.1 - 3.4\n'
                           '3 | 1.00 0.50 E4 "~" | 2.00 0.50 D4 "~" | 3.50 0.25 G4 "new" |\n')
    v = new.parts["vocals"]
    assert [n.pitch for n in v.notes] == [64, 62, 67]
    assert v.notes[0].lyric == "La"                   # masked lyric kept
    assert v.notes[2].tick == 2 * BAR + 1200 and v.notes[2].dur == 120
    assert v.phrases == [Span(2 * BAR, 1440)]
    with pytest.raises(TabError):                     # masked lyric on a brand-new note
        apply_tab(ch, '@part vocals\n3 | 1.25 0.50 E4 "~" |\n')
    with pytest.raises(TabError):                     # pitch out of range
        apply_tab(ch, '@part vocals\n3 | 1.00 0.50 C7 "La" |\n')


def test_cli_show_apply(tmp_path, capsys):
    from rb3f.cli import main

    slug = "_pytest_" + uuid.uuid4().hex[:8]
    sd = config.song_dir(slug)
    try:
        make_chart().save(sd / "chart" / "chart.json")
        assert main(["tab", "show", slug, "--part", "guitar", "--diff", "X", "--bars", "3-4"]) == 0
        out = capsys.readouterr().out
        assert "3 | G GY^ | R | - | B! |" in out
        f = tmp_path / "e.rbtab"
        f.write_text("@part guitar X\n4 | Y | . | . | . |\n", encoding="utf-8")
        assert main(["tab", "apply", slug, str(f)]) == 0
        assert list((sd / "chart" / "history").glob("chart_*.json"))
        ch = Chart.load(sd / "chart" / "chart.json")
        assert FiveGem(3 * BAR, 0, "Y") in ch.parts["guitar"].diffs["X"]
        f.write_text("@part guitar X\n4 | Y | . | . |\n", encoding="utf-8")
        assert main(["tab", "apply", slug, str(f)]) == 1
        # vocals: lyrics never on stdout
        assert main(["tab", "show", slug, "--part", "vocals"]) == 0
        assert '"La"' not in capsys.readouterr().out
        assert main(["tab", "show", slug, "--part", "vocals", "--lyrics"]) == 2
    finally:
        shutil.rmtree(sd, ignore_errors=True)


def test_analysis_overlay(tmp_path):
    import json

    from rb3f.tab import load_analysis

    ad = tmp_path / "analysis"
    ad.mkdir()
    (ad / "notes_guitar.json").write_text(json.dumps({
        "stem": "guitar", "polyphony_hint": "mono",
        "onsets": [{"t": 4.0, "strength": 0.95}, {"t": 4.25, "strength": 0.3}],
        "notes": [{"t": 4.0, "dur": 0.2, "pitch": 61, "vel": 0.9}, {"t": 4.25, "dur": 0.2, "pitch": 64, "vel": 0.5}]}))
    (ad / "chords.json").write_text(json.dumps({"key": "C major", "chords": [{"t0": 0, "t1": 5, "label": "F"},
                                                                             {"t0": 5, "t1": 9, "label": "C"}]}))
    an = load_analysis(tmp_path, "guitar")
    txt = show(make_chart(), "guitar", "X", "3", analysis=an)
    assert "#  on : 9 3 | . | . | ." in txt
    assert "#  pc : C e | . | . | ." in txt
    assert "chords: F . | C ." in txt
    # overlay comments are ignored on apply
    new, _ = apply_tab(make_chart(), txt)
    assert same(new, make_chart())
