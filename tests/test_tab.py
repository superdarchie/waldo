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
    # beats use the coarsest grid that is exact for the gems and their sustain ends; the R
    # sustain (600 ticks) ends on the second 16th of beat 3; the O sustain (900) ends off the
    # 16th grid, so it carries its exact length
    assert lines[1] == "3 | G GY^ | R | - . . . | B! |"
    assert lines[2] == "4 | . | . | . | O=900 |"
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
    ch.parts["guitar"].diffs["X"].append(FiveGem(6 * BAR + 37, 0, "B"))     # off any grid
    ch.parts["guitar"].diffs["X"].append(FiveGem(6 * BAR + 45, 333, "G"))   # 8 ticks later
    ch.parts["guitar"].diffs["X"].append(FiveGem(6 * BAR + 1000, 500, "R", "s"))
    ch.sort()
    for bars in ("7", "6-8", None):
        txt = show(ch, "guitar", "X", bars)
        assert "@+" in txt or "@-" in txt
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
    "@part guitar E\n6 | G^ | . | . | . |\n",                  # forced HOPO on Easy
    "@part guitar X\n6 | G=600 | R | . | . |\n",               # explicit sustain overlaps R
    "@part guitar X\n6 | G=200 - | . | . | . |\n",             # '-' run disagrees with =N
    "@part guitar X\n6 | G@+500 | . | . | . |\n",              # offset moves the gem out of its beat
    "@part guitar X\n6 | G@-1 | . | . | . |\n",                # ... and out of the bar
    "@part drums X\n6 | K=240 | . | . | . |\n",                # sustain on drums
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
        assert "3 | G GY^ | R | - . . . | B! |" in out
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
    assert "#  on : 9 3 | . | . . . . | ." in txt
    assert "#  pc : C e | . | . . . . | ." in txt
    assert "chords: F . | C ." in txt
    # overlay comments are ignored on apply
    new, _ = apply_tab(make_chart(), txt)
    assert same(new, make_chart())


# ---------------------------------------------------------------------------- hidden sustains (fault 1)
def _one(gems, part="guitar", diff="X"):
    ch = make_chart()
    ch.parts[part].diffs[diff] = [g for g in ch.parts[part].diffs[diff] if not 5 * BAR <= g.tick < 6 * BAR] + gems
    ch.sort()
    return ch


def _bar6(ch, part="guitar", diff="X"):
    return [ln for ln in show(ch, part, diff, "6").splitlines() if ln.startswith("6 |")][0]


def test_sustain_ending_on_next_slot_is_visible():
    # 480-tick sustain ending exactly on beat 2, next gem on beat 3: used to render "G | . | R"
    ch = _one([FiveGem(5 * BAR, 480, "G"), FiveGem(5 * BAR + 960, 0, "R")])
    assert _bar6(ch) == "6 | G - | . | R | . |"
    new, _ = apply_tab(ch, show(ch, "guitar", "X", "6"))
    assert same(new, ch)


def test_short_sustain_gets_exact_length():
    # shorter than any slot and off the 16th grid: shown with its exact length
    ch = _one([FiveGem(5 * BAR, 200, "G"), FiveGem(5 * BAR + 960, 0, "R")])
    assert _bar6(ch) == "6 | G=200 | . | R | . |"
    new, summ = apply_tab(ch, show(ch, "guitar", "X", "6"))
    assert same(new, ch) and not summ.get("warnings")
    ch = _one([FiveGem(5 * BAR, 100, "G"), FiveGem(5 * BAR + 960, 0, "R")])
    assert _bar6(ch) == "6 | G=100 | . | R | . |"
    new, summ = apply_tab(ch, show(ch, "guitar", "X", "6"))
    assert same(new, ch)
    assert any("shorter than a 1/16" in w for w in summ["warnings"])


def test_gap_rule_sustain_drawn_up_to_next_gem():
    ch = _one([FiveGem(5 * BAR, 360, "G"), FiveGem(5 * BAR + 480, 0, "R")])
    assert _bar6(ch) == "6 | G - | R | . | . |"
    new, _ = apply_tab(ch, show(ch, "guitar", "X", "6"))
    assert same(new, ch)


def test_plain_token_removes_sustain():
    ch = _one([FiveGem(5 * BAR, 480, "G"), FiveGem(5 * BAR + 960, 0, "R")])
    new, summ = apply_tab(ch, "@part guitar X\n6 | G | . | R | . |\n")
    g = [x for x in new.parts["guitar"].diffs["X"] if x.tick == 5 * BAR][0]
    assert g.dur == 0
    assert summ["guitar X"]["new_or_changed"] == 1 and summ["guitar X"]["kept"] == 1


def test_apply_is_determined_by_text():
    # the same text gives the same gems whatever the chart held before
    txt = "@part guitar X\n6 | G - | . | R=600 | - . . . |\n"
    a, _ = apply_tab(_one([FiveGem(5 * BAR, 0, "G")]), txt)
    b, _ = apply_tab(_one([FiveGem(5 * BAR, 333, "G"), FiveGem(5 * BAR + 960, 900, "R", "h")]), txt)
    bar = lambda c: [g for g in c.parts["guitar"].diffs["X"] if 5 * BAR <= g.tick < 6 * BAR]  # noqa: E731
    assert bar(a) == bar(b) == [FiveGem(5 * BAR, 480, "G"), FiveGem(5 * BAR + 960, 600, "R")]


def test_overlapping_baseline_sustain_is_shown_and_refused():
    ch = _one([FiveGem(5 * BAR, 960, "G"), FiveGem(5 * BAR + 480, 0, "R")])
    assert _bar6(ch).startswith("6 | G=960 | R |")
    with pytest.raises(TabError) as e:
        apply_tab(ch, show(ch, "guitar", "X", "6"))
    assert "overlaps" in str(e.value)
    new, _ = apply_tab(ch, "@part guitar X\n6 | G - | R | . | . |\n")    # the fix: a run to R
    assert [g.dur for g in new.parts["guitar"].diffs["X"] if g.tick == 5 * BAR] == [360]


def test_sustain_into_bar_outside_file():
    # bar 4's O sustains into bar 5; applying bar 4 alone keeps the length it says (=900)
    ch = make_chart()
    txt = show(ch, "guitar", "X", "4")
    assert "O=900" in txt
    new, _ = apply_tab(ch, txt)
    assert same(new, ch)
    # a plain O cuts it
    new, _ = apply_tab(ch, "@part guitar X\n4 | . | . | . | O |\n")
    assert [g.dur for g in new.parts["guitar"].diffs["X"] if g.tick == 3 * BAR + 1440] == [0]


def test_explicit_length_must_agree_with_run():
    ch = make_chart()
    new, _ = apply_tab(ch, "@part guitar X\n6 | G=600 - | - . . . | . | . |\n")
    assert [g.dur for g in new.parts["guitar"].diffs["X"] if g.tick == 5 * BAR] == [600]
    with pytest.raises(TabError):
        apply_tab(ch, "@part guitar X\n6 | G=600 - | - - . . | . | . |\n")


def test_old_format_files_still_apply():
    # files written by the previous tool (no =N / @ suffixes) keep their meaning for '-' runs
    ch = make_chart()
    new, _ = apply_tab(ch, "@part guitar X\n6 | G - | R . | Y - - - | - . . . |\n")
    x = {g.tick - 5 * BAR: g.dur for g in new.parts["guitar"].diffs["X"] if 5 * BAR <= g.tick < 6 * BAR}
    assert x == {0: 360, 480: 0, 960: 600}


# ---------------------------------------------------------------------------- strum flags (fault 2)
def test_forced_strum_on_medium_easy():
    ch = make_chart()
    ch.parts["guitar"].diffs["M"] = [FiveGem(2 * BAR, 0, "G", "s"), FiveGem(2 * BAR + 480, 0, "R", "s")]
    txt = show(ch, "guitar", "M", "3")
    assert "3 | G! | R! | . | . |" in txt                 # the reducer's strum flags are shown
    new, _ = apply_tab(ch, txt)
    assert same(new, ch)
    new, _ = apply_tab(ch, "@part guitar E\n6 | G! | . | R! | . |\n")
    assert all(g.flags == "s" for g in new.parts["guitar"].diffs["E"] if g.tick >= 5 * BAR)
    with pytest.raises(TabError):
        apply_tab(ch, "@part guitar M\n6 | G^ | . | . | . |\n")
    # a plain 16th-note colour change on Medium would auto-HOPO: warned, not silently kept
    _new, summ = apply_tab(ch, "@part guitar M\n6 | G R . . | . | . | . |\n")
    assert any("auto-HOPO" in w for w in summ["warnings"])
    _new, summ = apply_tab(ch, "@part guitar M\n6 | G! R! . . | . | . | . |\n")
    assert not summ.get("warnings")


def test_flags_reach_the_midi_writer(tmp_path):
    from rb3f import midi_io

    ch = make_chart()
    new, _ = apply_tab(ch, "@part guitar M\n6 | G! | . | R! | . |\n")
    out = tmp_path / "n.mid"
    midi_io.write_midi(new, out)
    back = midi_io.read_midi(out)
    assert [g.flags for g in back.parts["guitar"].diffs["M"] if g.tick >= 5 * BAR] == ["s", "s"]


# ---------------------------------------------------------------------------- provenance (fault 5)
def test_tab_apply_records_provenance():
    from rb3f import provenance

    ch = make_chart()
    new, _ = apply_tab(ch, show(ch, "guitar", "H"))           # no change: nothing recorded
    assert provenance.get(new, "guitar", "H") is None
    new, _ = apply_tab(ch, "@part guitar H\n6 | G | . | . | . |\n")
    assert provenance.get(new, "guitar", "H")["by"] == "tab"
    assert provenance.status(new, "guitar", "H") == "tab"
    new.parts["guitar"].diffs["H"].append(FiveGem(8 * BAR, 0, "Y"))   # edited later by a script
    assert provenance.status(new, "guitar", "H") == "edited"


# ---------------------------------------------------------------------------- round-trip property
def _assert_round_trip(ch: Chart, ranges: int = 12, seed: int = 0):
    import random

    from rb3f.model import DrumPart, FivePart
    from rb3f.tab import n_bars

    tm = ch.tempo()
    total = n_bars(ch, tm)
    rnd = random.Random(seed)
    refused = []
    for part, p in ch.parts.items():
        diffs = ("X",) if not isinstance(p, (FivePart, DrumPart)) else ("X", "H", "M", "E")
        for d in diffs:
            specs = [None] + [f"{a}-{min(total, a + rnd.randint(0, 5))}" for a in
                              (rnd.randint(1, total) for _ in range(ranges))]
            for spec in specs:
                txt = show(ch, part, d, spec)
                try:
                    new, _ = apply_tab(ch, txt)
                except TabError as e:
                    # only an existing sustain that runs into the next gem may be refused
                    assert all("overlaps the next gem" in x for x in e.errors), e.errors[:3]
                    refused.append((part, d, spec))
                    continue
                assert new.parts[part].to_json() == p.to_json(), (part, d, spec)
    return refused


REAL_SONGS = [s for s in ("uprising", "where_you_are", "evil_woman", "time", "smells_like_teen_spirit",
                          "you_get_what_you_give") if (config.ROOT / "songs" / s / "chart" / "chart.json").exists()]


@pytest.mark.real_data   # reads the factory's real files (read-only)
@pytest.mark.skipif(not REAL_SONGS, reason="no real song chart on this machine")
def test_round_trip_property_real_chart_copy(tmp_path):
    src = config.ROOT / "songs" / REAL_SONGS[0] / "chart" / "chart.json"
    dst = tmp_path / "chart.json"
    dst.write_bytes(src.read_bytes())                        # read-only use of the real song
    ch = Chart.load(dst)
    assert _assert_round_trip(ch, ranges=6) == []


CORPUS = __import__("glob").glob("R:/corpus/mid/*.mid")


@pytest.mark.skipif(not CORPUS, reason="corpus not present")
def test_round_trip_property_corpus_sample():
    from rb3f import midi_io

    for path in sorted(CORPUS)[::37][:5]:                     # Harmonix and custom charts, off-grid gems
        _assert_round_trip(midi_io.read_midi(path), ranges=2)
