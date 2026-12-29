import glob
import os

import pytest

from rb3f import midi_io
from rb3f.midi_io import _Track, check_written, parse_smf, read_midi, write_midi
from rb3f.model import Chart, DrumGem, DrumPart, Events, FiveGem, FivePart, Span, VocalNote, VocalPart
from rb3f.timing import TempoMap

BAR = 1920


def synth_chart(end=None):
    # 4/4 @120 for 4 bars, a 3/4 bar (bar 5) @100, then 4/4
    ch = Chart(tempo_map=[[0, 120.0], [4 * BAR, 100.0]],
               time_signatures=[[0, 4, 4], [4 * BAR, 3, 4], [4 * BAR + 1440, 4, 4]])
    ch.events = Events(music_start=2 * BAR, music_end=8 * BAR, end=end if end is not None else 10 * BAR + 1440)
    ch.sections = [[2 * BAR, "prc_intro"], [4 * BAR, "prc_verse_1"]]
    g = FivePart()
    for d in "XHME":
        g.diffs[d] = [FiveGem(2 * BAR, 0, "G"), FiveGem(2 * BAR + 60, 0, "G"),       # back-to-back same pitch
                      FiveGem(2 * BAR + 480, 720, "R" if d in "ME" else "RY", "h" if d in "XH" else ""),
                      FiveGem(3 * BAR, 0, "B", "s" if d == "X" else "")]
    g.overdrive = [Span(2 * BAR, BAR)]
    g.solos = [Span(3 * BAR, BAR)]
    ch.parts["guitar"] = g
    dr = DrumPart()
    for d in "XHME":
        dr.diffs[d] = [DrumGem(2 * BAR, "KG"), DrumGem(2 * BAR + 480, "Ry"), DrumGem(2 * BAR + 960, "Y")]
    dr.fills = [Span(3 * BAR, BAR)]
    ch.parts["drums"] = dr
    v = VocalPart(phrases=[Span(2 * BAR, BAR)], notes=[VocalNote(2 * BAR, 240, 60, "Hel-", ""),
                                                       VocalNote(2 * BAR + 480, 240, 62, "lo", ""),
                                                       VocalNote(2 * BAR + 960, 200, None, "hey", "#")],
                  overdrive=[Span(2 * BAR, BAR)], percussion=[3 * BAR])
    ch.parts["vocals"] = v
    ch.parts["harm2"] = VocalPart(notes=[VocalNote(2 * BAR, 240, 64, "Hel-", ""),
                                         VocalNote(3 * BAR + 100, 240, 65, "oh", "")])
    return ch


@pytest.fixture
def written(tmp_path):
    ch = synth_chart()
    p = tmp_path / "t.mid"
    write_midi(ch, p)
    return ch, p


def tracks(p):
    _f, tpq, raw = parse_smf(p)
    return tpq, raw, [_Track(t) for t in raw]


def test_structure_invariants(written):
    ch, p = written
    assert check_written(p) == []
    tpq, raw, trs = tracks(p)
    assert tpq == 480
    names = [t.name for t in trs]
    assert names[0] == "notes"
    for n in ("PART DRUMS", "PART GUITAR", "PART VOCALS", "HARM1", "HARM2", "EVENTS", "BEAT"):
        assert n in names
    assert not trs[0].notes and not trs[0].texts
    assert len(trs[0].tempos) == 2 and len(trs[0].sigs) == 3


def test_beat_track(written):
    ch, p = written
    _tpq, _raw, trs = tracks(p)
    beat = next(t for t in trs if t.name == "BEAT")
    ons = sorted((s, n) for s, _e, n, _v in beat.notes)
    tm = TempoMap.from_chart(ch)
    end = ch.events.end
    assert ons[-1][0] == end - 480
    downs = {t for t, d in tm.beats(end) if d}
    for t, n in ons:
        assert n == (12 if t in downs else 13)
    # 3/4 bar: one 12 and two 13s
    bar5 = [n for t, n in ons if 4 * BAR <= t < 4 * BAR + 1440]
    assert bar5 == [12, 13, 13]
    assert all(e - s <= 120 for s, e, _n, _v in beat.notes)


def test_end_is_last_event_and_off_grid_end(tmp_path):
    ch = synth_chart(end=10 * BAR + 1440 + 479)     # one tick before a beat (common in Harmonix files)
    p = tmp_path / "e.mid"
    write_midi(ch, p)
    assert check_written(p) == []
    _tpq, raw, trs = tracks(p)
    end = ch.events.end
    for ev in raw:
        assert max(t for t, *_ in ev) <= end
    events = next(t for t in trs if t.name == "EVENTS")
    assert events.texts[-1][2] == "[end]"
    assert [x[2] for x in events.texts][:1] == ["[music_start]"]
    beat = next(t for t in trs if t.name == "BEAT")
    assert max(s for s, *_ in beat.notes) == end - 480


def test_note_numbers_lengths_and_order(written):
    _ch, p = written
    _tpq, raw, trs = tracks(p)
    gi = next(i for i, t in enumerate(trs) if t.name == "PART GUITAR")
    gt = trs[gi]
    starts = {(s, n): e - s for s, e, n, _v in gt.notes}
    assert starts[(2 * BAR, 96)] == 60          # dur 0 -> 1/32
    assert starts[(2 * BAR, 84)] == 60 and starts[(2 * BAR, 72)] == 60 and starts[(2 * BAR, 60)] == 60
    assert starts[(2 * BAR + 480, 97)] == 720 and starts[(2 * BAR + 480, 98)] == 720
    assert (2 * BAR + 480, 101) in starts and (2 * BAR + 480, 89) in starts      # forced HOPO X/H
    assert (2 * BAR + 480, 77) not in starts
    assert (3 * BAR, 102) in starts                                              # forced strum X
    assert starts[(2 * BAR, 116)] == BAR and starts[(3 * BAR, 103)] == BAR
    # note-off of the first G precedes the note-on of the second G at the same tick
    seq = [(t, k, a) for t, k, a, _b in raw[gi] if k in ("on", "off") and a == 96]
    i_off = seq.index((2 * BAR + 60, "off", 96))
    i_on = seq.index((2 * BAR + 60, "on", 96))
    assert i_off < i_on


def test_drums_mix_toms_fills(written):
    _ch, p = written
    _tpq, _raw, trs = tracks(p)
    d = next(t for t in trs if t.name == "PART DRUMS")
    texts = [x[2] for x in d.texts]
    assert texts[:4] == ["[mix 0 drums0]", "[mix 1 drums0]", "[mix 2 drums0]", "[mix 3 drums0]"]
    notes = {(s, n) for s, _e, n, _v in d.notes}
    assert (2 * BAR + 480, 110) in notes and (2 * BAR + 960, 110) not in notes
    assert all((3 * BAR, n) in notes for n in (120, 121, 122, 123, 124))


def test_vocals_lyrics_and_harm1(written):
    ch, p = written
    _tpq, _raw, trs = tracks(p)
    v = next(t for t in trs if t.name == "PART VOCALS")
    ons = {s for s, _e, n, _v in v.notes if 36 <= n <= 84}
    lyr = [(t, s) for t, ty, s in v.texts if ty == "lyrics"]
    assert {t for t, _ in lyr} == ons
    assert dict(lyr)[2 * BAR + 960].endswith("#")
    h1 = next(t for t in trs if t.name == "HARM1")
    assert sorted((s, n) for s, _e, n, _v in h1.notes if 36 <= n <= 84) == \
        sorted((s, n) for s, _e, n, _v in v.notes if 36 <= n <= 84)
    # HARM1 phrases must cover the HARM2 note outside the lead phrase
    phr = [(s, e) for s, e, n, _v in h1.notes if n == 105]
    assert any(s <= 3 * BAR + 100 and 3 * BAR + 340 <= e for s, e in phr)
    assert any(n == 116 for _s, _e, n, _v in h1.notes)


def test_read_back_equals(written):
    ch, p = written
    back = read_midi(p)
    # an unpitched (None) note is written with its neighbour's pitch for display
    v = ch.parts["vocals"]
    v.notes = [n._replace(pitch=62) if n.pitch is None else n for n in v.notes]
    assert midi_io.compare(ch, back) == []


CORPUS = sorted(glob.glob("R:/corpus/mid/*.mid"))


@pytest.mark.skipif(not CORPUS, reason="corpus not present")
def test_corpus_sample_roundtrip(tmp_path):
    # quick sample; the full sweep is test_corpus_roundtrip.py / scripts/midi_roundtrip.py
    for f in CORPUS[::30]:
        _a, _b, diffs = midi_io.roundtrip(f, tmp_path / "rt.mid")
        assert diffs == [], os.path.basename(f)
        assert check_written(tmp_path / "rt.mid") == []
