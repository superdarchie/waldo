"""D vs E. All timings come from generated activity patterns, not authored songs."""
from copy import deepcopy
import json

import numpy as np
import pytest

from rb3f import midi_io
from rb3f.model import Chart, part_from_json
from rb3f.timing import TempoMap
from rb3f.vocals import notes, pipeline, playtest, tochart, words

TM = TempoMap([(0, 120.)])


def voice(*regions):
    # Each segment is (start, end, dBFS, MIDI). A pitch can still be tracked in bleed.
    db = np.full(1600, -100.)
    midi = np.full(len(db), np.nan)
    for a, b, level, p in regions:
        sl = slice(round(a * 100), round(b * 100))
        db[sl], midi[sl] = level, p
    return dict(db=db, midi=midi, midi_s=midi.copy(), ref_db=-12.,
                f0=np.nan_to_num(440 * 2**((midi-69)/12)))


def word(a, b, token="la", **kw):
    return dict(text=token, t0=a, t1=b, ctc_t0=a, ctc_t1=b, route="lyrics", line=0, **kw)


def source(ws, lead, back=None, replies=(), lines=(), spans=(), intro=False):
    # The existing D extension, timing, trimming, serialization, annotation and MIDI path.
    return phrase_source([ws], lead, back, replies, lines, spans, intro)


def phrase_source(groups, lead, back=None, replies=(), lines=(), spans=(), intro=False):
    ws = [w for group in groups for w in group]
    words.extend_through_voicing(ws, lead)
    playtest.pickups(ws, lead, spans, back)
    for w in ws:
        sy = dict(t0=w["t0"], t1=w["t1"], text=w["text"], join="")
        notes.analyse_syllable(sy, lead)
        w["syllables"] = [sy]
    phr = [dict(words=g, t0=g[0]["t0"], t1=g[-1]["t1"]) for g in groups]
    notes.trim_to_voicing(phr, lead)
    out = pipeline._serialise(phr, {"syl": 0, "mel": 0})
    vj = {"lead": {"phrases": out}, "backing": {"notes": [], "words": list(replies),
                                                 "response_spans": list(spans)}, "summary": {"octaves": "range"}}
    playtest.annotate(vj, lines, back, intro=intro, lead_track=lead)
    return vj


def render(vj, lead, back, candidate):
    if candidate:
        from rb3f.vocals import handoffs
        vj = deepcopy(vj)
        handoffs.refine(vj, lead, back)
    parts, info = tochart.parts_from_vocals(vj, TM)
    assert not info["phrase_invariant_unresolved"]
    return {k: p["notes"] for k, p in parts.items() if p}, parts


def roundtrip(parts, path):
    chart = Chart.empty(TM)
    chart.events.end = TM.sec_to_tick(65.)
    chart.events.music_end = chart.events.end - 1920
    chart.parts = {k: part_from_json(p) for k, p in parts.items() if p}
    midi_io.write_midi(chart, path)
    restored = midi_io.read_midi(path)
    for k, p in chart.parts.items():
        read = restored.parts.get(k, restored.parts["vocals"] if k == "harm1" else None)
        assert read and len(read.notes) == len(p.notes)
        assert all(b.tick >= a.tick + a.dur for a, b in zip(read.notes, read.notes[1:]))
        for n in read.notes:
            assert any(s.tick <= n.tick and s.tick+s.dur >= n.tick+n.dur for s in restored.parts["vocals"].phrases)
    return restored


def timing_cases():
    # Pulses separated by low-level voiced bleed rather than clean digital silence.
    # The places where energy rises and falls are the independent timing targets.
    for level in (-32., -36., -39.):
        for offset in (-.13, -.09, .08, .12):
            onsets = (4., 4.58, 5.21)
            lead = voice((3.75, 5.85, level, 57), *((a, a+.34, -12., 57) for a in onsets))
            vj = source([word(a+offset, a+.25) for a in onsets], lead)
            yield vj, lead, onsets


def releases(inner=True):
    for offset in (.1, .23, .32):
        for level in (-28., -33., -37.):
            lead = voice((4., 4.55, -12., 57), (4.55, 5.25, level, 60), (5.42, 5.9, -12., 57))
            back = voice((4.55, 5.25, -11., 60))
            ws = [word(4., 4.55+offset)]
            if inner:
                ws.append(word(5.42, 5.8))
            vj = source(ws, lead, back, spans=[[4.50, 5.35, 1, False]])
            yield vj, lead, back, 4.55


def reply_cases():
    for start in (4., 4.2, 4.55, 5.8):
        # The entrance is more than a bar from the lead for three of these answers.
        lead = voice((7., 7.48, -12., 57))
        back = voice((start, start+.27, -13., 61), (start+.32, start+.61, -12., 62))
        replies = [dict(t0=a, t1=a+.26, part=0, syllables=[dict(text=s, t0=a, t1=a+.26)])
                   for a, s in ((start, "ta"), (start+.32, "da"))]
        yield source([word(7., 7.42)], lead, back, replies), lead, back


def turns():
    for label in ("one", "two", "three"):
        # A short direct answer inside a block has inherited the caller's role.
        lead = voice((4., 4.38, -12., 57), (4.6, 4.9, -12., 61), (5., 5.3, -12., 61))
        lines = [dict(section_singers=[s]) for s in ("one", "two", "three")]
        ws = [word(4., 4.3), word(4.6, 4.85, "ta", answer=True), word(5., 5.24, "da", answer=True)]
        for w in ws:
            w["line"] = ("one", "two", "three").index(label)
        vj = source(ws, lead, lines=lines)
        # These flags normally pass through the private cue reader.
        assert vj["lead"]["phrases"][0]["words"][1]["answer"]
        yield vj, lead


def score(candidate=False):
    errors, over, replies, turns_ok = [], [], [], []
    for vj, lead, onsets in timing_cases():
        chart, _ = render(vj, lead, None, candidate)
        errors.extend(abs(TM.tick_to_sec(n[0]) - onset) for n, onset in
                      zip(chart["vocals"], onsets, strict=True))
    for vj, lead, back, end in releases():
        chart, _ = render(vj, lead, back, candidate)
        assert sum("+" not in n[4] for n in chart["vocals"]) == 2
        over.append(sum(max(0., TM.tick_to_sec(n[0]+n[1]) - max(end, TM.tick_to_sec(n[0])))
                        for n in chart["vocals"][:-1]))
    for vj, lead, back in reply_cases():
        chart, _ = render(vj, lead, back, candidate)
        replies.append(any([n[3].lower() for n in ns] == ["ta", "da"]
                           for k, ns in chart.items() if k.startswith("harm")))
    for vj, lead in turns():
        chart, _ = render(vj, lead, None, candidate)
        turns_ok.append(any([n[3].lower() for n in ns] == ["ta", "da"]
                            for k, ns in chart.items() if k.startswith("harm")))
    return dict(attacks=len(errors), median_ms=round(float(np.median(errors))*1000, 1),
                within_50_ms=sum(e <= .05 for e in errors), releases=len(over),
                overhang_s=round(sum(over), 3), complete_answers=sum(replies), answer_total=len(replies),
                separate_turns=sum(turns_ok), turn_total=len(turns_ok))


def test_measured_change_with_unchanged_inputs():
    d, e = score(), score(True)
    assert d["within_50_ms"] < e["within_50_ms"] == e["attacks"]
    assert e["median_ms"] < 20 < d["median_ms"]
    assert e["overhang_s"] < .2 * d["overhang_s"]
    assert d["complete_answers"] < e["complete_answers"] == e["answer_total"]
    assert d["separate_turns"] < e["separate_turns"] == e["turn_total"]


def test_replies_survive_midi_on_one_lane_and_solo_rests(tmp_path):
    from rb3f.vocals.handoffs import response_counts
    for vj, lead, back in reply_cases():
        _, parts = render(vj, lead, back, True)
        restored = roundtrip(parts, tmp_path / "answer.mid")
        assert response_counts(restored, vj) == (1, 1)
        assert len(restored.parts["vocals"].notes) == 1
        assert TM.tick_to_sec(restored.parts["vocals"].notes[0].tick) >= 6.95
    for vj, lead in turns():
        _, parts = render(vj, lead, None, True)
        restored = roundtrip(parts, tmp_path / "turns.mid")
        assert len(restored.parts["vocals"].notes) == 3
        assert sorted(len(restored.parts[k].notes) for k in ("harm1", "harm2")) == [1, 2]


def test_no_earlier_cut_of_correctly_released_phrase_end(tmp_path):
    for vj, lead, back, end in releases(inner=False):
        d, _ = render(vj, lead, back, False)
        e, parts = render(vj, lead, back, True)
        assert e == d
        roundtrip(parts, tmp_path / "final.mid")


def test_harmony_caller_on_second_lane_gets_an_answer_from_another_player(tmp_path):
    lead = voice((4., 4.3, -12., 57))
    back = voice((4.6, 4.92, -13., 62))
    replies = [dict(t0=4.6, t1=4.92, part=0, syllables=[dict(text="da", t0=4.6, t1=4.92)])]
    vj = source([word(4., 4.3)], lead, back, replies)
    vj["lead"]["phrases"][0]["words"][0]["lane"] = 1
    d, _ = render(vj, lead, back, False)
    assert "harm2" not in d
    _, parts = render(vj, lead, back, True)
    result = roundtrip(parts, tmp_path / "reply.mid")
    assert len(result.parts["vocals"].notes) == 1
    assert result.parts["harm2"].notes[0].pitch == 57
    assert result.parts["harm1"].notes[0].pitch == 62


@pytest.mark.parametrize("scenario", ["separate", "both", "names", "pitch", "unconfirmed"])
def test_whole_backing_turn_with_no_character_labels(scenario, tmp_path):
    a = (3.1, 3.5, -12., 57)
    b = [(5., 5.32, -12., 61), (5.5, 5.88, -12., 61)]
    lead = voice(a, *(b if scenario == "both" else []))
    back = voice(*[(i, j, db, 65 if scenario == "pitch" else p) for i, j, db, p in b])
    vj = phrase_source([[word(*a[:2])], [word(i, j) for i, j, *_ in b]], voice(a, *b), back)
    if scenario != "unconfirmed":
        vj["summary"]["backing_promoted_spans"] = [[4.6, 6.3]]
    if scenario == "names":
        vj["summary"]["playtest"]["roles"] = 1
    d, _ = render(vj, lead, back, False)
    e, parts = render(vj, lead, back, True)
    assert d["vocals"] == e["vocals"] and "harm2" not in d
    restored = roundtrip(parts, tmp_path / "alternate.mid")
    assert ("harm2" in restored.parts) == (scenario == "separate")
    if scenario == "separate":
        assert len(restored.parts["harm2"].notes) == 2


@pytest.mark.parametrize("level", [-12, -16, -22])
def test_continuous_pitch_and_breath_dips_are_protected(level):
    lead = voice((3., 4., -12., 57), (4., 4.1, -38., 57), (4.1, 5., level, 57))
    back = voice((4., 5., -10., 60))
    vj = source([word(3., 5.)], lead, back, spans=[[3.95, 5.1, 2, True]])
    original = render(vj, lead, back, False)[0]
    assert render(vj, lead, back, True)[0] == original
    assert 4.97 <= TM.tick_to_sec(sum(original["vocals"][0][:2])) <= 5.05


@pytest.mark.parametrize("kind", ["bleed", "fade", "breath", "recovery", "soft"])
def test_last_vowel_can_stop_even_if_spill_has_pitch(kind, tmp_path):
    lead = voice((3., 3.45, -12., 57), (3.45, 4.7, -35., 57))
    if kind == "fade":
        lead["db"][345:470] = np.linspace(-12., -35., 125)
    elif kind in ("breath", "recovery"):
        lead["db"][355 if kind == "breath" else 385:470] = -12.
    elif kind == "soft":
        lead["db"][345:470] = -24.
    vj = source([word(3., 3.4)], lead)
    d, _ = render(vj, lead, None, False)
    e, parts = render(vj, lead, None, True)
    restored = roundtrip(parts, tmp_path / "end.mid")
    n = restored.parts["vocals"].notes[0]
    if kind == "bleed":
        assert TM.tick_to_sec(sum(d["vocals"][0][:2])) > 4.5
        assert 3.45 <= TM.tick_to_sec(n.tick+n.dur) <= 3.49
    else:
        assert d == e


def test_replies_require_whole_words_separate_notes_and_correct_clock(tmp_path):
    from rb3f.vocals.handoffs import response_counts
    vj, lead, back = next(reply_cases())
    _, parts = render(vj, lead, back, True)
    chart = roundtrip(parts, tmp_path / "answer.mid")
    assert response_counts(chart, vj) == (1, 1)
    a, b = vj["backing"]["words"]
    a["syllables"][0]["text"] = "t"
    assert response_counts(chart, vj) == (0, 1)
    a["syllables"][0]["text"] = "ta"
    vj["backing"]["words"] = [a, a]
    assert response_counts(chart, vj) == (0, 1)
    vj["backing"]["words"] = [b]
    b["t0"] += .2
    assert response_counts(chart, vj) == (0, 1)


def test_no_timing_changes_to_speech_placeholders_and_distinct_turns():
    from rb3f.vocals.handoffs import refine
    lead = voice((3., 3.5, -12., 57), (4., 4.5, -12., 57))
    vj = source([word(3., 3.4), word(4., 4.4)], lead)
    ws = vj["lead"]["phrases"][0]["words"]
    ws[0].update(talky=True)
    ws[1].update(placeholder=True, answer=True, lane=1)
    before = deepcopy(ws)
    refine(vj, voice((3.1, 3.5, -12., 57), (4.1, 4.5, -12., 57)), None)
    assert ws == before


def test_private_cue_scores_are_for_playable_words_and_show_missing_cues(tmp_path):
    from rb3f.vocals.handoffs import cue_audit
    lead = voice((3., 3.3, -12., 57), (3.5, 3.8, -12., 57), (4., 4.4, -12., 57))
    back = voice((4.6, 4.95, -12., 62))
    cues = [dict(match="la ma", reply="da"), dict(match="ta la", share=True),
            dict(match="ma la"), dict(match="la ma", replace="ta")]
    reply = dict(t0=4.6, t1=4.9, part=0, syllables=[dict(text="da", t0=4.6, t1=4.9)])
    vj = source([word(3., 3.3, "ta", shared=True), word(3.5, 3.8, "la", shared=True),
                 word(4., 4.4, "ma")], lead, back, [reply])
    _, parts = render(vj, lead, back, True)
    restored = roundtrip(parts, tmp_path / "cues.mid")
    audit = cue_audit(restored, cues)
    assert [c["passed"] for c in audit] == [1, 1, 0, 1]
    assert all(set(c) == {"passed", "action", "found"} for c in audit)
    restored.parts["harm2"].notes.clear()
    assert [c["passed"] for c in cue_audit(restored, cues)] == [0, 0, 0, 1]


@pytest.mark.parametrize("offset,expected", [(0, 57), (12, 69), (5, 69)])
def test_octave_change_requires_two_neighbours_and_independent_pitch(offset, expected):
    from rb3f.vocals.handoffs import refine
    lead = voice((3., 3.25, -12., 57), (3.4, 3.65, -12., 69), (3.8, 4.05, -12., 57))
    vj = source([word(t, t+.24) for t in (3., 3.4, 3.8)], lead)
    second = voice((3., 3.25, -12., 57), (3.4, 3.65, -12., 57+offset), (3.8, 4.05, -12., 57))
    refine(vj, second, None)
    assert vj["lead"]["phrases"][0]["words"][1]["syllables"][0]["pitch"] == expected


@pytest.mark.parametrize("style", ["matched", "pad", "bleed", "single", "silent", "delayed", "quiet"])
def test_repeated_matched_backing_attacks_or_conservative_rest(style, tmp_path):
    onsets = [4., 4.55, 5.1]
    lead = voice(*[(a, a+.31, -12., 57) for a in onsets])
    vj = source([word(a, a+.30) for a in onsets], lead)
    segments = [(a, a+.31, -14., 61) for a in onsets]
    if style == "pad":
        segments = [(4., 5.5, -14., 61)]
    elif style == "bleed":
        segments = [(a, a+.31, -14., 57) for a in onsets]
    elif style == "single":
        segments = segments[:1]
    elif style == "silent":
        segments = []
    elif style == "delayed":
        segments = [(a+.18, a+.49, -14., 61) for a in onsets]
    elif style == "quiet":
        segments = [(a, a+.31, -42., 61) for a in onsets]
    back = voice(*segments)
    e, parts = render(vj, lead, back, True)
    d, _ = render(vj, lead, back, False)
    assert e["vocals"] == d["vocals"]
    assert ("harm2" in e) == (style == "matched")
    if style == "matched":
        restored = roundtrip(parts, tmp_path / "shared.mid")
        assert [n.pitch for n in restored.parts["harm2"].notes] == [61,61,61]


@pytest.mark.parametrize("kind", ["restored", "quiet", "absent", "spoken", "guessed", "same_voice"])
def test_retry_only_supplied_replies_with_new_pitch_evidence(kind, tmp_path):
    lead = voice((4., 4.42, -12., 57))
    back = voice((4.67, 4.97, -13., 61), (5.1, 5.44, -13., 62))
    replies = [dict(t0=t, t1=t+.28, part=0, syllables=[dict(t0=t, t1=t+.28, text=text)])
               for t, text in [(4.67, "ta"), (5.1, "da")]]
    vj = source([word(4., 4.38)], lead, back, replies)
    final = vj["backing"]["words"][-1]
    sy = final["syllables"][0]
    sy.pop("pitch")
    if kind == "absent":
        back["midi"][500:] = np.nan
    elif kind == "quiet":
        back["db"][500:] = -58.
    elif kind == "spoken":
        sy["pitch"] = None
    elif kind == "guessed":
        final.pop("part")
    elif kind == "same_voice":
        final["lead_rest"] = True
        final["t0"] = sy["t0"] = 4.0
        final["t1"] = sy["t1"] = 4.3
    d, _ = render(vj, lead, back, False)
    e, parts = render(vj, lead, back, True)
    assert d["vocals"] == e["vocals"]
    if kind == "restored":
        assert len(d["harm2"]) == 1
        result = roundtrip(parts, tmp_path / "recovered.mid")
        assert [n.pitch for n in result.parts["harm2"].notes] == [61, 62]
    else:
        assert d == e


def test_weak_consonant_attaches_to_its_own_syllable_without_extending_pitch(tmp_path):
    from rb3f.vocals.handoffs import response_counts
    lead = voice((4., 4.5, -12., 57))
    back = voice((4.64, 4.96, -15., 61))
    replies = [dict(t0=4.58, t1=4.95, part=0, syllables=[
        dict(t0=4.58, t1=4.63, text="ta-"), dict(t0=4.64, t1=4.95, text="da")])]
    vj = source([word(4., 4.4)], lead, back, replies)
    assert "harm2" not in render(vj, lead, back, False)[0]
    _, parts = render(vj, lead, back, True)
    restored = roundtrip(parts, tmp_path / "short.mid")
    assert response_counts(restored, vj) == (1,1)
    assert abs(TM.tick_to_sec(restored.parts["harm2"].notes[0].tick)-4.64) < .018


if __name__ == "__main__":
    import sys
    print(json.dumps(score("--candidate" in sys.argv)))
