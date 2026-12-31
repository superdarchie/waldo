"""Acoustic edge cases with synthetic signals and nonsense syllables."""
import numpy as np
import pytest
import soundfile as sf

from rb3f import config
from rb3f.chart.fivelane import trim_trial_guitar
from rb3f.model import Chart, FiveGem, FivePart, Span
from rb3f.timing import TempoMap
from rb3f.vocals import playtest, tochart, words

TM = TempoMap([(0, 120.)])


def track(*spans):
    trk = dict(db=np.full(1400, -100.), f0=np.zeros(1400), ref_db=-10., midi=np.full(1400, np.nan))
    for a, b in spans:
        trk["db"][a:b] = -12
        trk["f0"][a:b] = 220.
        trk["midi"][a:b] = 57.
    return trk


def word(a, b, text="la", **opts):
    return dict(t0=a, t1=b, ctc_t0=a, ctc_t1=b, text=text,
                syllables=[dict(text=text, t0=a, t1=b, pitch=60)], **opts)


def analysis(ws, replies=()):
    return {"lead": {"phrases": [{"t0": ws[0]["t0"], "t1": ws[-1]["t1"], "words": ws}]},
            "summary": {"octaves": "range"}, "backing": {"notes": [], "words": list(replies)}}


def test_lead_stops_on_reply_keeps_continuous_note_and_stacked_vowel():
    lead = track((100, 300))
    for spans, target in (([[1.45, 2.4, 3, False]], 1.50), ([], 3.), ([[1.45, 2.4, 3, True]], 3.)):
        ws = [word(1., 1.45)]
        words.extend_through_voicing(ws, lead)
        playtest.pickups(ws, lead, spans)
        assert ws[0]["t1"] == pytest.approx(target)
    lead["db"][150:300] = -28
    ws = [word(1., 1.4)]
    words.extend_through_voicing(ws, lead)
    playtest.pickups(ws, lead, [], track((150, 300)))
    assert ws[0]["t1"] == pytest.approx(1.5)


def test_repeated_pickups_can_be_early_or_late_and_never_cross():
    ws = [word(.88, 1.2), word(1.62, 1.9), word(2., 2.35)]
    trk = track((100, 130), (150, 180), (210, 240))
    words.extend_through_voicing(ws, trk)
    playtest.pickups(ws, trk, [])
    assert [w["t0"] for w in ws] == pytest.approx([.98, 1.48, 2.08])
    assert all(a["t1"] <= b["t0"] for a, b in zip(ws, ws[1:]))


def test_cast_changes_inside_phrase_and_shared_word():
    ws = [word(4+i*.5, 4.3+i*.5, line=i) for i in range(5)]
    lines = [dict(section_singers=[name]) for name in ("one", "two", "three", "one")] + [dict(singer="AB")]
    vj = analysis(ws)
    playtest.annotate(vj, lines, None)
    parts, info = tochart.parts_from_vocals(vj, TM)
    assert not info["phrase_invariant_unresolved"]
    solo = parts["vocals"]["notes"]
    assert len(solo) == 5
    for lane, positions in enumerate(([0, 3, 4], [1, 4], [2]), 1):
        assert [n[0] for n in parts[f"harm{lane}"]["notes"]] == [solo[i][0] for i in positions]
    assert parts["harm1"]["phrases"] == parts["vocals"]["phrases"]


def test_sparse_answer_kept_as_a_whole_even_in_duet_with_no_stream_notes():
    ws = [word(4., 4.4, singer="A"), word(6., 6.4, singer="B")]
    responses = [word(4.55, 4.75, "ta", part=0), word(4.78, 5., "da", part=0)]
    for w in responses:
        w["syllables"][0].pop("pitch")
    vj = analysis(ws, responses)
    back = track((455, 475))
    back["db"][478:500] = -14  # spoken answer
    playtest.annotate(vj, [], back)
    parts, info = tochart.parts_from_vocals(vj, TM)
    assert info["answers_placed"] == 1
    assert len(parts["vocals"]["notes"]) == 2
    assert [n[3].lower() for n in parts["harm2"]["notes"]] == ["ta", "da", "la"]
    assert parts["harm2"]["notes"][0][2] == 57
    assert parts["harm2"]["notes"][1][4] in "#^"
    assert parts["harm3"] is None


def test_silent_answer_and_unsupported_sharing_do_not_create_a_singer():
    response = word(5., 5.3, part=0)
    response["syllables"][0].pop("pitch")
    vj = analysis([word(4., 4.4, line=0)], [response])
    playtest.annotate(vj, [dict(section_singers=["one", "two"])], track())
    parts, info = tochart.parts_from_vocals(vj, TM)
    assert not info["answers_placed"]
    assert not parts["harm2"]


def test_misrouted_reply_requires_clear_audio_and_an_empty_lead_window():
    class Aligner:
        def align_words(self, logp, part, start, stop, sil):
            return [dict(t0=5., t1=5.3, score=.9)]

    fallback = (None, None, track((500, 530)))
    args = (Aligner(), ["la"], None, track())
    assert playtest.reply_in_rest(*args, fallback, 4.9, 5.6, 50)[1]
    assert not playtest.reply_in_rest(*args, fallback, 4.9, 5.1, 50)[1]
    assert not playtest.reply_in_rest(*args, (None, None, track()), 4.9, 5.6, 50)[1]


def test_backed_double_and_intro_preserve_lead():
    ws = [word(3., 3.6, placeholder=True), word(4., 4.4, line=0), word(4.5, 4.9, line=0)]
    vj = analysis(ws)
    playtest.annotate(vj, [dict(section_singers=["one", "two"])], track((400, 440)), intro=True)
    parts, _ = tochart.parts_from_vocals(vj, TM)
    assert parts["vocals"]["notes"][0][3].lower() == "ooh"
    assert len(parts["harm2"]["notes"]) == 1
    assert parts["harm2"]["notes"][0][2] == 57
    assert parts["vocals"]["notes"][1][2] == 60


def test_backing_only_intro_is_measured_and_never_synthesized_in_a_rest():
    for backing, expected in [(track(), 0), (track((310, 370)), 1)]:
        vj = analysis([word(4., 4.4)])
        counts = playtest.annotate(vj, [], backing, intro=True)
        assert counts["intro"] == expected
        parts, _ = tochart.parts_from_vocals(vj, TM)
        assert bool(parts["harm2"]) == bool(expected)
        if expected:
            assert parts["harm2"]["notes"][0][3].lower() == "ooh"


def test_recover_only_credible_local_words_in_a_real_gap():
    trk = track((100, 400))
    candidates = [word(t, t+.25, conf=.95) for t in (1., 2., 3., 5.)] + [word(3.5, 3.8, conf=.25)]
    assert playtest.recover([word(1., 1.3)], candidates, trk, [(3., 3.4)]) == [candidates[1]]
    insert = word(5., 5.2, t_est=True, route="asr", agree=False)
    assert playtest.unreliable_insert(insert, trk)
    assert not playtest.unreliable_insert(dict(insert, route="lyrics"), trk)
    assert not playtest.unreliable_insert(dict(insert, ctc_score=.95), trk)


def test_private_cues_match_context_and_do_not_invent_missing_words():
    lines = [{"words": ["la", "ma", "ta", "da"]}, {"words": ["la", "pa", "fa"]}]
    ws = words.words_from_lyrics(lines)
    cues = [dict(match="ma ta da", previous="la", replace="na"),
            dict(match="pa fa", reply="sa", share=True), dict(match="za ka", reply="ba")]
    assert playtest.apply_cues(ws, lines, cues) == 2
    assert ws[0]["text"] == "na" and ws[4]["text"] == "la"
    assert [w["text"] for w in ws if w.get("shared")] == ["pa", "fa"]
    assert lines[1]["backing"] == [["sa"]] and lines[1]["backing_after"] == [True]
    playtest.apply_cues(ws, lines, cues)
    assert len(lines[1]["backing"]) == 1 and "backing" not in lines[0]


def test_rescue_only_dropped_anchored_words_with_a_backing_voice():
    ws = [word(i, i+.3, line=2) for i in (3, 4, 5, 6)]
    aligned = [(w, w.copy()) for w in ws]
    kept = [{"words": ws[:1]}]
    found = playtest.rescue_answers(aligned, kept, [ws[1]], track((300, 560)))
    assert [w["t0"] for w in found] == [5]
    assert not playtest.rescue_answers(aligned, kept, [], None)


@pytest.mark.parametrize("protect", ["", "audio", "onset", "overdrive", "sustain", "nearby", "missing", "chord"])
def test_guitar_tail_requires_positive_silence_evidence(tmp_path, protect):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "stems").mkdir()
    config.save_json(tmp_path / "analysis/beatgrid.json", {"music_end": 11.})
    if protect == "onset":
        config.save_json(tmp_path / "analysis/notes_guitar.json", {"onsets": [{"t": 10.05}]})
    sig = np.zeros(12 * 16000)
    sig[16000:32000] = .2
    if protect == "audio":
        sig[160000:162000] = .2
    if protect != "missing":
        sf.write(tmp_path / "stems/guitar.wav", sig, 16000)
    final = TM.sec_to_tick(10.)
    part = FivePart(overdrive=[Span(final-300, 600)] if protect == "overdrive" else [])
    for level in part.diffs:
        part.diffs[level] = [FiveGem(3200, 0, "G"), FiveGem(9400 if protect == "nearby" else 4500, 0, "G"),
                             FiveGem(final, 180 if protect == "sustain" else 0, "GR" if protect == "chord" else "G")]
    ch = Chart(parts={"guitar": part})
    assert trim_trial_guitar(ch, tmp_path) == (None if protect else 10.)
    assert all(len(g) == (3 if protect else 2) for g in part.diffs.values())
