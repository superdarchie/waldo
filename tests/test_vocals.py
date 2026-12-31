"""Unit tests for the vocals area: lyric-token rules, syllables, phrase rules, tick conversion,
harmony selection. Placeholder words only ("la", "hello", ...) - no real song text."""
from __future__ import annotations

import numpy as np
import pytest

from rb3f.midi_io import join_lyric, split_lyric
from rb3f.timing import TempoMap
from rb3f.vocals import harmony, lyrics as L, phrases as PH, syllables as S, tochart as TC
from rb3f.vocals.evaluate import estimate_offset

TM120 = TempoMap([(0, 120.0)], [(0, 4, 4)])         # 1 beat = 0.5 s = 480 ticks


# ----------------------------------------------------------------------------- words / tokens
def test_clean_word_strips_punctuation_and_folds_quotes():
    assert L.clean_word('"hello,') == "hello"
    assert L.clean_word("la.") == "la"
    assert L.clean_word("i’m") == "I'm"
    assert L.clean_word("i") == "I"
    assert L.clean_word("hello?!") == "hello?"
    assert L.clean_word("...") == ""
    assert L.clean_word("singin'") == "singin'"


def test_latin1_and_numbers():
    assert L.to_latin1("café") == "café"            # Latin-1 letter kept
    assert L.to_latin1("ła") == "a" or L.to_latin1("ła").isascii()
    assert L.split_words("la 3 la") == ["la", "three", "la"]
    assert L.split_words("21") == ["twenty-one"]
    for w in L.split_words("la “hello” — la"):
        w.encode("latin-1")


def test_syllable_counts_and_pieces():
    assert S.syllable_count("la") == 1
    assert S.syllable_count("hello") == 2
    assert S.word_pieces("la") == [("la", "")]
    pcs = S.word_pieces("hello")
    assert len(pcs) == 2 and "".join(p for p, _ in pcs) == "hello"
    assert [j for _, j in pcs] == ["-", ""]
    # literal hyphen inside a word -> '=' joiner, sung breaks -> '-'
    pcs = S.word_pieces("la-hello")
    assert [p for p, _ in pcs][0] == "la" and pcs[0][1] == "="
    assert pcs[-1][1] == ""
    assert "".join(p for p, _ in pcs) == "lahello"


def test_split_word_respects_count():
    assert len(S.split_word("lalala", 3)) == 3
    assert S.split_word("la", 1) == ["la"]


def test_capitalize_and_talky_suffix_order():
    assert L.capitalize_first("hel-") == "Hel-"
    assert L.capitalize_first("'la") == "'La"
    # model keeps talky marks in flags; the MIDI writer puts them after the hyphen (in-# de-#)
    assert join_lyric("la-", "#") == "la-#"
    assert split_lyric("la-#") == ("la-", "#")
    assert join_lyric("+", "+") == "+"
    assert join_lyric("la$", "^") == "la^$"


def test_sanitize_token():
    assert TC.sanitize_token('la,"') == "la"
    assert TC.sanitize_token("hel-") == "hel-"
    assert TC.sanitize_token("la=") == "la="
    assert TC.sanitize_token("la$") == "la$"


# ----------------------------------------------------------------------------- tochart
def _syl(text, t0, t1, pitch, notes=None):
    d = {"text": text, "t0": t0, "t1": t1, "pitch": pitch, "voiced": pitch is not None}
    if notes:
        d["notes"] = notes
    return d


def _vj(phrases):
    return {"lead": {"phrases": phrases}, "backing": {"notes": []}, "lyrics_source": "test"}


def _phrase(words, spoken=False):
    t0 = words[0]["syllables"][0]["t0"]
    t1 = words[-1]["syllables"][-1]["t1"]
    return {"t0": t0, "t1": t1, "words": words, "spoken": spoken, "singer_hint": None}


def _word(text, syls):
    return {"text": text, "t0": syls[0]["t0"], "t1": syls[-1]["t1"], "syllables": syls}


def test_tick_conversion_and_snap():
    vj = _vj([_phrase([_word("la", [_syl("la", 2.0, 2.5, 60)]), _word("la", [_syl("la", 2.51, 3.0, 62)])])])
    lead, meta, _ = TC.build_lead(vj, TM120)
    n0, n1 = lead["notes"]
    assert n0[0] == 1920                         # 2.0 s at 120 BPM
    assert n0[0] % 30 == 0 and n1[0] % 30 == 0   # 1/64 snap
    assert n1[0] - (n0[0] + n0[1]) >= TC.GAP     # 1/64 gap kept between notes
    assert n0[3] == "La"                         # first syllable of the phrase capitalised
    assert n1[3] == "la"


def test_slow_tempo_uses_128th_snap():
    tm = TempoMap([(0, 80.0)], [(0, 4, 4)])
    vj = _vj([_phrase([_word("la", [_syl("la", 2.02, 2.6, 60)])])])
    lead, _, _ = TC.build_lead(vj, tm)
    assert lead["notes"][0][0] % 15 == 0


def test_hyphenated_word_melisma_and_phrase_rules():
    hello = _word("hello", [_syl("hel-", 4.0, 4.4, 64,
                                  notes=[{"t0": 4.0, "t1": 4.2, "pitch": 64}, {"t0": 4.2, "t1": 4.4, "pitch": 66}]),
                             _syl("lo", 4.45, 5.0, 62)])
    vj = _vj([_phrase([hello]), _phrase([_word("la", [_syl("la", 6.0, 6.1, 60)])])])
    lead, _, _ = TC.build_lead(vj, TM120)
    toks = [(n[3], n[4]) for n in lead["notes"]]
    assert toks[0] == ("Hel-", "")
    assert toks[1] == ("+", "+")                 # melisma continuation note
    assert toks[2] == ("lo", "")
    ph = lead["phrases"]
    assert len(ph) == 2
    for (s, d) in ph:
        assert d >= TC.MIN_PHRASE                # >= a quarter note even for one short note
    assert ph[0][0] + ph[0][1] <= ph[1][0]       # no overlap
    for n in lead["notes"]:                      # every note inside a phrase
        assert any(s <= n[0] and n[0] + n[1] <= s + d for s, d in ph)
    notes = lead["notes"]
    for a, b in zip(notes, notes[1:]):
        assert b[0] - (a[0] + a[1]) >= TC.GAP


def test_talkies_and_lenient_talkies():
    sung = _phrase([_word("la", [_syl("la", 2.0, 2.6, 60)])])
    spoken_long = _phrase([_word("hello", [_syl("hel-", 3.0, 3.2, None), _syl("lo", 3.2, 3.5, None)]),
                           _word("la", [_syl("la", 3.6, 3.8, None)]), _word("la", [_syl("la", 3.9, 4.1, None)])],
                          spoken=True)
    spoken_short = _phrase([_word("la", [_syl("la", 6.0, 6.2, None)])], spoken=True)
    lead, _, _ = TC.build_lead(_vj([sung, spoken_long, spoken_short]), TM120)
    n = lead["notes"]
    assert n[0][2] == 60 and n[0][4] == ""
    assert n[1][2] is None and n[1][4] == "#" and n[1][3] == "Hel-"
    assert join_lyric(n[1][3], n[1][4]) == "Hel-#"
    assert n[-1][4] == "^"                      # 1-3 short syllables -> lenient talky
    # a pitched phrase end followed by a talky phrase start leaves a 16th
    assert n[1][0] - (n[0][0] + n[0][1]) >= TC.TALKY_GAP


def test_octave_shift_for_mixed_singers_and_range():
    low = [_phrase([_word("la", [_syl("la", t0 + k * 0.3, t0 + 0.2 + k * 0.3, 50)]) for k in range(4)])
           for t0 in (2.0, 5.0)]
    high = [_phrase([_word("la", [_syl("la", 8.0 + k * 0.3, 8.2 + k * 0.3, 67)]) for k in range(4)])]
    back_low = [_phrase([_word("la", [_syl("la", 11.0 + k * 0.3, 11.2 + k * 0.3, 52)]) for k in range(4)])]
    lead, _, info = TC.build_lead(_vj(low + high + back_low), TM120)
    ps = [n[2] for n in lead["notes"]]
    assert ps[:8] == [50] * 8
    assert ps[8:12] == [55] * 4                  # the far-off phrase moved down an octave as a whole
    assert ps[12:] == [52] * 4
    assert info["octave_shifts"] == {2: -12}
    # out-of-range material is moved into 36-83 (84 avoided)
    vj = _vj([_phrase([_word("la", [_syl("la", 2.0, 2.3, 90)]), _word("la", [_syl("la", 2.4, 2.7, 30)])])])
    lead, _, _ = TC.build_lead(vj, TM120)
    for n in lead["notes"]:
        assert TC.VMIN <= n[2] <= TC.VMAX


# ----------------------------------------------------------------------------- phrases
def _w(t0, t1, text="la"):
    return {"text": text, "t0": t0, "t1": t1, "line": None, "stanza": False}


def test_phrase_grouping_breaks_at_long_gaps_and_keeps_words_whole():
    beats = np.arange(0, 120, 0.5)                    # 120 BPM grid
    words = []
    t = 4.0
    for _phrase_i in range(3):                         # three 2-bar lines with 2 s rests
        for k in range(8):
            words.append(_w(t, t + 0.4))
            t += 0.5
        t += 2.0
    groups = PH.group(words, beats)
    assert [len(g) for g in groups] == [8, 8, 8]
    flat = [i for g in groups for i in g]
    assert flat == list(range(len(words)))            # every word exactly once, in order


def test_phrase_grouping_splits_long_runs():
    beats = np.arange(0, 120, 0.5)
    words = [_w(4.0 + k * 0.5, 4.4 + k * 0.5) for k in range(48)]   # 24 s of continuous singing
    for k in (15, 31):                                 # small breaths every 8 beats
        words[k]["t1"] -= 0.25
    groups = PH.group(words, beats)
    assert len(groups) >= 3
    for g in groups:
        span = words[g[-1]]["t1"] - words[g[0]]["t0"]
        assert span <= PH.MAX_SEC + 0.5


def test_lyric_lines_guide_phrases():
    beats = np.arange(0, 120, 0.5)
    words = []
    t = 4.0
    for line in range(4):
        for k in range(4):
            w = _w(t, t + 0.45)
            w["line"] = line
            words.append(w)
            t += 0.5
    groups = PH.group(words, beats)
    for g in groups:                                   # no phrase splits a lyric line
        assert len({words[i]["line"] for i in g}) >= 1
        lines = [words[i]["line"] for i in g]
        assert lines == sorted(lines)
        for ln in set(lines):
            assert lines.count(ln) == 4


# ----------------------------------------------------------------------------- harmony
def test_harmony_needs_a_sustained_clean_line():
    lead = [{"t0": 2.0 + k * 0.5, "t1": 2.4 + k * 0.5, "pitch": 60, "phrase": 0} for k in range(16)]
    third = [{"t": 2.0 + k * 0.5, "dur": 0.4, "pitch": 64, "conf": 0.8} for k in range(16)]
    h2, h3 = harmony.pick_harmonies(lead, third)
    assert len(h2) == 16 and all(p == 64 for _, p in h2) and h3 == []
    # unison / octave doublings are not harmonies
    h2, h3 = harmony.pick_harmonies(lead, [dict(b, pitch=72) for b in third])
    assert h2 == [] and h3 == []
    # isolated blips are dropped
    blips = [third[0], third[7], third[14]]
    h2, h3 = harmony.pick_harmonies(lead, blips)
    assert h2 == [] and h3 == []


def test_harmony_parts_share_lead_timing_and_show_shared_lyrics():
    """Block harmony takes the lead's timing and words. HARM3's lyric is hidden ($) only where
    HARM2 sings other words at the same time (Harmonix: 92 % of HARM3 notes show their lyric)."""
    lead_ph = _phrase([_word("la", [_syl("la", 2.0 + k * 0.5, 2.4 + k * 0.5, 60)]) for k in range(16)])
    back = [{"t": 2.0 + k * 0.5, "dur": 0.4, "pitch": 64, "conf": 0.8} for k in range(16)] + \
           [{"t": 2.0 + k * 0.5, "dur": 0.4, "pitch": 55, "conf": 0.8} for k in range(16)]
    vj = _vj([lead_ph])
    vj["backing"]["notes"] = back
    parts, _ = TC.parts_from_vocals(vj, TM120)
    lead, h2, h3 = parts["vocals"], parts["harm2"], parts["harm3"]
    assert h2 is not None and h3 is not None
    assert [n[0] for n in h2["notes"]] == [n[0] for n in lead["notes"]]
    assert all(n[2] == 64 for n in h2["notes"]) and all(n[2] == 55 for n in h3["notes"])
    assert not any(n[3].endswith("$") for n in h3["notes"])          # same words as HARM2: shown
    assert not any(n[3].endswith("$") for n in h2["notes"])
    assert [n[3] for n in h2["notes"]] == [n[3] for n in lead["notes"]]


def test_read_lyrics_txt(tmp_path):
    f = tmp_path / "lyrics.txt"
    f.write_text("[verse]\nla la, hello.\nhello la\n\n> la la\n", encoding="utf-8")
    lines = L.read_lyrics_txt(f)
    assert [ln["words"] for ln in lines] == [["la", "la", "hello"], ["hello", "la"], ["la", "la"]]
    assert [ln["stanza_start"] for ln in lines] == [True, False, True]
    assert [ln["spoken"] for ln in lines] == [False, False, True]


# ----------------------------------------------------------------------------- evaluation helper
def test_offset_estimate():
    rng = np.random.default_rng(0)
    ref = np.sort(rng.uniform(10, 200, 300))
    est = ref + 3.21 + rng.normal(0, 0.02, 300)
    assert estimate_offset(ref, est) == pytest.approx(3.21, abs=0.02)


# ----------------------------------------------------------------------------- long tokens / continuations
def test_runon_shout_is_collapsed_and_capped():
    assert L.clean_word("w" + "o" * 900) == "wooo"
    assert L.clean_word("wooooooooooo") == "wooo"
    w = L.clean_word("la" * 400)
    assert len(w) <= L.MAX_CORE and w.startswith("lala")
    assert L.clean_word("hello") == "hello" and L.clean_word("boo") == "boo"
    assert TC.sanitize_token("wooooooooooo-") == "wooo-"
    tok = TC.sanitize_token("ab" * 500 + "$")
    assert len(tok) <= L.MAX_CORE + 2 and tok.endswith("$")
    vj = _vj([_phrase([_word("wooo", [_syl("w" + "o" * 300, 2.0, 4.0, 60,
                                           notes=[{"t0": 2.0, "t1": 3.0, "pitch": 60},
                                                  {"t0": 3.0, "t1": 4.0, "pitch": 64}])])])])
    lead, _, _ = TC.build_lead(vj, TM120)
    assert [n[3] for n in lead["notes"]] == ["Wooo", "+"]      # one short token + continuation
    assert all(len(n[3]) <= 40 for n in lead["notes"])


def test_orphan_continuation_notes_are_removed():
    phrases = [[0, 2000], [2400, 2000]]
    notes = [[100, 200, 60, "la", ""], [330, 200, 62, "+", "+"],     # ok: follows a real token
             [2400, 200, 60, "+", "+"],                                 # first note of a phrase
             [3000, 200, 60, "la", ""], [3900, 200, 60, "+", "+"]]      # more than a beat later
    assert TC.fix_continuations(notes, phrases) == 2
    assert [n[0] for n in notes] == [100, 330, 3000]


def test_harmony_parts_have_no_orphan_continuations():
    words = [_word("la", [_syl("la", 2.0 + k * 0.6, 2.5 + k * 0.6, 60,
                               notes=[{"t0": 2.0 + k * 0.6, "t1": 2.25 + k * 0.6, "pitch": 60},
                                      {"t0": 2.25 + k * 0.6, "t1": 2.5 + k * 0.6, "pitch": 62}])]) for k in range(8)]
    vj = _vj([_phrase(words)])
    # the backing harmonises only the continuation notes -> they must not appear on their own
    vj["backing"]["notes"] = [{"t": 2.25 + k * 0.6, "dur": 0.25, "pitch": 66, "conf": 0.9} for k in range(8)]
    parts, _ = TC.parts_from_vocals(vj, TM120)
    for k in ("harm2", "harm3"):
        if parts[k]:
            assert all(n[3] != "+" for n in parts[k]["notes"])


# ----------------------------------------------------------------------------- tail trimming / overlaps
def test_tail_trim_ends_notes_at_last_voiced_frame():
    from rb3f.vocals import notes as N

    f0 = np.zeros(600)
    f0[200:260] = 220.0                                   # voiced 2.00-2.60 s only
    trk = {"f0": f0}
    syl = {"text": "la", "join": "", "t0": 2.0, "t1": 3.2, "pitch": 57.0,
           "notes": [{"t0": 2.0, "t1": 2.5, "pitch": 57.0}, {"t0": 2.5, "t1": 3.2, "pitch": 59.0}]}
    ph = {"t0": 2.0, "t1": 3.2, "spoken": False,
          "words": [{"text": "la", "t0": 2.0, "t1": 3.2, "syllables": [syl]}]}
    phr = [ph]
    st = N.trim_to_voicing(phr, trk)
    assert syl["t1"] == pytest.approx(2.62, abs=0.011)    # last voiced frame + 20 ms
    assert all(x["t1"] <= syl["t1"] + 1e-9 for x in syl["notes"])
    assert ph["t1"] == syl["t1"] and st["trimmed_s"] > 0.5
    # an unvoiced syllable merges into its word; a word with no voice at all disappears
    f0[300:340] = 220.0
    hello = {"text": "hello", "t0": 3.0, "t1": 3.6, "syllables": [
        {"text": "hel", "join": "-", "t0": 3.0, "t1": 3.4}, {"text": "lo", "join": "", "t0": 3.4, "t1": 3.6}]}
    silent = {"t0": 4.0, "t1": 4.5, "spoken": False, "words": [
        {"text": "la", "t0": 4.0, "t1": 4.5, "syllables": [{"text": "la", "join": "", "t0": 4.0, "t1": 4.5}]}]}
    phr = [{"t0": 3.0, "t1": 3.6, "spoken": False, "words": [hello]}, silent]
    st = N.trim_to_voicing(phr, trk)
    assert len(phr) == 1 and st["phrases_dropped"] == 1
    assert [s["text"] + s["join"] for s in hello["syllables"]] == ["hello"]


def _stream(n, voiced, midi_val, db=-20.0):
    f0 = np.zeros(n)
    f0[voiced] = 440.0 * 2 ** ((midi_val - 69) / 12)
    midi = np.where(f0 > 0, float(midi_val), np.nan)
    return {"f0": f0, "midi": midi, "midi_s": midi.copy(), "db": np.where(f0 > 0, db, -90.0),
            "active": f0 > 0, "ref_db": -20.0}


def test_overlap_follows_one_voice_and_blanks_the_other():
    from rb3f.vocals import voices as V

    n = 1000
    low = _stream(n, slice(100, 500), 52)                 # followed voice: 1.0-5.0 s
    high = _stream(n, slice(300, 700), 67)                # other voice: 3.0-7.0 s
    trks = {"male": low, "female": high, "overlap": low["active"] & high["active"]}
    # the mixed lead track jumps to the high voice from 3.0 s
    lead = {"f0": np.where(low["f0"] > 0, low["f0"], high["f0"]), "db": np.full(n, -20.0), "ref_db": -20.0}
    lead["midi"] = np.where(np.arange(n) >= 300, np.where(high["f0"] > 0, 67.0, np.nan), low["midi"])
    lead["midi_s"] = lead["midi"].copy()
    adj, c = V.adjusted_track(lead, trks, "male", "female", 1.0, 5.0)
    assert np.allclose(adj["midi"][300:500], 52.0)       # overlap: the followed voice's pitch
    assert np.all(adj["f0"][500:520] == 0)                # other voice alone right after: no lead tube
    assert np.all(adj["f0"][600:700] > 0)                 # (outside the phrase window: untouched)
    assert c["overlap_frames"] == 200 and c["blanked_frames"] > 0
    assert V.word_matches({"t0": 2.0, "t1": 2.5}, trks, "male", "female", 52.0) == "keep"
    # a word sung only by the other voice is taken off the solo line
    assert V.word_matches({"t0": 5.2, "t1": 5.6}, trks, "male", "female", 52.0) == "other"
    # ...unless the "other" stream sings in the followed voice's register (one voice split
    # across both separator outputs): then it stays on the solo line
    same = _stream(n, slice(300, 700), 53)
    trks2 = {"male": low, "female": same, "overlap": low["active"] & same["active"]}
    assert V.word_matches({"t0": 5.2, "t1": 5.6}, trks2, "male", "female", 52.0) == "keep"


def test_harmony_slots_put_the_other_voice_line_first():
    line = [[1000, 200, 67, "La", ""], [1300, 200, 69, "la", ""]]
    par = [[1000, 200, 64, "la", ""], [2000, 200, 64, "la", ""]]
    h2, h3, st = TC.merge_harmony_slots(line, par, [])
    assert [n[0] for n in h2] == [1000, 1300, 2000]       # parallel note fills HARM2 where free
    assert [n[0] for n in h3] == [1000] and h3[0][3].endswith("$")
    assert st["harmony_line_notes"] == 2 and st["parallel_dropped"] == 0


# ----------------------------------------------------------------------------- coverage / routes (round 3)
def _track(n=800, ref=-20.0):
    """Synthetic 10 ms track: silent everywhere (f0 0, -90 dB) until frames are set."""
    return {"f0": np.zeros(n), "midi": np.full(n, np.nan), "db": np.full(n, -90.0), "ref_db": ref}


def _sing(trk, i0, i1, midi, db=-22.0):
    trk["f0"][i0:i1] = 440.0 * 2 ** ((midi - 69) / 12)
    trk["midi"][i0:i1] = float(midi)
    trk["db"][i0:i1] = db
    from rb3f.vocals.pitch import smooth_midi

    trk["midi_s"] = smooth_midi(trk["midi"], 5)


def test_transliteration_keeps_other_alphabets_readable():
    assert L.to_latin1("\u0437\u0438\u043c\u0430") == "zima"               # Cyrillic placeholder word
    assert L.ctc_text("\u03bb\u03b1\u03bb\u03b1") == "LALA"                 # Greek
    assert L.ctc_text("ma\u00dfe") == "MASSE" and L.ctc_text("\u0142a") == "LA"
    assert L.clean_word("\u6f22\u5b57") == ""                               # no Latin form: dropped (pitch-only covers it)
    assert L.to_latin1("\u02bbala") == "'ala"


def test_non_english_syllables_use_vowel_groups():
    assert [p for p, _ in S.word_pieces("tamaiti", "mi")] == ["ta", "mai", "ti"]
    assert len(S.word_pieces("lanare", "it")) == 3                         # no English silent-e rule
    assert len(S.word_pieces("lanare")) == 2                               # English rule unchanged
    assert S.syllable_count("l\u00e9l\u00e9", "fr") == 2                    # accented vowels count


def test_coverage_uncovered_and_notes_over_silence():
    from rb3f.vocals import coverage as C

    trk = _track()
    _sing(trk, 100, 300, 60)                                               # 1.0-3.0 s held note
    ph = [{"t0": 1.0, "t1": 1.9, "words": [{"syllables": [{"t0": 1.0, "t1": 1.9, "notes": []}]}]},
          {"t0": 4.0, "t1": 5.5, "words": [{"syllables": [{"t0": 4.0, "t1": 5.5, "notes": []}]}]}]
    cov = C.analyse(trk, ph)
    assert cov["confident_sung_s"] == pytest.approx(2.0, abs=0.05)
    assert cov["uncovered_sung_s"] == pytest.approx(0.95, abs=0.06)       # 2.05-3.0 s (0.15 s tolerance)
    assert cov["notes_over_silence_s"] == pytest.approx(1.5, abs=0.02)    # the 4.0-5.5 s note sings over nothing
    # the same figures from the stored runs (what rb3f validate uses for the chart)
    f = C.chart_coverage(cov, [(p["t0"], p["t1"]) for p in ph], [(1.0, 1.9), (4.0, 5.5)])
    assert f["uncovered_sung_s"] == pytest.approx(cov["uncovered_sung_s"], abs=0.02)
    assert f["notes_over_silence_s"] == pytest.approx(1.5, abs=0.02)


def test_pitch_only_route_fills_uncovered_singing_with_placeholders():
    from rb3f.vocals import coverage as C, pitchonly as PO

    trk = _track()
    _sing(trk, 100, 160, 60)
    _sing(trk, 160, 170, 60, db=-40.0)                                    # energy dip: a re-articulation
    _sing(trk, 170, 240, 64)
    _sing(trk, 500, 560, 62)                                               # covered by a real word below
    conf = C.confident_mask(trk)
    word = {"text": "la", "t0": 5.0, "t1": 5.6, "route": "asr"}
    new, st = PO.fill([word], trk, conf)
    assert st["passages"] == 1 and len(new) == 2
    assert all(w["text"] == PO.PLACEHOLDER and w["route"] == "pitch" and w["placeholder"] for w in new)
    assert new[0]["t0"] == pytest.approx(1.0, abs=0.02) and new[1]["t1"] == pytest.approx(2.4, abs=0.02)
    # nothing over silence or over covered singing
    assert all(not (w["t0"] < 5.6 and w["t1"] > 5.0) for w in new)


def test_placeholder_phrases_are_never_talkies():
    from rb3f.vocals import notes as N

    trk = _track()
    _sing(trk, 100, 300, 60)
    trk["midi_s"] = trk["midi"].copy()
    w = {"text": "ah", "t0": 1.0, "t1": 3.0, "placeholder": True, "route": "pitch",
         "syllables": [{"text": "ah", "join": "", "t0": 1.0, "t1": 3.0}]}
    ph = [{"t0": 1.0, "t1": 3.0, "words": [w]}]
    N.decide_spoken(ph, trk)
    assert ph[0]["spoken"] is False and w["unpitched"] is False


def test_trim_cuts_leading_and_inner_silence():
    from rb3f.vocals import notes as N

    trk = _track()
    _sing(trk, 130, 200, 60)                       # 1.3-2.0 s voiced; 1.0-1.3 silence before it
    _sing(trk, 260, 280, 60)                       # short voiced blip after a 0.6 s silence
    syl = {"text": "la", "join": "", "t0": 1.0, "t1": 2.8, "pitch": 60.0,
           "notes": [{"t0": 1.0, "t1": 2.8, "pitch": 60.0}]}
    phr = [{"t0": 1.0, "t1": 2.8, "spoken": False, "words": [{"text": "la", "t0": 1.0, "t1": 2.8, "syllables": [syl]}]}]
    st = N.trim_to_voicing(phr, trk)
    assert syl["t0"] == pytest.approx(1.3, abs=0.011)
    assert syl["t1"] == pytest.approx(2.0, abs=0.025)
    assert syl["notes"][0]["t0"] == syl["t0"] and syl["notes"][-1]["t1"] == syl["t1"]
    assert st["silence_cut_s"] > 0.9


def test_language_search_words_only_fill_gaps_of_the_first_pass():
    from rb3f.vocals import words as W

    seg = lambda t0, t1, ws, **k: {"t0": t0, "t1": t1, "avg_logprob": -0.3, "no_speech_prob": 0.1,
                                   "compression_ratio": 1.2, "words": ws, **k}
    asr = {"segments": [seg(1.0, 2.0, [{"w": " la", "t0": 1.0, "t1": 1.5, "p": 0.9}])],
           "retry": {"segments": [seg(0.5, 4.0, [{"w": " lo", "t0": 1.1, "t1": 1.6, "p": 0.9},      # overlaps pass 1
                                                  {"w": " li", "t0": 3.0, "t1": 3.4, "p": 0.8}], lang="mi")]}}
    ws = W.words_from_asr(asr, "en")
    assert [w["text"] for w in ws] == ["la", "li"]
    assert [w["route"] for w in ws] == ["asr", "asr_lang"] and ws[1]["lang"] == "mi"


def test_worker_language_search_prefers_song_language_on_near_ties():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace as NS

    import rb3f.vocals as V

    spec = importlib.util.spec_from_file_location("asr_worker", Path(V.__file__).with_name("asr_worker.py"))
    AW = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AW)

    def seg(n, p, lp):
        return NS(start=0.0, end=1.0, avg_logprob=lp, no_speech_prob=0.1, compression_ratio=1.2, temperature=0.0,
                  words=[NS(word=" la", start=0.1 * i, end=0.1 * i + 0.1, probability=p) for i in range(n)])

    class Fake:
        def __init__(self, out):
            self.out = out

        def detect_language(self, a):
            return "en", 0.7, [("en", 0.7), ("mi", 0.05), ("ja", 0.04), ("cy", 0.03)]

        def transcribe(self, a, **o):
            return [self.out[o["language"]]], NS(language=o["language"])

    audio = np.zeros(16000 * 3, np.float32)
    srch = {"exclude": "en", "prefer": "en", "prefer_ratio": 0.9, "min_words": 3}
    near = Fake({"en": seg(10, 0.9, -0.4), "mi": seg(10, 0.9, -0.35), "cy": seg(2, 0.9, -0.3)})
    segs, info = AW.language_search(near, audio, [[0.0, 3.0]], {}, srch)
    assert info[0]["chosen"] == "en" and "ja" not in [t["lang"] for t in info[0]["tried"]]   # Latin only
    clear = Fake({"en": seg(0, 0.9, -1.0), "mi": seg(10, 0.9, -0.35), "cy": seg(4, 0.5, -0.9)})
    segs, info = AW.language_search(clear, audio, [[0.0, 3.0]], {}, srch)
    assert info[0]["chosen"] == "mi" and all(s["pass"] == 2 and s["lang"] == "mi" for s in segs)


def test_validator_warns_on_uncovered_singing_and_silent_notes():
    from types import SimpleNamespace as NS

    from rb3f.vocals import coverage as C

    cov = {"confident_runs": [[10.0, 20.0]], "silent_runs": [[30.0, 32.0]]}
    tm = TM120
    tk = tm.sec_to_tick
    chart = NS(parts={"vocals": NS(phrases=[NS(tick=tk(10.0), dur=tk(12.0) - tk(10.0)), NS(tick=tk(29.5), dur=tk(33.0) - tk(29.5))],
                                   notes=[NS(tick=tk(10.0), dur=tk(11.5) - tk(10.0)), NS(tick=tk(29.6), dur=tk(32.5) - tk(29.6))])})
    got = []
    I = NS(warn=lambda rule, msg, *a, **k: got.append(rule))
    f = C.check_chart(chart, tm, I, cov)
    assert f["uncovered_sung_s"] == pytest.approx(7.85, abs=0.05)
    assert f["notes_over_silence_s"] == pytest.approx(2.0, abs=0.02)
    assert "vocal_uncovered" in got and "vocal_over_silence" in got


def test_foreign_language_retry_only_for_songs_mostly_without_words():
    from rb3f.vocals import pipeline as P

    conf = np.zeros(1000, bool)
    conf[100:900] = True                                    # 8 s of confident singing
    seg = lambda t0, t1, clip, lang: {"t0": t0, "t1": t1, "avg_logprob": -0.3, "no_speech_prob": 0.1,
                                      "compression_ratio": 1.2, "clip": clip, "lang": lang,
                                      "words": [{"w": " lu", "t0": t0, "t1": t1, "p": 0.9}]}
    info = {"detected": "en", "detected_p": 0.6, "chosen": "mi", "english_share": 0.1}
    retry = {"clips": [[6.0, 9.0]], "clip_info": [info], "segments": [seg(6.5, 7.0, 0, "mi")]}
    mostly_sung = {"segments": [seg(1.0, 8.0, None, "en")], "retry": retry}    # first pass covers most
    acc = P._accepted_retry(mostly_sung, conf, "en")
    assert acc["segments"] == [] and acc["decisions"][0].startswith("rejected")
    wordless = {"segments": [seg(1.0, 2.0, None, "en")], "retry": retry}        # first pass covers little
    acc = P._accepted_retry(wordless, conf, "en")
    assert len(acc["segments"]) == 1 and acc["decisions"] == ["other_language"]
    retry_en = {**retry, "clip_info": [{**info, "english_share": 0.95}]}          # English text in disguise
    acc = P._accepted_retry({"segments": [seg(1.0, 6.0, None, "en")], "retry": retry_en}, conf, "en")
    assert acc["decisions"] == ["song_language"] and acc["segments"][0]["lang"] == "en"


def test_lyrics_txt_counts_words_without_latin_form(tmp_path):
    f = tmp_path / "lyrics.txt"
    f.write_text("la lu\n\u6f22\u5b57 li\n", encoding="utf-8")
    ln = L.read_lyrics_txt(f)
    assert [x["words"] for x in ln] == [["la", "lu"], ["li"]] and [x["dropped_tokens"] for x in ln] == [0, 1]


# ----------------------------------------------------------------------------- duets (round 4)
def _duet_tracks(n=2400):
    """A sings 1-3, 5-7, 9-11 ... s at MIDI 50 (lead stem); B answers 3.2-4.8, 7.2-8.8 ... at 62."""
    a, b = _track(n), _track(n)
    for k in range(0, 22, 4):
        _sing(a, k * 100 + 100, k * 100 + 300, 50)
        _sing(b, k * 100 + 320, k * 100 + 480, 62)
    return a, b


def test_duet_detection_from_alternating_stems_and_override():
    from rb3f.vocals import duet as D

    a, b = _duet_tracks()
    st = D.stats(a, b)
    assert st["turns"] >= 10 and st["b_passages"] == 6 and st["median_pitch_b"] - st["median_pitch_a"] == pytest.approx(12, abs=0.5)
    big = {**st, "a_solo_s": 30.0, "b_solo_s": 30.0, "turns": 20, "b_passages": 20}
    assert D.detect(big)[0] is True
    assert D.detect({**big, "median_pitch_b": big["median_pitch_a"] + 1})[0] is False     # same register: not a duet
    assert D.detect({**big, "turns": 3})[0] is False                                     # no trading of lines
    assert D.detect(st, override=True)[0] is True and D.detect(big, override=False)[0] is False


def test_backing_oohs_under_the_lead_are_not_a_second_singer():
    from rb3f.vocals import duet as D

    a, b = _track(2400), _track(2400)
    _sing(a, 100, 2200, 55)
    for k in range(0, 20, 2):
        _sing(b, k * 100 + 150, k * 100 + 250, 62, db=-30.0)       # quiet pad under the lead
    st = D.stats(a, b)
    assert st["b_solo_s"] == 0.0 and D.detect(st)[0] is False


def _dw(text, t0, t1, singer, pitch=60.0):
    return {"text": text, "t0": t0, "t1": t1, "singer": singer,
            "syllables": [{"text": text, "join": "", "t0": t0, "t1": t1, "pitch": pitch}]}


def test_solo_line_alternates_and_moves_simultaneous_words_to_the_other_line():
    from rb3f.vocals import duet as D

    a = D.segments([_dw("la", 1.0, 1.5, "A"), _dw("lo", 1.6, 2.4, "A"), _dw("li", 4.0, 4.5, "A")], "A")
    assert len(a) == 2                                            # a 1.6 s rest ends A's turn
    b = D.segments([_dw("na", 2.0, 2.3, "B"), _dw("ne", 2.5, 3.0, "B"), _dw("nu", 3.1, 3.6, "B")], "B")
    solo, other = D.solo_line(a, b)
    assert [w["text"] for w in solo] == ["la", "lo", "ne", "nu", "li"]
    assert [[w["text"] for w in q["words"]] for q in other] == [["na"]] and other[0]["singer"] == "B"
    assert all(x["t1"] <= y["t0"] for x, y in zip(solo, solo[1:]))


def test_doubling_is_not_a_second_part():
    from rb3f.vocals import duet as D

    solo = [_dw("la", 1.0, 2.0, "A", 50.0)]
    assert D.doubling(_dw("lu", 1.0, 2.0, "B", 50.4), solo)            # unison: bleed of the solo voice
    assert D.doubling(_dw("la", 1.0, 2.0, "B", 62.0), solo)            # same word an octave up
    assert not D.doubling(_dw("lu", 1.0, 2.0, "B", 62.0), solo)        # own words: a real second line
    assert not D.doubling(_dw("lu", 1.0, 2.0, "B", 55.0), solo)


def test_phrases_never_span_a_change_of_singer():
    words = [_dw("la", 1.0 + 0.4 * i, 1.3 + 0.4 * i, "A" if i < 4 else "B") for i in range(8)]
    groups = PH.group(words, np.arange(0, 20, 0.5))
    assert all(len({words[i]["singer"] for i in g}) == 1 for g in groups)


def test_duet_octave_plan_keeps_each_singer_in_her_own_register():
    def ph(t0, p, singer):
        ws = [_word("la", [_syl("la", t0 + 0.5 * k, t0 + 0.5 * k + 0.4, p)]) for k in range(4)]
        d = _phrase(ws)
        if singer:
            d["singer"] = singer
        return d
    plain = _vj([ph(1.0, 50, None), ph(4.0, 62, None), ph(7.0, 50, None), ph(10.0, 62, None), ph(13.0, 50, None)])
    duet = _vj([ph(1.0, 50, "A"), ph(4.0, 62, "B"), ph(7.0, 50, "A"), ph(10.0, 62, "B"), ph(13.0, 50, "A")])
    assert TC.octave_plan(TC.lead_events(plain), 5)                          # one voice: the jumps get folded
    assert TC.octave_plan(TC.lead_events(duet), 5) == {}                     # duet: both registers kept


def test_extend_phrases_covers_second_line_without_touching_neighbours():
    phr = [[0, 960], [2400, 960]]
    notes = [[900, 300, 60, "la", ""], [2100, 200, 60, "lo", ""], [6000, 100, 60, "li", ""]]
    n = TC.extend_phrases(phr, notes)
    assert n == 2
    assert phr[0][0] + phr[0][1] >= 1200 and phr[0][0] + phr[0][1] <= 1300   # grown just past the note
    assert phr[1][0] <= 2100 and phr[1][0] >= phr[0][0] + phr[0][1] + TC.GAP
    assert phr[1][0] + phr[1][1] < 6000                                      # too far: left out (dropped later)


def test_duet_coverage_report_counts_both_singers():
    from rb3f.vocals import duet as D

    a, b = _duet_tracks()
    m = D.masks(a, b)
    rep = D.coverage_report(m, [(1.0, 3.0)], [(1.0, 3.0)], [])
    assert rep["a_solo_charted_s"] == pytest.approx(2.0, abs=0.2) and rep["b_solo_charted_s"] < 0.3
    assert rep["b_solo_s"] == pytest.approx(8.2, abs=0.6)               # minus the 0.25 s hand-over pads


# ----------------------------------------------------------------------------- round 5: phrases, lyrics file, gender, check
def _pw(t0, t1, pitch=60.0, **k):
    return {"text": "la", "t0": t0, "t1": t1, "syllables": [{"text": "la", "join": "", "t0": t0, "t1": t1, "pitch": pitch}], **k}


def test_breath_splits_two_one_bar_lines():
    """Two one-bar lines (120 BPM: 2 s a bar) with a clear 0.9 s breath between them: the old
    period prior merged them below the 1.6 s hard gap; a clear breath is now a phrase boundary
    (shorter breaths may still give one two-bar phrase, as Harmonix often charts)."""
    beats = np.arange(0, 40, 0.5)
    line = lambda t: [_pw(t + 0.3 * i, t + 0.3 * i + 0.25) for i in range(5)]
    words = line(1.0) + line(1.0 + 1.45 + 0.9)          # second line starts 0.9 s after the first ends
    assert [len(x) for x in PH.group(words, beats)] == [5, 5]


def test_no_break_inside_legato_without_rest():
    beats = np.arange(0, 40, 0.5)
    words = [_pw(1.0 + 0.4 * i, 1.0 + 0.4 * i + 0.39) for i in range(10)]      # 4 s legato, 10 ms gaps
    assert len(PH.group(words, beats)) == 1


def test_lyrics_lines_are_near_hard_breaks():
    beats = np.arange(0, 40, 0.5)
    words = [_pw(1.0 + 0.4 * i, 1.0 + 0.4 * i + 0.39, line=0 if i < 3 else 1) for i in range(10)]
    g = PH.group(words, beats)
    assert [len(x) for x in g] == [3, 7]                 # the line break wins even without a rest
    words = [_pw(1.0 + 0.4 * i, 1.0 + 0.4 * i + 0.3, line=0) for i in range(6)]
    assert len(PH.group(words, beats)) == 1              # one supplied line is not split on short rests


def test_repeated_lines_are_segmented_the_same_way():
    beats = np.arange(0, 80, 0.5)
    words = []
    melody = [60, 62, 64, 62, 60, 59, 57, 59]
    for rep, t in enumerate((1.0, 9.0, 17.0)):
        for i, p in enumerate(melody):
            g = 0.45 if (i == 3 and rep == 1) else 0.02    # only the second time a breath is audible mid-line
            words.append(_pw(t + 0.5 * i, t + 0.5 * i + 0.5 - g, pitch=p))
    reps = PH.repeats(words, beats)
    assert reps and all(k >= PH.REPEAT_MIN for _i, _j, k in reps)
    groups, info = PH.consistent_group(words, beats)
    starts = {g[0] for g in groups}
    pattern = [{o for o in range(1, 8) if r * 8 + o in starts} for r in range(3)]
    assert pattern[0] == pattern[1] == pattern[2]


def test_lyrics_file_skips_labels_names_and_flags_repeats(tmp_path):
    f = tmp_path / "lyrics.txt"
    f.write_text("# a comment\nChorus:\nla la lu x2\n(Verse 2)\nThe Testers\nB: lo li\n\nPre-chorus\nnu 3\n", encoding="utf-8")
    rep = {}
    ln = L.read_lyrics_txt(f, artist="The Testers", title="Lala", report=rep)
    assert [x["words"] for x in ln] == [["la", "la", "lu"], ["lo", "li"], ["nu", "three"]]
    assert [x["singer"] for x in ln] == [None, "B", None]
    assert {k: rep[k] for k in ("section_labels", "name_lines", "repeat_marks")} ==         {"section_labels": 3, "name_lines": 1, "repeat_marks": 1}
    assert L.LYRICS_TEMPLATE.format(slug="x").startswith("#")


@pytest.mark.skipif(not S.CMUDICT.is_file(), reason="Onyx's cmudict (tools/onyx, not in git) is not in this checkout")
def test_contractions_split_like_rock_band():
    assert [p + j for p, j in S.word_pieces("shouldn't")] == ["should-", "n't"]
    assert [p + j for p, j in S.word_pieces("it'd")] == ["it-", "'d"]
    assert [p + j for p, j in S.word_pieces("don't")] == ["don't"]


def test_gender_guess_is_unsure_in_the_overlap_without_timbre():
    from rb3f.vocals import gender as G

    trk = _track(400)
    assert G.guess(np.zeros(64000, np.float32), trk, 63.0)["unsure"] is True
    assert G.guess(np.zeros(64000, np.float32), trk, 50.0)["gender"] == "male"
    assert G.guess(np.zeros(64000, np.float32), trk, 72.0)["gender"] == "female"


def test_vocal_check_verdicts():
    from types import SimpleNamespace as NS

    from rb3f.vocals import check as K

    n = 600
    midi = np.full(n, np.nan)
    voiced = np.zeros(n, bool)
    midi[100:200], voiced[100:200] = 60.0, True          # sung at 60
    midi[300:400], voiced[300:400] = 72.0, True          # sung an octave above the note
    trk = {"midi": midi, "voiced": voiced}
    tk = TM120.sec_to_tick
    notes = [NS(tick=tk(1.0), dur=tk(2.0) - tk(1.0), pitch=60, lyric="la", flags=""),
             NS(tick=tk(3.0), dur=tk(4.0) - tk(3.0), pitch=60, lyric="la", flags=""),
             NS(tick=tk(4.5), dur=tk(5.5) - tk(4.5), pitch=65, lyric="la", flags="")]
    chart = NS(parts={"vocals": NS(notes=notes, phrases=[NS(tick=tk(0.9), dur=tk(5.6) - tk(0.9))])})
    rep = K.check(chart, TM120, trk)
    assert [x["verdict"] for x in rep["_notes"]] == ["ok", "octave", "silent"]
    assert rep["notes"]["ok"] == 1 and rep["bad_share"] == pytest.approx(2 / 3, abs=0.01)


def test_rest_evidence_finds_breath_hidden_by_extended_word_ends():
    from rb3f.vocals import words as W

    trk = _track(600)
    _sing(trk, 100, 200, 60)
    trk["db"][200:240] = -45.0                         # reverb tail: quiet but the tracker keeps it voiced
    trk["f0"][200:240] = 261.6
    _sing(trk, 240, 340, 62)
    ws = [{"t0": 1.0, "t1": 2.38}, {"t0": 2.4, "t1": 3.4}]   # first word extended through the tail
    W.rest_evidence(ws, trk)
    assert ws[0]["rest_after"] >= 0.3 and ws[1]["rest_after"] == 10.0


def test_lyrics_vs_recognition_and_slot_mapping():
    from rb3f.vocals import words as W

    lyr = [{"text": t} for t in "la lu lo li na ne".split()]
    rec = [{"text": t, "t0": 1.0 * i, "t1": 1.0 * i + 0.5, "seg": i // 3} for i, t in enumerate("la lu lo xx ne".split())]
    m = W.lyrics_vs_asr(lyr, rec)
    assert m["matched"] == 4 and m["matched_share"] == pytest.approx(4 / 6, abs=0.01)
    n = W.lyrics_onto_asr(lyr, rec)
    assert n >= 4 and all(w.get("t0") is not None for w in lyr)
    assert [w["t0"] for w in lyr] == sorted(w["t0"] for w in lyr)


def test_single_peak_snapping_rule():
    from rb3f.vocals.words import _single_peak

    assert _single_peak(np.array([0, 0.2, 1.0, 0.3, 0, 0, 0, 0, 0.1]))
    assert not _single_peak(np.array([0, 0.9, 0.2, 0, 0, 0, 0, 1.0, 0]))


# ----------------------------------------------------------------------------- round 6: harmony streams
def _bk(t, dur, pitch, conf=0.8):
    return {"t": t, "dur": dur, "pitch": pitch, "conf": conf}


def test_streams_keep_each_voice_when_voices_enter_one_at_a_time():
    from rb3f.vocals import streams as S

    ev, _ = S.prepare_events([_bk(1.0, 6.0, 60), _bk(3.0, 4.0, 64), _bk(5.0, 2.0, 55)], [])
    st, info = S.form_streams(ev)
    assert info["streams"] == 3 and sorted(len(s) for s in st) == [1, 1, 1]
    # a voice moving stepwise stays one stream; a 4th simultaneous voice is dropped
    ev, _ = S.prepare_events([_bk(1.0, 0.5, 60), _bk(1.5, 0.5, 62), _bk(2.0, 0.5, 64),
                              _bk(1.0, 1.5, 67), _bk(1.0, 1.5, 55), _bk(1.0, 1.5, 50)], [])
    st, info = S.form_streams(ev)
    assert info["dropped_4th_voice"] == 1
    assert any([e["pitch"] for e in s] == [60, 62, 64] for s in st)


def test_doubling_of_the_lead_is_not_a_harmony():
    from rb3f.vocals import streams as S

    ev, info = S.prepare_events([_bk(1.0, 1.0, 60), _bk(1.0, 1.0, 72), _bk(1.0, 1.0, 64)],
                                [{"t0": 1.0, "t1": 2.0, "pitch": 60.2}])
    assert [e["pitch"] for e in ev] == [64] and info["doubling_removed"] == 2


def test_sustained_chord_with_lead_on_top_gives_two_ordered_parts():
    """Backing holds 55/60/64 for two bars, the lead sings a line on top (made-up words)."""
    ws = [_word("la", [_syl("la", 2.0 + 0.5 * k, 2.45 + 0.5 * k, 67 + (k % 2))]) for k in range(14)]
    vj = _vj([_phrase(ws)])
    vj["backing"]["notes"] = [_bk(2.0, 7.0, p) for p in (55, 60, 64)]
    parts, info = TC.parts_from_vocals(vj, TM120)
    h2, h3 = parts["harm2"], parts["harm3"]
    assert h2 is not None and h3 is not None
    assert {n[2] for n in h2["notes"]} == {64} and {n[2] for n in h3["notes"]} == {60}
    assert info["third_stream_notes_dropped"] >= 1
    assert parts["vocals"]["notes"] == TC.build_lead(vj, TM120)[0]["notes"]       # lead untouched


def test_echo_responses_in_the_leads_rests_go_to_harm2_inside_phrases():
    phr = []
    back = []
    for r in range(4):
        t = 2.0 + 4.0 * r                                  # one bar of lead, then a one-beat echo
        phr.append(_phrase([_word("la", [_syl("la", t + 0.5 * k, t + 0.45 + 0.5 * k, 60)]) for k in range(4)]))
        back += [_bk(t + 2.3 + 0.4 * k, 0.35, 64 + (k % 2)) for k in range(3)]
    vj = _vj(phr)
    vj["backing"]["notes"] = back
    parts, info = TC.parts_from_vocals(vj, TM120)
    h2 = parts["harm2"]
    assert h2 is not None and len(h2["notes"]) == 12
    spans = [(s, s + d) for s, d in parts["vocals"]["phrases"]]
    assert all(any(a <= n[0] and n[0] + n[1] <= b for a, b in spans) for n in h2["notes"])
    assert info["phrases_extended"] >= 4
    assert h2["notes"][0][3] == TC.PLACEHOLDER                 # no recognised backing words: placeholder


def test_promoted_stack_lead_takes_the_top_voice():
    """Lead stem silent, backing promoted: voices enter one at a time (60, then 64, then 67);
    PART VOCALS (which followed the first voice) moves to the top voice once it sounds, and the
    voices it leaves become HARM2 / HARM3."""
    ws = [_word("ah", [_syl("ah", 2.0 + 1.0 * k, 2.9 + 1.0 * k, 60)]) for k in range(12)]
    vj = _vj([_phrase(ws)])
    vj["summary"] = {"backing_promoted_spans": [[1.5, 14.5]]}
    vj["backing"]["notes"] = [_bk(2.0, 12.0, 60), _bk(6.0, 8.0, 64), _bk(10.0, 4.0, 67)]
    parts, info = TC.parts_from_vocals(vj, TM120)
    lead = parts["vocals"]["notes"]
    assert [n[2] for n in lead[:4]] == [60] * 4 and {n[2] for n in lead[4:8]} == {64} and {n[2] for n in lead[8:]} == {67}
    assert info["pv_top_voice_moves"] == 8
    h2 = parts["harm2"]
    h3 = parts["harm3"]
    assert h2 is not None and {n[2] for n in h2["notes"]} <= {60, 64}
    # while PART VOCALS is on 67, the 64 voice is a harmony again (the doubled stretch only is cut)
    t10 = TM120.sec_to_tick(9.85)
    assert any(n[2] == 64 and n[0] >= t10 for n in h2["notes"])
    assert h3 is not None and {n[2] for n in h3["notes"]} == {60}         # HARM2 above HARM3, fixed per phrase


def test_harmony_coverage_and_harmony_check():
    from types import SimpleNamespace as NS

    from rb3f.vocals import check as K, coverage as C

    hc = C.harmony_coverage({"backing_runs": [[1.0, 5.0], [8.0, 9.0]]}, [(1.0, 3.0)])
    assert hc["backing_sung_s"] == pytest.approx(5.0, abs=0.05)
    assert hc["backing_with_harmony_note_s"] == pytest.approx(2.0, abs=0.1)
    assert hc["backing_without_harmony_note_s"] == pytest.approx(3.0, abs=0.1)
    n = 800
    midi = np.full(n, np.nan)
    voiced = np.zeros(n, bool)
    midi[100:300], voiced[100:300] = 64.0, True
    tk = TM120.sec_to_tick
    h2 = [NS(tick=tk(1.0), dur=tk(2.0) - tk(1.0), pitch=64), NS(tick=tk(2.0), dur=tk(3.0) - tk(2.0), pitch=59),
          NS(tick=tk(5.0), dur=tk(6.0) - tk(5.0), pitch=64)]
    chart = NS(parts={"harm2": NS(notes=h2)})
    r = K.check_harmony(chart, TM120, {"midi": midi, "voiced": voiced})
    assert r["harm2"] == {"ok": 1, "other": 1, "silent": 1, "notes": 3}
    assert r["backing_without_harmony_note_s"] == pytest.approx(0.0, abs=0.05)


# ----------------------------------------------------------------------------- round 7: pasted lyrics form
def test_pasted_form_headers_singers_and_parenthesised_parts(tmp_path):
    f = tmp_path / "lyrics.txt"
    f.write_text("[Verse 1: Ann Lee and Bob Ray]\nla la lu\nlo li (na na)\n\n[Chorus: Ann, Bob, Both]\n"
                 "(nu nu nu)\nla lo\n\n[Ann, Villagers]\nle le (ta ta) le\n", encoding="utf-8")
    ln = L.read_lyrics_txt(f)
    assert [x["words"] for x in ln] == [["la", "la", "lu"], ["lo", "li"], [], ["la", "lo"], ["le", "le", "le"]]
    assert [x["backing"] for x in ln] == [[], [["na", "na"]], [["nu", "nu", "nu"]], [], [["ta", "ta"]]]
    assert [x["response_only"] for x in ln] == [False, False, True, False, False]
    assert ln[0]["section_singers"] == ["ann lee", "bob ray"] and ln[0]["section_label"] == "verse 1"
    assert "both" in ln[3]["section_singers"] and ln[4]["section_singers"] == ["ann", "villagers"]
    assert len({x["section"] for x in ln}) == 3


def test_duet_layout_harm1_singer_a_harm2_singer_b_pv_composite(tmp_path):
    from rb3f.midi_io import read_midi, write_midi
    from rb3f.model import Chart, part_from_json

    def ph(t0, singer, p):
        d = _phrase([_word("la", [_syl("la", t0 + 0.5 * k, t0 + 0.45 + 0.5 * k, p)]) for k in range(4)])
        d["singer"] = singer
        return d
    vj = _vj([ph(2.0, "A", 50), ph(5.0, "B", 62), ph(8.0, "A", 50)])
    # B sings along (her own words) during A's last line
    hl_ph = _phrase([_word("lo", [_syl("lo", 8.0 + 0.5 * k, 8.45 + 0.5 * k, 62)]) for k in range(4)])
    vj["harmony_lines"] = [{"role": "second_singer", "stream": "B", "singer": "B", "phrases": [hl_ph]}]
    parts, info = TC.parts_from_vocals(vj, TM120)
    pv, h1, h2 = parts["vocals"], parts["harm1"], parts["harm2"]
    assert len(pv["notes"]) == 12                                    # composite: always someone to sing
    assert {n[2] for n in h1["notes"]} == {50} and len(h1["notes"]) == 8    # A only
    assert {n[2] for n in h2["notes"]} == {62} and len(h2["notes"]) == 8    # B's turn + her line with A
    assert h1["phrases"] == pv["phrases"] and h2["phrases"] == []
    # the written MIDI keeps HARM1's phrases = PART VOCALS phrases (they cover every HARM2 note)
    ch = Chart(tempo_map=[(0, 120.0)], time_signatures=[(0, 4, 4)])
    for k in ("vocals", "harm1", "harm2"):
        ch.parts[k] = part_from_json(parts[k])
    ch.parts["vocals"].overdrive = list(ch.parts["vocals"].phrases[:1])
    ch.parts["harm1"].overdrive = list(ch.parts["vocals"].overdrive)
    mp = tmp_path / "n.mid"
    write_midi(ch, mp)
    back = read_midi(mp)
    h1b = back.parts.get("harm1")
    assert h1b is not None and [(s.tick, s.dur) for s in h1b.phrases] == [(s.tick, s.dur) for s in back.parts["vocals"].phrases]
    assert [(o.tick, o.dur) for o in h1b.overdrive] == [(o.tick, o.dur) for o in back.parts["vocals"].overdrive]


def test_slow_held_phrase_is_never_a_talky():
    from rb3f.vocals import notes as N

    trk = _track(800)
    t = np.arange(800) * 0.01
    trk["f0"][100:600] = 220.0
    trk["midi"][100:600] = 57.0 + 1.2 * np.sin(2 * np.pi * 6.0 * t[100:600])      # heavy vibrato, no held frames
    trk["db"][100:600] = -22.0
    from rb3f.vocals.pitch import smooth_midi

    trk["midi_s"] = trk["midi"].copy()
    w = {"text": "la", "t0": 1.0, "t1": 6.0, "syllables": [{"text": "la", "join": "", "t0": 1.0, "t1": 6.0, "voiced": True,
                                                            "stable_frac": 0.7, "pitch_spread": 1.0}]}
    ph = [{"t0": 1.0, "t1": 6.0, "words": [w]}]
    N.decide_spoken(ph, trk)
    assert ph[0]["spoken"] is False                      # 0.2 syllables/s: singing, however wobbly


def test_line_spans_and_names_helpers():
    from rb3f.vocals import pipeline as P

    ws = [{"t0": 1.0, "t1": 1.5, "line": 0}, {"t0": 1.6, "t1": 2.0, "line": 0}, {"t0": 3.0, "t1": 3.4, "line": 2}]
    assert P._line_spans(ws) == {0: (1.0, 2.0), 2: (3.0, 3.4)}
    assert P._names({"section_singers": ["ann", "bob", "both"]}) == ["ann", "bob"]


# ----------------------------------------------------------------------------- round 8: RBN authoring rules
def _vchart(phrases_s, notes, od=(), harm2=None, harm3=None, harm1=None, h1_od=None):
    """Chart from seconds at 120 BPM: phrases [(t0, t1)], notes [(t0, t1, pitch, lyric, flags)]."""
    from rb3f.model import Chart, Span, VocalNote, VocalPart

    tk = TM120.sec_to_tick
    mkn = lambda ns: [VocalNote(tk(a), tk(b) - tk(a), p, l, f) for a, b, p, l, f in ns]
    v = VocalPart(phrases=[Span(tk(a), tk(b) - tk(a)) for a, b in phrases_s], notes=mkn(notes))
    v.overdrive = [Span(tk(a), tk(b) - tk(a)) for a, b in od]
    ch = Chart(tempo_map=[(0, 120.0)], time_signatures=[(0, 4, 4)])
    ch.parts["vocals"] = v
    for k, ns in (("harm2", harm2), ("harm3", harm3), ("harm1", harm1)):
        if ns is not None:
            ch.parts[k] = VocalPart(notes=mkn(ns))
    if harm1 is not None:
        ch.parts["harm1"].phrases = list(v.phrases)
        ch.parts["harm1"].overdrive = [Span(tk(a), tk(b) - tk(a)) for a, b in (h1_od if h1_od is not None else od)]
    return ch


def _rules(ch):
    from rb3f.vocals import rbn_rules as R

    return [r for r, *_x in R.issues(ch, TM120)]


def _lines(n, start=1.0, gap=0.2, length=2.0):
    ph, ns = [], []
    t = start
    for k in range(n):
        ph.append((t, t + length))
        ns += [(t + 0.1 + 0.4 * j, t + 0.4 + 0.4 * j, 60, "La" if j == 0 else "la", "") for j in range(4)]
        t += length + gap
    return ph, ns


def test_rbn_overdrive_rules():
    ph, ns = _lines(20, gap=0.2)                        # no deploy gap anywhere until the end
    assert "vocal_od_count" in _rules(_vchart(ph, ns, od=[ph[0]]))                 # 1 OD for 20 phrases: too few
    assert "vocal_od_count" not in _rules(_vchart(ph, ns, od=[ph[2], ph[7], ph[12], ph[16]]))
    assert "vocal_od_late" in _rules(_vchart(ph, ns, od=[ph[2], ph[7], ph[12], ph[19]]))
    ph2, ns2 = _lines(30, gap=0.2)
    ph2 = ph2[:25] + [(a + 1.0, b + 1.0) for a, b in ph2[25:]]          # first deploy gap after phrase 25
    ns2 = [n for n in ns2 if n[0] < ph2[24][1]] + [(a + 1.0, b + 1.0, p, l, f) for a, b, p, l, f in ns2 if a >= ph2[24][1]]
    od = [ph2[k] for k in (1, 6, 11, 16, 21)]
    assert "vocal_od_before_gap" in _rules(_vchart(ph2, ns2, od=od))
    ch = _vchart(ph, ns, od=[ph[2], ph[7]], harm1=ns, h1_od=[ph[2]])
    assert "vocal_od_harm1" in _rules(ch)


def test_rbn_round9_lyric_rules():
    # capitals inside phrases on a word that is lower case elsewhere (3 or more)
    ph = [(1.0, 3.0), (3.2, 5.2)]
    ns = [(1.1, 1.4, 60, "La", ""), (1.5, 1.8, 60, "Lo", ""), (1.9, 2.2, 60, "Lo", ""), (2.3, 2.6, 60, "Lo", ""),
          (3.3, 3.6, 60, "Lo", ""), (3.7, 4.0, 60, "lo", ""), (4.1, 4.4, 60, "I", ""), (4.5, 4.8, 60, "Nu", "")]
    assert "vocal_capital_mid" in _rules(_vchart(ph, ns))
    ok = [(a, b, p, (l if k in (0, 4, 6, 7) else l.lower()), f) for k, (a, b, p, l, f) in enumerate(ns)]
    assert "vocal_capital_mid" not in _rules(_vchart(ph, ok))       # I and a proper noun keep capitals
    # ? / ! on most phrases
    ph, ns = _lines(10)
    ns = [(a, b, p, (l + "!" if k % 4 == 3 else l), f) for k, (a, b, p, l, f) in enumerate(ns)]
    assert "vocal_exclaim_many" in _rules(_vchart(ph, ns))
    ph, ns = _lines(10)
    assert "vocal_exclaim_many" not in _rules(_vchart(ph, ns))
    # a talky phrase of one syllable
    ph, ns = _lines(2)
    ch = _vchart(ph + [(6.0, 7.0)], ns + [(6.1, 6.5, None, "Hey", "#")])
    assert "vocal_talky_short" in _rules(ch)


def test_rbn_round9_harmony_rules():
    ph, ns = _lines(2)
    h2 = [(1.1, 1.4, 64, "La", ""), (1.5, 1.8, 64, "la", "")]
    same = _vchart(ph, ns, harm2=h2, harm3=[(1.1, 1.4, 67, "la$", "")], harm1=ns)
    diff = _vchart(ph, ns, harm2=h2, harm3=[(1.1, 1.4, 67, "nu$", "")], harm1=ns)
    assert "harm_hidden_same" in _rules(same) and "harm_hidden_same" not in _rules(diff)
    # HARM2 markers (its own, else HARM1's as the writer copies them) must hold every harmony note
    out = _vchart(ph, ns, harm2=h2 + [(9.0, 9.3, 64, "ah", "")], harm1=ns)
    assert "harm2_markers" in _rules(out)
    assert "harm2_markers" not in _rules(same)


def test_conversion_lowers_mid_phrase_capitals_merges_single_talkies_and_hides_only_different_words():
    notes = [[0, 100, 60, "La", ""], [200, 100, 60, "Lo", ""], [400, 100, 60, "I'm", ""], [600, 100, 60, "Nu", ""],
             [800, 100, 60, "lo", ""], [1000, 100, 60, "Hey!", ""], [1200, 100, 60, "Lo", ""]]
    assert TC.decap_mid_phrase(notes, [[0, 1, 2, 3], [4, 5, 6]]) == 1
    assert [n[3] for n in notes] == ["La", "lo", "I'm", "Nu", "lo", "Hey!", "Lo"]   # Nu: never lower case
    # a lone talky syllable joins the nearer phrase of the same singer within a bar
    notes = [[0, 200, 60, "La", ""], [300, 200, 60, "la", ""], [800, 200, None, "Hey", "#"], [5000, 200, 60, "Lo", ""]]
    g = [[0, 1], [2], [3]]
    assert TC.merge_single_talkies(notes, g, [None, None, None], 480) == 1 and g == [[0, 1, 2], [3]]
    g = [[0, 1], [2], [3]]
    assert TC.merge_single_talkies(notes, g, ["A", "B", "A"], 480) == 0          # other singer: kept apart
    h2 = [[0, 200, 64, "La", ""], [300, 200, 64, "lo", ""]]
    h3 = [[0, 200, 67, "la$", ""], [300, 200, 67, "nu", ""], [900, 200, 67, "ah$", ""]]
    assert TC.hide_harm3(h2, h3) == 1 and [n[3] for n in h3] == ["la", "nu$", "ah"]


def test_rbn_overdrive_placement_respects_first_deploy_gap():
    from rb3f.chart.overdrive import place_vocal_overdrive

    ph, ns = _lines(30, gap=0.2)
    ch = _vchart(ph, ns)
    place_vocal_overdrive(ch, TM120)
    assert len(ch.parts["vocals"].overdrive) <= 4           # no deploy gap before the end: at most 4 first


def test_rbn_phrase_lyric_and_talky_rules():
    ph = [(1.0, 16.0)]
    ns = [(1.1 + 0.4 * j, 1.4 + 0.4 * j, 60, "La" if j == 0 else "la", "") for j in range(34)]
    assert "vocal_phrase_long" in _rules(_vchart(ph, ns))
    ns = [(1.1, 1.4, 60, "La", ""), (1.5, 1.8, None, "lo", "#"), (1.9, 2.2, None, "lu", "#"), (2.3, 2.6, 60, "li", ""),
          (2.7, 3.0, 60, "le", "")]
    assert "vocal_talky_mix" in _rules(_vchart([(1.0, 3.5)], ns))
    ns = [(1.1, 1.4, 60, "La", ""), (1.5, 1.8, 62, "3", "")]
    assert "vocal_digits" in _rules(_vchart([(1.0, 2.0)], ns))
    # the same word split two ways
    ns = [(1.1, 1.3, 60, "Lo-", ""), (1.4, 1.6, 60, "la", ""), (2.1, 2.3, 60, "Lol-", ""), (2.4, 2.6, 60, "a", "")]
    assert "vocal_split_inconsistent" in _rules(_vchart([(1.0, 1.8), (2.0, 2.8)], ns))
    ns = [(1.1, 1.4, 40, "La", ""), (1.5, 1.8, 75, "la", "")]
    assert "vocal_range_split" in _rules(_vchart([(1.0, 2.0)], ns))
    assert "vocal_range_split" not in _rules(_vchart([(1.0, 2.0)], [(1.1, 1.4, 40, "La%", ""), (1.5, 1.8, 75, "la", "")]))


def test_rbn_harmony_rules():
    ph, ns = _lines(2)
    h2 = [(n[0], n[1], 64, n[3] + "$", "") for n in ns[:2]]                  # hidden while singing alone
    assert "harm_hidden_alone" in _rules(_vchart(ph, ns, harm2=h2))
    h2 = [(n[0], n[1], 55, n[3], "") for n in ns]
    h3 = [(n[0], n[1], 64, n[3], "") for n in ns]                            # HARM3 above HARM2
    assert "harm_order" in _rules(_vchart(ph, ns, harm2=h2, harm3=h3))


def test_range_divider_added_for_wide_parts():
    lo = _phrase([_word("la", [_syl("la", 2.0 + 0.5 * k, 2.4 + 0.5 * k, 40)]) for k in range(4)])
    hi = _phrase([_word("la", [_syl("la", 5.0 + 0.5 * k, 5.4 + 0.5 * k, 75)]) for k in range(4)])
    lo["singer"], hi["singer"] = "A", "B"                  # two singers: no octave move between them
    lead, _m, info = TC.build_lead(_vj([lo, hi]), TM120)
    assert info["range_dividers"] == 1 and lead["notes"][3][3].endswith("%")


def test_response_spans_keep_backing_voices_and_build_follows_entry_order():
    from rb3f.vocals import streams as S

    lead = [{"t0": 1.0, "t1": 2.0, "pitch": 60.0}]
    back = [_bk(1.0, 1.0, 60), _bk(1.0, 1.0, 72)]
    ev, info = S.prepare_events(back, lead)                       # unison / octave with the lead: removed
    assert ev == [] and info["doubling_removed"] == 2
    ev, info = S.prepare_events(back, lead, exempt=[[0.9, 2.1, 3]])  # inside a response span: kept
    assert len(ev) == 2
    # a build: voices enter one at a time; parts follow entry order, not pitch
    ev, _ = S.prepare_events([_bk(1.0, 6.0, 55), _bk(3.0, 4.0, 67)], [])
    st, _ = S.form_streams(ev)
    h2, h3, _i = S.assign(st, [(0.5, 7.5)], entry_order=[(0.9, 7.0)])
    assert [e["pitch"] for e in h2] == [55] and [e["pitch"] for e in h3] == [67]
    h2, h3, _i = S.assign(st, [(0.5, 7.5)])                         # no build: higher stream on HARM2
    assert [e["pitch"] for e in h2] == [67]
    # build span, but the voices are heard one after another (no held chord): rank by pitch
    ev, _ = S.prepare_events([_bk(1.0, 0.5, 55), _bk(3.0, 0.5, 64)], [])
    st, _ = S.form_streams(ev, max_jump=5.0)
    h2, h3, _i = S.assign(st, [(0.5, 7.5)], entry_order=[(0.9, 7.0)])
    assert [e["pitch"] for e in h2] == [64] and [e["pitch"] for e in h3] == [55]


def test_held_note_keeps_its_response_part_when_it_starts_under_the_lead():
    from rb3f.vocals import streams as S

    lead = [{"t0": 1.0, "t1": 2.0, "pitch": 60.0}]
    ev, _ = S.prepare_events([_bk(1.0, 2.0, 72)], lead, exempt=[[2.0, 3.2, 2]])
    # 1.0-2.0 doubles the lead (octave): cut; 2.0-3.0 lies in the response span: kept
    assert [(round(e["t0"], 2), round(e["t1"], 2)) for e in ev] == [(2.0, 3.0)]


def test_harmony_note_across_touching_phrases_moves_the_boundary_or_is_trimmed():
    G = TC.GAP
    # boundary at 1000; next lead note starts at 1600: the boundary moves past the note (ends 1300)
    ph = [[0, 1000], [1000, 1000]]
    lead = [[100, 300, 60, "la", ""], [1600, 200, 62, "lo", ""]]
    h = [[800, 500, 64, "ah", ""]]
    assert TC.fit_boundaries(ph, lead, h) == (1, 0)
    assert ph[0][0] + ph[0][1] == 1300 and ph[1][0] == ph[0][0] + ph[0][1]
    assert sum(ph[1]) == 2000
    # the lead sings on both sides of the boundary: the note is trimmed to its larger side
    ph = [[0, 1000], [1000, 1000]]
    lead = [[700, 300, 60, "la", ""], [1000, 200, 62, "lo", ""]]
    h = [[600, 600, 64, "ah", ""]]
    assert TC.fit_boundaries(ph, lead, h) == (0, 1)
    assert ph == [[0, 1000], [1000, 1000]] and h[0][0] == 600 and h[0][0] + h[0][1] == 1000 - G


def test_lyrics_reader_marks_responses_written_after_the_line(tmp_path):
    f = tmp_path / "lyrics.txt"
    f.write_text("la la (lo lo)\n(nu) le le\n", encoding="utf-8")
    ln = L.read_lyrics_txt(f)
    assert ln[0]["backing_after"] == [True] and ln[1]["backing_after"] == [False]


def test_harm3_above_harm2_in_a_phrase_swaps_parts():
    h2 = [[0, 100, 60, "la", ""], [1000, 100, 70, "lo", ""]]
    h3 = [[200, 100, 67, "la", ""], [1200, 100, 65, "lo", ""]]
    assert TC.order_harmonies(h2, h3, [(0, 900), (900, 1900)]) == 1
    assert [n[2] for n in h2] == [67, 70] and [n[2] for n in h3] == [60, 65]


# ----------------------------------------------------------------------------- two recognisers (asrmerge)
def _ww(toks, t=1.0, d=0.3, p=0.9):
    return [{"w": " " + x, "t0": round(t + i * d, 3), "t1": round(t + i * d + d * 0.9, 3), "p": p} for i, x in enumerate(toks)]


def test_whisper_loop_needs_more_words_than_the_audio_holds():
    from rb3f.vocals import asrmerge as AM

    toks = ["la", "lo"] * 6 + ["nu"]
    assert AM.loop_runs(toks) == [(0, 12)]
    ws = _ww(toks, d=0.1)
    assert AM.whisper_loops(ws, lambda a, b: 2) == set(range(12))        # 12 words, 2 sung notes: a loop
    assert AM.whisper_loops(ws, lambda a, b: 12) == set()                # a real refrain: kept
    assert AM.loop_runs(["la", "lo", "nu", "li"]) == []


def test_merge_clip_prefers_qwen_text_with_whisper_times_and_flags():
    from rb3f.vocals import asrmerge as AM

    wh = _ww(["ka", "lo", "mi", "nu"], t=1.0)
    qw = _ww(["ka", "la", "mi", "nu"], t=5.0, p=0.8)                     # Qwen times are estimates
    out, st = AM.merge_clip(wh, qw, False, set(), 0.0, 10.0)
    assert [AM.norm(w["w"]) for w in out] == ["ka", "la", "mi", "nu"]
    assert [w["agree"] for w in out] == [True, False, True, True]
    assert out[0]["t0"] == wh[0]["t0"] and out[2]["t0"] == wh[2]["t0"]  # anchored on Whisper's times
    assert wh[0]["t1"] <= out[1]["t0"] < out[2]["t0"] and out[1].get("t_est")
    assert st["agree"] == 3 and st["flagged"] == 1


def test_merge_clip_uses_whisper_for_a_collapsed_refrain_and_repetition_fix():
    from rb3f.vocals import asrmerge as AM

    wh = _ww(["ka", "lo", "mi", "mi", "mi", "mi", "mi", "nu"])
    qw = _ww(["ka", "lo", "nu"])
    out, st = AM.merge_clip(wh, qw, False, set(), 0.0, 10.0)
    assert len(out) == 8 and st["deletion_runs"] == 1 and st["from_whisper"] == 5
    out, st = AM.merge_clip(wh, qw, True, set(), 0.0, 10.0)               # Qwen's collapse fired
    assert len(out) == 8 and all(w["src"] == "whisper" for w in out) and st["agree"] == 3
    loops = set(range(2, 7))                                              # ... unless Whisper looped there
    out, st = AM.merge_clip(wh, qw, False, loops, 0.0, 10.0)
    assert [AM.norm(w["w"]) for w in out] == ["ka", "lo", "nu"]


def test_merge_keeps_whisper_segments_and_passes_qwen_words_through_the_filter():
    from rb3f.vocals import asrmerge as AM
    from rb3f.vocals import words as W

    whisper = {"clips": [[0.0, 10.0], [10.0, 20.0]],
               "segments": [{"t0": 1.0, "t1": 3.0, "clip": 0, "avg_logprob": -1.6, "no_speech_prob": 0.1,
                             "compression_ratio": 1.2, "words": _ww(["ka", "lo"], t=1.0)},
                            {"t0": 3.0, "t1": 6.0, "clip": 0, "avg_logprob": -0.2, "no_speech_prob": 0.1,
                             "compression_ratio": 1.2, "words": _ww(["mi", "nu"], t=3.2)}]}
    qwen = {"clips": whisper["clips"], "segments": [
        {"clip": 0, "t0": 0.0, "t1": 10.0, "repetition_fixed": False, "words": _ww(["ka", "le", "mi", "nu"], t=4.0)},
        {"clip": 1, "t0": 10.0, "t1": 20.0, "repetition_fixed": False, "words": _ww(["so", "fa"], t=12.0)}]}
    res, st = AM.merge(whisper, qwen, lambda a, b: 10)
    assert [len(s["words"]) for s in res["segments"]] == [2, 2, 2]       # clip 1: a segment from Qwen alone
    ws = W.words_from_asr(res)
    assert len(ws) == 6                                                  # the low-logprob segment is not dropped
    assert [w.get("agree") for w in ws] == [True, False, True, True, False, False]
    assert st["flagged"] == 3 and st["agree"] == 3


def test_flagged_windows_and_missing_second_recogniser(tmp_path, monkeypatch):
    from rb3f.vocals import asr, asrmerge as AM

    ws = [{"t0": float(t), "t1": t + 0.3, "agree": t % 3 != 0 or t > 30} for t in range(60)]
    win = AM.flagged_windows(ws, min_share=0.3)
    assert win and win[0][0] == 0.0 and all(w[1] <= 40.0 for w in win)
    monkeypatch.setattr(asr, "asr2_paths", lambda: (tmp_path / "missing.exe", tmp_path / "nomodel"))
    assert asr.transcribe_qwen(None, np.zeros(16000, dtype=np.float32), [[0.0, 1.0]]) is None


def test_merge_places_clipless_whisper_segments_by_time():
    from rb3f.vocals import asrmerge as AM

    whisper = {"clips": [[0.0, 10.0]], "segments": [{"t0": 1.0, "t1": 3.0, "avg_logprob": -0.2,
                                                       "words": _ww(["ka", "lo"], t=1.0)}]}
    qwen = {"segments": [{"clip": 0, "words": _ww(["ka", "lo"], t=6.0)}]}
    res, st = AM.merge(whisper, qwen, lambda a, b: 10)
    assert st["agree"] == 2 and res["segments"][0]["words"][0]["t0"] == 1.0


def test_whisper_loop_is_cut_to_the_sung_notes():
    from rb3f.vocals import asrmerge as AM

    ws = _ww(["la", "lo"] * 10, d=0.1)
    kept, cut = AM.trim_loops(ws, lambda a, b: 6)
    assert len(kept) == 6 and cut == 14 and [AM.norm(w["w"]) for w in kept] == ["la", "lo"] * 3
    assert kept[-1]["t1"] <= ws[-1]["t1"] + 1e-6



def test_moved_boundary_never_leaves_a_lead_note_before_its_phrase():
    # regression (baby_its_cold_outside / evil_woman): phrases 1/64 apart, the next lead note right
    # after the straddling harmony note - the old move put the next phrase start 15 ticks after it
    G = TC.GAP
    ph = [[0, 1000], [1000 + G, 1000]]
    lead = [[100, 300, 60, "La", ""], [1300 + G, 200, 62, "Lo", ""]]
    h = [[800, 500, 64, "ah", ""]]
    TC.fit_boundaries(ph, lead, h)
    for n in lead + h:
        assert TC._enclosed(ph, n), (n, ph)
    assert ph[0][0] + ph[0][1] <= ph[1][0]


def test_enclose_notes_extends_or_pulls_markers_and_parts_keep_the_invariant():
    ph = [[0, 1000], [1500, 1000]]
    notes = [[900, 300, 60, "la", ""],          # runs past the end: the end grows
             [1400, 200, 60, "Lo", ""],         # starts in the rest before a phrase: its start comes back
             [2600, 100, 60, "lu", ""]]         # after the last phrase: that phrase grows
    assert TC.enclose_notes(ph, notes) == (3, 0)
    assert all(TC._enclosed(ph, n) for n in notes)
    assert ph == [[0, 1200], [1400, 1300]]
    # the conversion's output always satisfies it
    lead_ph = [_phrase([_word("la", [_syl("la", 2.0 + k * 0.5, 2.4 + k * 0.5, 60)]) for k in range(8)]),
               _phrase([_word("lo", [_syl("lo", 7.0 + k * 0.5, 7.4 + k * 0.5, 62)]) for k in range(8)])]
    vj = _vj(lead_ph)
    # a response held across the rest between the two lines (harmony across the boundary)
    vj["backing"]["notes"] = [{"t": 5.6 + k * 0.5, "dur": 0.45, "pitch": 67, "conf": 0.8} for k in range(4)] +                              [{"t": 2.0 + k * 0.5, "dur": 0.4, "pitch": 64, "conf": 0.8} for k in range(16)]
    parts, info = TC.parts_from_vocals(vj, TM120)
    ph = parts["vocals"]["phrases"]
    assert all(TC._enclosed(ph, n) for k in ("vocals", "harm1", "harm2", "harm3") if parts.get(k)
               for n in parts[k]["notes"])
    assert info["phrase_invariant_unresolved"] == 0


# ----------------------------------------------------------------------------- vocal overdrive vs notes (jersey_giant)
def test_moved_boundary_keeps_the_last_lead_note_off_the_next_phrase_start():
    # regression (jersey_giant): touching phrases, the harmony note starts where the last lead note
    # ends - the boundary moved onto that point, so overdrive on the next phrase began as a note ended
    ph = [[0, 1000], [1000, 1000]]
    lead = [[100, 290, 60, "La", ""], [1100, 200, 62, "Lo", ""]]
    h = [[390, 800, 64, "ah", ""]]
    TC.fit_boundaries(ph, lead, h)
    starts = [p[0] for p in ph]
    assert not any(n[0] < s <= n[0] + n[1] for n in lead for s in starts)


def test_clear_phrase_starts_shortens_a_note_ending_on_the_next_marker():
    ph = [[0, 1000], [1000, 1000]]
    notes = [[700, 300, 60, "la", ""], [1000, 200, 62, "Lo", ""]]
    assert TC.clear_phrase_starts(ph, notes) == 1
    assert notes[0][0] + notes[0][1] == 1000 - TC.EDGE and notes[1][0] == 1000


def _od_chart(note_end):
    ch = _vchart([(1.0, 2.0), (2.0, 3.0)], [(1.1, note_end, 60, "La", ""), (2.0, 2.4, 62, "Lo", "")], od=[(2.0, 3.0)])
    return ch


def test_validator_rejects_overdrive_that_begins_during_a_note():
    import tempfile
    from pathlib import Path

    from rb3f.midi_io import write_midi
    from rb3f.validate import Issues, check_raw_midi
    from rb3f.vocals.rbn_rules import od_edge_issues

    bad, good = _od_chart(2.0), _od_chart(1.9)              # a note ending exactly at the overdrive start
    assert [r for r, *_ in od_edge_issues(bad.parts)] == ["vocal_od_during_note"]
    assert od_edge_issues(good.parts) == []
    off = _vchart([(1.0, 2.0), (2.0, 3.0)], [(1.1, 1.9, 60, "La", ""), (2.0, 2.4, 62, "Lo", "")], od=[(2.0, 2.8)])
    assert [r for r, *_ in od_edge_issues(off.parts)] == ["vocal_od_phrase"]
    for ch, n_err in ((bad, 1), (good, 0)):                 # as a hard error on the written MIDI (HARM1 too)
        ch.parts["harm2"] = _vchart([(1.0, 2.0)], [(1.1, 1.5, 64, "ah", "")]).parts["vocals"]
        ch.parts["harm2"].phrases, ch.parts["harm2"].overdrive = [], []
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "n.mid"
            write_midi(ch, mp)
            I = Issues(TM120)
            check_raw_midi(mp, I)
        od = [e for e in I.errors if e["rule"].startswith("vocal_od")]
        assert len(od) == 2 * n_err and ({e["part"] for e in od} == ({"vocals", "harm1"} if n_err else set()))


def test_vocal_overdrive_placement_skips_a_phrase_whose_start_a_note_still_sounds():
    from rb3f.chart.overdrive import place_vocal_overdrive

    ph, ns = _lines(10, gap=0.0)
    ch = _vchart(ph, ns)
    place_vocal_overdrive(ch, TM120)
    first = {o.tick for o in ch.parts["vocals"].overdrive}
    k = next(i for i, s in enumerate(sorted(ch.parts["vocals"].phrases, key=lambda s: s.tick)) if s.tick in first)
    st = sorted(ch.parts["vocals"].phrases, key=lambda s: s.tick)[k].tick
    # make the previous phrase's last note end exactly on that start
    vn = ch.parts["vocals"].notes
    i = max((j for j, n in enumerate(vn) if n.tick < st), key=lambda j: vn[j].tick)
    vn[i] = vn[i]._replace(dur=st - vn[i].tick)
    place_vocal_overdrive(ch, TM120)
    assert st not in {o.tick for o in ch.parts["vocals"].overdrive}
