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


def test_harmony_parts_share_lead_timing_and_hide_harm3_lyrics():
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
    assert all(n[3].endswith("$") for n in h3["notes"])
    assert not any(n[3].endswith("$") for n in h2["notes"])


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
