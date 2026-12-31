"""Rock Band Network vocal / harmony authoring rules as validator checks (round 8).

Source: the RBN authoring docs (Vocal_Authoring, Harmony_Authoring, Overdrive_and_Big_Rock_Endings,
Lyrics_and_Spelling) as summarised in research/vocals_options_survey.md (c). Every check was run
over the 115 Harmonix charts (`corpus_rates()`); a rule Harmonix itself breaks often stays a
warning with a tolerance (see VOCALS_NOTES §15 for the measured rates). All messages carry positions
and counts only, never lyric text.

`check(chart, tm, I)` is called by rb3f.validate (mode "full"); `issues(chart, tm)` returns
[(rule, message, part, tick)] for tests and the corpus run.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

ACTIVATION_GAP_S = 0.6           # a rest this long between phrases is an overdrive deploy point
OD_BEFORE_FIRST_GAP = 4
OD_LAST_BARS = 8
OD_PER_PHRASES = (8.0, 3.0)      # one OD phrase per 3..8 phrases (docs: about 1 per 5)
PHRASE_MAX_BEATS = 24.0          # 6 bars at 4/4 (Harmonix: 39 % of charts have a phrase > 4 bars / 24 syl)
PHRASE_MAX_SYL = 32
RANGE_SPLIT_ST = 30              # > 2.5 octaves on PART VOCALS without a `%` divider
TALKY_MIX_OK = 1                 # talky words allowed at a phrase's first / last word only
CAPITAL_MID_MIN = 3              # mid-phrase capitals on words written lower case elsewhere (Harmonix: 1-2 slip through)
EXCLAIM_SHARE, EXCLAIM_MIN = 0.3, 6   # ? / ! on more than 30 % of phrases (Harmonix 95th pct: 0.3 per phrase)
_ALWAYS_CAP = {"i", "i'm", "i'll", "i've", "i'd", "o"}


def _sec(tm, t):
    return tm.tick_to_sec(t)


def _notes(p):
    return sorted(p.notes, key=lambda n: n.tick) if p is not None else []


def _phr(p):
    return sorted(p.phrases, key=lambda s: s.tick) if p is not None else []


def _is_talky(n) -> bool:
    return n.pitch is None or any(c in (n.flags or "") for c in "#^")


def _core(lyr: str) -> str:
    return (lyr or "").rstrip("$%#^").rstrip("-=")


def _word(lyr: str) -> str:
    return re.sub(r"[^a-z']", "", _core(lyr).lower())


def _eff_h2_markers(chart):
    """The HARM2 phrase markers as written: its own, else HARM1's (else PART VOCALS'), which is
    what rb3f.midi_io writes when chart.json leaves HARM2's markers empty."""
    for k in ("harm2", "harm1", "vocals"):
        p = chart.parts.get(k)
        if p is not None and p.phrases:
            return p.phrases
    return []


def issues(chart, tm) -> list[tuple[str, str, str | None, int | None]]:
    out: list[tuple[str, str, str | None, int | None]] = []
    v = chart.parts.get("vocals")
    if v is None or not v.notes:
        return out
    ph = _phr(v)
    notes = _notes(v)
    starts = [n.tick for n in notes]

    # ---------------------------------------------------------------- overdrive
    od = sorted(v.overdrive, key=lambda s: s.tick)
    if ph:
        n_od = len(od)
        lo, hi = len(ph) / OD_PER_PHRASES[0], len(ph) / OD_PER_PHRASES[1]
        if od and not (lo <= n_od <= hi + 1):
            out.append(("vocal_od_count", f"{n_od} vocal overdrive phrases for {len(ph)} phrases (about 1 per 5)", "vocals", None))
        last_bar = tm.bar_of(max(n.tick + n.dur for n in notes))
        for o in od:
            if tm.bar_of(o.tick + o.dur) > last_bar - OD_LAST_BARS:
                out.append(("vocal_od_late", "vocal overdrive in the last 8 bars", "vocals", o.tick))
        # deploy points: gaps between consecutive phrases
        first_gap = None
        for a, b in zip(ph, ph[1:]):
            if _sec(tm, b.tick) - _sec(tm, a.tick + a.dur) > ACTIVATION_GAP_S:
                first_gap = a.tick + a.dur
                break
        if first_gap is None:
            first_gap = ph[-1].tick + ph[-1].dur          # no deploy point at all
        if od:
            before = sum(1 for o in od if o.tick + o.dur <= first_gap)
            if before > OD_BEFORE_FIRST_GAP:
                out.append(("vocal_od_before_gap", f"{before} overdrive phrases before the first deploy gap (max 4)",
                            "vocals", od[0].tick))
    h1 = chart.parts.get("harm1")
    if h1 is not None and h1.notes and od:
        if sorted((o.tick, o.dur) for o in h1.overdrive) != [(o.tick, o.dur) for o in od]:
            out.append(("vocal_od_harm1", "HARM1 overdrive differs from PART VOCALS overdrive", "harm1", None))

    # ---------------------------------------------------------------- phrases
    for s in ph:
        i0, i1 = np.searchsorted(starts, s.tick), np.searchsorted(starts, s.tick + s.dur)
        inside = notes[i0:i1]
        syl = sum(1 for n in inside if "+" not in (n.flags or "") and n.lyric != "+")
        if s.dur / tm.tpq > PHRASE_MAX_BEATS or syl > PHRASE_MAX_SYL:
            out.append(("vocal_phrase_long", f"phrase of {s.dur / tm.tpq:.1f} beats / {syl} syllables "
                        "(about one breath, must fit the static view)", "vocals", s.tick))
        # (the docs' 1/64-1/128 marker-to-note gap is NOT checked: 35 % of Harmonix charts start
        # markers exactly on their first note, 302 times)
        # talkies mixed into a pitched phrase away from its first / last word
        if inside:
            words, cur = [], []
            for n in inside:
                cur.append(n)
                if not _core(n.lyric) or not (n.lyric or "").rstrip("$%#^").endswith(("-", "=")):
                    words.append(cur)
                    cur = []
            if cur:
                words.append(cur)
            tk = [all(_is_talky(n) for n in w) for w in words]
            if any(tk) and not all(tk):
                mid = [k for k, t in enumerate(tk) if t and 0 < k < len(tk) - 1]
                if len(mid) >= 2:                      # Harmonix: 25 % of charts have one such word
                    out.append(("vocal_talky_mix", f"{len(mid)} talky words inside a pitched phrase", "vocals", s.tick))

    # ---------------------------------------------------------------- lyrics
    pitched = [n.pitch for n in notes if not _is_talky(n)]
    if pitched and max(pitched) - min(pitched) > RANGE_SPLIT_ST and not any("%" in (n.lyric or "") for n in notes):
        out.append(("vocal_range_split", f"range {max(pitched) - min(pitched)} st without a % divider", "vocals", None))
    splits = defaultdict(set)
    word, toks, t0 = "", [], None
    for n in notes:
        lyr = (n.lyric or "").rstrip("$%#^")
        if lyr == "+" or "+" in (n.flags or ""):
            continue
        core = lyr.rstrip("-=")
        if t0 is None:
            t0 = n.tick
        toks.append(re.sub(r"[^a-z']", "", core.lower()))
        if not lyr.endswith(("-", "=")):
            w = "".join(toks)
            if len(toks) >= 1 and w:
                splits[w].add(tuple(toks))
            toks, t0 = [], None
    n_incons = sum(1 for w, s in splits.items() if len(s) > 1)
    if n_incons:
        out.append(("vocal_split_inconsistent", f"{n_incons} words split into syllables differently where they recur",
                    "vocals", None))
    for n in notes:
        if re.search(r"\d", n.lyric or ""):
            out.append(("vocal_digits", "lyric contains a digit (spell numbers out)", "vocals", n.tick))
    # capitals: only the first syllable of a phrase, proper nouns (never lower case in the song),
    # I and its contractions, and the word after a mid-phrase ? or !
    lower_words = {_word(n.lyric) for n in notes if (n.lyric or "")[:1].islower()}
    n_mid = 0
    first_mid = None
    q_phr = 0
    for s in ph:
        ins = [n for n in notes if s.tick <= n.tick < s.tick + s.dur and n.lyric and n.lyric != "+"
               and "+" not in (n.flags or "")]
        q_phr += any(re.search(r"[?!]", n.lyric) for n in ins)
        for prev, n in zip(ins, ins[1:]):
            c = next((x for x in n.lyric if x.isalpha()), "")
            pl = prev.lyric.rstrip("$%#^")
            if (c.isupper() and _word(n.lyric) in lower_words and _word(n.lyric) not in _ALWAYS_CAP
                    and not pl.endswith(("?", "!", "-", "="))):
                n_mid += 1
                first_mid = n.tick if first_mid is None else first_mid
        talky = [n for n in ins if _is_talky(n)]
        if len(ins) == 1 and talky:
            out.append(("vocal_talky_short", "a talky phrase of one syllable (too little to score)", "vocals", s.tick))
    if n_mid >= CAPITAL_MID_MIN:
        out.append(("vocal_capital_mid", f"{n_mid} capitalised syllables inside phrases (words written in lower "
                    "case elsewhere in the song)", "vocals", first_mid))
    if ph and q_phr >= EXCLAIM_MIN and q_phr > EXCLAIM_SHARE * len(ph):
        out.append(("vocal_exclaim_many", f"? or ! in {q_phr} of {len(ph)} phrases (use them sparingly)", "vocals", None))

    # ---------------------------------------------------------------- harmonies
    h2, h3 = chart.parts.get("harm2"), chart.parts.get("harm3")
    for name, p in (("harm2", h2), ("harm3", h3)):
        if p is None:
            continue
        if p.percussion:
            out.append(("harm_percussion", "percussion notes in a harmony part", name, None))
        if name == "harm3" and p.phrases:
            out.append(("harm3_phrases", "HARM3 has phrase markers (it should have none)", name, None))
        other = h3 if name == "harm2" else h2
        on = _notes(other)
        for n in _notes(p):
            if (n.lyric or "").endswith("$"):
                at = [m for m in on if m.tick < n.tick + max(1, n.dur) and n.tick < m.tick + max(1, m.dur)]
                if not at:
                    out.append(("harm_hidden_alone", "lyric hidden ($) on a harmony part singing alone", name, n.tick))
                elif (name == "harm3" and _core(n.lyric) != "+" and
                      any(_word(m.lyric) == _word(n.lyric) and _core(m.lyric) != "+" for m in at)):
                    # the docs: `$` only where HARM2 and HARM3 sing different words at once
                    out.append(("harm_hidden_same", "HARM3 lyric hidden ($) while HARM2 sings the same word",
                                name, n.tick))
    marks = _eff_h2_markers(chart)
    for name, p in (("harm2", h2), ("harm3", h3)):
        if p is not None and p.notes and marks:
            k = sum(1 for n in p.notes if not any(s.tick <= n.tick < s.tick + s.dur for s in marks))
            if k:
                out.append(("harm2_markers", f"{k} {name.upper()} notes start outside the HARM2 phrase markers "
                            "(they shift the harmony lyrics)", name, None))
    if h2 is not None and h3 is not None and h2.notes and h3.notes:
        for s in ph:
            a = [n.pitch for n in h2.notes if s.tick <= n.tick < s.tick + s.dur and n.pitch is not None]
            b = [n.pitch for n in h3.notes if s.tick <= n.tick < s.tick + s.dur and n.pitch is not None]
            if a and b and np.median(a) < np.median(b) - 1:
                out.append(("harm_order", "HARM3 sits above HARM2 in this phrase (HARM2 is usually the high part)",
                            "harm2", s.tick))
    return out


HARD = set()                     # none of these is a compiler error; all are warnings


def check(chart, tm, I) -> dict:
    cnt: dict[str, int] = defaultdict(int)
    for rule, msg, part, tick in issues(chart, tm):
        cnt[rule] += 1
        (I.err if rule in HARD else I.warn)(rule, msg, part, None, tick)
    return dict(cnt)


def corpus_rates(author: str = "Harmonix") -> dict:
    """Share of the corpus charts that trigger each rule (and issues per chart)."""
    import json
    import os

    from rb3f import config
    from rb3f.midi_io import read_midi
    from rb3f.timing import TempoMap

    lib = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
    files = [config.CORPUS / "mid" / os.path.basename(x["mid"]) for x in lib if x.get("mid") and x.get("author") == author]
    charts, hit, tot = 0, defaultdict(int), defaultdict(int)
    for f in files:
        try:
            ch = read_midi(str(f))
        except Exception:
            continue
        if ch.parts.get("vocals") is None:
            continue
        charts += 1
        seen = defaultdict(int)
        for rule, *_x in issues(ch, TempoMap.from_chart(ch)):
            seen[rule] += 1
        for r, k in seen.items():
            hit[r] += 1
            tot[r] += k
    return {"charts": charts, "rules": {r: {"charts_hit": hit[r], "share": round(hit[r] / max(1, charts), 3),
                                            "issues": tot[r]} for r in sorted(hit)}}


def od_edge_issues(parts) -> list[tuple[str, str, str, int]]:
    """Vocal overdrive the RB compiler (Magma) rejects, for PART VOCALS and each HARM part as
    written: an overdrive span that is not exactly one of the part's phrase markers, and overdrive
    that begins or ends while a note sounds (a note ending exactly at the overdrive start counts:
    Magma's "begins during a note"; Harmonix has none in 1479 overdrive phrases). Hard errors on
    our charts. Harmonix's own MIDI (another toolchain) has 109 of 1028 PART VOCALS overdrive spans
    off a phrase marker and 3 ending inside a note, so in corpus mode those two are warnings; the
    start rule stays hard everywhere.
    `parts`: {name: VocalPart} (a Chart's .parts, or the tracks of a written MIDI)."""
    out = []
    for name in ("vocals", "harm1", "harm2", "harm3"):
        p = parts.get(name)
        if p is None or not p.overdrive:
            continue
        spans = {(s.tick, s.dur) for s in p.phrases}
        notes = [(n.tick, n.tick + max(1, n.dur)) for n in p.notes]
        for o in p.overdrive:
            a, b = o.tick, o.tick + o.dur
            if (o.tick, o.dur) not in spans:
                out.append(("vocal_od_phrase", "vocal overdrive is not exactly a phrase marker of this part", name, a))
            if any(s < a <= e for s, e in notes):
                out.append(("vocal_od_during_note", "vocal overdrive begins during a note (a note sounds at, or "
                            "ends exactly on, its start)", name, a))
            if any(s < b < e for s, e in notes):
                out.append(("vocal_od_end_in_note", "vocal overdrive ends during a note", name, b))
    return out
