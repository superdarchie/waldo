"""Practice sections and the global EVENTS (`[music_start]`, `[music_end]`, `[end]`).

Practice sections: `analysis/sections.json` labels -> names from the engine's list
(research/rb3_practice_sections_all.txt): intro -> prc_intro (prc_intro_a/_b.. if repeated),
verse -> prc_verse_1.., prechorus -> prc_prechorus_1.., chorus -> prc_chorus_1..,
bridge -> prc_bridge (prc_bridge_1.. if repeated), solo -> prc_gtr_solo(_1..),
interlude -> prc_interlude(_1..), break -> prc_break(_1..), outro -> prc_outro (_a/_b..).
Verses/choruses of 16+ bars are split into 8-bar practice chunks (`prc_chorus_2a`, `_2b`, ...).
Every name is checked against the list; an unknown one falls back to its base name.

`[end]`: on a beat (a bar line when one fits), at least one beat after the last gem and after
`[music_end]`, after the audio's last music when possible, and at least 2 s before the end of the
audio file (DESIGN §7). The BEAT track (written by midi_io) then ends one beat before it.
"""
from __future__ import annotations

from collections import Counter

from rb3f.model import Chart, Events
from rb3f.timing import TempoMap

LABEL_BASE = {"intro": "intro", "verse": "verse", "prechorus": "prechorus", "pre_chorus": "prechorus",
              "chorus": "chorus", "bridge": "bridge", "solo": "gtr_solo", "interlude": "interlude",
              "break": "break", "outro": "outro", "instrumental": "interlude"}
NUMBERED = {"verse", "chorus", "prechorus"}            # always _1, _2, ...
NUMBER_IF_REPEATED = {"bridge", "gtr_solo", "interlude", "break"}
LETTERED = {"intro", "outro"}                           # _a, _b when repeated
SPLIT_BARS = 16
CHUNK_BARS = 8
END_TAIL_SEC = 2.0
END_MARGIN_SEC = 0.05
END_BEATS_AFTER = 4             # [end] at least this many beats after the last gem (bar line next)


def _valid() -> set:
    from rb3f.validate import valid_section_names

    return valid_section_names()


def section_name(base: str, idx: int, total: int, chunk: int | None = None) -> str:
    names = _valid()
    letters = "abcd"
    if base in NUMBERED or (base in NUMBER_IF_REPEATED and total > 1):
        cands = [f"prc_{base}_{idx}" + (letters[chunk] if chunk is not None else "")]
        if idx > 9:
            cands.append(f"prc_{base}_9" + letters[min(3, idx - 9)])
        cands.append(f"prc_{base}_{idx}")
    elif base in LETTERED and total > 1:
        cands = [f"prc_{base}_{letters[min(idx - 1, 3)]}"]
    else:
        cands = [f"prc_{base}" + (f"_{letters[chunk]}" if chunk is not None else "")]
    cands.append(f"prc_{base}")
    for c in cands:
        if not names or c in names:
            return c
    return "prc_verse" if "prc_verse" in names else cands[-1]


def neutral_names(groups: list) -> list[str]:
    """Lettered practice names for neutral sections: same material (group) = same letter,
    numbered per occurrence (`prc_a1`, `prc_b1`, `prc_a2`, ...). Used for `section` labels in
    sections.json files that carry no `prc` name."""
    names = _valid()
    letters = "abcdefghijklmnopqrstuvwxyz"
    letter_of: dict = {}
    seen: Counter = Counter()
    out = []
    for g in groups:
        if g not in letter_of:
            letter_of[g] = letters[min(len(letter_of), len(letters) - 1)]
        lt = letter_of[g]
        seen[lt] += 1
        n = min(seen[lt], 9)
        cand = f"prc_{lt}{n}"
        out.append(cand if (not names or cand in names) else "prc_verse")
    return out


def make_sections(sections: list[dict], tm: TempoMap) -> list[list]:
    """sections.json entries -> chart.json [[tick, "prc_..."]] (bar-aligned, valid names).

    Entries written by the current `audio/sections.py` carry `prc`, a practice name that is
    already numbered, lettered for continuations and cut to Harmonix lengths: it is used as it
    is (no re-numbering, no splitting). Older files without `prc` keep the label-based naming
    below; their neutral `section` labels get lettered names (`prc_a1` ...)."""
    from rb3f.chart.drums import section_bars

    rows = section_bars(sections, tm)
    if not rows:
        return []
    src = sections.get("sections", []) if isinstance(sections, dict) else sections
    if src and isinstance(src[0], dict) and len(src) == len(rows) and any(s.get("prc") for s in src):
        names = _valid()
        neutral_iter = iter(neutral_names([s.get("group") for s in src
                                           if str(s.get("label", "")).lower() == "section" and not s.get("prc")]))
        out = []
        for r, s in zip(rows, src):
            nm = str(s.get("prc") or "").lower()
            if not nm or (names and nm not in names):
                lab = str(s.get("label", "")).lower()
                nm = next(neutral_iter) if lab == "section" else section_name(LABEL_BASE.get(lab, "verse"), 1, 1)
            out.append([tm.bar_start_tick(r["bar0"]), nm])
        ded = []
        for t, n in sorted(out, key=lambda x: x[0]):
            if ded and ded[-1][0] == t:
                continue
            ded.append([int(t), n])
        return ded
    labels = [str(r["label"]).lower() for r in rows]
    if "section" in labels:                 # neutral labels in a file without `prc` names
        groups = [r.get("group") for r, lab in zip(rows, labels) if lab == "section"]
        it = iter(neutral_names(groups))
        neutral = {i: next(it) for i, lab in enumerate(labels) if lab == "section"}
    else:
        neutral = {}
    bases = [LABEL_BASE.get(lab, "verse") for lab in labels]
    totals = Counter(bases)
    seen: Counter = Counter()
    out = []
    for i, (r, base) in enumerate(zip(rows, bases)):
        if i in neutral:
            out.append([tm.bar_start_tick(r["bar0"]), neutral[i]])
            continue
        seen[base] += 1
        nbars = r["bar1"] - r["bar0"]
        if base in ("verse", "chorus") and nbars >= SPLIT_BARS:
            n_chunks = min(4, nbars // CHUNK_BARS)
            for k in range(n_chunks):
                bar = r["bar0"] + k * CHUNK_BARS
                out.append([tm.bar_start_tick(bar), section_name(base, seen[base], totals[base], k)])
        else:
            out.append([tm.bar_start_tick(r["bar0"]), section_name(base, seen[base], totals[base])])
    # one name per tick, strictly increasing
    ded = []
    for t, n in sorted(out):
        if ded and ded[-1][0] == t:
            continue
        ded.append([int(t), n])
    return ded


def fallback_sections(tm: TempoMap, first_tick: int, last_tick: int) -> list[list]:
    """No sections.json: intro / verse / chorus blocks of 8 bars so practice mode works."""
    b0, b1 = tm.bar_of(first_tick), tm.bar_of(last_tick)
    out = [[tm.bar_start_tick(b0), "prc_intro"]]
    k, kind = 1, 0
    for b in range(b0 + 4, b1, 8):
        base = ("verse", "chorus")[kind % 2]
        out.append([tm.bar_start_tick(b), section_name(base, k, 2)])
        if kind % 2:
            k += 1
        kind += 1
    return out


def choose_end(tm: TempoMap, last_tick: int, audio_sec: float | None, music_end_sec: float | None) -> tuple[int, list]:
    """[end] tick and notes. Never closer than END_TAIL_SEC to the end of the audio."""
    notes = []
    # corpus: [music_end] -> [end] p50 8 beats (4.0 s); aim there, the audio tail permitting
    lo = last_tick + END_BEATS_AFTER * tm.beat_len_at(last_tick)
    hi0 = tm.sec_to_tick(audio_sec - END_TAIL_SEC - END_MARGIN_SEC) if audio_sec else None
    if hi0 is not None and lo > hi0:
        lo = max(last_tick + tm.beat_len_at(last_tick), hi0 - 4 * tm.beat_len_at(last_tick))
    if music_end_sec:
        lo = max(lo, tm.sec_to_tick(min(music_end_sec + 0.5,
                                        (audio_sec - END_TAIL_SEC - END_MARGIN_SEC) if audio_sec else 1e9)))
    hi = tm.sec_to_tick(audio_sec - END_TAIL_SEC - END_MARGIN_SEC) if audio_sec else None
    # beats from lo onwards
    bar = tm.bar_of(lo)
    best_beat = None
    for b in range(bar, bar + 64):
        for t in tm.beat_ticks_in_bar(b):
            if t < lo:
                continue
            if hi is not None and t > hi:
                break
            if t == tm.bar_start_tick(b):
                return t, notes
            if best_beat is None:
                best_beat = t
        if hi is not None and tm.bar_start_tick(b) > hi:
            break
        if best_beat is not None and tm.bar_start_tick(b + 1) - best_beat > 2 * 1920:
            break
    if best_beat is not None:
        notes.append("no bar line fits before the audio tail; [end] on a beat")
        return best_beat, notes
    # nothing fits: the last beat before hi (caller must drop later gems)
    if hi is None:
        return tm.bar_start_tick(bar + 1), notes
    b = tm.bar_of(hi)
    t = max([x for x in tm.beat_ticks_in_bar(b) if x <= hi] or [tm.bar_start_tick(b)])
    notes.append("audio too short for the chart: [end] forced before the last gem + 1 beat")
    return t, notes


def place_events(chart: Chart, tm: TempoMap, beatgrid: dict | None, audio_sec: float | None) -> dict:
    bg = beatgrid or {}
    last = chart.last_content_tick()
    ev = chart.events or Events()
    ms_sec = bg.get("music_start")
    first_gem = min((g.tick for p in chart.parts.values() for d in getattr(p, "diffs", {}).values() for g in d),
                    default=0)
    if ms_sec is not None:
        ms = tm.snap(tm.sec_to_tick_float(float(ms_sec)), 1)
    else:
        ms = first_gem
    ms = min(ms, first_gem) if first_gem else ms
    end, notes = choose_end(tm, last, audio_sec, bg.get("music_end"))
    me = min(end - 1, tm.snap(last + 120, 4) if last else end - 1)
    me = max(me, ms + 1)
    ev.music_start, ev.music_end, ev.end = int(ms), int(me), int(end)
    chart.events = ev
    return {"music_start": ev.music_start, "music_end": ev.music_end, "end": ev.end,
            "end_sec": round(tm.tick_to_sec(end), 3), "audio_sec": audio_sec, "notes": notes}
