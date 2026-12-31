"""`rb3f validate <slug>`: hard rules (block the build) + fun metrics (DESIGN §7).

Hard rules come from DESIGN §7 and the Magma checklist in research/rb3_authoring_reference.md §9.
Every rule was run over the 184 real charts in corpus/mid (`rb3f validate --corpus`); rules that
professional charts break routinely were downgraded to warnings (see docs/DRUMS_QA_NOTES.md for
the counts and the reasoning per rule).

Report (`songs/<slug>/qa/report.json`)::

    {"slug", "ok", "errors": [issue], "warnings": [issue], "metrics": {...},
     "summary": {"errors": n, "warnings": n, "by_rule": {rule: n}}}

    issue = {"rule", "part", "diff", "at" ("bar.beat[.frac]"), "tick", "msg"}

Messages never contain lyric text (only positions and counts).
"""
from __future__ import annotations

import bisect
import json
import math
import statistics as st
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from rb3f.model import DIFFS, Chart, DrumPart, FivePart, VocalPart
from rb3f.timing import TempoMap

FIVE = ("guitar", "bass", "keys")
INSTR = ("guitar", "bass", "drums", "keys")
REQUIRED_PARTS = ("guitar", "bass", "drums", "keys", "vocals")
MIN_GEM_SEC = 2.5
WARN_GEM_SEC = 3.0
AUDIO_TAIL_SEC = 2.0
SONG_ID_RANGE = (1950000000, 1999999999)
MAX_ISSUES_PER_KEY = 40
SUSTAIN_GAP_MIN = 60          # 1/32 (hard floor in [GB]); 1/16 is standard
VOCAL_GAP_MIN = 30            # 1/64
OD_BEATS_PER_PHRASE = 40
SYNC_TOL_MS = 60.0

# corpus norms (115 Harmonix charts, `rb3f validate --corpus-norms`; overridden by
# corpus/profile.json when it provides the same keys)
DEFAULT_NORMS: dict = {
    'guitar.X': {"run_p50": 10, "run_p90": 27, "entropy_p10": 2.01, "entropy_p50": 2.223, "nps_p05": 0.538, "nps_p50": 3.245, "nps_p95": 5.957, "charts": 115, "motif_p50": 0.321, "chorus_verse_p50": 1.002},
    'guitar.H': {"run_p50": 8, "run_p90": 33, "entropy_p10": 2.008, "entropy_p50": 2.215, "nps_p05": 0.398, "nps_p50": 2.388, "nps_p95": 4.21, "charts": 114},
    'guitar.M': {"run_p50": 7, "run_p90": 24, "entropy_p10": 1.811, "entropy_p50": 1.953, "nps_p05": 0.314, "nps_p50": 1.55, "nps_p95": 2.501, "charts": 114},
    'guitar.E': {"run_p50": 6, "run_p90": 17, "entropy_p10": 1.537, "entropy_p50": 1.636, "nps_p05": 0.298, "nps_p50": 0.939, "nps_p95": 1.635, "charts": 112},
    'bass.X': {"run_p50": 10, "run_p90": 32, "entropy_p10": 1.922, "entropy_p50": 2.212, "nps_p05": 0.398, "nps_p50": 2.875, "nps_p95": 5.104, "charts": 114, "motif_p50": 0.409, "chorus_verse_p50": 1.024},
    'bass.H': {"run_p50": 8, "run_p90": 28, "entropy_p10": 1.933, "entropy_p50": 2.175, "nps_p05": 0.377, "nps_p50": 2.35, "nps_p95": 4.216, "charts": 114},
    'bass.M': {"run_p50": 7, "run_p90": 16, "entropy_p10": 1.798, "entropy_p50": 1.956, "nps_p05": 0.346, "nps_p50": 1.56, "nps_p95": 2.686, "charts": 114},
    'bass.E': {"run_p50": 4, "run_p90": 16, "entropy_p10": 1.52, "entropy_p50": 1.652, "nps_p05": 0.312, "nps_p50": 0.964, "nps_p95": 1.566, "charts": 114},
    'drums.X': {"run_p50": 7, "run_p90": 31, "entropy_p10": 1.608, "entropy_p50": 2.141, "nps_p05": 1.234, "nps_p50": 4.236, "nps_p95": 6.134, "charts": 115, "motif_p50": 0.325, "chorus_verse_p50": 0.999},
    'drums.H': {"run_p50": 8, "run_p90": 30, "entropy_p10": 1.601, "entropy_p50": 2.167, "nps_p05": 1.069, "nps_p50": 3.684, "nps_p95": 5.096, "charts": 115},
    'drums.M': {"run_p50": 7, "run_p90": 19, "entropy_p10": 1.534, "entropy_p50": 2.078, "nps_p05": 0.935, "nps_p50": 2.717, "nps_p95": 4.012, "charts": 115},
    'drums.E': {"run_p50": 8, "run_p90": 40, "entropy_p10": 1.501, "entropy_p50": 1.985, "nps_p05": 0.841, "nps_p50": 2.223, "nps_p95": 3.583, "charts": 115},
    'keys.X': {"run_p50": 6, "run_p90": 16, "entropy_p10": 2.116, "entropy_p50": 2.248, "nps_p05": 0.181, "nps_p50": 1.689, "nps_p95": 4.367, "charts": 56, "motif_p50": 0.432, "chorus_verse_p50": 1.03},
    'keys.H': {"run_p50": 6, "run_p90": 16, "entropy_p10": 2.04, "entropy_p50": 2.245, "nps_p05": 0.181, "nps_p50": 1.32, "nps_p95": 3.349, "charts": 56},
    'keys.M': {"run_p50": 5, "run_p90": 12, "entropy_p10": 1.985, "entropy_p50": 2.222, "nps_p05": 0.181, "nps_p50": 1.108, "nps_p95": 2.033, "charts": 55},
    'keys.E': {"run_p50": 4, "run_p90": 9, "entropy_p10": 1.847, "entropy_p50": 2.174, "nps_p05": 0.173, "nps_p50": 0.817, "nps_p95": 1.453, "charts": 55},
}


# ============================================================================ issues
class Issues:
    def __init__(self, tm: TempoMap | None, mode: str = "full"):
        self.tm = tm
        self.mode = mode
        self.errors: list[dict] = []
        self.warnings: list[dict] = []
        self.infos: list[dict] = []          # notes for a human (never block, not counted as warnings)
        self.counts: Counter = Counter()
        self._per_key: Counter = Counter()

    def pos(self, tick):
        if tick is None or self.tm is None:
            return None
        try:
            from rb3f.tab import fmt_pos

            return fmt_pos(self.tm, int(tick))
        except Exception:
            bar, beat, frac = self.tm.bar_beat(int(tick))
            return f"{bar}.{beat}" if frac < 1e-6 else f"{bar}.{beat + frac:.2f}"

    def add(self, level: str, rule: str, msg: str, part=None, diff=None, tick=None):
        key = (level, rule, part, diff)
        self.counts[(level, rule)] += 1
        self._per_key[key] += 1
        if self._per_key[key] > MAX_ISSUES_PER_KEY:
            return
        it = {"rule": rule, "part": part, "diff": diff, "at": self.pos(tick),
              "tick": None if tick is None else int(tick), "msg": msg}
        {"error": self.errors, "info": self.infos}.get(level, self.warnings).append(it)

    def info(self, rule, msg, part=None, diff=None, tick=None):
        self.add("info", rule, msg, part, diff, tick)

    def err(self, rule, msg, part=None, diff=None, tick=None):
        self.add("error", rule, msg, part, diff, tick)

    def style(self, rule, msg, part=None, diff=None, tick=None):
        """DESIGN §7 house rule: hard for our charts, a warning on the corpus (Harmonix breaks it)."""
        self.add("error" if self.mode == "full" else "warning", rule, msg, part, diff, tick)

    def warn(self, rule, msg, part=None, diff=None, tick=None):
        self.add("warning", rule, msg, part, diff, tick)

    def summary(self) -> dict:
        by = defaultdict(dict)
        for (lvl, rule), n in sorted(self.counts.items()):
            by[lvl][rule] = n
        sup = {f"{l}:{r}:{p}:{d}": n - MAX_ISSUES_PER_KEY for (l, r, p, d), n in self._per_key.items()
               if n > MAX_ISSUES_PER_KEY}
        return {"errors": sum(n for (l, _r), n in self.counts.items() if l == "error"),
                "warnings": sum(n for (l, _r), n in self.counts.items() if l == "warning"),
                "by_rule": dict(by), **({"suppressed": sup} if sup else {})}


# ============================================================================ helpers
_VALID_NAMES: set | None = None


def valid_section_names() -> set:
    global _VALID_NAMES
    if _VALID_NAMES is None:
        from rb3f import config

        p = Path(__file__).resolve().parent.parent / "research" / "rb3_practice_sections_all.txt"  # this checkout
        names = set()
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = ln.strip().strip("[]")
                if ln:
                    names.add(ln.split()[0].lower())
        _VALID_NAMES = names
    return _VALID_NAMES


def chart_end(chart: Chart, tm: TempoMap) -> int | None:
    return chart.events.end


def last_bar(tm: TempoMap, tick: int) -> int:
    return tm.bar_of(max(0, tick - 1))


def _gem_end(g) -> int:
    return g.tick + (g.dur if hasattr(g, "dur") else 0)


def five_last_tick(part: FivePart) -> int:
    return max((g.tick + g.dur for d in DIFFS for g in part.diffs.get(d, [])), default=0)


def content_last_tick(chart: Chart) -> int:
    return chart.last_content_tick()


# ============================================================================ structure
def check_structure(chart: Chart, tm: TempoMap, I: Issues, mode: str) -> None:
    if chart.tpq != 480:
        I.err("tpq", f"time division {chart.tpq}, must be 480")
    parts = chart.parts
    if mode == "full":
        for p in REQUIRED_PARTS:
            if p not in parts:
                I.err("part_missing", f"part {p} is missing", part=p)
    for name, p in parts.items():
        if isinstance(p, (FivePart, DrumPart)):
            for d in DIFFS:
                if not p.diffs.get(d):
                    I.err("diff_empty", f"{name} has no gems on {d}", part=name, diff=d)
        elif isinstance(p, VocalPart) and name in ("vocals", "harm1"):
            if not p.notes:
                I.err("vocals_empty", f"{name} has no notes", part=name)
            if not p.phrases and name == "vocals":
                I.err("vocals_no_phrase", f"{name} has no phrase marker", part=name)
    # lead-in
    for name, p in parts.items():
        ticks = []
        if isinstance(p, (FivePart, DrumPart)):
            for d in DIFFS:
                if p.diffs.get(d):
                    ticks.append((p.diffs[d][0].tick, d))
        elif isinstance(p, VocalPart) and p.notes:
            ticks.append((min(n.tick for n in p.notes), None))
        for t, d in ticks:
            s = tm.tick_to_sec(t)
            if s < MIN_GEM_SEC:
                I.err("early_gem", f"first gem at {s:.2f} s (< {MIN_GEM_SEC} s; Onyx would pad the song)",
                      part=name, diff=d, tick=t)
            elif s < WARN_GEM_SEC:
                I.warn("early_gem_warn", f"first gem at {s:.2f} s (< {WARN_GEM_SEC} s)", part=name, diff=d, tick=t)
    # events
    ev = chart.events
    if ev.end is None:
        I.err("no_end", "no [end] event")
        return
    end = ev.end
    if ev.music_start is None:
        (I.err if mode == "full" else I.warn)("no_music_start", "no [music_start] event")
    if ev.music_end is None:
        (I.err if mode == "full" else I.warn)("no_music_end", "no [music_end] event")
    if ev.music_start is not None and ev.music_end is not None and ev.music_start >= ev.music_end:
        I.err("event_order", "[music_start] is not before [music_end]", tick=ev.music_start)
    if ev.music_end is not None and ev.music_end > end:
        I.err("event_order", "[music_end] after [end]", tick=ev.music_end)
    last = content_last_tick(chart)
    if last > end:
        I.err("after_end", f"content runs to {I.pos(last)}, after [end] at {I.pos(end)}", tick=last)
    for name, p in parts.items():
        spans = []
        if isinstance(p, FivePart):
            spans = p.overdrive + p.solos + p.trills + p.tremolos
        elif isinstance(p, DrumPart):
            spans = p.overdrive + p.fills + p.solos + p.rolls + p.swells
        elif isinstance(p, VocalPart):
            spans = p.overdrive + p.phrases
        for s in spans:
            if s.tick >= end:
                I.err("after_end", f"marker starts at/after [end]", part=name, tick=s.tick)
            elif s.tick + s.dur > end:
                I.warn("span_past_end", "marker runs past [end] (clipped by the writer)", part=name, tick=s.tick)
    for t, s in chart.sections:
        if t >= end:
            I.err("after_end", f"practice section after [end]", tick=t)
    for t, _b in chart.tempo_map:
        if t > end:
            I.err("after_end", "tempo change after [end]", tick=t)
    # tempo density
    beats_seen = Counter(tm.bar_beat(int(t))[:2] for t, _b in chart.tempo_map)
    dense = [k for k, n in beats_seen.items() if n > 1]
    if dense:
        I.warn("tempo_density", f"{len(dense)} beats carry more than one tempo marker")
    # practice sections
    names = valid_section_names()
    if not chart.sections:
        I.err("no_sections", "no practice sections")
    else:
        bad = [(t, s) for t, s in chart.sections if names and s.lower() not in names]
        for t, s in bad:
            (I.err if mode == "full" else I.warn)("section_name", f"practice section name not in the RB3 list",
                                                  tick=t)
        cov = {k for k in ("intro", "verse", "chorus", "bridge", "outro")
               if any(k in s for _t, s in chart.sections)}
        missing = sorted({"intro", "verse", "chorus", "bridge", "outro"} - cov)
        if missing:
            I.warn("section_coverage", "no section containing " + ", ".join(missing)
                   + " (venue autogeneration likes all five)")


def check_raw_midi(path, I: Issues) -> None:
    """[end] last on every track, BEAT 12/13 grid, last BEAT one beat before [end]."""
    from rb3f.midi_io import _Track, parse_smf
    from rb3f.timing import usec_to_bpm

    _fmt, tpq, raw = parse_smf(path)
    tracks = [_Track(t) for t in raw]
    try:                      # vocal overdrive per track as written (the writer builds HARM1 from PART VOCALS)
        from rb3f.midi_io import _read_vocals
        from rb3f.vocals.rbn_rules import od_edge_issues

        names = {"PART VOCALS": "vocals", "HARM1": "harm1", "HARM2": "harm2", "HARM3": "harm3"}
        vparts = {names[t.name.strip()]: _read_vocals(t, []) for t in tracks if (t.name or "").strip() in names}
        for rule, msg, part, tick in od_edge_issues(vparts):
            soft = I.mode == "corpus" and rule != "vocal_od_during_note"     # Harmonix MIDI: see od_edge_issues
            (I.warn if soft else I.err)(rule, msg, part, None, tick)
    except Exception as e:    # never let the check itself hide the other raw-MIDI checks
        I.warn("vocal_od_check", f"vocal overdrive check could not run: {type(e).__name__}")
    end = None
    for tr in tracks:
        if tr.name == "EVENTS":
            for t, _ty, txt in tr.texts:
                if txt.strip() == "[end]":
                    end = t if end is None else min(end, t)
    if end is None:
        I.err("no_end", "no [end] in EVENTS")
        return
    for i, (ev, tr) in enumerate(zip(raw, tracks)):
        last = max((t for t, kind, a, _b in ev if not (kind == "meta" and a == 0x2F)), default=0)
        if last > end:
            I.err("end_not_last", f"track {tr.name or i} has events after [end]", part=tr.name, tick=last)
    beat = next((tr for tr in tracks if tr.name == "BEAT"), None)
    if beat is None:
        I.err("beat_missing", "no BEAT track")
        return
    tm = TempoMap([(t, usec_to_bpm(u)) for t, u in tracks[0].tempos] or [(0, 120.0)],
                  tracks[0].sigs or [(0, 4, 4)])
    ons = sorted((s0, p) for s0, _e, p, _v in beat.notes)
    if not ons:
        I.err("beat_missing", "BEAT track has no notes")
        return
    other = [p for _t, p in ons if p not in (12, 13)]
    if other:
        I.err("beat_notes", f"BEAT has {len(other)} notes other than 12/13")
    last_t = ons[-1][0]
    bl = tm.beat_len_at(max(0, end - 1))
    if abs((end - last_t) - bl) > 1:
        I.style("beat_last", f"last BEAT note is {end - last_t} ticks before [end] (one beat = {bl})", tick=last_t)
    down = {t for t, d in tm.beats(end) if d}
    allb = {t for t, _d in tm.beats(end)}
    wrong = [(t, p) for t, p in ons[:-1] if t in allb and (p == 12) != (t in down)]
    if wrong:
        I.style("beat_downbeat", f"{len(wrong)} BEAT notes disagree with the bar lines (12 = downbeat)",
              tick=wrong[0][0])
    off = [t for t, _p in ons if t not in allb]
    if len(off) > max(2, len(ons) // 20):
        I.warn("beat_offgrid", f"{len(off)} BEAT notes are not on counted beats (half/double-time BEAT?)",
               tick=off[0])


# ============================================================================ five-lane
FORBIDDEN = {"M": ("GB", "GO", "RO"), "H": ("GO",)}


def check_five(name: str, p: FivePart, tm: TempoMap, I: Issues, end: int | None, mode: str) -> None:
    for d in DIFFS:
        gems = sorted(p.diffs.get(d, []), key=lambda g: g.tick)
        for i, g in enumerate(gems):
            n = len(g.lanes)
            if n == 0:
                I.err("five_empty_gem", "gem with no lanes", name, d, g.tick)
                continue
            keys = name == "keys"     # 5-lane keys: 3-note chords up to Hard, any shape ([K5])
            if d == "E" and n > 1:
                I.style("five_chord_easy", f"{n}-note chord on Easy", name, d, g.tick)
            elif d == "M":
                if n > 2:
                    I.style("five_chord_medium", f"{n}-note chord on Medium", name, d, g.tick)
                elif n == 2 and g.lanes in FORBIDDEN["M"] and not keys:
                    I.style("five_shape_medium", f"{g.lanes} chord on Medium", name, d, g.tick)
            elif d == "H":
                if n > (3 if keys else 2):
                    I.style("five_chord_hard", f"{n}-note chord on Hard", name, d, g.tick)
                elif n == 2 and g.lanes == "GO" and not keys:
                    I.style("five_shape_hard", "GO chord on Hard", name, d, g.tick)
            elif d == "X":
                if n > 3:
                    I.style("five_chord_expert", f"{n}-note chord", name, d, g.tick)
                elif n == 3 and "G" in g.lanes and "O" in g.lanes and not keys:
                    I.style("five_shape_expert", "3-note chord with both G and O", name, d, g.tick)
            if "h" in g.flags and d in ("M", "E"):
                # forced HOPOs are an Expert/Hard tool; forced strums cover ~100 % of Harmonix M/E gems
                I.warn("five_forced_low", f"forced HOPO on {d}", name, d, g.tick)
            if i + 1 < len(gems):
                nx = gems[i + 1]
                if g.dur and g.tick + g.dur > nx.tick:
                    if name == "keys":   # [K5]: up to 3 overlapping notes on keys Expert/Hard
                        (I.warn if d in "XH" else I.style)("five_overlap", "sustain overlaps the next gem",
                                                         name, d, g.tick)
                    else:
                        I.err("five_overlap", "sustain runs into the next gem", name, d, g.tick)
                elif g.dur and nx.tick - (g.tick + g.dur) < SUSTAIN_GAP_MIN:
                    I.warn("five_sustain_gap", f"only {nx.tick - g.tick - g.dur} ticks after the sustain "
                           f"(1/16 = 120 is standard)", name, d, g.tick)
        # every Expert lane used on lower difficulties
        if d != "X" and gems and p.diffs.get("X"):
            xl = set("".join(g.lanes for g in p.diffs["X"]))
            dl = set("".join(g.lanes for g in gems))
            miss = sorted(xl - dl, key="GRYBO".index)
            if miss:
                I.warn("five_lane_unused", f"lanes {''.join(miss)} used on Expert but not on {d}", name, d)
    check_overdrive(name, p, tm, I, end)
    for s in p.solos:
        if not any(s.tick <= g.tick < s.tick + s.dur for g in p.diffs.get("X", [])):
            I.warn("solo_empty", "solo marker covers no Expert gem", name, "X", s.tick)


def check_overdrive(name: str, p, tm: TempoMap, I: Issues, end: int | None) -> None:
    od = sorted(p.overdrive, key=lambda s: s.tick)
    gx = p.diffs.get("X", [])
    if not gx:
        return
    if not od:
        I.err("od_missing", "no overdrive phrases", name)
        return
    beats = (gx[-1].tick - gx[0].tick) / 480.0
    per = beats / len(od)
    if per < 25 or per > 75:
        I.warn("od_rate", f"one overdrive phrase per {per:.0f} beats (target about {OD_BEATS_PER_PHRASE})", name)
    for a, b in zip(od, od[1:]):
        if b.tick < a.tick + a.dur:
            I.err("od_overlap", "overlapping overdrive phrases", name, None, b.tick)
    last_gem_bar = tm.bar_of(gx[-1].tick)
    for s in od:
        if tm.bar_of(s.tick) > last_gem_bar - 8:
            I.warn("od_late", "overdrive phrase in the last 8 bars", name, None, s.tick)
        for d in DIFFS:
            gems = p.diffs.get(d, [])
            ts = [g.tick for g in gems]
            i = bisect.bisect_left(ts, s.tick)
            if not (i < len(ts) and ts[i] < s.tick + max(1, s.dur)) and ts:
                # an unplayable phrase on that difficulty; no corpus chart (184) has one, and
                # `marks apply` already rejects it
                I.err("od_no_gem", f"overdrive phrase has no gem on {d}", name, d, s.tick)


def check_unison_spans(chart: Chart, tm: TempoMap, I: Issues) -> None:
    """Overdrive phrases of two instrument parts that overlap without being identical: the
    game treats them as two separate phrases, so the unison bonus is lost and the
    players' phrases end at different times. A warning, not an error: 43 of the 115
    Harmonix charts (64 of 184 corpus charts) have at least one such pair."""
    parts = [(n, chart.parts[n]) for n in INSTR if isinstance(chart.parts.get(n), (FivePart, DrumPart))]
    seen = set()
    for i, (a, pa) in enumerate(parts):
        for b, pb in parts[i + 1:]:
            for s in pa.overdrive:
                for o in pb.overdrive:
                    if s.tick < o.tick + o.dur and o.tick < s.tick + s.dur and (s.tick, s.dur) != (o.tick, o.dur):
                        key = (a, b, s.tick, o.tick)
                        if key in seen:
                            continue
                        seen.add(key)
                        I.warn("od_partial_unison", f"{a} phrase {I.pos(s.tick)}-{I.pos(s.tick + s.dur)} overlaps {b} "
                               f"phrase {I.pos(o.tick)}-{I.pos(o.tick + o.dur)} with a different span (a unison needs "
                               "identical spans; `rb3f marks unison`)", a, None, s.tick)


# ============================================================================ drums
def check_drums(p: DrumPart, tm: TempoMap, I: Issues, end: int | None, mode: str) -> None:
    name = "drums"
    for d in DIFFS:
        for g in p.diffs.get(d, []):
            pads = [c for c in g.lanes if c != "K"]
            if not g.lanes:
                I.err("drum_empty_gem", "gem with no lanes", name, d, g.tick)
                continue
            for c in "YBG":
                if c in g.lanes and c.lower() in g.lanes:
                    I.err("drum_cymbal_tom", f"{c} as cymbal and tom at once", name, d, g.tick)
            if len(pads) > 2:
                I.err("drum_three_pads", f"{len(pads)} pads at once (two hands)", name, d, g.tick)
            if d == "E" and "K" in g.lanes and pads:
                I.style("drum_easy_kick_pad", "Easy pairs the kick with a pad", name, d, g.tick)
            if d == "M" and "K" in g.lanes and len(pads) >= 2:
                I.style("drum_medium_3limb", "3-limb hit on Medium", name, d, g.tick)
    check_overdrive(name, p, tm, I, end)
    # fills
    X = p.diffs.get("X", [])
    xt = [g.tick for g in X]
    dts = {d: sorted(g.tick for g in p.diffs.get(d, [])) for d in DIFFS}
    coda = None
    for f in p.fills:
        e = f.tick + f.dur
        bs = tm.bar_start_tick(tm.bar_of(e))
        if bs != e:
            j = bisect.bisect_left(xt, bs)
            k = bisect.bisect_left(xt, e - 10)
            on_gem = k < len(xt) and xt[k] <= e + 10
            if 0 < e - bs < tm.beat_len_at(bs) and j < len(xt) and xt[j] == bs and not on_gem:
                I.err("fill_past_bar_line", "fill runs past the bar line onto the next first note", name, None,
                      f.tick)
            else:
                I.style("fill_bar_line", "fill does not end on a bar line", name, None, f.tick)
        for o in p.overdrive:
            if o.tick < e and f.tick < o.tick + o.dur:
                I.style("fill_overlaps_od", "fill overlaps an overdrive phrase", name, None, f.tick)
            elif o.tick == e or o.tick + o.dur == f.tick:
                I.warn("fill_touches_od", "fill touches an overdrive phrase", name, None, f.tick)
        for s in p.solos:
            if s.tick < e and f.tick < s.tick + s.dur:
                I.warn("fill_in_solo", "fill inside a drum solo", name, None, f.tick)
        for r in p.rolls + p.swells:
            if r.tick < e and f.tick < r.tick + r.dur:
                I.warn("fill_over_roll", "fill over a roll lane", name, None, f.tick)
        for d in DIFFS:
            dt = dts[d]
            i = bisect.bisect_left(dt, e - 10)
            j = bisect.bisect_right(dt, e + 10)
            if j >= len(dt):
                # Magma: "MIDI Compiler: (PART DRUMS): No gems after drum fill at [..]". The gem
                # on the lane's end tick (the activation note) does not count: the compiler
                # needs a gem strictly after it (you_get_what_you_give: a lane ending on the
                # part's last gem was rejected on all four difficulties). Corpus: all 3773
                # fills of 180 charts have >= 1 gem after their end tick on every difficulty.
                I.err("fill_no_gem_after", f"no gem after the fill's end gem on {d} (Magma rejects this)",
                      name, d, f.tick)
            elif dt[i] > e + 10:
                I.style("fill_no_end_gem", f"no gem where the fill ends on {d} (activation note)", name, d, f.tick)


# ============================================================================ vocals
def check_vocals(chart: Chart, tm: TempoMap, I: Issues, mode: str) -> None:
    v = chart.parts.get("vocals")
    for name in ("vocals", "harm1", "harm2", "harm3"):
        p = chart.parts.get(name)
        if not isinstance(p, VocalPart):
            continue
        notes = sorted(p.notes, key=lambda n: n.tick)
        for n in notes:
            if n.pitch is not None and not (36 <= n.pitch <= 84):
                I.err("vocal_pitch", f"pitch {n.pitch} outside 36-84", name, None, n.tick)
            lyr = n.lyric or ""
            if not lyr and "+" not in n.flags:
                (I.err if name in ("vocals", "harm1") else I.style)("vocal_no_lyric", "note without a lyric",
                                                                   name, None, n.tick)
            try:
                lyr.encode("latin-1")
            except UnicodeEncodeError:
                I.err("vocal_latin1", "lyric is not Latin-1", name, None, n.tick)
            if len(lyr) > 40:
                # the Rock Band compiler rejects text events over 255 characters; anything near
                # that is a recognition artefact (an elongated shout), never a real syllable
                I.err("vocal_lyric_too_long", f"lyric token is {len(lyr)} characters long", name, None, n.tick)
            core = lyr.rstrip("$%#^-=")
            if any(c in core for c in ',"') or (core.endswith(".") and not _abbrev(core)):
                I.warn("vocal_punct", "lyric contains , . or \"", name, None, n.tick)
        for a, b in zip(notes, notes[1:]):
            if b.tick < a.tick + a.dur:
                I.err("vocal_overlap", "vocal notes overlap", name, None, b.tick)
            elif b.tick - (a.tick + a.dur) < VOCAL_GAP_MIN:
                I.warn("vocal_gap", f"only {b.tick - a.tick - a.dur} ticks between notes (1/64 = 30)",
                       name, None, b.tick)
        if name in ("harm2", "harm3") and mode == "full" and isinstance(v, VocalPart):
            # the Rock Band compiler rejects harmony notes that fall outside the lead's phrases
            lead_ph = v.phrases
            for n in notes:
                if not any(s.tick <= n.tick and n.tick + max(1, n.dur) <= s.tick + s.dur for s in lead_ph):
                    I.err("harm_outside_lead_phrase", "harmony note is not inside a lead vocal phrase",
                          name, None, n.tick)
        phrases = sorted(p.phrases, key=lambda s: s.tick)
        cover = sorted(p.phrases + p.phrases_p2, key=lambda s: s.tick)     # 106 = player-2 phrases
        if name in ("vocals", "harm1") or phrases:
            for s in phrases:
                if s.dur < 480 and mode == "full":
                    I.err("phrase_short", f"phrase of {s.dur} ticks (< a quarter note)", name, None, s.tick)
                elif s.dur < 480:
                    I.warn("phrase_short", f"phrase of {s.dur} ticks (< a quarter note)", name, None, s.tick)
            for a, b in zip(phrases, phrases[1:]):
                if b.tick < a.tick + a.dur:
                    I.err("phrase_overlap", "overlapping phrase markers", name, None, b.tick)
            for n in notes:
                inside = any(s.tick <= n.tick and n.tick + max(1, n.dur) <= s.tick + s.dur for s in cover
                             if s.tick <= n.tick)
                if not inside and (name in ("vocals", "harm1") or mode == "full"):
                    starts_in = any(s.tick <= n.tick < s.tick + s.dur for s in cover)
                    (I.style if starts_in else I.err)("note_outside_phrase", "note not inside a phrase" if not
                                                      starts_in else "note runs past its phrase end", name, None, n.tick)
            # first syllable capitalised
            for s in phrases:
                first = next((n for n in notes if s.tick <= n.tick < s.tick + s.dur and n.lyric
                              and "+" not in n.flags), None)
                if first is None:
                    continue
                c = next((ch for ch in first.lyric if ch.isalpha()), "")
                if c and not c.isupper():
                    I.warn("vocal_capital", "phrase starts with a lowercase syllable", name, None, first.tick)
        if name == "vocals" and p.overdrive:
            ph = {(s.tick, s.dur) for s in phrases}
            for o in p.overdrive:
                if (o.tick, o.dur) not in ph:
                    I.warn("vocal_od_align", "vocal overdrive does not match a phrase marker", name, None, o.tick)
        if name == "vocals" and mode == "full" and not p.overdrive and phrases:
            I.err("od_missing", "no vocal overdrive phrases", name)


def _abbrev(s: str) -> bool:
    return s.count(".") >= 2 or (len(s) <= 3 and s[:-1].isupper())


# ============================================================================ fun metrics
def longest_run(gems) -> tuple[int, int | None]:
    best, cur, start, best_start = 0, 0, None, None
    prev = None
    for g in gems:
        ln = g.lanes
        if ln == prev:
            cur += 1
        else:
            cur, start = 1, g.tick
        if cur > best:
            best, best_start = cur, start
        prev = ln
    return best, best_start


def lane_entropy(gems) -> float:
    c = Counter(ch for g in gems for ch in g.lanes)
    tot = sum(c.values())
    if not tot:
        return 0.0
    return -sum(n / tot * math.log2(n / tot) for n in c.values())


def section_spans(chart: Chart, tm: TempoMap) -> list[tuple[int, int, str]]:
    rows = sorted((int(t), s) for t, s in chart.sections)
    end = chart.events.end or content_last_tick(chart)
    out = []
    for i, (t, s) in enumerate(rows):
        t1 = rows[i + 1][0] if i + 1 < len(rows) else end
        if t1 > t:
            out.append((t, t1, s))
    return out


def _base(name: str) -> str:
    from rb3f.chart.drums import _base_label

    return _base_label(name[4:] if name.startswith("prc_") else name)


def section_density(gems, spans, tm) -> list[dict]:
    ts = [g.tick for g in gems]
    out = []
    for t0, t1, s in spans:
        n = bisect.bisect_left(ts, t1) - bisect.bisect_left(ts, t0)
        dur = tm.tick_to_sec(t1) - tm.tick_to_sec(t0)
        out.append({"section": s, "tick": t0, "notes": n, "nps": round(n / dur, 3) if dur > 0 else 0.0})
    return out


def motif_consistency(gems, chart: Chart, tm: TempoMap, groups: dict | None = None) -> float | None:
    """Share of bars identical across repeats of the same section group (aligned bar by bar)."""
    spans = section_spans(chart, tm)
    by_group: dict = defaultdict(list)
    for t0, t1, s in spans:
        g = (groups or {}).get(t0, _base(s))
        by_group[g].append((t0, t1))
    pat: dict[int, tuple] = defaultdict(list)
    for gm in gems:
        b = tm.bar_of(gm.tick)
        pat[b].append((gm.tick - tm.bar_start_tick(b), gm.lanes))
    same = total = 0
    for g, inst in by_group.items():
        if len(inst) < 2:
            continue
        first = inst[0]
        fb0 = tm.bar_of(first[0])
        fbars = tm.bar_of(max(first[0], first[1] - 1)) - fb0 + 1
        for t0, t1 in inst[1:]:
            b0 = tm.bar_of(t0)
            nb = min(fbars, tm.bar_of(max(t0, t1 - 1)) - b0 + 1)
            for k in range(nb):
                a, b = tuple(pat.get(fb0 + k, ())), tuple(pat.get(b0 + k, ()))
                if not a and not b:
                    continue
                total += 1
                same += a == b
    return round(same / total, 3) if total else None


def sync_error(gems, tm: TempoMap, onset_secs: list[float]) -> dict | None:
    if not gems or not onset_secs:
        return None
    on = sorted(onset_secs)
    errs = []
    for g in gems:
        s = tm.tick_to_sec(g.tick)
        i = bisect.bisect_left(on, s)
        d = min(abs(on[j] - s) for j in (i - 1, i) if 0 <= j < len(on))
        errs.append(d * 1000.0)
    return {"median_ms": round(st.median(errs), 1), "no_onset_share": round(sum(e > SYNC_TOL_MS for e in errs) / len(errs), 3),
            "gems": len(errs)}


def load_norms() -> dict:
    norms = json.loads(json.dumps(DEFAULT_NORMS))
    try:
        from rb3f import config

        prof = config.CORPUS / "profile.json"
        if prof.exists():
            pj = json.loads(prof.read_text(encoding="utf-8"))
            norms["_profile"] = True
            ext = _norms_from_profile(pj)
            for k, v in ext.items():
                norms.setdefault(k, {}).update(v)
    except Exception as e:  # pragma: no cover - profile schema owned by another agent
        norms["_profile_error"] = str(e)
    return norms


def _norms_from_profile(pj: dict) -> dict:
    """Song-level NPS percentiles from corpus/profile.json (subsets.harmonix.<part>.<diff>.nps)."""
    out: dict = {}
    h = (pj.get("subsets") or {}).get("harmonix") or {}
    for part in INSTR:
        pp = h.get(part)
        if not isinstance(pp, dict):
            continue
        for d in DIFFS:
            nps = (pp.get(d) or {}).get("nps") if isinstance(pp.get(d), dict) else None
            if isinstance(nps, dict) and "p10" in nps and "p90" in nps:
                out[f"{part}.{d}"] = {"song_nps_p10": round(nps["p10"], 3), "song_nps_p50": round(nps.get("p50", 0), 3),
                                      "song_nps_p90": round(nps["p90"], 3)}
    return out


ARC_MIN_CONF = 0.6     # sections.json confidence needed for the chorus/verse comparison (SECTIONS_NOTES §2.7)


def _confident_section(tick: int, analysis: dict | None) -> bool:
    """A practice section counts for the chorus/verse arc when the sections.json entry it starts
    in has confidence >= ARC_MIN_CONF and is not neutral. Files without confidence (older
    analyses) and charts without analysis count every section, as before."""
    conf = (analysis or {}).get("section_confidence")
    if not conf:
        return True
    for a, b, c, neutral in conf:
        if a <= tick < b:
            return not neutral and (c is None or float(c) >= ARC_MIN_CONF)
    return True


def fun_metrics(chart: Chart, tm: TempoMap, I: Issues, analysis: dict | None, norms: dict,
                emit: bool = True) -> dict:
    spans = section_spans(chart, tm)
    groups = (analysis or {}).get("section_groups")
    m: dict = {}
    for name in INSTR:
        p = chart.parts.get(name)
        if p is None:
            continue
        pm: dict = {}
        for d in DIFFS:
            gems = sorted(p.diffs.get(d, []), key=lambda g: g.tick)
            if not gems:
                continue
            run, run_at = longest_run(gems)
            ent = lane_entropy(gems)
            dens = section_density(gems, spans, tm)
            nm = norms.get(f"{name}.{d}", {})
            dur = tm.tick_to_sec(gems[-1].tick) - tm.tick_to_sec(gems[0].tick)
            song_nps = round(len(gems) / dur, 3) if dur > 0 else 0.0
            rec = {"gems": len(gems), "nps": song_nps, "longest_run": run, "longest_run_at": I.pos(run_at),
                   "lane_entropy": round(ent, 3), "sections": dens}
            if emit and nm.get("song_nps_p90") and not (nm["song_nps_p10"] * 0.8 <= song_nps <= nm["song_nps_p90"] * 1.2):
                I.warn("fun_song_density", f"{song_nps} notes/s overall, outside the corpus p10-p90 "
                       f"{nm['song_nps_p10']}-{nm['song_nps_p90']} (+-20 %)", name, d)
            if nm.get("run_p90"):
                rec["longest_run_p90"] = nm["run_p90"]
                if emit and run > nm["run_p90"] and d == "X":
                    I.warn("fun_long_run", f"{run} identical gems in a row (corpus p90 {nm['run_p90']})",
                           name, d, run_at)
            if emit and nm.get("entropy_p10") and ent < nm["entropy_p10"] and d == "X":
                I.warn("fun_low_entropy", f"lane entropy {ent:.2f} below corpus p10 {nm['entropy_p10']}", name, d)
            for s in dens:
                if not emit or d != "X" or s["notes"] == 0:
                    continue
                if nm.get("nps_p95") and s["nps"] > nm["nps_p95"]:
                    I.warn("fun_dense", f"{s['nps']} notes/s above corpus p95 {nm['nps_p95']}", name, d, s["tick"])
                elif nm.get("nps_p05") and s["nps"] < nm["nps_p05"]:
                    I.warn("fun_sparse", f"{s['nps']} notes/s below corpus p5 {nm['nps_p05']}", name, d, s["tick"])
            if d == "X":
                rec["motif_consistency"] = motif_consistency(gems, chart, tm, groups)
                sure = [s for s in dens if _confident_section(s["tick"], analysis)]
                ch = [s["nps"] for s in sure if "chorus" in s["section"] and "pre" not in s["section"] and s["notes"]]
                vs = [s["nps"] for s in sure if "verse" in s["section"] and s["notes"]]
                fell_back = bool((analysis or {}).get("sections_fallback"))
                if ch and vs and st.mean(vs) > 0:
                    rec["chorus_verse_ratio"] = round(st.mean(ch) / st.mean(vs), 3)
                    if emit and rec["chorus_verse_ratio"] < 0.9:
                        if fell_back:
                            I.info("fun_flat_arc", f"chorus density {rec['chorus_verse_ratio']}x the verse (section "
                                   "labels are a neutral fallback grid: not judged)", name, d)
                        else:
                            I.warn("fun_flat_arc", f"chorus density {rec['chorus_verse_ratio']}x the verse "
                                   f"(sections with confidence >= {ARC_MIN_CONF})", name, d)
                elif emit and name == INSTR[0] and any("chorus" in s["section"] and "pre" not in s["section"]
                                                       for s in dens) and any("verse" in s["section"] for s in dens):
                    I.info("fun_flat_arc_skipped", "chorus/verse density not compared: "
                           + ("sections fell back to a neutral grid" if fell_back else
                              f"no chorus or no verse with section confidence >= {ARC_MIN_CONF}"), None, d)
                ons = (analysis or {}).get("onsets", {}).get(name)
                if ons:
                    if name in FIVE:        # late-onset allowance, silent-stem gems left out (five_qa)
                        from rb3f.chart import five_qa

                        lv = ((analysis or {}).get("stem_levels") or {}).get(name)
                        se = five_qa.sync_error(gems, tm, ons, five_qa.silent_mask(gems, tm, lv))
                        win = f"from {five_qa.SYNC_EARLY_MS:.0f} ms before to {five_qa.SYNC_LATE_MS:.0f} ms after"
                    else:
                        se = sync_error(gems, tm, ons)
                        win = f"within {SYNC_TOL_MS:.0f} ms"
                    if se:
                        rec["sync"] = se
                        if emit and se["no_onset_share"] > 0.25:
                            I.warn("fun_sync", f"{se['no_onset_share'] * 100:.0f}% of gems have no stem onset "
                                   f"{win} (median error {se['median_ms']} ms)", name, d)
            pm[d] = rec
        m[name] = pm
    v = chart.parts.get("vocals")
    if isinstance(v, VocalPart) and v.notes:
        rec = {"notes": len(v.notes), "phrases": len(v.phrases), "overdrive": len(v.overdrive),
               "harmonies": sum(1 for k in ("harm2", "harm3") if k in chart.parts and chart.parts[k].notes)}
        ons = (analysis or {}).get("onsets", {}).get("vocals")
        if ons:
            se = sync_error(v.notes, tm, ons)
            if se:
                rec["sync"] = se
        m["vocals"] = rec
    return m


def load_analysis(slug: str, tm: TempoMap) -> dict:
    from rb3f import config

    ad = config.song_dir(slug) / "analysis"
    out: dict = {"onsets": {}}

    def lj(name):
        p = ad / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    for part in FIVE:
        nj = lj(f"notes_{part}.json")
        if nj:
            ts = [o["t"] for o in nj.get("onsets", [])] + [n["t"] for n in nj.get("notes", [])]
            out["onsets"][part] = sorted(set(round(t, 4) for t in ts))
            # stem attacks only (no transcribed note starts): five_qa's music-end rule
            out.setdefault("attacks", {})[part] = sorted(float(o["t"]) for o in nj.get("onsets", []))
    dj = lj("drums.json")
    if dj:
        out["onsets"]["drums"] = sorted(h["t"] for h in dj.get("hits", []))
        out.setdefault("attacks", {})["drums"] = out["onsets"]["drums"]
    vj = lj("vocals.json")
    if vj:
        ts = []
        for ph in (vj.get("lead") or {}).get("phrases", []):
            for w in ph.get("words", []):
                for s in w.get("syllables", []) or [w]:
                    if s.get("t0") is not None:
                        ts.append(float(s["t0"]))
        out["onsets"]["vocals"] = sorted(ts)
        out["vocal_coverage"] = vj.get("coverage")     # confident-singing / silence runs (rb3f.vocals.coverage)
        out["vocal_asr_agreement"] = (vj.get("summary") or {}).get("asr_agreement")   # two recognisers
    vc = config.song_dir(slug) / "qa" / "vocals" / "check.json"   # rb3f vocals-check report
    if vc.exists():
        out["vocal_check"] = json.loads(vc.read_text(encoding="utf-8"))
    sj = lj("sections.json")
    if sj:
        groups = {}
        conf = []
        for s in sj.get("sections", []):
            t0 = tm.bar_start_tick(tm.bar_of(tm.sec_to_tick(float(s["t0"])) + 240))
            groups[t0] = f"g{s.get('group')}"
            if s.get("bar0") is not None and s.get("bars"):
                a, b = tm.bar_start_tick(int(s["bar0"])), tm.bar_start_tick(int(s["bar0"]) + int(s["bars"]))
            else:
                a, b = t0, tm.bar_start_tick(tm.bar_of(tm.sec_to_tick(float(s["t1"])) + 240))
            conf.append((a, b, s.get("confidence"), bool(s.get("neutral")) or s.get("label") == "section"))
        out["section_groups"] = groups
        out["section_confidence"] = conf           # (tick0, tick1, confidence | None, neutral)
        out["sections_fallback"] = bool(sj.get("fallback"))
    bg = lj("beatgrid.json")
    if bg:
        out["duration"] = bg.get("duration")
    try:    # music end, stem levels, orchestrated bars for the five-lane audio rules (five_qa)
        from rb3f.chart import five_qa

        info = five_qa.load_audio_info(config.song_dir(slug))
        out.update({k: info[k] for k in ("music_end", "orchestrated") if k in info})
        out["stem_levels"] = five_qa.stem_levels(info.get("stem_files"))
    except Exception as e:  # pragma: no cover - audio libs missing
        out["five_qa_error"] = f"{type(e).__name__}: {e}"
    return out


# ============================================================================ entry points
def validate_chart(chart: Chart, *, mode: str = "full", midi_path=None, song: dict | None = None,
                   audio_sec: float | None = None, analysis: dict | None = None, library=None,
                   norms: dict | None = None, metrics: bool = True) -> dict:
    """Validate a Chart. mode "full" (our songs) or "corpus" (structure + playability only)."""
    tm = TempoMap.from_chart(chart)
    I = Issues(tm, mode)
    check_structure(chart, tm, I, mode)
    end = chart.events.end
    for name in FIVE:
        p = chart.parts.get(name)
        if isinstance(p, FivePart):
            check_five(name, p, tm, I, end, mode)
    d = chart.parts.get("drums")
    if isinstance(d, DrumPart):
        check_drums(d, tm, I, end, mode)
    check_vocals(chart, tm, I, mode)
    check_unison_spans(chart, tm, I)
    from rb3f.chart import five_qa      # music end, silent stems, rests, presence, thin OD (five_qa)

    for name in FIVE:
        p = chart.parts.get(name)
        if isinstance(p, FivePart):
            five_qa.check_od_thin(name, p, tm, I)
    five_m = five_qa.check_audio(chart, tm, I, analysis) if mode == "full" and analysis else {}
    presence = five_qa.check_presence(chart, tm, I)
    vcov = None
    if mode == "full" and (analysis or {}).get("vocal_coverage"):
        from rb3f.vocals.coverage import check_chart      # sung passages with no phrase / notes over silence

        vcov = check_chart(chart, tm, I, analysis["vocal_coverage"])
    if mode == "full" and (analysis or {}).get("vocal_check"):
        from rb3f.vocals.check import warnings_from_report

        warnings_from_report(analysis["vocal_check"], chart, tm, I)
    if mode == "full" and ((analysis or {}).get("vocal_asr_agreement") or {}).get("doubtful_windows"):
        # words the two recognisers read differently, where they cluster (no lyrics.txt)
        for t0, t1, sh, n in analysis["vocal_asr_agreement"]["doubtful_windows"]:
            a_, b_ = tm.sec_to_tick(t0), tm.sec_to_tick(t1)
            I.warn("vocal_words_doubtful", f"{sh:.0%} of {n} recognised words in bars {tm.bar_of(a_) + 1}-"
                   f"{tm.bar_of(b_) + 1} were read differently by the two recognisers: check the words there "
                   "(or supply lyrics.txt)", "vocals", None, a_)
    if mode == "full":
        from rb3f.vocals.rbn_rules import check as rbn_vocal_rules   # RBN vocal / harmony authoring rules

        rbn_vocal_rules(chart, tm, I)
    if midi_path is not None:
        check_raw_midi(midi_path, I)
    elif mode == "full" and end is not None:
        from rb3f.midi_io import write_midi

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "notes.mid"
            try:
                for w in write_midi(chart, mp):
                    I.warn("writer", w)
                check_raw_midi(mp, I)
            except Exception as e:
                I.err("writer", f"midi_io.write_midi failed: {type(e).__name__}: {e}")
    if mode == "full":
        if audio_sec is not None and end is not None:
            es = tm.tick_to_sec(end)
            if audio_sec - es < AUDIO_TAIL_SEC:
                I.err("audio_tail", f"audio ({audio_sec:.2f} s) is not {AUDIO_TAIL_SEC:.0f} s longer than [end] "
                      f"({es:.2f} s)", tick=end)
        elif end is not None:
            I.warn("audio_tail", "audio length unknown (no mix.wav/beatgrid); tail not checked")
        check_song_id(song or {}, library, I)
        check_vocal_gender(song or {}, chart, I)
    m = fun_metrics(chart, tm, I, analysis, norms if norms is not None else load_norms(), emit=(mode == "full")) \
        if metrics else {}
    if vcov is not None and isinstance(m.get("vocals"), dict):
        m["vocals"]["coverage"] = vcov
    for name, r in presence.items():
        if isinstance(m.get(name), dict):
            m[name]["presence"] = r
    for name, r in five_m.items():
        if isinstance(m.get(name), dict):
            m[name].update(r)
    if end is not None:
        m["song"] = {"end_sec": round(tm.tick_to_sec(end), 3), "bars": tm.bar_of(max(0, end - 1)),
                     "sections": len(chart.sections)}
    return {"ok": not I.errors, "errors": I.errors, "warnings": I.warnings, "info": I.infos, "metrics": m,
            "summary": I.summary()}


def check_vocal_gender(song: dict, chart: Chart, I: Issues) -> None:
    """The singer model's gender should be stated by the user (`rb3f new --vocal-gender`,
    queue `vocal_gender`): `rb3f vocals` guesses it from the lead's median pitch when unset, and
    that guess has been wrong (male leads built as female). Warns when the value in use is the
    guess, so a human checks it."""
    if not song or not isinstance(chart.parts.get("vocals"), VocalPart) or not chart.parts["vocals"].notes:
        return
    g, sug, src = song.get("vocal_gender"), song.get("vocal_gender_suggested"), song.get("vocal_gender_source")
    if src == "user" and g in ("male", "female"):
        if sug and sug != g:
            I.info("vocal_gender_stated", f"vocal_gender '{g}' as stated; the pitch-based guess was '{sug}'")
        return
    if g in ("male", "female"):
        how = "the pitch-based guess of `rb3f vocals`" if (not sug or sug == g) else "set by hand in song.json"
        I.warn("vocal_gender_guessed", f"vocal_gender '{g}' is {how}, not stated by the user: check it, then state "
               "it (song.json vocal_gender + vocal_gender_source \"user\"; for a new song `rb3f new "
               "--vocal-gender`, or vocal_gender in the queue)")
    else:
        I.warn("vocal_gender_guessed", "vocal_gender is not set" + (f" (pitch suggests '{sug}')" if sug else "")
               + "; the build leaves the game's default singer")


def check_song_id(song: dict, library, I: Issues) -> None:
    sid = song.get("song_id")
    if sid in (None, ""):
        I.warn("song_id", "song_id not set yet (rb3f build allocates one)")
        return
    try:
        sid = int(sid)
    except (TypeError, ValueError):
        I.err("song_id", "song_id is not numeric")
        return
    if not (SONG_ID_RANGE[0] <= sid <= SONG_ID_RANGE[1]):
        I.err("song_id", f"song_id outside {SONG_ID_RANGE[0]}-{SONG_ID_RANGE[1]}")
    if library is None:
        try:
            from rb3f import config

            library = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
        except Exception:
            library = []
    for rec in library or []:
        try:
            other = int(rec.get("song_id"))
        except (TypeError, ValueError):
            continue
        if other == sid and rec.get("origin") != "rb3f" and rec.get("slug") != song.get("slug"):
            I.err("song_id", f"song_id {sid} already used by an installed song")
            break


def audio_seconds(slug: str) -> float | None:
    from rb3f import config

    sd = config.song_dir(slug)
    mix = sd / "audio" / "mix.wav"
    try:
        import soundfile as sf

        if mix.exists():
            return float(sf.info(str(mix)).duration)
    except Exception:
        pass
    bg = sd / "analysis" / "beatgrid.json"
    if bg.exists():
        return float(json.loads(bg.read_text(encoding="utf-8")).get("duration") or 0) or None
    return None


def validate(slug: str, write: bool = True) -> dict:
    from rb3f import config

    sd = config.song_dir(slug)
    cf = sd / "chart" / "chart.json"
    if not cf.exists():
        rep = {"slug": slug, "ok": False, "errors": [{"rule": "no_chart", "part": None, "diff": None, "at": None,
                                                       "tick": None, "msg": "chart/chart.json not found"}],
               "warnings": [], "metrics": {}, "summary": {"errors": 1, "warnings": 0}}
    else:
        chart = Chart.load(cf)
        song = config.load_json(sd / "song.json", {}) if (sd / "song.json").exists() else {}
        tm = TempoMap.from_chart(chart)
        rep = validate_chart(chart, mode="full", song={**song, "slug": slug}, audio_sec=audio_seconds(slug),
                             analysis=load_analysis(slug, tm))
        rep = {"slug": slug, **rep}
    if write:
        config.save_json(sd / "qa" / "report.json", rep)
        try:
            config.mark_stage(slug, "validate", f"{len(rep['errors'])} errors, {len(rep['warnings'])} warnings",
                              done=not rep["errors"])
        except FileNotFoundError:
            pass
    return rep


def qa_summary(rep: dict) -> str:
    s = rep.get("summary", {})
    e, w = s.get("errors", len(rep.get("errors", []))), s.get("warnings", len(rep.get("warnings", [])))
    top = Counter(it["rule"] for it in rep.get("errors", []))
    txt = f"{e} errors, {w} warnings"
    if top:
        txt += " (" + ", ".join(f"{r} x{n}" for r, n in top.most_common(4)) + ")"
    return txt


# ============================================================================ corpus
def validate_corpus(authors=None, out_path=None, verbose=False) -> dict:
    """Run the structure/playability rules over every chart in corpus/mid."""
    from rb3f import config
    from rb3f.midi_io import read_midi

    lib = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
    res = {"charts": 0, "clean": 0, "by_rule_errors": Counter(), "by_rule_warnings": Counter(),
           "charts_with_rule": defaultdict(list), "per_chart": {}}
    for rec in lib:
        m = rec.get("mid")
        if not m or (authors and rec.get("author") not in authors):
            continue
        p = config.ROOT / m
        if not p.exists():
            continue
        try:
            ch = read_midi(p)
        except Exception as e:
            res["per_chart"][p.name] = {"read_error": str(e)}
            continue
        rep = validate_chart(ch, mode="corpus", midi_path=p, metrics=False)
        res["charts"] += 1
        s = rep["summary"]["by_rule"]
        for r, n in s.get("error", {}).items():
            res["by_rule_errors"][r] += n
            res["charts_with_rule"][r].append(p.name)
        for r, n in s.get("warning", {}).items():
            res["by_rule_warnings"][r] += n
        if not rep["errors"]:
            res["clean"] += 1
        res["per_chart"][p.name] = {"author": rec.get("author"), "errors": s.get("error", {}),
                                    "first_errors": rep["errors"][:5]}
        if verbose and rep["errors"]:
            print(p.name, rec.get("author"), dict(s.get("error", {})), file=sys.stderr)
    res["by_rule_errors"] = dict(res["by_rule_errors"])
    res["by_rule_warnings"] = dict(res["by_rule_warnings"])
    res["charts_with_rule"] = {k: v for k, v in res["charts_with_rule"].items()}
    if out_path:
        config.save_json(out_path, res)
    return res


def corpus_norms(charts) -> dict:
    """Percentiles of the fun metrics over (name, Chart) pairs -> DEFAULT_NORMS shape."""
    acc = defaultdict(lambda: defaultdict(list))
    for _name, ch in charts:
        tm = ch.tempo()
        spans = section_spans(ch, tm)
        for part in INSTR:
            p = ch.parts.get(part)
            if p is None:
                continue
            for d in DIFFS:
                gems = sorted(p.diffs.get(d, []), key=lambda g: g.tick)
                if len(gems) < 50:
                    continue
                k = f"{part}.{d}"
                acc[k]["run"].append(longest_run(gems)[0])
                acc[k]["ent"].append(lane_entropy(gems))
                for s in section_density(gems, spans, tm):
                    if s["notes"]:
                        acc[k]["nps"].append(s["nps"])
                if d == "X":
                    mc = motif_consistency(gems, ch, tm)
                    if mc is not None:
                        acc[k]["motif"].append(mc)
                    dens = section_density(gems, spans, tm)
                    c = [s["nps"] for s in dens if "chorus" in s["section"] and "pre" not in s["section"] and s["notes"]]
                    v = [s["nps"] for s in dens if "verse" in s["section"] and s["notes"]]
                    if c and v and st.mean(v) > 0:
                        acc[k]["cv"].append(st.mean(c) / st.mean(v))

    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]

    out = {}
    for k, a in acc.items():
        out[k] = {"run_p50": q(a["run"], .5), "run_p90": q(a["run"], .9),
                  "entropy_p10": round(q(a["ent"], .1), 3), "entropy_p50": round(q(a["ent"], .5), 3),
                  "nps_p05": round(q(a["nps"], .05), 3), "nps_p50": round(q(a["nps"], .5), 3),
                  "nps_p95": round(q(a["nps"], .95), 3), "charts": len(a["run"])}
        if a.get("motif"):
            out[k]["motif_p50"] = round(q(a["motif"], .5), 3)
        if a.get("cv"):
            out[k]["chorus_verse_p50"] = round(q(a["cv"], .5), 3)
    return out


# ============================================================================ CLI
def _print_report(rep: dict, limit: int = 30) -> None:
    print(f"[validate] {rep.get('slug', '')}: {qa_summary(rep)}")
    for it in rep["errors"][:limit]:
        print(f"  ERROR {it['rule']:22s} {it.get('part') or '-':7s} {it.get('diff') or '-'} {it.get('at') or '-':>9s}  {it['msg']}")
    if len(rep["errors"]) > limit:
        print(f"  ... {len(rep['errors']) - limit} more errors in qa/report.json")
    wc = Counter(it["rule"] for it in rep["warnings"])
    if wc:
        print("  warnings: " + ", ".join(f"{r} x{n}" for r, n in wc.most_common()))
    for it in rep.get("info", [])[:limit]:
        print(f"  info  {it['rule']:22s} {it.get('part') or '-':7s} {it.get('at') or '-':>9s}  {it['msg']}")


def _cmd(args) -> int:
    if args.corpus or args.corpus_norms:
        from rb3f import config

        if args.corpus_norms:
            from rb3f.chart.reduce_drums import corpus_charts

            norms = corpus_norms(corpus_charts(("Harmonix",)))
            print(json.dumps(norms, indent=1))
            return 0
        res = validate_corpus(authors=args.authors.split(",") if args.authors else None,
                              out_path=config.ROOT / "tmp" / "validate_corpus.json", verbose=args.verbose)
        print(f"[validate --corpus] {res['charts']} charts, {res['clean']} without hard errors")
        for r, n in sorted(res["by_rule_errors"].items(), key=lambda x: -x[1]):
            print(f"  ERROR   {r:24s} {n:6d} in {len(res['charts_with_rule'][r])} charts")
        for r, n in sorted(res["by_rule_warnings"].items(), key=lambda x: -x[1]):
            print(f"  warning {r:24s} {n:6d}")
        return 0
    if not args.slug:
        print("validate: need a slug (or --corpus)", file=sys.stderr)
        return 2
    rep = validate(args.slug)
    _print_report(rep)
    return 1 if rep["errors"] else 0


def register(sub) -> None:
    p = sub.add_parser("validate", help="hard rules + fun metrics -> qa/report.json (exit 1 on errors)")
    p.add_argument("slug", nargs="?")
    p.add_argument("--corpus", action="store_true", help="run the structure/playability rules over corpus/mid")
    p.add_argument("--authors", help="with --corpus: comma list of library authors (default all)")
    p.add_argument("--corpus-norms", action="store_true", help="print fun-metric percentiles of the Harmonix charts")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=_cmd)
