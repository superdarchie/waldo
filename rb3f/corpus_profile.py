"""`rb3f corpus-profile`: statistics over the reference charts in corpus/mid + corpus/library.json.

Writes `corpus/profile.json` (machine-readable targets for the charter, reducer and validator)
and `docs/CORPUS_FINDINGS.md` (readable summary with recommendations). Never touches lyric text:
vocal statistics use timing, pitch and flags only.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rb3f import config
from rb3f.midi_io import read_midi
from rb3f.model import DIFFS, FIVE_LANES, DrumPart, FivePart, VocalPart
from rb3f.timing import TempoMap

FIVE = ("guitar", "bass", "keys")
RANK_KEY = {"guitar": "guitar", "bass": "bass", "keys": "keys", "drums": "drum", "vocals": "vocals"}
LEVELS = ("downbeat", "beat", "8th", "16th", "triplet", "32nd", "other")
IOI_BINS = [(1 / 8, "1/32"), (1 / 6, "1/16T"), (1 / 4, "1/16"), (1 / 3, "1/8T"), (1 / 2, "1/8"), (2 / 3, "1/4T"),
            (3 / 4, "dotted 1/8"), (1.0, "1/4"), (1.5, "dotted 1/4"), (2.0, "1/2")]
RUN_BREAK_BEATS = 2.0          # a rest longer than this ends a run of identical gems
PEAK_WINDOW = 4.0              # seconds, for peak density
STRUM_AUTHOR = "rbchart (STRUM auto-chart)"
EXEMPLARS = {"DWAYNETHEROCKJOHNSON": "You're Welcome", "LEASALONGA": "A Whole New World",
             "IDINAMENZEL": "Let it Go"}


# ============================================================================ small helpers
def pct(xs, ps=(10, 25, 50, 75, 90)) -> dict | None:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None
    a = np.asarray(xs, dtype=float)
    d = {f"p{p}": round(float(np.percentile(a, p)), 4) for p in ps}
    d["mean"] = round(float(a.mean()), 4)
    d["n"] = int(a.size)
    return d


def section_type(name: str) -> str:
    n = name.lower()
    n = n[4:] if n.startswith("prc_") else n
    for key, typ in (("prechorus", "prechorus"), ("pre_chorus", "prechorus"), ("postchorus", "postchorus"),
                     ("post_chorus", "postchorus"), ("chorus", "chorus"), ("verse", "verse"), ("intro", "intro"),
                     ("outro", "outro"), ("ending", "outro"), ("coda", "outro"), ("bre", "outro"),
                     ("bridge", "bridge"), ("solo", "solo"), ("break", "break"), ("interlude", "interlude"),
                     ("riff", "riff"), ("hook", "chorus"), ("refrain", "chorus"), ("vamp", "interlude"),
                     ("instrumental", "interlude"), ("melody", "riff"), ("line", "riff")):
        if key in n:
            return typ
    return "other"


def base_section_name(name: str) -> str:
    n = name[4:] if name.startswith("prc_") else name
    n = re.sub(r"_?\d+[a-z]?$", "", n)
    n = re.sub(r"_[a-z]$", "", n)
    return n


def norm_counter(c: Counter, top: int | None = None) -> list:
    tot = sum(c.values())
    items = c.most_common(top)
    return [[k, v, round(v / tot, 4) if tot else 0] for k, v in items]


def bar_pattern(gems, b0, b1):
    return tuple((g.tick - b0, g.lanes) for g in gems if b0 <= g.tick < b1)


def runs_of_identical(gems, tm: TempoMap) -> list[int]:
    out = []
    run = 0
    prev = None
    for g in gems:
        if prev is not None and g.lanes == prev.lanes and (g.tick - prev.tick) <= RUN_BREAK_BEATS * tm.beat_len_at(prev.tick):
            run += 1
        else:
            if run:
                out.append(run)
            run = 1
        prev = g
    if run:
        out.append(run)
    return out


def lag_repeats(pats: list) -> dict:
    """Share of non-empty bars equal to the bar k earlier (k = 2, 4) and of 2-bar units equal to the
    previous 2-bar unit."""
    out = {}
    for k in (2, 4):
        den = sum(1 for i in range(k, len(pats)) if pats[i] and pats[i - k])
        num = sum(1 for i in range(k, len(pats)) if pats[i] and pats[i - k] and pats[i] == pats[i - k])
        out[f"bar_repeat_lag{k}"] = num / den if den else None
    units = [(pats[i], pats[i + 1]) for i in range(0, len(pats) - 1, 2)]
    den = sum(1 for a, b in zip(units, units[1:]) if any(a) and any(b))
    num = sum(1 for a, b in zip(units, units[1:]) if any(a) and any(b) and a == b)
    out["unit2_repeat_prev"] = num / den if den else None
    return out


def lane_entropy(gems) -> float:
    """Shannon entropy (bits) of the gem-shape distribution (chords count as their own symbol)."""
    c = Counter(g.lanes for g in gems)
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values()) if n else 0.0


def ioi_bin(beats: float) -> str:
    best = min(IOI_BINS, key=lambda b: abs(math.log(beats / b[0])) if beats > 0 else 9e9)
    if beats > 2.5:
        return ">1/2"
    return best[1]


def peak_density(secs: list[float], window: float = PEAK_WINDOW) -> float:
    if not secs:
        return 0.0
    j = 0
    best = 0
    for i in range(len(secs)):
        while secs[i] - secs[j] > window:
            j += 1
        best = max(best, i - j + 1)
    return best / window


def tick_level(tm: TempoMap, tick: int) -> str:
    lv = tm.metric_level(tick)
    return lv if lv in LEVELS else "other"


def sections_spans(chart, tm: TempoMap, end: int):
    secs = sorted(chart.sections)
    out = []
    for i, (t, name) in enumerate(secs):
        t1 = secs[i + 1][0] if i + 1 < len(secs) else end
        if t1 > t:
            out.append((t, t1, name))
    return out


# ============================================================================ per-song analysis
def analyse_five(part: FivePart, tm: TempoMap, sect, span_x) -> dict:
    res = {}
    x = sorted(part.diffs.get("X", []), key=lambda g: g.tick)
    xmap = {g.tick: g for g in x}
    t0x, t1x = span_x
    dur_s = max(1e-6, tm.tick_to_sec(t1x) - tm.tick_to_sec(t0x)) if x else 0
    for d in DIFFS:
        gems = sorted(part.diffs.get(d, []), key=lambda g: g.tick)
        if not gems:
            res[d] = {"n": 0}
            continue
        secs = [tm.tick_to_sec(g.tick) for g in gems]
        r: dict = {"n": len(gems), "nps": len(gems) / dur_s if dur_s else None,
                   "nps_peak": peak_density(secs)}
        chords = [g for g in gems if len(g.lanes) > 1]
        r["chord_ratio"] = len(chords) / len(gems)
        r["chord_shapes"] = Counter(g.lanes for g in chords)
        r["chord_sizes"] = Counter(len(g.lanes) for g in gems)
        r["lane_all"] = Counter(c for g in gems for c in g.lanes)
        singles = [g for g in gems if len(g.lanes) == 1]
        r["lane_single"] = Counter(g.lanes for g in singles)
        tr = np.zeros((5, 5), dtype=int)
        for a, b in zip(gems, gems[1:]):
            if len(a.lanes) == 1 and len(b.lanes) == 1:
                tr[FIVE_LANES.index(a.lanes), FIVE_LANES.index(b.lanes)] += 1
        r["transitions"] = tr
        sus = [g for g in gems if g.dur > 0]
        r["sustain_ratio"] = len(sus) / len(gems)
        r["sustain_beats"] = [g.dur / tm.beat_len_at(g.tick) for g in sus]
        iois = [(b.tick - a.tick) for a, b in zip(gems, gems[1:]) if b.tick > a.tick]
        ioi_b = [(b.tick - a.tick) / tm.beat_len_at(a.tick) for a, b in zip(gems, gems[1:]) if b.tick > a.tick]
        ioi_ms = [1000 * (tm.tick_to_sec(b.tick) - tm.tick_to_sec(a.tick)) for a, b in zip(gems, gems[1:]) if b.tick > a.tick]
        r["min_gap_ticks"] = min(iois) if iois else None
        r["min_gap_ms"] = min(ioi_ms) if ioi_ms else None
        r["ioi_ms"] = ioi_ms
        r["ioi_bins"] = Counter(ioi_bin(b) for b in ioi_b)
        r["hopo_ratio"] = sum(1 for g in gems if "h" in g.flags) / len(gems)
        r["strum_ratio"] = sum(1 for g in gems if "s" in g.flags) / len(gems)
        runs = runs_of_identical(gems, tm)
        r["runs"] = runs
        r["max_run"] = max(runs) if runs else 0
        # motif reuse
        pats = []
        bar = tm.bar_of(gems[0].tick)
        last_bar = tm.bar_of(gems[-1].tick)
        ticks = [g.tick for g in gems]
        for b in range(bar, last_bar + 1):
            b0, b1 = tm.bar_start_tick(b), tm.bar_end_tick(b)
            i0, i1 = bisect.bisect_left(ticks, b0), bisect.bisect_left(ticks, b1)
            pats.append(tuple((g.tick - b0, g.lanes) for g in gems[i0:i1]) if i1 > i0 else None)
        nonempty = [p for p in pats if p]
        prev_rep = sum(1 for a, b in zip(pats, pats[1:]) if a and b and a == b)
        prev_den = sum(1 for a, b in zip(pats, pats[1:]) if a and b)
        r.update(lag_repeats(pats))
        r["lane_entropy"] = lane_entropy(gems)
        cnt = Counter(nonempty)
        r["bar_repeat_prev"] = prev_rep / prev_den if prev_den else None
        r["bar_repeat_any"] = (sum(v for v in cnt.values() if v > 1) / len(nonempty)) if nonempty else None
        r["distinct_bar_ratio"] = len(cnt) / len(nonempty) if nonempty else None
        # density per section type
        bysec = defaultdict(list)
        silent = Counter()
        for s0, s1, name in sect:
            sl = tm.tick_to_sec(s1) - tm.tick_to_sec(s0)
            if sl < 2.0:
                continue
            n = bisect.bisect_left(ticks, s1) - bisect.bisect_left(ticks, s0)
            typ = section_type(name)
            if n:
                bysec[typ].append(n / sl)
            else:
                silent[typ] += 1
        r["nps_by_section"] = dict(bysec)
        r["silent_sections"] = silent
        if d != "X" and x:
            kept = defaultdict(lambda: [0, 0])
            lane_map = np.zeros((5, 5), dtype=int)
            chord_map = Counter()
            sus_x = sus_kept = 0
            dur_ratio = []
            dmap = {g.tick: g for g in gems}
            for g in x:
                lv = tick_level(tm, g.tick)
                kept[lv][1] += 1
                h = dmap.get(g.tick)
                if h is None:
                    continue
                kept[lv][0] += 1
                if len(g.lanes) == 1 and len(h.lanes) == 1:
                    lane_map[FIVE_LANES.index(g.lanes), FIVE_LANES.index(h.lanes)] += 1
                elif len(g.lanes) > 1:
                    chord_map[(g.lanes, h.lanes)] += 1
                if g.dur > 0:
                    sus_x += 1
                    if h.dur > 0:
                        sus_kept += 1
                        dur_ratio.append(h.dur / g.dur)
            extra = sum(1 for g in gems if g.tick not in xmap)
            r["kept_by_level"] = {k: list(v) for k, v in kept.items()}
            r["lane_map"] = lane_map
            r["chord_map"] = chord_map
            r["sustain_kept"] = [sus_kept, sus_x]
            r["dur_ratio"] = dur_ratio
            r["density_ratio"] = len(gems) / len(x)
            r["not_in_x"] = extra / len(gems)
            r["max_lane"] = max(FIVE_LANES.index(c) for g in gems for c in g.lanes)
        if d == "X":
            r["max_lane"] = max(FIVE_LANES.index(c) for g in gems for c in g.lanes)
        res[d] = r
    res["overdrive"] = [s.dur / tm.tpq for s in part.overdrive]
    res["solos"] = [s.dur / tm.tpq for s in part.solos]
    res["od_ticks"] = [(s.tick, s.tick + s.dur) for s in part.overdrive]
    res["span_beats"] = (t1x - t0x) / tm.tpq if x else 0
    res["span_sec"] = dur_s
    res["has_trills"] = len(part.trills)
    res["has_tremolos"] = len(part.tremolos)
    return res


DRUM_PAD = {"R": "R", "Y": "Y", "y": "Y", "B": "B", "b": "B", "G": "G", "g": "G", "K": "K"}


def drum_groove_string(tm: TempoMap, bar: int, gems) -> str:
    from rb3f.tab import _render_bar_tokens

    toks, _slots, _lossy, _own = _render_bar_tokens(tm, bar, gems, "drums", -1)
    return "| " + " | ".join(" ".join(t) for t in toks) + " |"


def analyse_drums(part: DrumPart, tm: TempoMap, sect, span_x) -> dict:
    res = {}
    x = sorted(part.diffs.get("X", []), key=lambda g: g.tick)
    t0x, t1x = span_x
    dur_s = max(1e-6, tm.tick_to_sec(t1x) - tm.tick_to_sec(t0x)) if x else 0
    for d in DIFFS:
        gems = sorted(part.diffs.get(d, []), key=lambda g: g.tick)
        if not gems:
            res[d] = {"n": 0}
            continue
        ticks = [g.tick for g in gems]
        secs = [tm.tick_to_sec(t) for t in ticks]
        r = {"n": len(gems), "nps": len(gems) / dur_s if dur_s else None, "nps_peak": peak_density(secs)}
        lanes = Counter(c for g in gems for c in g.lanes)
        r["lanes"] = lanes
        cym = sum(lanes[c] for c in "YBG")
        tom = sum(lanes[c] for c in "ybg")
        r["tom_share"] = tom / (tom + cym) if tom + cym else 0
        r["kick_ps"] = lanes["K"] / dur_s if dur_s else None
        r["kick_share"] = sum(1 for g in gems if "K" in g.lanes) / len(gems)
        r["hits_ps"] = sum(lanes.values()) / dur_s if dur_s else None
        r["combos"] = Counter(g.lanes for g in gems)
        r["limbs"] = Counter(len(g.lanes) for g in gems)
        ioi_ms = [1000 * (b - a) for a, b in zip(secs, secs[1:]) if b > a]
        r["min_gap_ms"] = min(ioi_ms) if ioi_ms else None
        r["ioi_ms"] = ioi_ms
        runs = runs_of_identical(gems, tm)
        r["runs"] = runs
        r["max_run"] = max(runs) if runs else 0
        pats = []
        for b in range(tm.bar_of(ticks[0]), tm.bar_of(ticks[-1]) + 1):
            b0, b1 = tm.bar_start_tick(b), tm.bar_end_tick(b)
            i0, i1 = bisect.bisect_left(ticks, b0), bisect.bisect_left(ticks, b1)
            pats.append(tuple((g.tick - b0, g.lanes) for g in gems[i0:i1]) if i1 > i0 else None)
        nonempty = [p for p in pats if p]
        prev_den = sum(1 for a, b in zip(pats, pats[1:]) if a and b)
        r.update(lag_repeats(pats))
        r["lane_entropy"] = lane_entropy(gems)
        r["bar_repeat_prev"] = (sum(1 for a, b in zip(pats, pats[1:]) if a and b and a == b) / prev_den) if prev_den else None
        cnt = Counter(nonempty)
        r["bar_repeat_any"] = (sum(v for v in cnt.values() if v > 1) / len(nonempty)) if nonempty else None
        r["distinct_bar_ratio"] = len(cnt) / len(nonempty) if nonempty else None
        bysec = defaultdict(list)
        for s0, s1, name in sect:
            sl = tm.tick_to_sec(s1) - tm.tick_to_sec(s0)
            if sl < 2.0:
                continue
            n = bisect.bisect_left(ticks, s1) - bisect.bisect_left(ticks, s0)
            if n:
                bysec[section_type(name)].append(n / sl)
        r["nps_by_section"] = dict(bysec)
        # kicks per 4/4 bar
        if d == "X":
            grooves = Counter()
            for b in range(tm.bar_of(ticks[0]), tm.bar_of(ticks[-1]) + 1):
                b0, b1, n_, d_ = tm.bar_info(b)
                if (n_, d_) != (4, 4) or b1 - b0 != 1920:
                    continue
                i0, i1 = bisect.bisect_left(ticks, b0), bisect.bisect_left(ticks, b1)
                if i1 - i0 < 4:
                    continue
                # skip bars inside fills
                if any(f.tick < b1 and f.tick + f.dur > b0 for f in part.fills):
                    continue
                grooves[drum_groove_string(tm, b, gems[i0:i1])] += 1
            r["grooves"] = grooves
        if d != "X" and x:
            dmap = {g.tick: g for g in gems}
            kept = defaultdict(lambda: [0, 0])
            lane_kept = defaultdict(lambda: [0, 0])
            for g in x:
                lv = tick_level(tm, g.tick)
                h = dmap.get(g.tick)
                kept[lv][1] += 1
                if h is not None:
                    kept[lv][0] += 1
                hp = {DRUM_PAD[c] for c in h.lanes} if h else set()
                for c in g.lanes:
                    lane_kept[c][1] += 1
                    if DRUM_PAD[c] in hp:
                        lane_kept[c][0] += 1
            r["kept_by_level"] = {k: list(v) for k, v in kept.items()}
            r["lane_kept"] = {k: list(v) for k, v in lane_kept.items()}
            r["density_ratio"] = len(gems) / len(x)
            r["kick_with_pad"] = sum(1 for g in gems if "K" in g.lanes and len(g.lanes) > 1) / len(gems)
        res[d] = r
    res["overdrive"] = [s.dur / tm.tpq for s in part.overdrive]
    res["od_ticks"] = [(s.tick, s.tick + s.dur) for s in part.overdrive]
    res["solos"] = [s.dur / tm.tpq for s in part.solos]
    fills = [f for f in part.fills if f.dur > 0]
    res["fills_len_beats"] = [f.dur / tm.tpq for f in fills]
    offs = []
    for f in fills:
        e = f.tick + f.dur
        bl = tm.bar_start_tick(tm.bar_of(e))
        nb = tm.bar_start_tick(tm.bar_of(e) + 1)
        near = bl if e - bl <= nb - e else nb
        offs.append((e - near) / tm.tpq)
    res["fill_end_offset_beats"] = offs
    res["fills_end_on_bar"] = (sum(1 for o in offs if abs(o) <= 0.25) / len(offs)) if offs else None
    fill_bars = [tm.bar_of(f.tick) for f in fills]
    res["fill_spacing_bars"] = [b - a for a, b in zip(fill_bars, fill_bars[1:])]
    res["n_fills"] = len(fills)
    res["span_sec"] = dur_s
    res["span_beats"] = (t1x - t0x) / tm.tpq if x else 0
    res["mix"] = part.mix
    seqs = defaultdict(list)
    for _t, n, cfg in sorted(part.mix_events):
        if not seqs[n] or seqs[n][-1] != cfg:
            seqs[n].append(cfg)
    res["mix_changes"] = sum(len(v) - 1 for v in seqs.values())
    res["kick2x"] = len(part.kick2x)
    res["rolls"] = len(part.rolls)
    res["od_fill_conflicts"] = sum(1 for o in part.overdrive for f in fills if o.tick < f.tick + f.dur and f.tick < o.tick + o.dur)
    return res


def analyse_vocals(ch, tm: TempoMap) -> dict | None:
    v = ch.parts.get("vocals")
    if not isinstance(v, VocalPart) or not v.notes:
        return None
    notes = sorted(v.notes, key=lambda n: n.tick)
    res = {"n": len(notes)}
    phr = sorted(v.phrases)
    res["phrase_beats"] = [s.dur / tm.tpq for s in phr]
    res["phrase_sec"] = [tm.duration_sec(s.tick, s.dur) for s in phr]
    starts = [n.tick for n in notes]
    res["notes_per_phrase"] = [bisect.bisect_left(starts, s.tick + s.dur) - bisect.bisect_left(starts, s.tick) for s in phr]
    res["phrase_gap_sec"] = [tm.tick_to_sec(b.tick) - tm.tick_to_sec(a.tick + a.dur) for a, b in zip(phr, phr[1:])]
    pitched = [n.pitch for n in notes if n.pitch is not None and not any(c in n.flags for c in "#^")]
    res["pitch_range"] = (max(pitched) - min(pitched)) if pitched else None
    res["pitch_min"] = min(pitched) if pitched else None
    res["pitch_max"] = max(pitched) if pitched else None
    res["pitch_median"] = float(np.median(pitched)) if pitched else None
    res["talky_share"] = sum(1 for n in notes if "#" in n.flags or "^" in n.flags) / len(notes)
    res["slide_share"] = sum(1 for n in notes if "+" in n.flags) / len(notes)
    res["note_beats"] = [n.dur / tm.beat_len_at(n.tick) for n in notes]
    span = tm.tick_to_sec(notes[-1].tick + notes[-1].dur) - tm.tick_to_sec(notes[0].tick)
    res["nps"] = len(notes) / span if span > 0 else None
    res["span_sec"] = span
    res["od_per_phrase"] = len(v.overdrive) / len(phr) if phr else None
    res["n_phrases"] = len(phr)
    res["percussion"] = len(v.percussion)
    res["od"] = len(v.overdrive)
    for h in ("harm2", "harm3"):
        hp = ch.parts.get(h)
        if isinstance(hp, VocalPart) and hp.notes:
            hn = sorted(hp.notes, key=lambda n: n.tick)
            hs = [n.tick for n in hn]
            cov = 0
            for n in notes:
                i = bisect.bisect_left(hs, n.tick - 4 * tm.tpq)
                ok = False
                while i < len(hn) and hn[i].tick < n.tick + max(1, n.dur):
                    if hn[i].tick + max(1, hn[i].dur) > n.tick:
                        ok = True
                        break
                    i += 1
                cov += ok
            res[f"{h}_coverage"] = cov / len(notes)
            res[f"{h}_notes"] = len(hn)
            hpitch = [n.pitch for n in hn if n.pitch is not None]
            res[f"{h}_median_offset"] = (float(np.median(hpitch)) - res["pitch_median"]) if hpitch and pitched else None
        else:
            res[f"{h}_coverage"] = 0.0
            res[f"{h}_notes"] = 0
    return res


def analyse_song(path: str, meta: dict) -> dict:
    ch = read_midi(path)
    tm = ch.tempo()
    ev = ch.events
    end = ev.end if ev.end is not None else ch.last_content_tick()
    sect = sections_spans(ch, tm, end)
    out = {"file": os.path.basename(path), "shortname": meta.get("shortname"), "title": meta.get("title"),
           "artist": meta.get("artist"), "author": meta.get("author"), "genre": meta.get("genre"),
           "folder": meta.get("folder"), "rank": meta.get("rank", {}), "vocal_parts": meta.get("vocal_parts"),
           "harmonix": meta.get("author") == "Harmonix", "strum": meta.get("author") == STRUM_AUTHOR}
    # first gem over all instrument parts
    firsts = []
    lasts = []
    for k, p in ch.parts.items():
        if isinstance(p, (FivePart, DrumPart)):
            for d in DIFFS:
                if p.diffs.get(d):
                    firsts.append(min(g.tick for g in p.diffs[d]))
                    lasts.append(max(g.tick + getattr(g, "dur", 0) for g in p.diffs[d]))
        elif isinstance(p, VocalPart) and p.notes:
            firsts.append(min(n.tick for n in p.notes))
            lasts.append(max(n.tick + n.dur for n in p.notes))
    first = min(firsts) if firsts else 0
    last = max(lasts) if lasts else 0
    s = {"first_gem_sec": tm.tick_to_sec(first), "first_gem_bar": tm.bar_of(first),
         "first_gem_on_bar_line": tm.bar_start_tick(tm.bar_of(first)) == first,
         "music_start_sec": tm.tick_to_sec(ev.music_start) if ev.music_start is not None else None,
         "music_end_sec": tm.tick_to_sec(ev.music_end) if ev.music_end is not None else None,
         "end_sec": tm.tick_to_sec(end), "last_gem_sec": tm.tick_to_sec(last),
         "n_tempo": len(ch.tempo_map), "n_ts": len(ch.time_signatures),
         "ts_set": sorted({f"{n}/{d}" for _t, n, d in ch.time_signatures}),
         "bpm_median": float(np.median([b for _t, b in ch.tempo_map])),
         "bpm_first": ch.tempo_map[0][1], "coda": ev.coda is not None}
    if ev.music_end is not None:
        s["music_end_to_end_sec"] = tm.tick_to_sec(end) - tm.tick_to_sec(ev.music_end)
        s["music_end_to_end_beats"] = (end - ev.music_end) / tm.tpq
        s["last_gem_to_music_end_sec"] = tm.tick_to_sec(ev.music_end) - tm.tick_to_sec(last)
    if ev.music_start is not None:
        s["music_start_to_first_gem_sec"] = tm.tick_to_sec(first) - tm.tick_to_sec(ev.music_start)
    dur_min = max(1e-6, (tm.tick_to_sec(last) - tm.tick_to_sec(first)) / 60)
    s["tempo_per_min"] = len(ch.tempo_map) / dur_min
    s["song_minutes"] = dur_min
    # tempo stability: median |delta bpm| between consecutive events
    bp = [b for _t, b in ch.tempo_map]
    s["tempo_delta_median"] = float(np.median(np.abs(np.diff(bp)))) if len(bp) > 1 else 0.0
    s["sections"] = [[name, section_type(name), round(tm.ticks_to_beats(t0, t1) / 4, 2), round(tm.tick_to_sec(t1) - tm.tick_to_sec(t0), 2)]
                     for t0, t1, name in sect]
    s["n_sections"] = len(sect)
    out["structure"] = s
    out["parts_present"] = sorted(k for k, p in ch.parts.items()
                                  if (isinstance(p, (FivePart, DrumPart)) and any(p.diffs.get(d) for d in DIFFS))
                                  or (isinstance(p, VocalPart) and p.notes))
    for k in FIVE:
        p = ch.parts.get(k)
        if isinstance(p, FivePart) and p.diffs.get("X"):
            x = p.diffs["X"]
            out[k] = analyse_five(p, tm, sect, (min(g.tick for g in x), max(g.tick + g.dur for g in x)))
    p = ch.parts.get("drums")
    if isinstance(p, DrumPart) and p.diffs.get("X"):
        x = p.diffs["X"]
        out["drums"] = analyse_drums(p, tm, sect, (min(g.tick for g in x), max(g.tick for g in x)))
    out["vocals"] = analyse_vocals(ch, tm)
    # unison detection: an overdrive phrase on guitar that overlaps one on bass AND drums
    od = {k: out[k]["od_ticks"] for k in ("guitar", "bass", "drums") if out.get(k)}
    if len(od) == 3:
        def ov(a, lst):
            return any(a[0] < b[1] and b[0] < a[1] for b in lst)
        uni = sum(1 for a in od["guitar"] if ov(a, od["bass"]) and ov(a, od["drums"]))
        out["unison_share"] = uni / len(od["guitar"]) if od["guitar"] else None
    # OD in the last 8 bars
    last_bar = tm.bar_of(last)
    for k in ("guitar", "bass", "drums", "keys"):
        if out.get(k):
            out[k]["od_in_last8"] = sum(1 for a, b in out[k]["od_ticks"] if tm.bar_of(a) > last_bar - 8)
    out["_tm_bars"] = last_bar
    return out


# ============================================================================ aggregation
def _sum_counters(cs) -> Counter:
    tot = Counter()
    for c in cs:
        tot.update(c)
    return tot


def _matrix(ms):
    tot = np.zeros((5, 5), dtype=float)
    for m in ms:
        tot += m
    rows = tot.sum(axis=1, keepdims=True)
    prob = np.divide(tot, rows, out=np.zeros_like(tot), where=rows > 0)
    return {"counts": tot.astype(int).tolist(), "row_prob": np.round(prob, 3).tolist(), "lanes": list(FIVE_LANES)}


def agg_five(songs: list[dict], part: str) -> dict:
    ss = [s[part] for s in songs if s.get(part)]
    out = {"songs": len(ss)}
    for d in DIFFS:
        rs = [x[d] for x in ss if x.get(d, {}).get("n")]
        if not rs:
            continue
        a = {"songs": len(rs)}
        for k in ("nps", "nps_peak", "chord_ratio", "sustain_ratio", "hopo_ratio", "strum_ratio", "min_gap_ms",
                  "max_run", "bar_repeat_prev", "bar_repeat_lag2", "bar_repeat_lag4", "unit2_repeat_prev",
                  "bar_repeat_any", "distinct_bar_ratio", "max_lane", "lane_entropy"):
            a[k] = pct([r.get(k) for r in rs])
        a["min_gap_ticks"] = pct([r.get("min_gap_ticks") for r in rs], (5, 10, 25, 50))
        a["ioi_ms"] = pct([v for r in rs for v in r["ioi_ms"]], (1, 5, 10, 25, 50))
        a["ioi_bins"] = norm_counter(_sum_counters(r["ioi_bins"] for r in rs))
        a["sustain_beats"] = pct([v for r in rs for v in r["sustain_beats"]])
        allruns = [v for r in rs for v in r["runs"]]
        a["runs_all"] = pct(allruns, (50, 75, 90, 95, 99))
        a["runs_ge2"] = pct([v for v in allruns if v >= 2], (50, 75, 90, 95, 99))
        a["chord_shapes"] = norm_counter(_sum_counters(r["chord_shapes"] for r in rs), 20)
        a["chord_sizes"] = norm_counter(_sum_counters(r["chord_sizes"] for r in rs))
        a["lane_all"] = norm_counter(_sum_counters(r["lane_all"] for r in rs))
        a["lane_single"] = norm_counter(_sum_counters(r["lane_single"] for r in rs))
        a["transitions"] = _matrix([r["transitions"] for r in rs])
        tr = np.array(a["transitions"]["counts"], dtype=float)
        a["same_lane_repeat"] = round(float(np.trace(tr) / tr.sum()), 4) if tr.sum() else None
        steps = Counter()
        for i in range(5):
            for j in range(5):
                steps[j - i] += int(tr[i, j])
        a["single_step_hist"] = norm_counter(steps)
        bysec = defaultdict(list)
        for r in rs:
            for typ, vals in r["nps_by_section"].items():
                bysec[typ].extend(vals)
        a["nps_by_section"] = {k: pct(v) for k, v in sorted(bysec.items()) if len(v) >= 5}
        if d != "X":
            kept = defaultdict(lambda: [0, 0])
            for r in rs:
                for k, (kk, tt) in r.get("kept_by_level", {}).items():
                    kept[k][0] += kk
                    kept[k][1] += tt
            a["kept_by_level"] = {k: {"kept": v[0], "of": v[1], "ratio": round(v[0] / v[1], 4) if v[1] else None}
                                  for k, v in kept.items()}
            a["kept_by_level_song_p50"] = {
                k: pct([r["kept_by_level"][k][0] / r["kept_by_level"][k][1] for r in rs
                        if r.get("kept_by_level", {}).get(k, [0, 0])[1] >= 8], (25, 50, 75))
                for k in LEVELS}
            a["lane_map"] = _matrix([r["lane_map"] for r in rs if "lane_map" in r])
            cm = _sum_counters(r.get("chord_map", Counter()) for r in rs)
            tot = sum(cm.values())
            outcome = Counter()
            for (xs, hs), v in cm.items():
                outcome["same chord" if xs == hs else ("other chord" if len(hs) > 1 else "single note")] += v
            a["chord_outcome"] = norm_counter(outcome)
            a["chord_map_top"] = [[f"{xs}->{hs}", v, round(v / tot, 4)] for (xs, hs), v in cm.most_common(25)]
            # per X shape, most common result
            byx = defaultdict(Counter)
            for (xs, hs), v in cm.items():
                byx[xs][hs] += v
            a["chord_map_by_x"] = {xs: norm_counter(c, 4) for xs, c in sorted(byx.items(), key=lambda kv: -sum(kv[1].values()))[:12]}
            sk = [r["sustain_kept"] for r in rs if r.get("sustain_kept")]
            a["sustain_kept"] = round(sum(x[0] for x in sk) / max(1, sum(x[1] for x in sk)), 4)
            a["sustain_dur_ratio"] = pct([v for r in rs for v in r.get("dur_ratio", [])])
            a["density_ratio"] = pct([r.get("density_ratio") for r in rs])
            a["not_in_x"] = pct([r.get("not_in_x") for r in rs])
        out[d] = a
    out["od_len_beats"] = pct([v for x in ss for v in x["overdrive"]])
    out["od_per_40_beats"] = pct([len(x["overdrive"]) / (x["span_beats"] / 40) for x in ss if x["span_beats"] > 40])
    out["od_per_min"] = pct([len(x["overdrive"]) / (x["span_sec"] / 60) for x in ss if x["span_sec"] > 30])
    out["od_in_last8_songs"] = sum(1 for x in ss if x.get("od_in_last8"))
    out["solo_songs"] = sum(1 for x in ss if x["solos"])
    out["solo_len_beats"] = pct([v for x in ss for v in x["solos"]])
    out["solos_per_song"] = pct([len(x["solos"]) for x in ss if x["solos"]])
    out["trill_songs"] = sum(1 for x in ss if x["has_trills"])
    out["tremolo_songs"] = sum(1 for x in ss if x["has_tremolos"])
    return out


def agg_drums(songs: list[dict]) -> dict:
    ss = [s["drums"] for s in songs if s.get("drums")]
    out = {"songs": len(ss)}
    for d in DIFFS:
        rs = [x[d] for x in ss if x.get(d, {}).get("n")]
        if not rs:
            continue
        a = {"songs": len(rs)}
        for k in ("nps", "nps_peak", "tom_share", "kick_ps", "kick_share", "hits_ps", "min_gap_ms", "max_run",
                  "bar_repeat_prev", "bar_repeat_lag2", "bar_repeat_lag4", "unit2_repeat_prev", "bar_repeat_any",
                  "distinct_bar_ratio", "lane_entropy"):
            a[k] = pct([r.get(k) for r in rs])
        a["ioi_ms"] = pct([v for r in rs for v in r["ioi_ms"]], (1, 5, 10, 25, 50))
        lanes = _sum_counters(r["lanes"] for r in rs)
        a["lanes"] = norm_counter(lanes)
        a["combos"] = norm_counter(_sum_counters(r["combos"] for r in rs), 20)
        a["limbs"] = norm_counter(_sum_counters(r["limbs"] for r in rs))
        a["tom_songs"] = sum(1 for r in rs if r["tom_share"] > 0)
        allruns = [v for r in rs for v in r["runs"]]
        a["runs_ge2"] = pct([v for v in allruns if v >= 2], (50, 75, 90, 95, 99))
        bysec = defaultdict(list)
        for r in rs:
            for typ, vals in r["nps_by_section"].items():
                bysec[typ].extend(vals)
        a["nps_by_section"] = {k: pct(v) for k, v in sorted(bysec.items()) if len(v) >= 5}
        if d == "X":
            g = Counter()
            gs = Counter()
            for r in rs:
                g.update(r.get("grooves", {}))
                gs.update(set(r.get("grooves", {})))
            tot = sum(g.values())
            a["grooves_top"] = [[k, v, round(v / tot, 4), gs[k]] for k, v in g.most_common(25)]
            a["groove_bars"] = tot
        if d != "X":
            kept = defaultdict(lambda: [0, 0])
            lk = defaultdict(lambda: [0, 0])
            for r in rs:
                for k, (kk, tt) in r.get("kept_by_level", {}).items():
                    kept[k][0] += kk
                    kept[k][1] += tt
                for k, (kk, tt) in r.get("lane_kept", {}).items():
                    lk[k][0] += kk
                    lk[k][1] += tt
            a["kept_by_level"] = {k: {"kept": v[0], "of": v[1], "ratio": round(v[0] / v[1], 4) if v[1] else None}
                                  for k, v in kept.items()}
            a["lane_kept"] = {k: {"kept": v[0], "of": v[1], "ratio": round(v[0] / v[1], 4) if v[1] else None}
                              for k, v in sorted(lk.items())}
            a["density_ratio"] = pct([r.get("density_ratio") for r in rs])
            a["kick_with_pad"] = pct([r.get("kick_with_pad") for r in rs])
        out[d] = a
    out["fills_per_min"] = pct([x["n_fills"] / (x["span_sec"] / 60) for x in ss if x["span_sec"] > 30])
    out["fill_len_beats"] = pct([v for x in ss for v in x["fills_len_beats"]])
    out["fill_spacing_bars"] = pct([v for x in ss for v in x["fill_spacing_bars"]])
    out["fills_end_on_bar"] = pct([x["fills_end_on_bar"] for x in ss if x["fills_end_on_bar"] is not None])
    out["fill_end_offset_beats"] = pct([v for x in ss for v in x["fill_end_offset_beats"]], (5, 25, 50, 75, 95))
    out["od_len_beats"] = pct([v for x in ss for v in x["overdrive"]])
    out["od_per_40_beats"] = pct([len(x["overdrive"]) / (x["span_beats"] / 40) for x in ss if x["span_beats"] > 40])
    out["od_per_min"] = pct([len(x["overdrive"]) / (x["span_sec"] / 60) for x in ss if x["span_sec"] > 30])
    out["od_fill_conflict_songs"] = sum(1 for x in ss if x["od_fill_conflicts"])
    out["solo_songs"] = sum(1 for x in ss if x["solos"])
    out["mix"] = norm_counter(Counter(x["mix"] for x in ss))
    out["mix_change_songs"] = sum(1 for x in ss if x["mix_changes"])
    out["kick2x_songs"] = sum(1 for x in ss if x["kick2x"])
    out["roll_songs"] = sum(1 for x in ss if x["rolls"])
    return out


def agg_vocals(songs: list[dict]) -> dict:
    vs = [s["vocals"] for s in songs if s.get("vocals")]
    out = {"songs": len(vs)}
    for k in ("phrase_beats", "phrase_sec", "notes_per_phrase", "phrase_gap_sec", "note_beats"):
        out[k] = pct([v for x in vs for v in x[k]])
    for k in ("pitch_range", "pitch_min", "pitch_max", "pitch_median", "talky_share", "slide_share", "nps",
              "od_per_phrase", "n_phrases"):
        out[k] = pct([x.get(k) for x in vs])
    for h in ("harm2", "harm3"):
        hs = [x for x in vs if x[f"{h}_notes"]]
        out[f"{h}_songs"] = len(hs)
        out[f"{h}_coverage"] = pct([x[f"{h}_coverage"] for x in hs])
        out[f"{h}_median_offset"] = pct([x[f"{h}_median_offset"] for x in hs if x[f"{h}_median_offset"] is not None])
    out["percussion_songs"] = sum(1 for x in vs if x["percussion"])
    out["phrase_gap_over_600ms"] = round(sum(1 for x in vs for g in x["phrase_gap_sec"] if g > 0.6) /
                                         max(1, sum(len(x["phrase_gap_sec"]) for x in vs)), 4)
    return out


def agg_structure(songs: list[dict]) -> dict:
    st = [s["structure"] for s in songs]
    out = {"songs": len(st)}
    for k in ("first_gem_sec", "first_gem_bar", "music_start_sec", "music_end_to_end_sec", "music_end_to_end_beats",
              "last_gem_to_music_end_sec", "music_start_to_first_gem_sec", "n_tempo", "tempo_per_min", "n_ts",
              "bpm_median", "n_sections", "song_minutes", "tempo_delta_median"):
        out[k] = pct([x.get(k) for x in st])
    out["first_gem_on_bar_line"] = round(sum(1 for x in st if x["first_gem_on_bar_line"]) / len(st), 4) if st else None
    out["constant_tempo_songs"] = sum(1 for x in st if x["n_tempo"] == 1)
    out["ts_change_songs"] = sum(1 for x in st if x["n_ts"] > 1)
    out["ts_used"] = norm_counter(Counter(t for x in st for t in x["ts_set"]))
    names = Counter()
    bases = Counter()
    types = Counter()
    lens = defaultdict(list)
    for x in st:
        for name, typ, bars, sec in x["sections"]:
            names[name] += 1
            bases[base_section_name(name)] += 1
            types[typ] += 1
            lens[typ].append(bars)
    out["section_names_top"] = norm_counter(names, 40)
    out["section_bases_top"] = norm_counter(bases, 30)
    out["section_types"] = norm_counter(types)
    out["section_len_bars"] = {k: pct(v) for k, v in sorted(lens.items()) if len(v) >= 5}
    out["section_coverage"] = {typ: round(sum(1 for x in st if any(t == typ for _n, t, _b, _s in x["sections"])) / len(st), 3)
                               for typ in ("intro", "verse", "prechorus", "chorus", "bridge", "solo", "outro")} if st else {}
    out["coda_songs"] = sum(1 for x in st if x["coda"])
    return out


# ============================================================================ difficulty ranks
TIER_CUTS = {}


def infer_tiers(lib: list[dict]) -> dict:
    """Rank values are tier lower bounds. Cutoffs come from the Harmonix-authored entries (clean, one value
    per tier); keys and real_keys share one scale, so a keys tier missing from Harmonix is taken from real_keys."""
    out = {}
    hmx = [x for x in lib if x.get("author") == "Harmonix" and x.get("rank")]
    for inst in ("guitar", "bass", "drum", "keys", "vocals", "band", "real_keys"):
        ch = Counter(x["rank"][inst] for x in hmx)
        c = Counter(x["rank"][inst] for x in lib if x.get("rank"))
        vals = sorted(v for v in ch if v > 0)
        out[inst] = {"values": vals, "counts": {str(v): c[v] for v in sorted(c) if v > 0},
                     "off_scale": sorted(v for v in c if v > 0 and v not in vals)}
    rk = out["real_keys"]["values"]
    if len(out["keys"]["values"]) < 7 and set(out["keys"]["values"]) - {1} <= set(rk):
        out["keys"]["values"] = sorted(set(out["keys"]["values"]) | set(rk))
        out["keys"]["off_scale"] = [v for v in out["keys"]["off_scale"] if v not in rk]
        out["keys"]["note"] = "tier 7 (443) taken from real_keys (same scale)"
    return out


def rank_to_tier(v: int, cuts: list[int]) -> int:
    """1-based tier index (1 = no dots/Warmup ... 7 = Impossible)."""
    t = 0
    for i, c in enumerate(cuts):
        if v >= c:
            t = i + 1
    return t


def features_for(s: dict, inst: str) -> dict | None:
    if inst in FIVE or inst == "drums":
        p = s.get(inst)
        if not p or not p.get("X", {}).get("n"):
            return None
        x = p["X"]
        f = {"nps": x["nps"], "nps_peak": x["nps_peak"]}
        if inst in FIVE:
            f["chord_ratio"] = x["chord_ratio"]
            f["hopo_ratio"] = x["hopo_ratio"]
            f["fast_share"] = sum(1 for v in x["ioi_ms"] if v < 150) / max(1, len(x["ioi_ms"]))
        else:
            f["kick_ps"] = x["kick_ps"]
            f["hits_ps"] = x["hits_ps"]
            f["tom_share"] = x["tom_share"]
        return f
    if inst == "vocals":
        v = s.get("vocals")
        if not v:
            return None
        return {"nps": v["nps"], "pitch_range": v["pitch_range"] or 0, "talky_share": v["talky_share"],
                "note_beats_p50": float(np.median(v["note_beats"])) if v["note_beats"] else 0}
    return None


def fit_ranks(songs: list[dict], tiers: dict) -> dict:
    out = {}
    for inst in ("guitar", "bass", "drums", "keys", "vocals"):
        rk = RANK_KEY[inst]
        cuts = tiers[rk]["values"]
        rows = []
        for s in songs:
            r = (s.get("rank") or {}).get(rk, 0)
            if r <= 1:          # 0 = no part; 1 = placeholder written by converters (no dots / unrated)
                continue
            f = features_for(s, inst)
            if f is None:
                continue
            rows.append((r, rank_to_tier(r, cuts), f))
        if len(rows) < 8:
            continue
        names = list(rows[0][2])
        X = np.array([[row[2][k] for k in names] for row in rows], dtype=float)
        y_rank = np.array([row[0] for row in rows], dtype=float)
        y_tier = np.array([row[1] for row in rows], dtype=float)
        res = {"n": len(rows), "features": names}
        corr = {}
        for i, k in enumerate(names):
            if X[:, i].std() > 0:
                corr[k] = round(float(np.corrcoef(X[:, i], y_tier)[0, 1]), 3)
        res["corr_with_tier"] = corr
        # one-variable: tier ~ a + b * nps
        A = np.c_[np.ones(len(rows)), X[:, names.index("nps")]]
        coef, *_ = np.linalg.lstsq(A, y_tier, rcond=None)
        pred = A @ coef
        res["tier_from_nps"] = {"a": round(float(coef[0]), 3), "b": round(float(coef[1]), 3),
                                "r2": round(1 - float(((y_tier - pred) ** 2).sum() / max(1e-9, ((y_tier - y_tier.mean()) ** 2).sum())), 3),
                                "mae": round(float(np.abs(y_tier - pred).mean()), 3)}
        # multi-variable (top features)
        A = np.c_[np.ones(len(rows)), X]
        coef, *_ = np.linalg.lstsq(A, y_tier, rcond=None)
        pred = A @ coef
        res["tier_multi"] = {"intercept": round(float(coef[0]), 3),
                             **{k: round(float(c), 3) for k, c in zip(names, coef[1:])},
                             "r2": round(1 - float(((y_tier - pred) ** 2).sum() / max(1e-9, ((y_tier - y_tier.mean()) ** 2).sum())), 3),
                             "mae": round(float(np.abs(y_tier - pred).mean()), 3)}
        A = np.c_[np.ones(len(rows)), X[:, names.index("nps")]]
        coef, *_ = np.linalg.lstsq(A, y_rank, rcond=None)
        res["rank_from_nps"] = {"a": round(float(coef[0]), 1), "b": round(float(coef[1]), 1)}
        by_tier = defaultdict(list)
        for r, t, f in rows:
            by_tier[t].append(f["nps"])
        res["nps_by_tier"] = {str(t): pct(v, (25, 50, 75)) for t, v in sorted(by_tier.items())}
        if inst in FIVE:
            byc = defaultdict(list)
            for r, t, f in rows:
                byc[t].append(f["chord_ratio"])
            res["chord_ratio_by_tier"] = {str(t): pct(v, (25, 50, 75)) for t, v in sorted(byc.items())}
        res["tier_cuts"] = cuts
        ones = [features_for(x, inst) for x in songs if (x.get("rank") or {}).get(rk, 0) == 1]
        ones = [o for o in ones if o]
        res["rank1_parts"] = len(ones)
        res["rank1_nps_p50"] = float(np.median([o["nps"] for o in ones])) if ones else None
        out[inst] = res
    return out


# ============================================================================ comparisons / exemplars
def song_card(s: dict) -> dict:
    card = {"title": s["title"], "artist": s["artist"], "author": s["author"], "genre": s["genre"],
            "rank": s["rank"], "vocal_parts": s["vocal_parts"], "parts_present": s["parts_present"],
            "bpm_median": round(s["structure"]["bpm_median"], 1), "n_tempo": s["structure"]["n_tempo"],
            "ts": s["structure"]["ts_set"], "first_gem_sec": round(s["structure"]["first_gem_sec"], 2),
            "minutes": round(s["structure"]["song_minutes"], 2),
            "sections": [n[4:] if n.startswith("prc_") else n for n, _t, _b, _s in s["structure"]["sections"]]}
    for k in FIVE + ("drums",):
        p = s.get(k)
        if not p:
            continue
        c = {}
        for d in DIFFS:
            r = p.get(d, {})
            if not r.get("n"):
                continue
            e = {"n": r["n"], "nps": round(r["nps"], 2), "peak": round(r["nps_peak"], 2)}
            if k in FIVE:
                e.update({"chord": round(r["chord_ratio"], 3), "sustain": round(r["sustain_ratio"], 3),
                          "max_run": r["max_run"], "bar_rep_prev": None if r["bar_repeat_prev"] is None else round(r["bar_repeat_prev"], 3),
                          "lanes": {k2: round(v / sum(r["lane_all"].values()), 3) for k2, v in sorted(r["lane_all"].items(), key=lambda kv: FIVE_LANES.index(kv[0]))},
                          "same_lane": round(float(np.trace(r["transitions"]) / max(1, r["transitions"].sum())), 3),
                          "hopo": round(r["hopo_ratio"], 3),
                          "top_chords": [a for a, _b in r["chord_shapes"].most_common(4)]})
                if d != "X":
                    e["density_vs_x"] = round(r["density_ratio"], 3)
            else:
                e.update({"tom_share": round(r["tom_share"], 3), "kick_ps": round(r["kick_ps"], 2),
                          "lanes": {k2: v for k2, v in sorted(r["lanes"].items())},
                          "max_run": r["max_run"],
                          "bar_rep_prev": None if r["bar_repeat_prev"] is None else round(r["bar_repeat_prev"], 3)})
                if d == "X":
                    e["top_grooves"] = [[g, n] for g, n in r.get("grooves", Counter()).most_common(3)]
                else:
                    e["density_vs_x"] = round(r["density_ratio"], 3)
            e["bar_rep_lag2"] = None if r.get("bar_repeat_lag2") is None else round(r["bar_repeat_lag2"], 3)
            e["unit2_rep"] = None if r.get("unit2_repeat_prev") is None else round(r["unit2_repeat_prev"], 3)
            e["bar_rep_any"] = None if r.get("bar_repeat_any") is None else round(r["bar_repeat_any"], 3)
            e["entropy"] = round(r.get("lane_entropy", 0), 3)
            rg = [v for v in r.get("runs", []) if v >= 2]
            e["runs_ge2_p90"] = float(np.percentile(rg, 90)) if rg else None
            e["min_gap_ms"] = None if r.get("min_gap_ms") is None else round(r["min_gap_ms"], 1)
            if d != "X" and r.get("kept_by_level"):
                e["kept_by_level"] = {k: round(v[0] / v[1], 3) for k, v in r["kept_by_level"].items() if v[1] >= 8}
            c[d] = e
        c["overdrive"] = len(p["overdrive"])
        c["od_len_beats_p50"] = float(np.median(p["overdrive"])) if p["overdrive"] else None
        c["solos"] = len(p["solos"])
        if k == "drums":
            c["fills"] = p["n_fills"]
            c["fill_len_beats_p50"] = float(np.median(p["fills_len_beats"])) if p["fills_len_beats"] else None
        card[k] = c
    v = s.get("vocals")
    if v:
        card["vocals"] = {"notes": v["n"], "phrases": v["n_phrases"], "nps": round(v["nps"], 2),
                          "phrase_beats_p50": round(float(np.median(v["phrase_beats"])), 2) if v["phrase_beats"] else None,
                          "pitch_range": v["pitch_range"], "talky_share": round(v["talky_share"], 3),
                          "harm2_coverage": round(v["harm2_coverage"], 3), "harm3_coverage": round(v["harm3_coverage"], 3),
                          "harm2_notes": v["harm2_notes"], "harm3_notes": v["harm3_notes"],
                          "harm2_median_offset": v.get("harm2_median_offset"), "percussion": v["percussion"],
                          "od": v["od"]}
    return card


# ============================================================================ main
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Counter):
        return dict(o)
    return o


def build_profile(corpus_dir=None, library=None, progress=True) -> tuple[dict, list[dict]]:
    corpus_dir = Path(corpus_dir or config.CORPUS / "mid")
    lib = json.loads(Path(library or config.CORPUS / "library.json").read_text(encoding="utf-8"))
    by_file = {os.path.basename(x["mid"]): x for x in lib if x.get("mid")}
    songs = []
    t0 = time.time()
    files = sorted(p for p in corpus_dir.glob("*.mid") if p.name in by_file)
    for i, f in enumerate(files):
        try:
            songs.append(analyse_song(str(f), by_file[f.name]))
        except Exception as e:  # keep going; report
            print(f"  ! {f.name[:40]}: {type(e).__name__}: {e}")
        if progress and (i + 1) % 25 == 0:
            print(f"  analysed {i + 1}/{len(files)} ({time.time() - t0:.0f}s)")
    tiers = infer_tiers(lib)
    subsets = {"all": songs, "harmonix": [s for s in songs if s["harmonix"]],
               "non_harmonix": [s for s in songs if not s["harmonix"] and not s["strum"]],
               "strum": [s for s in songs if s["strum"]]}
    prof = {"generated": time.strftime("%Y-%m-%d %H:%M"), "n_files": len(files), "n_songs": len(songs),
            "subset_sizes": {k: len(v) for k, v in subsets.items()},
            "definitions": {
                "nps": "gems (a chord = 1 gem) per second between the first and the last Expert gem of the part",
                "nps_peak": f"max gems in any {PEAK_WINDOW:.0f} s window / {PEAK_WINDOW:.0f}",
                "runs": f"runs of consecutive identical gems (same lane set); a rest > {RUN_BREAK_BEATS} beats ends a run",
                "bar_repeat_prev": "share of non-empty bars identical (ticks+lanes) to the previous non-empty bar",
                "bar_repeat_any": "share of non-empty bars whose exact pattern occurs elsewhere in the song",
                "kept_by_level": "share of Expert gems whose tick also carries a gem on the lower difficulty",
                "tier": "1-based tier index from rank cutoffs (1 = no dots ... 7 = devils)"},
            "tiers": tiers, "subsets": {}}
    for name, ss in subsets.items():
        if not ss:
            continue
        prof["subsets"][name] = {
            "structure": agg_structure(ss),
            **{p: agg_five(ss, p) for p in FIVE},
            "drums": agg_drums(ss),
            "vocals": agg_vocals(ss),
            "unison_share": pct([s.get("unison_share") for s in ss if s.get("unison_share") is not None]),
            "parts_present": norm_counter(Counter(p for s in ss for p in s["parts_present"])),
        }
    prof["ranks"] = {"harmonix": fit_ranks(subsets["harmonix"], tiers), "all": fit_ranks(songs, tiers)}
    ex = {}
    for key, title in EXEMPLARS.items():
        m = [s for s in songs if key in (s.get("folder") or "")]
        if m:
            ex[title] = song_card(m[0])
    prof["exemplars"] = ex
    prof["strum_songs"] = {s["title"]: song_card(s) for s in subsets["strum"]}
    prof["strum_missing"] = [x["title"] for x in lib if x.get("author") == STRUM_AUTHOR and not x.get("mid")]
    prof["recommendations"] = recommendations(prof)
    return _jsonable(prof), songs


# ============================================================================ recommendations
def _g(d, *path, default=None):
    for p in path:
        if d is None:
            return default
        d = d.get(p) if isinstance(d, dict) else None
    return default if d is None else d


def recommendations(prof: dict) -> dict:
    h = prof["subsets"].get("harmonix", {})
    rec = {"source": "harmonix subset"}
    for part in FIVE + ("drums",):
        r = {}
        for d in DIFFS:
            a = _g(h, part, d)
            if not a:
                continue
            e = {"nps_p25_p50_p75": [_g(a, "nps", "p25"), _g(a, "nps", "p50"), _g(a, "nps", "p75")],
                 "nps_peak_p90": _g(a, "nps_peak", "p90"),
                 "max_identical_run_warn": _g(a, "runs_ge2", "p90"), "max_identical_run_error": _g(a, "runs_ge2", "p99"),
                 "min_gap_ms_p10": _g(a, "min_gap_ms", "p10"), "bar_repeat_prev_p50": _g(a, "bar_repeat_prev", "p50")}
            if part in FIVE:
                e.update({"chord_ratio_p25_p50_p75": [_g(a, "chord_ratio", "p25"), _g(a, "chord_ratio", "p50"), _g(a, "chord_ratio", "p75")],
                          "sustain_ratio_p50": _g(a, "sustain_ratio", "p50"), "same_lane_repeat": _g(a, "same_lane_repeat"),
                          "hopo_forced_p50": _g(a, "hopo_ratio", "p50")})
                if d != "X":
                    e["keep_by_level"] = {k: v.get("ratio") for k, v in (a.get("kept_by_level") or {}).items()}
                    e["density_vs_x_p50"] = _g(a, "density_ratio", "p50")
                    e["sustain_kept"] = a.get("sustain_kept")
                    e["sustain_dur_ratio_p50"] = _g(a, "sustain_dur_ratio", "p50")
            else:
                e.update({"kick_ps_p50": _g(a, "kick_ps", "p50"), "tom_share_p50": _g(a, "tom_share", "p50")})
                if d != "X":
                    e["keep_by_level"] = {k: v.get("ratio") for k, v in (a.get("kept_by_level") or {}).items()}
                    e["lane_kept"] = {k: v.get("ratio") for k, v in (a.get("lane_kept") or {}).items()}
                    e["density_vs_x_p50"] = _g(a, "density_ratio", "p50")
            r[d] = e
        r["overdrive_per_40_beats_p50"] = _g(h, part, "od_per_40_beats", "p50")
        r["overdrive_len_beats_p50"] = _g(h, part, "od_len_beats", "p50")
        if part == "drums":
            r["fill_len_beats_p50"] = _g(h, "drums", "fill_len_beats", "p50")
            r["fill_spacing_bars_p50"] = _g(h, "drums", "fill_spacing_bars", "p50")
            r["fills_per_min_p50"] = _g(h, "drums", "fills_per_min", "p50")
        rec[part] = r
    rec["vocals"] = {"phrase_beats_p50": _g(h, "vocals", "phrase_beats", "p50"),
                     "phrase_beats_p10_p90": [_g(h, "vocals", "phrase_beats", "p10"), _g(h, "vocals", "phrase_beats", "p90")],
                     "notes_per_phrase_p50": _g(h, "vocals", "notes_per_phrase", "p50"),
                     "phrase_gap_sec_p50": _g(h, "vocals", "phrase_gap_sec", "p50"),
                     "od_per_phrase_p50": _g(h, "vocals", "od_per_phrase", "p50")}
    rec["structure"] = {"first_gem_sec_p10_p50": [_g(h, "structure", "first_gem_sec", "p10"), _g(h, "structure", "first_gem_sec", "p50")],
                        "music_end_to_end_sec_p50": _g(h, "structure", "music_end_to_end_sec", "p50"),
                        "music_end_to_end_beats_p50": _g(h, "structure", "music_end_to_end_beats", "p50"),
                        "n_sections_p50": _g(h, "structure", "n_sections", "p50")}
    return rec


def run(args=None) -> int:
    out_json = Path(getattr(args, "out", None) or config.CORPUS / "profile.json")
    out_md = Path(getattr(args, "md", None) or config.ROOT / "docs" / "CORPUS_FINDINGS.md")
    prof, songs = build_profile(getattr(args, "corpus", None), getattr(args, "library", None))
    config.save_json(out_json, prof, indent=1)
    from rb3f.corpus_report import render_markdown

    out_md.write_text(render_markdown(prof), encoding="utf-8")
    print(f"profiled {prof['n_songs']} charts ({prof['subset_sizes']}) -> {out_json}, {out_md}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("corpus-profile", help="statistics over corpus/mid -> corpus/profile.json + docs/CORPUS_FINDINGS.md")
    p.add_argument("--corpus", default=None, help="folder of .mid files (default corpus/mid)")
    p.add_argument("--library", default=None, help="library.json (default corpus/library.json)")
    p.add_argument("--out", default=None, help="profile.json path")
    p.add_argument("--md", default=None, help="findings markdown path")
    p.set_defaults(func=run)
