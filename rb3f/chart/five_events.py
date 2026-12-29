"""Analysis -> quantised onset events for five-lane charting.

1. `load_analysis(slug, part)` reads songs/<slug>/analysis/*.json (missing files -> None).
2. `raw_events(notes_json, part)` clusters transcribed note starts (40 ms) into events with a
   pitch set, a strength (stem onset strength and note velocity) and a held duration, and adds
   onset-only re-strikes of notes that are still sounding (strummed chords the transcriber
   reports as one long note).
3. `quantise(events, tm)` snaps events to a per-bar grid: straight sixteenths or eighth-note
   triplets, chosen per bar by weighted fit and smoothed per section; events landing on one
   slot are merged.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rb3f.chart.five_common import ROOT

PITCH_RANGE = {"guitar": (36, 90), "bass": (24, 64), "keys": (33, 100)}
CLUSTER_S = 0.040          # note starts closer than this form one event
ONSET_MATCH_S = 0.050      # stem onset <-> event match window
RESTRIKE_MIN = 0.35        # onset strength needed for an onset-only re-strike


@dataclass
class Event:
    t: float                         # seconds (padded audio)
    pitches: list                    # [(pitch, vel)] sorted by pitch, unique pitches
    strength: float                  # 0..1 combined evidence
    onset: float                     # matched stem-onset strength (0 if none)
    held: float                      # seconds the main notes ring
    kind: str = "note"               # note | restrike
    tick: int = 0                    # quantised tick (after quantise)
    err: float = 0.0                 # snap error in ticks
    grid: str = "s"                  # s straight | t triplet
    extra: dict = field(default_factory=dict)

    @property
    def top(self) -> int:
        return self.pitches[-1][0]

    @property
    def low(self) -> int:
        return self.pitches[0][0]

    def strong_pitches(self, rel=0.6) -> list:
        if not self.pitches:
            return []
        mv = max(v for _, v in self.pitches)
        return [p for p, v in self.pitches if v >= rel * mv]


def song_dir(slug: str) -> Path:
    p = Path(slug)
    if p.is_dir() and (p / "analysis").is_dir():
        return p
    return ROOT / "songs" / slug


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_analysis(slug: str, part: str) -> dict:
    a = song_dir(slug) / "analysis"
    out = {k: _load(a / f"{k}.json") for k in ("beatgrid", "sections", "chords", "stems")}
    for p in ("guitar", "bass", "keys"):
        out[f"notes_{p}"] = _load(a / f"notes_{p}.json")
    out["notes"] = out.get(f"notes_{part}")
    return out


# ----------------------------------------------------------------------------- events
def _norm_vel(notes) -> np.ndarray:
    v = np.array([float(n.get("vel", 0.5)) for n in notes]) if notes else np.zeros(0)
    if len(v) == 0:
        return v
    hi = np.percentile(v, 95) or 1.0
    return np.clip(v / hi, 0, 1)


def raw_events(nj: dict, part: str, t_min: float = 0.0, t_max: float = 1e9) -> list[Event]:
    if not nj:
        return []
    lo, hi = PITCH_RANGE.get(part, (24, 100))
    notes = [n for n in nj.get("notes", []) if lo <= int(n["pitch"]) <= hi and t_min <= float(n["t"]) <= t_max]
    notes.sort(key=lambda n: (float(n["t"]), int(n["pitch"])))
    vel = _norm_vel(notes)
    ons = sorted(nj.get("onsets", []), key=lambda o: o["t"])
    ot = np.array([float(o["t"]) for o in ons]) if ons else np.zeros(0)
    os_ = np.array([float(o.get("strength", 0.5)) for o in ons]) if ons else np.zeros(0)
    # few onsets reported (e.g. pYIN bass with a gated onset list) -> do not trust onset absence
    onset_reliable = len(ons) >= 0.25 * max(1, len(notes)) and len(ons) >= 20

    def onset_at(t):
        if len(ot) == 0:
            return 0.0, None
        i = int(np.searchsorted(ot, t))
        best, bi = 0.0, None
        for j in (i - 1, i):
            if 0 <= j < len(ot) and abs(ot[j] - t) <= ONSET_MATCH_S and os_[j] > best:
                best, bi = float(os_[j]), j
        return best, bi

    # cluster note starts
    groups: list[list[int]] = []
    for i, n in enumerate(notes):
        if groups and float(n["t"]) - float(notes[groups[-1][0]]["t"]) <= CLUSTER_S:
            groups[-1].append(i)
        else:
            groups.append([i])
    events: list[Event] = []
    used_onsets = set()
    for g in groups:
        ps = {}
        for i in g:
            p = int(notes[i]["pitch"])
            ps[p] = max(ps.get(p, 0.0), float(vel[i]))
        t = min(float(notes[i]["t"]) for i in g)
        o, oi = onset_at(t)
        if oi is not None:
            used_onsets.add(oi)
            t = 0.5 * t + 0.5 * float(ot[oi])
        mv = max(ps.values())
        strong = [i for i in g if vel[i] >= 0.6 * mv]
        held = float(np.median([float(notes[i]["dur"]) for i in strong]))
        if onset_reliable:
            strength = 0.55 * o + 0.45 * mv
        else:
            strength = max(o, mv)
        events.append(Event(t, sorted(ps.items()), float(strength), o, held, "note"))
    # onset-only re-strikes of sounding notes
    if onset_reliable and part != "bass":
        starts = np.array([float(n["t"]) for n in notes])
        ends = np.array([float(n["t"]) + float(n["dur"]) for n in notes])
        for j, (t, s) in enumerate(zip(ot, os_)):
            if j in used_onsets or s < RESTRIKE_MIN or not (t_min <= t <= t_max):
                continue
            act = np.where((starts < t - CLUSTER_S) & (ends > t + 0.03))[0]
            if len(act) == 0:
                continue
            ps = {}
            for i in act:
                p = int(notes[i]["pitch"])
                ps[p] = max(ps.get(p, 0.0), float(vel[i]) * 0.8)
            held = float(np.median(ends[act] - t))
            events.append(Event(float(t), sorted(ps.items()), float(0.7 * s), float(s), held, "restrike"))
    events.sort(key=lambda e: e.t)
    return events


# ----------------------------------------------------------------------------- quantise
def _grid_cost(fticks, weights, b0, spans, per_beat):
    cost = 0.0
    for ft, w in zip(fticks, weights):
        best = 1e9
        for s0, s1 in spans:
            if ft < s0 - (s1 - s0) or ft > s1 + (s1 - s0):
                continue
            step = (s1 - s0) / per_beat
            k = round((ft - s0) / step)
            best = min(best, abs(ft - (s0 + k * step)))
        cost += w * min(best, 120.0) ** 2
    return cost


def quantise(events: list[Event], tm, sections=None, triplet_bias: float = 0.6) -> list[Event]:
    """Snap events to straight 16ths or 8th triplets per bar (choice by fit, smoothed over the
    section), merging events that land on the same slot."""
    if not events:
        return []
    ft = np.array([tm.sec_to_tick_float(e.t) for e in events])
    bars = {}
    for i, f in enumerate(ft):
        bars.setdefault(tm.bar_of(int(round(f))), []).append(i)
    choice = {}
    pref = {}
    for bar, idx in bars.items():
        spans = tm.beat_spans_in_bar(bar)
        w = [0.3 + events[i].strength for i in idx]
        cs = _grid_cost(ft[idx], w, 0, spans, 4)
        ct = _grid_cost(ft[idx], w, 0, spans, 3)
        # only offbeat evidence can tell the grids apart; require a clear triplet win
        pref[bar] = (ct + 1.0) / (cs + 1.0)
        choice[bar] = "t" if pref[bar] < triplet_bias else "s"
    # section smoothing: a bar follows its section's majority unless its own preference is strong
    if sections:
        for s in sections:
            b0 = tm.bar_of(tm.sec_to_tick(s["t0"]))
            b1 = tm.bar_of(max(0, tm.sec_to_tick(s["t1"]) - 1))
            sb = [b for b in range(b0, b1 + 1) if b in choice]
            if not sb:
                continue
            nt = sum(1 for b in sb if choice[b] == "t")
            maj = "t" if nt > len(sb) / 2 else "s"
            for b in sb:
                if choice[b] != maj and 0.4 < pref[b] < 1.6:
                    choice[b] = maj
    out: dict[int, Event] = {}
    for bar, idx in bars.items():
        per = 3 if choice[bar] == "t" else 4
        for i in idx:
            f = ft[i]
            b0 = tm.beat_start(int(round(f)))
            bl = tm.beat_len_at(int(round(f)))
            k = round((f - b0) * per / bl)
            tick = int(b0 + round(k * bl / per))
            e = events[i]
            e.tick, e.err, e.grid = tick, float(f - tick), choice[bar]
            if tick in out:
                o = out[tick]
                ps = dict(o.pitches)
                for p, v in e.pitches:
                    ps[p] = max(ps.get(p, 0), v)
                keep = o if o.strength >= e.strength else e
                keep.pitches = sorted(ps.items())
                keep.strength = max(o.strength, e.strength)
                keep.onset = max(o.onset, e.onset)
                keep.held = max(o.held, e.held)
                keep.kind = "note" if "note" in (o.kind, e.kind) else keep.kind
                keep.tick = tick
                out[tick] = keep
            else:
                out[tick] = e
    return [out[t] for t in sorted(out)]
