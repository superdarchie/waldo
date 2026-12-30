"""Motif detection and stamping for five-lane charts (DESIGN §6.2).

A bar's *figure* is its quantised rhythm (slot ticks relative to the bar start) plus the
pitch-interval pattern of its main pitches (transposition invariant). Bars whose figures are
similar enough (`similarity() >= threshold`, same time signature) form one motif; the motif
gets one consensus figure (slots present in at least half of the instances, interval of the
most common pitch per slot) which is stamped on every instance, transposed to that instance's
own pitch level. After lane assignment `stamp_lanes()` copies the canonical instance's lanes
to every other instance (shifted as a whole when the instance is transposed), so repeated
riffs are charted identically.

Everything is deterministic: clusters are built greedily in bar order.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Motif:
    id: int
    bars: list                         # member bar numbers (first = canonical after build)
    canonical: int
    slots: list = field(default_factory=list)         # consensus [(rel_tick, interval)] rel to first slot pitch
    transpose: dict = field(default_factory=dict)     # bar -> semitones vs canonical
    support: dict = field(default_factory=dict)       # rel_tick -> share of instances with the slot


def bar_figures(events, tm, main_pitch) -> dict:
    """bar -> [(rel_tick, main_pitch, strength, event_index)]."""
    out = defaultdict(list)
    for i, e in enumerate(events):
        bar = tm.bar_of(e.tick)
        out[bar].append((e.tick - tm.bar_start_tick(bar), main_pitch(e), e.strength, i))
    return dict(out)


def similarity(a, b) -> tuple[float, int]:
    """(similarity 0..1, transposition b - a in semitones) of two bar figures."""
    if not a or not b:
        return 0.0, 0
    wa = {x[0]: 0.3 + x[2] for x in a}
    wb = {x[0]: 0.3 + x[2] for x in b}
    common = sorted(set(wa) & set(wb))
    if not common:
        return 0.0, 0
    num = sum(min(wa[t], wb[t]) for t in common)
    rhythm = 2 * num / (sum(wa.values()) + sum(wb.values()))
    pa = {x[0]: x[1] for x in a}
    pb = {x[0]: x[1] for x in b}
    diffs = [pb[t] - pa[t] for t in common]
    tr = Counter(diffs).most_common(1)[0][0]
    same = sum(1 for d in diffs if d == tr or (d - tr) % 12 == 0)
    pitch = same / len(common)
    return rhythm * (0.4 + 0.6 * pitch), int(tr)


def section_pairs(tm, sections: list[dict]) -> dict:
    """bar -> bar of the first occurrence of the same section group at the same offset
    (sections.json: same group = same musical material)."""
    first = {}
    out = {}
    for s in sections:
        g = s.get("group")
        if g is None:
            continue
        b0 = tm.bar_of(s["t0"])
        b1 = tm.bar_of(max(s["t0"], s["t1"] - 1))
        if g not in first:
            first[g] = (b0, b1)
            continue
        c0, c1 = first[g]
        for k in range(0, min(b1 - b0, c1 - c0) + 1):
            out[b0 + k] = c0 + k
    return out


def find_motifs(events, tm, main_pitch, sections_of_bar=None, threshold: float = 0.72,
                min_events: int = 2, forced: dict | None = None, forced_threshold: float = 0.5) -> list[Motif]:
    """Greedy clustering of bar figures. `forced` (bar -> earlier bar, from section_pairs)
    joins a bar to its counterpart's motif at the lower `forced_threshold`."""
    figs = bar_figures(events, tm, main_pitch)
    motifs: list[Motif] = []
    protos: list[tuple] = []       # (motif index, figure, ts)
    motif_of_bar = {}
    for bar in sorted(figs):
        f = figs[bar]
        if len(f) < min_events:
            continue
        ts = tm.ts_at(tm.bar_start_tick(bar))
        fb = (forced or {}).get(bar)
        if fb is not None and fb in motif_of_bar and fb in figs and tm.ts_at(tm.bar_start_tick(fb)) == ts:
            s, tr = similarity(figs[fb], f)
            if s >= forced_threshold:
                m = motifs[motif_of_bar[fb]]
                m.bars.append(bar)
                m.transpose[bar] = tr
                motif_of_bar[bar] = motif_of_bar[fb]
                continue
        best = None
        for mi, pf, pts in protos:
            if pts != ts:
                continue
            s, tr = similarity(pf, f)
            if sections_of_bar and sections_of_bar.get(bar) is not None and \
                    sections_of_bar.get(bar) == sections_of_bar.get(motifs[mi].canonical):
                s += 0.03
            if s >= threshold and (best is None or s > best[0]):
                best = (s, mi, tr)
        if best is None:
            motifs.append(Motif(len(motifs), [bar], bar, transpose={bar: 0}))
            protos.append((len(motifs) - 1, f, ts))
            motif_of_bar[bar] = len(motifs) - 1
        else:
            m = motifs[best[1]]
            m.bars.append(bar)
            m.transpose[bar] = best[2]
            motif_of_bar[bar] = best[1]
    out = [m for m in motifs if len(m.bars) >= 2]
    for k, m in enumerate(out):
        m.id = k
        _consensus(m, figs)
    return out


def _consensus(m: Motif, figs: dict) -> None:
    # medoid as canonical
    if len(m.bars) > 2:
        best = None
        for b in m.bars:
            tot = sum(similarity(figs[b], figs[c])[0] for c in m.bars if c != b)
            if best is None or tot > best[0] + 1e-9:
                best = (tot, b)
        can = best[1]
    else:
        can = m.bars[0]
    m.canonical = can
    m.transpose = {b: similarity(figs[can], figs[b])[1] for b in m.bars}
    m.transpose[can] = 0
    n = len(m.bars)
    slot_count = Counter()
    slot_pitch = defaultdict(Counter)
    for b in m.bars:
        tr = m.transpose[b]
        for rel, p, s, _i in figs[b]:
            slot_count[rel] += 1
            slot_pitch[rel][p - tr] += 1
    keep = sorted(t for t, c in slot_count.items() if c >= max(2, (n + 1) // 2))
    if not keep:
        keep = sorted(t for t, *_ in figs[can])
    m.support = {t: slot_count[t] / n for t in keep}
    m.slots = [(t, slot_pitch[t].most_common(1)[0][0]) for t in keep]


def stamp_events(events, motifs, tm, main_pitch, set_main_pitch):
    """Replace every motif instance's events with the consensus figure (transposed). Missing
    slots are filled from the nearest instance that has the slot; extra events are dropped.
    Returns (new_events, motif_of_event index list)."""
    figs = bar_figures(events, tm, main_pitch)
    by_bar_new = {}
    member = {}
    for m in motifs:
        for b in m.bars:
            member[b] = m
    import copy

    for b, m in member.items():
        b0 = tm.bar_start_tick(b)
        tr = m.transpose[b]
        have = {rel: events[i] for rel, _p, _s, i in figs.get(b, [])}
        new = []
        for rel, pitch in m.slots:
            if rel in have:
                e = copy.copy(have[rel])
            else:
                # donor: closest instance (by bar distance) that has this slot
                donors = sorted((abs(c - b), c) for c in m.bars if c != b)
                e = None
                for _d, c in donors:
                    for r2, _p, _s, i in figs.get(c, []):
                        if r2 == rel:
                            e = copy.copy(events[i])
                            shift = tr - m.transpose[c]
                            e.pitches = [(p + shift, v) for p, v in e.pitches]
                            e.kind = "motif"
                            e.strength = min(e.strength, 0.5)
                            e.onset = 0.0
                            break
                    if e is not None:
                        break
                if e is None:
                    continue
            set_main_pitch(e, pitch + tr)
            e.tick = b0 + rel
            e.extra = dict(e.extra, motif=m.id, motif_bar=b)
            new.append(e)
        by_bar_new[b] = new
    out = []
    for i, e in enumerate(events):
        b = tm.bar_of(e.tick)
        if b in by_bar_new:
            continue
        out.append(e)
    for b, evs in by_bar_new.items():
        out.extend(evs)
    out.sort(key=lambda e: e.tick)
    return out


def stamp_lanes(gems: list, events: list, motifs: list, tm, copy_dur: bool = False, transposed: bool = True,
                dur_caps: list | None = None) -> list:
    """Copy the canonical instance's lanes to every instance of each motif. `gems[i]` belongs
    to `events[i]`. Transposed instances get the canonical shape moved by the difference of
    their own first-slot root lane (clamped into the five lanes); with `transposed=False` they
    are left alone (a stable pitch -> lane map already gives them their own correct shape).
    With `copy_dur` the canonical sustain is copied, but never longer than the instance's own
    `dur_caps[i]` (its measured hold and the air before its next gem): a repeat that is not
    held as long does not inherit a long tail."""
    if not motifs:
        return gems
    LANES = "GRYBO"
    pos = defaultdict(dict)           # (motif id, bar) -> rel -> gem index
    for i, e in enumerate(events):
        mid = e.extra.get("motif") if e.extra else None
        if mid is None:
            continue
        b = e.extra.get("motif_bar")
        pos[(mid, b)][e.tick - tm.bar_start_tick(b)] = i
    out = [list(g) for g in gems]
    for m in motifs:
        can = pos.get((m.id, m.canonical))
        if not can:
            continue
        first_rel = min(can)
        can_root = LANES.index(gems[can[first_rel]][2][0])
        for b in m.bars:
            if b == m.canonical:
                continue
            inst = pos.get((m.id, b))
            if not inst:
                continue
            if not transposed and m.transpose.get(b, 0) != 0:
                if copy_dur:
                    for rel, gi in inst.items():
                        if rel in can:
                            d = gems[can[rel]][1]
                            out[gi][1] = min(d, dur_caps[gi]) if dur_caps is not None else d
                continue
            delta = 0
            if m.transpose.get(b, 0) != 0 and first_rel in inst:
                delta = LANES.index(gems[inst[first_rel]][2][0]) - can_root
            shapes = {rel: [LANES.index(c) for c in gems[gi][2]] for rel, gi in can.items()}
            lo = min(min(s) for s in shapes.values())
            hi = max(max(s) for s in shapes.values())
            delta = max(-lo, min(4 - hi, delta))
            for rel, gi in inst.items():
                if rel not in can:
                    continue
                cg = gems[can[rel]]
                out[gi][2] = "".join(LANES[x + delta] for x in shapes[rel])
                if copy_dur:
                    out[gi][1] = min(cg[1], dur_caps[gi]) if dur_caps is not None else cg[1]
    return out


def motif_stats(motifs, n_bars_with_notes: int) -> dict:
    inst = sum(len(m.bars) for m in motifs)
    return {"motifs": len(motifs), "instances": inst,
            "bars_in_motifs_share": round(inst / n_bars_with_notes, 3) if n_bars_with_notes else 0.0,
            "largest": max((len(m.bars) for m in motifs), default=0)}
