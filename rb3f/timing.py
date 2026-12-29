"""Tempo map: seconds <-> ticks, bars and beats (480 ticks per quarter note).

A `TempoMap` holds piecewise-constant tempo events `[(tick, bpm)]` and time signatures
`[(tick, num, den)]` (each time signature starts a new bar). Bars are numbered from 1 at
tick 0. Beats follow the RB3 BEAT-track counting:

* x/4, x/2: one beat per denominator note (x/4 -> quarters, 2/2 -> halves);
* compound x/8 (6/8, 9/8, 12/8): dotted-quarter beats;
* other x/8 (5/8, 7/8, ...): eighths grouped in twos with a final three (7/8 -> 2+2+3);
* x/16: same rule on sixteenths.

`from_beatgrid()` builds a map whose beat *i* (as numbered by the beat tracker, starting
at t = 0) lands exactly on the bar/beat tick it claims, with as few tempo events as
possible while every beat time is reproduced within `tol` seconds (default 6 ms).
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Iterable, Iterator

TPQ = 480
USEC_MIN = 1


def bpm_to_usec(bpm: float) -> int:
    return max(USEC_MIN, int(round(60_000_000.0 / float(bpm))))


def usec_to_bpm(usec: int) -> float:
    return 60_000_000.0 / int(usec)


def beat_offsets(num: int, den: int, tpq: int = TPQ) -> list[int]:
    """Tick offsets of the counted beats inside one bar of num/den."""
    unit = tpq * 4 // den               # ticks of one denominator note
    if den <= 4:
        return [i * unit for i in range(num)]
    if num % 3 == 0 and num > 3:        # compound: groups of three
        return [i * 3 * unit for i in range(num // 3)]
    if num <= 3:
        return [0]
    groups = [2] * (num // 2)
    if num % 2:
        groups[-1] = 3
    out, acc = [], 0
    for g in groups:
        out.append(acc * unit)
        acc += g
    return out


def bar_ticks(num: int, den: int, tpq: int = TPQ) -> int:
    return num * tpq * 4 // den


@dataclass(frozen=True)
class _TS:
    tick: int
    num: int
    den: int
    bar: int          # bar number of the first bar of this signature


class TempoMap:
    def __init__(self, tempos: Iterable, time_signatures: Iterable | None = None,
                 tpq: int = TPQ, end_tick: int | None = None):
        self.tpq = tpq
        tl = sorted(((int(t), float(b)) for t, b in tempos), key=lambda x: x[0])
        if not tl or tl[0][0] != 0:
            tl.insert(0, (0, tl[0][1] if tl else 120.0))
        dedup: list[tuple[int, float]] = []
        for t, b in tl:
            if dedup and dedup[-1][0] == t:
                dedup[-1] = (t, b)
            else:
                dedup.append((t, b))
        self.tempos = dedup
        self._tticks = [t for t, _ in dedup]
        # seconds at each tempo event
        self._tsecs = [0.0]
        for i in range(1, len(dedup)):
            t0, b0 = dedup[i - 1]
            self._tsecs.append(self._tsecs[-1] + (dedup[i][0] - t0) * 60.0 / (b0 * tpq))
        tsl = sorted(((int(t), int(n), int(d)) for t, n, d in (time_signatures or [(0, 4, 4)])),
                     key=lambda x: x[0])
        if not tsl or tsl[0][0] != 0:
            tsl.insert(0, (0, 4, 4))
        sigs: list[_TS] = []
        for t, n, d in tsl:
            if sigs and sigs[-1].tick == t:
                sigs.pop()
            if sigs:
                p = sigs[-1]
                bl = bar_ticks(p.num, p.den, tpq)
                nbars = math.ceil((t - p.tick) / bl)
                bar = p.bar + nbars
            else:
                bar = 1
            if sigs and (sigs[-1].num, sigs[-1].den) == (n, d) and (t - sigs[-1].tick) % bar_ticks(n, d, tpq) == 0:
                continue        # redundant re-statement
            sigs.append(_TS(t, n, d, bar))
        self._sigs = sigs
        self._sig_ticks = [s.tick for s in sigs]
        self._sig_bars = [s.bar for s in sigs]
        self.end_tick = end_tick

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_chart(cls, chart) -> "TempoMap":
        end = None
        ev = getattr(chart, "events", None)
        if ev is not None:
            end = getattr(ev, "end", None) if not isinstance(ev, dict) else ev.get("end")
        return cls(chart.tempo_map, chart.time_signatures, getattr(chart, "tpq", TPQ), end)

    @classmethod
    def from_beatgrid(cls, beatgrid: dict, tol: float = 0.006, tpq: int = TPQ) -> "TempoMap":
        """Fit a tempo map to beatgrid.json (see DESIGN §3).

        Beats are placed on the tick their (bar, beat) labels name; tempo events are only
        emitted where a single tempo can no longer reproduce the following beats within
        `tol` seconds (greedy longest segments, at most one event per beat).
        """
        beats = beatgrid["beats"]
        if len(beats) < 2:
            raise ValueError("beatgrid needs at least two beats")
        tsigs = sorted(beatgrid.get("time_signatures") or [{"bar": 1, "num": 4, "den": 4}],
                       key=lambda x: x["bar"])
        # per-bar beat counts seen in the grid (to decide the beat unit in x/8 etc.)
        per_bar: dict[int, int] = {}
        for b in beats:
            per_bar[int(b["bar"])] = max(per_bar.get(int(b["bar"]), 0), int(b["beat"]))
        last_bar = max(per_bar)

        def sig_for_bar(bar):
            cur = tsigs[0]
            for s in tsigs:
                if s["bar"] <= bar:
                    cur = s
            return int(cur["num"]), int(cur["den"])

        # bar start ticks and time signature list in ticks
        bar_start = {}
        ts_ticks = []
        tick = 0
        prev = None
        for bar in range(1, last_bar + 2):
            n, d = sig_for_bar(bar)
            if (n, d) != prev:
                ts_ticks.append((tick, n, d))
                prev = (n, d)
            bar_start[bar] = tick
            tick += bar_ticks(n, d, tpq)

        # modal beat count per signature region (complete bars only)
        def offsets_for(bar):
            n, d = sig_for_bar(bar)
            std = beat_offsets(n, d, tpq)
            cnt = per_bar.get(bar, len(std))
            if cnt == len(std):
                return std
            unit = tpq * 4 // d
            if cnt == n:
                return [i * unit for i in range(n)]
            bl = bar_ticks(n, d, tpq)
            return [round(i * bl / cnt) for i in range(cnt)]

        anchors: list[tuple[int, float]] = []
        cache = {}
        for b in beats:
            bar, bt = int(b["bar"]), int(b["beat"])
            if bar not in cache:
                cache[bar] = offsets_for(bar)
            offs = cache[bar]
            if not 1 <= bt <= len(offs):
                raise ValueError(f"beat {bt} out of range in bar {bar}")
            anchors.append((bar_start[bar] + offs[bt - 1], float(b["t"])))
        anchors.sort()
        for i in range(1, len(anchors)):
            if anchors[i][0] <= anchors[i - 1][0] or anchors[i][1] <= anchors[i - 1][1]:
                raise ValueError("beat grid is not strictly increasing")
        if anchors[0][0] != 0:
            raise ValueError("first beat must be bar 1 beat 1")
        t_off = anchors[0][1]

        ticks = [a[0] for a in anchors]
        secs = [a[1] - t_off for a in anchors]
        tempos: list[tuple[int, float]] = []
        i = 0
        cur_sec = 0.0
        n = len(anchors)
        while i < n - 1:
            best_j = i + 1
            best_usec = None
            j = i + 1
            while j < n:
                spt = (secs[j] - cur_sec) / (ticks[j] - ticks[i])       # seconds per tick
                usec = max(1, int(round(spt * tpq * 1e6)))
                spt_q = usec / (tpq * 1e6)
                ok = True
                for k in range(i + 1, j + 1):
                    if abs(cur_sec + (ticks[k] - ticks[i]) * spt_q - secs[k]) > tol:
                        ok = False
                        break
                if not ok:
                    break
                best_j, best_usec = j, usec
                j += 1
            if best_usec is None:       # cannot happen: a 1-beat segment always fits
                spt = (secs[i + 1] - cur_sec) / (ticks[i + 1] - ticks[i])
                best_usec = max(1, int(round(spt * tpq * 1e6)))
            tempos.append((ticks[i], usec_to_bpm(best_usec)))
            cur_sec += (ticks[best_j] - ticks[i]) * best_usec / (tpq * 1e6)
            i = best_j
        # merge consecutive identical tempos (can appear after quantisation)
        merged: list[tuple[int, float]] = []
        for t, b in tempos:
            if merged and bpm_to_usec(merged[-1][1]) == bpm_to_usec(b):
                continue
            merged.append((t, b))
        return cls(merged, ts_ticks, tpq, end_tick=ticks[-1])

    def to_lists(self) -> tuple[list, list]:
        """(tempo_map, time_signatures) in chart.json form."""
        return ([[t, b] for t, b in self.tempos], [[s.tick, s.num, s.den] for s in self._sigs])

    # ------------------------------------------------------------------ seconds <-> ticks
    def tick_to_sec(self, tick: float) -> float:
        i = max(0, bisect.bisect_right(self._tticks, tick) - 1)
        t0, b = self.tempos[i]
        return self._tsecs[i] + (tick - t0) * 60.0 / (b * self.tpq)

    def sec_to_tick_float(self, sec: float) -> float:
        i = max(0, bisect.bisect_right(self._tsecs, sec) - 1)
        t0, b = self.tempos[i]
        return t0 + (sec - self._tsecs[i]) * b * self.tpq / 60.0

    def sec_to_tick(self, sec: float) -> int:
        return int(round(self.sec_to_tick_float(sec)))

    def bpm_at(self, tick: float) -> float:
        i = max(0, bisect.bisect_right(self._tticks, tick) - 1)
        return self.tempos[i][1]

    def duration_sec(self, tick: int, dur: int) -> float:
        return self.tick_to_sec(tick + dur) - self.tick_to_sec(tick)

    # ------------------------------------------------------------------ bars and beats
    def _sig_index_for_tick(self, tick: int) -> int:
        return max(0, bisect.bisect_right(self._sig_ticks, tick) - 1)

    def _sig_index_for_bar(self, bar: int) -> int:
        return max(0, bisect.bisect_right(self._sig_bars, bar) - 1)

    def ts_at(self, tick: int) -> tuple[int, int]:
        s = self._sigs[self._sig_index_for_tick(tick)]
        return s.num, s.den

    def bar_start_tick(self, bar: int) -> int:
        s = self._sigs[self._sig_index_for_bar(bar)]
        return s.tick + (bar - s.bar) * bar_ticks(s.num, s.den, self.tpq)

    def bar_of(self, tick: int) -> int:
        s = self._sigs[self._sig_index_for_tick(tick)]
        return s.bar + (int(tick) - s.tick) // bar_ticks(s.num, s.den, self.tpq)

    def bar_info(self, bar: int) -> tuple[int, int, int, int]:
        """(start_tick, end_tick, num, den) of a bar (a bar cut short by a signature change
        ends at that change)."""
        i = self._sig_index_for_bar(bar)
        s = self._sigs[i]
        start = s.tick + (bar - s.bar) * bar_ticks(s.num, s.den, self.tpq)
        end = start + bar_ticks(s.num, s.den, self.tpq)
        if i + 1 < len(self._sigs):
            end = min(end, self._sigs[i + 1].tick)
        return start, end, s.num, s.den

    def bar_end_tick(self, bar: int) -> int:
        return self.bar_info(bar)[1]

    def beat_ticks_in_bar(self, bar: int) -> list[int]:
        start, end, n, d = self.bar_info(bar)
        return [start + o for o in beat_offsets(n, d, self.tpq) if start + o < end]

    def beat_spans_in_bar(self, bar: int) -> list[tuple[int, int]]:
        """[(beat_start, beat_end)] for each counted beat in the bar."""
        bt = self.beat_ticks_in_bar(bar)
        end = self.bar_end_tick(bar)
        return [(b, bt[i + 1] if i + 1 < len(bt) else end) for i, b in enumerate(bt)]

    def bar_beat(self, tick: int) -> tuple[int, int, float]:
        """(bar, beat, frac): 1-based bar and beat, fraction of the way through the beat."""
        bar = self.bar_of(tick)
        spans = self.beat_spans_in_bar(bar)
        for i, (b0, b1) in enumerate(spans):
            if b0 <= tick < b1:
                return bar, i + 1, (tick - b0) / (b1 - b0)
        b0, b1 = spans[-1]
        return bar, len(spans), (tick - b0) / (b1 - b0)

    def bars(self, end_tick: int | None = None) -> Iterator[tuple[int, int, int, int]]:
        """Yield (bar, start_tick, num, den) for every bar starting before end_tick."""
        end = self.end_tick if end_tick is None else end_tick
        if end is None:
            raise ValueError("bars() needs an end tick (TempoMap.end_tick is not set)")
        bar = 1
        while True:
            start, _e, n, d = self.bar_info(bar)
            if start >= end:
                return
            yield bar, start, n, d
            bar += 1

    def beats(self, end_tick: int | None = None) -> Iterator[tuple[int, bool]]:
        """Yield (tick, is_downbeat) for every counted beat before end_tick."""
        end = self.end_tick if end_tick is None else end_tick
        for bar, _s, _n, _d in self.bars(end):
            for i, b in enumerate(self.beat_ticks_in_bar(bar)):
                if b >= end:
                    return
                yield b, i == 0

    def beat_len_at(self, tick: int) -> int:
        bar = self.bar_of(tick)
        for b0, b1 in self.beat_spans_in_bar(bar):
            if b0 <= tick < b1:
                return b1 - b0
        b0, b1 = self.beat_spans_in_bar(bar)[-1]
        return b1 - b0

    def beat_start(self, tick: int) -> int:
        bar = self.bar_of(tick)
        best = self.bar_start_tick(bar)
        for b0, _b1 in self.beat_spans_in_bar(bar):
            if b0 <= tick:
                best = b0
        return best

    # ------------------------------------------------------------------ grid helpers
    def grid(self, bar: int, per_beat: int) -> list[int]:
        """Ticks of an even `per_beat` subdivision of every beat of `bar`."""
        out = []
        for b0, b1 in self.beat_spans_in_bar(bar):
            out.extend(b0 + round(i * (b1 - b0) / per_beat) for i in range(per_beat))
        return out

    def snap(self, tick: float, per_beat: int = 4) -> int:
        """Nearest tick on an even `per_beat` subdivision of the beat containing `tick`."""
        t = int(math.floor(tick))
        b0 = self.beat_start(t)
        bl = self.beat_len_at(t)
        k = round((tick - b0) * per_beat / bl)
        return int(b0 + round(k * bl / per_beat))

    def snap_sec(self, sec: float, per_beat: int = 4) -> int:
        return self.snap(self.sec_to_tick_float(sec), per_beat)

    def position_in_beat(self, tick: int) -> float:
        """Fraction 0..1 of the way through the counted beat."""
        return self.bar_beat(tick)[2]

    def metric_level(self, tick: int) -> str:
        """Classify a tick: 'downbeat', 'beat', '8th', '16th', 'triplet', '32nd' or 'other'."""
        bar, beat, frac = self.bar_beat(tick)
        bl = self.beat_len_at(tick)
        off = round(frac * bl)
        if off == 0:
            return "downbeat" if beat == 1 else "beat"
        for name, div in (("8th", 2), ("16th", 4), ("triplet", 3), ("triplet", 6), ("32nd", 8)):
            step = bl / div
            if abs(off / step - round(off / step)) * step <= 1:
                return name
        return "other"

    def ticks_to_beats(self, t0: int, t1: int) -> float:
        """Length of [t0, t1) measured in quarter notes."""
        return (t1 - t0) / self.tpq

    def end_of_content_bar(self, tick: int) -> int:
        """Start tick of the bar after the one containing `tick`."""
        return self.bar_start_tick(self.bar_of(tick) + 1)

    def max_error(self, beats: list[dict]) -> float:
        """Largest |tick_to_sec(beat tick) - beat t| over a beatgrid's beats (for tests/QA)."""
        bg_t0 = beats[0]["t"]
        err = 0.0
        for b in beats:
            tick = self.bar_start_tick(int(b["bar"]))
            spans = self.beat_spans_in_bar(int(b["bar"]))
            if int(b["beat"]) <= len(spans):
                tick = spans[int(b["beat"]) - 1][0]
            err = max(err, abs(self.tick_to_sec(tick) - (b["t"] - bg_t0)))
        return err
