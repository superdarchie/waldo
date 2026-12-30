"""Orchestrated figures where a five-lane part's own stem is silent while the band plays
(ARRANGER_NOTES "Every role plays": no role may be bored).

After the silence gate has removed the transcriber's noise, `orchestrate()` looks for runs of at
least ORCH_MIN_BARS bars in which the band is playing (mix level) but the part has no events, and
writes one deliberate figure per section into each run, from the first source that exists, in
the owner's order of preference:

1. **another stem's line that no part charts** (`stem:<name>`): an unrouted stem (other / piano /
   guitar) that is active through the run gives the rhythm (its onsets folded onto the 8th grid
   of the bar, the slots it hits in >= 40 % of the bars), the harmony gives the notes;
2. **doubling another part's line** (`double:<part>`): the transcribed line of another part whose
   stem is active there, moved by octaves into this part's register and thinned;
3. **comping** (`comp:chords+drums`): the chord of every slot (analysis/chords.json) on the
   groove's accents (kick + snare slots of drums.json hit in >= 40 % of the bars; beats 1 and 3
   without drums) - bass plays the root, guitar a root-fifth power chord, keys a triad.

Every figure is lighter than the part's real playing: at most ORCH_LIGHT x the part's own median
events per bar (and the per-label slot count: verses lighter than choruses). The events carry
`kind = "orch"` and `extra["orch"] = source`; `segments()` turns the final gems into the
per-part bookkeeping of which bar ranges follow the stem and which are orchestrated (and from
what), written to `report["sources"]` (chart/chart_report.json) for arrangers, reviewers and
the validator (which does not flag orchestrated bars as "gems on a silent stem").
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from rb3f.chart.five_events import PITCH_RANGE, Event, raw_events

ORCH_MIN_BARS = 5           # a part may rest up to 4 bars while the band plays; longer -> a figure
BAND_REL_DB = 20.0          # a bar in which the mix (p75 of its frames) is within 20 dB of its loud level
ORCH_LIGHT = 0.75           # orchestrated density <= this x the part's own median events per bar
SLOTS_BY_LABEL = {"chorus": 4, "solo": 4, "bridge": 4, "prechorus": 3, "verse": 3, "interlude": 3,
                  "intro": 2, "outro": 2, "break": 1}
CENTRE = {"bass": 40, "guitar": 57, "keys": 64}
UNROUTED_CANDIDATES = ("other", "piano", "guitar")
_ONSET_CACHE: dict = {}


# ----------------------------------------------------------------------------- bars
def band_bars(tm, gate, t_lo: float, t_hi: float, fallback_times=()) -> list[int]:
    """Bars (whole, inside [t_lo, t_hi]) in which the band plays: the mix's p75 frame level in
    the bar is within BAND_REL_DB of the mix's loud level. Without a mix: bars that hold any
    analysis event of any part (`fallback_times`)."""
    b_lo = tm.bar_of(tm.sec_to_tick(t_lo))
    b_hi = tm.bar_of(max(0, tm.sec_to_tick(t_hi) - 1))
    out = []
    if gate is not None and getattr(gate, "mix_ok", False):
        for b in range(b_lo, b_hi + 1):
            a = tm.tick_to_sec(tm.bar_start_tick(b))
            z = tm.tick_to_sec(tm.bar_end_tick(b))
            if a < t_lo - 0.01 or z > t_hi + 0.5:
                continue
            i, j = np.searchsorted(gate.mt, a), np.searchsorted(gate.mt, z)
            if j > i and float(np.percentile(gate.mdb[i:j], 75)) >= gate.mref - BAND_REL_DB:
                out.append(b)
        return out
    have = {tm.bar_of(tm.sec_to_tick(t)) for t in fallback_times if t_lo <= t <= t_hi}
    return sorted(b for b in have if b_lo <= b <= b_hi)


def gaps(part_bars: set, band: list[int], min_bars: int = ORCH_MIN_BARS) -> list[tuple[int, int]]:
    """Runs (first, last bar) of consecutive band bars without part events, >= min_bars long."""
    out, cur = [], []

    def close():
        if len(cur) >= min_bars:
            out.append((cur[0], cur[-1]))

    for b in band:
        if b in part_bars:
            close()
            cur = []
            continue
        if cur and b != cur[-1] + 1:
            close()
            cur = []
        cur.append(b)
    close()
    return out


# ----------------------------------------------------------------------------- harmony
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _chord(label: str):
    """(root pc, minor) from a chords.json label, None for 'N'."""
    if not label or label[0] not in _PC:
        return None
    pc = _PC[label[0]]
    rest = label[1:]
    if rest[:1] == "#":
        pc, rest = pc + 1, rest[1:]
    elif rest[:1] == "b":
        pc, rest = pc - 1, rest[1:]
    minor = rest.startswith("m") and not rest.startswith("maj")
    return pc % 12, minor


class Harmony:
    def __init__(self, chords_json):
        self.items = []
        for c in (chords_json or {}).get("chords", []):
            ch = _chord(str(c.get("label", "N")))
            if ch is not None:
                self.items.append((float(c["t0"]), float(c["t1"]), ch))
        self.items.sort()
        self.t0 = [x[0] for x in self.items]

    def at(self, t: float):
        import bisect

        k = bisect.bisect_right(self.t0, t + 0.05) - 1
        return self.items[k][2] if k >= 0 else (self.items[0][2] if self.items else None)

    def voicing(self, part: str, t: float):
        ch = self.at(t)
        if ch is None:
            return None
        pc, minor = ch
        lo = {"bass": 28, "guitar": 40, "keys": 53}[part]
        r = lo + ((pc - lo) % 12)
        if part == "bass":
            return [r]
        if part == "guitar":
            return [r, r + 7]
        return [r, r + (3 if minor else 4), r + 7]


# ----------------------------------------------------------------------------- rhythm templates
def _slots_per_bar(tm, b) -> int:
    return 2 * len(tm.beat_ticks_in_bar(b))


def _slot_tick(tm, b, k) -> int:
    beats = tm.beat_spans_in_bar(b)
    s0, s1 = beats[k // 2]
    return int(s0 + (k % 2) * (s1 - s0) // 2)


def fold(tm, times, bars, min_share: float = 0.4) -> list[tuple[int, float]]:
    """(slot, share) of the 8th-grid slots hit in >= min_share of the bars, by share."""
    hits = defaultdict(set)
    bs = set(bars)
    for t in times:
        f = tm.sec_to_tick_float(t)
        b = tm.bar_of(int(round(f)))
        if b not in bs:
            continue
        best = min(range(_slots_per_bar(tm, b)), key=lambda k: abs(_slot_tick(tm, b, k) - f))
        if abs(_slot_tick(tm, b, best) - f) <= 120:
            hits[best].add(b)
    n = max(1, len(bars))
    out = [(k, len(v) / n) for k, v in hits.items() if len(v) / n >= min_share]
    return sorted(out, key=lambda x: (-x[1], x[0]))


def template(slots: list[tuple[int, float]], n: int) -> list[int]:
    """Up to n slots, the downbeat always first."""
    pick = [0] + [k for k, _s in slots if k != 0]
    return sorted(pick[:max(1, n)])


# ----------------------------------------------------------------------------- sources
def _stem_onsets(path):
    from rb3f.audio import read_audio
    from rb3f.audio.transcribe import onsets

    key = str(path)
    if key not in _ONSET_CACHE:
        y, sr = read_audio(path, mono=True)
        _ONSET_CACHE[key] = [o["t"] for o in onsets(y, sr) if o["strength"] >= 0.2]
    return _ONSET_CACHE[key]


def _active_share(spans, a: float, z: float) -> float:
    tot = sum(max(0.0, min(z, s1) - max(a, s0)) for s0, s1 in spans or [])
    return tot / max(1e-3, z - a)


def _unrouted_stems(an: dict, sd) -> list[tuple[str, object, list]]:
    st = an.get("stems") or {}
    routed = {r.get("stem") for r in (st.get("routing") or {}).values() if isinstance(r, dict)}
    out = []
    for name in UNROUTED_CANDIDATES:
        info = (st.get("stems") or {}).get(name) or {}
        if name in routed or not info.get("file") or sd is None:
            continue
        p = sd / info["file"]
        if p.exists():
            out.append((name, p, info.get("active_spans") or []))
    return out


def _other_parts(an: dict, part: str) -> list[str]:
    order = {"guitar": ("bass", "keys"), "keys": ("guitar", "bass"), "bass": ("guitar", "keys")}[part]
    st = (an.get("stems") or {}).get("routing") or {}
    own = (st.get(part) or {}).get("stem")
    return [p for p in order if (an.get(f"notes_{p}") or {}).get("notes") and (st.get(p) or {}).get("stem") != own]


def _octave_into(pitches, part):
    if not pitches:
        return 0
    c = CENTRE[part]
    med = float(np.median(pitches))
    return int(12 * round((c - med) / 12.0))


# ----------------------------------------------------------------------------- main
def orchestrate(q: list, tm, part: str, an: dict, sd, gate, sections, music_start: float, music_end: float,
                report: dict, other_gates: dict | None = None) -> list:
    """Return orchestrated events (quantised: `tick` set) for the gaps of `q`; fills
    report["orchestration"]. `sections` is the fivelane Sections helper."""
    from rb3f.chart.five_events import quantise

    rep = report.setdefault("orchestration", {"gaps": [], "min_bars": ORCH_MIN_BARS})
    fb_times = []
    for p in ("guitar", "bass", "keys"):
        fb_times += [float(n["t"]) for n in (an.get(f"notes_{p}") or {}).get("notes", [])]
    fb_times += [float(h["t"]) for h in (an.get("drums") or {}).get("hits", [])]
    band = band_bars(tm, gate, music_start, music_end, fb_times)
    pbars = {tm.bar_of(e.tick) for e in q}
    runs = gaps(pbars, band)
    if not runs:
        return []
    # the part's own density (events per bar where it plays) -> how light the figure must be
    per_bar = Counter(tm.bar_of(e.tick) for e in q)
    own = float(np.median(list(per_bar.values()))) if per_bar else None
    harm = Harmony(an.get("chords"))
    drums = [h for h in (an.get("drums") or {}).get("hits", []) if h.get("cls") in ("kick", "snare")]
    out = []
    lo_p, hi_p = PITCH_RANGE[part]
    for b0, b1 in runs:
        a = tm.tick_to_sec(tm.bar_start_tick(b0))
        z = min(music_end, tm.tick_to_sec(tm.bar_end_tick(b1)))
        # one figure per section inside the run
        chunks = defaultdict(list)
        for b in range(b0, b1 + 1):
            chunks[sections.index(tm.bar_start_tick(b))].append(b)
        for si, bars in sorted(chunks.items()):
            s = sections.items[si]
            n_slots = SLOTS_BY_LABEL.get(s["label"], 3)
            if own:
                n_slots = max(1, min(n_slots, int(ORCH_LIGHT * own)))
            ca = tm.tick_to_sec(tm.bar_start_tick(bars[0]))
            cz = min(music_end, tm.tick_to_sec(tm.bar_end_tick(bars[-1])))
            evs, src = [], None
            # 1. another stem's line that no part charts (rhythm) + harmony (notes)
            if harm.items:
                for name, path, spans in _unrouted_stems(an, sd):
                    if _active_share(spans, ca, cz) < 0.6:
                        continue
                    try:
                        ons = _stem_onsets(path)
                    except Exception:  # pragma: no cover - audio libs missing
                        continue
                    tpl = template(fold(tm, ons, bars), n_slots)
                    if len(tpl) >= 2:
                        evs = _figure(tm, bars, tpl, harm, part, music_end)
                        src = f"stem:{name}"
                        break
            # 2. doubling another part's line
            if not evs:
                for op in _other_parts(an, part):
                    og = (other_gates or {}).get(op)
                    oe = raw_events(an.get(f"notes_{op}"), op, ca, cz)
                    if og is not None and og.ok:
                        v = og.verdicts(oe)
                        oe = [e for e, why in zip(oe, v) if why is None]
                    if len(oe) < len(bars):
                        continue
                    sh = _octave_into([p for e in oe for p, _v in e.pitches], part)
                    for e in oe:
                        ps = [(p + sh, v) for p, v in e.pitches if lo_p <= p + sh <= hi_p]
                        if not ps:
                            continue
                        if part == "bass":
                            ps = ps[:1]
                        evs.append(Event(e.t, ps, min(0.6, e.strength), e.onset, min(e.held, 0.5), "orch"))
                    if evs:
                        evs = quantise(evs, tm, None, correct_lag=False)
                        evs = _lighten(evs, tm, bars, n_slots)
                        src = f"double:{op}"
                        break
            # 3. comping on the harmony and the groove's accents
            if not evs and harm.items:
                slots = fold(tm, [float(h["t"]) for h in drums], bars) if drums else []
                tpl = template(slots, n_slots) if slots else [0, 4] if n_slots >= 2 else [0]
                evs = _figure(tm, bars, tpl, harm, part, music_end)
                src = "comp:chords+drums" if drums else "comp:chords"
            for e in evs:
                e.kind = "orch"
                e.extra = dict(e.extra, orch=src)
            rep["gaps"].append({"bars": [bars[0], bars[-1]], "section": s["label"], "from": src or "rest (no source)",
                                "events": len(evs)})
            out.extend(evs)
    return out


def _figure(tm, bars, tpl, harm, part, music_end) -> list:
    out = []
    for b in bars:
        ticks = [_slot_tick(tm, b, k) for k in tpl if k < _slots_per_bar(tm, b)]
        for k, t in enumerate(ticks):
            sec = tm.tick_to_sec(t)
            if sec > music_end:
                continue
            v = harm.voicing(part, sec)
            if not v:
                continue
            nxt = ticks[k + 1] if k + 1 < len(ticks) else tm.bar_end_tick(b)
            gap = tm.tick_to_sec(nxt) - sec
            held = 0.8 * gap if (nxt - t) >= 2 * tm.beat_len_at(t) else min(0.2, 0.5 * gap)
            e = Event(sec, [(p, 0.7) for p in v], 0.55 if k == 0 else 0.45, 0.5, held, "orch")
            e.tick, e.grid = int(t), "s"
            out.append(e)
    return out


def _lighten(evs, tm, bars, n_slots) -> list:
    """Keep at most n_slots events per bar: the strongest on the strongest metric positions."""
    w = {"downbeat": 1.0, "beat": 0.8, "8th": 0.5, "16th": 0.25, "triplet": 0.3}
    by = defaultdict(list)
    bs = set(bars)
    for e in evs:
        b = tm.bar_of(e.tick)
        if b in bs:
            by[b].append(e)
    out = []
    for b, es in by.items():
        es = sorted(es, key=lambda e: -(e.strength + w.get(tm.metric_level(e.tick), 0.1)))[:n_slots]
        out.extend(es)
    return sorted(out, key=lambda e: e.tick)


def segments(gems, events, tm, stem_label: str) -> list[dict]:
    """Bar ranges of the final gems by source: {"bars": [b0, b1], "ticks": [t0, t1], "from": ...};
    "from" is `stem_label` (the part's own stem) or the orchestration source."""
    by_t = {e.tick: e for e in events}
    srcs = defaultdict(list)
    for g in gems:
        e = by_t.get(g[0])
        srcs[tm.bar_of(g[0])].append((e.extra.get("orch") if e is not None and e.extra else None) or stem_label)
    bar_src = {b: (stem_label if stem_label in v else v[0]) for b, v in srcs.items()}
    out = []
    for b in sorted(bar_src):
        s = bar_src[b]
        if out and out[-1]["from"] == s and out[-1]["bars"][1] == b - 1:
            out[-1]["bars"][1] = b
        else:
            out.append({"bars": [b, b], "from": s})
    for o in out:
        o["ticks"] = [tm.bar_start_tick(o["bars"][0]), tm.bar_end_tick(o["bars"][1])]
        o["orchestrated"] = o["from"] != stem_label
    return out
