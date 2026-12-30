"""Drums Expert baseline from `analysis/drums.json` (DESIGN §6.4, CHARTER_GUIDE "Drums").

Steps
1. hits -> ticks; per bar choose a straight (16th) or triplet (8th-triplet) grid by snap error;
   snap, drop weak detections (vel below a per-class floor), merge same-lane hits on a slot.
2. classes -> lanes. Kit: kick K, snare R, closed/open hat Y, ride B, crash G, toms y/b/g
   (high/mid/low; the tom letters make `midi_io` write pro tom markers). Hand percussion
   (`perc_low/mid/high`): lowest drum -> kick, the sharp backbeat slap -> snare, the steady
   high pulse -> yellow hat, the remaining (pitched) mid figures -> blue/green toms split by
   brightness, loud ensemble hits -> crash + kick.
3. regularise every section to its dominant 1- or 2-bar groove (consensus of the bars); bars
   that match it are replaced by it (the detector's misses and extras disappear), bars whose
   first half matches keep their own second half (half-bar fill), bars that really differ are
   kept as played and reported as fills / variations.
4. crash + kick on section downbeats when the audio has an accent there.
5. playability: <= 2 pads + kick per gem, no left-hand tom while the right hand keeps time on
   the hat (the hats next to the tom are dropped so the right hand takes the tom), nothing
   before 3.0 s.

`build_expert(slug, tempo_map)` returns `{"X": [[tick, lanes]], "report": {...}}`; the
report carries `fill_bars` (bars kept as played that look like fills) for the fill-lane placer
and the reducer.
"""
from __future__ import annotations

import bisect
import math
from collections import Counter, defaultdict
from pathlib import Path

from rb3f.model import canon_drums
from rb3f.timing import TempoMap

KIT_LANE = {"kick": "K", "snare": "R", "hihat_closed": "Y", "hihat_open": "Y", "ride": "B", "crash": "G",
            "tom_high": "y", "tom_mid": "b", "tom_low": "g"}
# minimum normalised velocity per class to keep a detection (velocities are per-class
# normalised to the class's 95th percentile by the audio stage)
VEL_FLOOR = {"kick": 0.12, "snare": 0.12, "hihat_closed": 0.08, "hihat_open": 0.08, "ride": 0.08, "crash": 0.15,
             "tom_high": 0.15, "tom_mid": 0.15, "tom_low": 0.15, "perc_low": 0.15, "perc_mid": 0.15, "perc_high": 0.1}
# which pads survive when more than two hands would be needed (first = most important)
PAD_PRIORITY = "GRgbyBY"
PADS = "RYBGybg"
MIN_GEM_SEC = 3.0            # Magma rejects < 2.5 s; < 3 s is a warning (reference §1.3)
REG_MATCH = 0.7              # bar F1 vs the section groove to be replaced by the groove
REG_NOISY = 0.35             # mid-phrase bars above this are treated as detector noise
REG_SURE = 0.8               # bars this close to the groove are always the groove (even with toms)
TWO_BAR_GAIN = 0.01          # 2-bar groove must beat the 1-bar one by this mean F1 (was 0.06: lost
                             # evil_woman's crash-bar / groove-bar kick figure; 2-bar riffs are the norm)
GROUP_FIT_SLACK = 0.06       # a group-wide groove may fit this much worse than per-section ones
# timekeeping pulse from the hh / ride piece stems (docs/DRUMS_QA_NOTES.md section 5)
PULSE_CONTRAST = 1.4         # median attack on the pulse slots vs the slots in between
PULSE_COVERAGE = 0.6         # share of the section's pulse slots that carry an attack
PULSE_BAR_MIN = 0.5          # a bar is stamped when this share of its own pulse slots has an attack
PULSE_BAR_STRONG = 0.75      # ... or, in a section without a section-wide pulse, this share
PULSE_LEVEL_DB = 25.0        # cymbal stem (p90 RMS) at most this far under the kick/snare stems
PULSE_ATTACK_REL = 0.08      # an attack is >= this share of the stem's loud attacks ...
PULSE_ATTACK_OVER = 1.5      # ... and this much above the section's in-between median
PULSE_OVER_DRUMS = 0.25      # median cymbal / (kick|snare|tom) attack ratio on the pulse slots
PULSE_KIT_MIN_DB = -70.0     # sections where the kick and snare stems are this quiet have no kit
SWING_RATIO = 0.57           # median off-beat position (fraction of the beat) that counts as swung
SWING_MIN_HITS = 8
CRASH_STEM_REL = 0.35        # a crash charted from the crash stem: attack >= this share of its loud attacks
CRASH_STEM_OVER = 1.5        # ... this much above the ride/hh attack, and above the crash 8ths around it
CRASH_OVER_DRUMS = 0.1       # ... and not snare/kick bleed: >= this share of the drum attack there
# pulse candidates: (name, pulse fractions of the beat, in-between fractions, stamped fractions)
PULSE_KINDS = {
    "8": ((0.5,), (0.25, 0.75), (0.0, 0.5)),
    "8s": ((2 / 3,), (1 / 3, 0.5), (0.0, 2 / 3)),
    "16": ((0.25, 0.75), (0.125, 0.375, 0.625, 0.875), (0.0, 0.25, 0.5, 0.75)),
}


# ============================================================================ small helpers
def load_json(path, default=None):
    import json

    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def section_bars(sections, tm: TempoMap, end_tick: int | None = None) -> list[dict]:
    """Normalise sections to [{bar0, bar1 (exclusive), label, group, energy, tick}].

    Accepts sections.json dicts (t0/t1 seconds, optional bar0/bars) or chart.json
    `[[tick, "prc_name"]]` lists.
    """
    out = []
    if not sections:
        return out
    if isinstance(sections, dict):
        sections = sections.get("sections", [])
    if isinstance(sections[0], dict):
        for s in sections:
            if s.get("bar0") is not None and s.get("bars"):
                b0, b1 = int(s["bar0"]), int(s["bar0"]) + int(s["bars"])
            else:
                b0 = tm.bar_of(tm.sec_to_tick(float(s["t0"])) + 240)
                b1 = tm.bar_of(tm.sec_to_tick(float(s["t1"])) + 240)
            if b1 <= b0:
                b1 = b0 + 1
            out.append({"bar0": b0, "bar1": b1, "label": str(s.get("label", "verse")), "group": s.get("group"),
                        "energy": s.get("energy"), "tick": tm.bar_start_tick(b0)})
    else:
        rows = sorted((int(t), str(n)) for t, n in sections)
        for i, (t, n) in enumerate(rows):
            b0 = tm.bar_of(t)
            if i + 1 < len(rows):
                b1 = tm.bar_of(rows[i + 1][0])
            else:
                b1 = tm.bar_of(end_tick) + 1 if end_tick else b0 + 8
            if b1 <= b0:
                b1 = b0 + 1
            label = n[4:] if n.startswith("prc_") else n
            out.append({"bar0": b0, "bar1": b1, "label": label, "group": _base_label(label), "energy": None,
                        "tick": t})
    out.sort(key=lambda s: s["bar0"])
    for i in range(len(out) - 1):         # no overlaps
        out[i]["bar1"] = min(out[i]["bar1"], out[i + 1]["bar0"]) if out[i + 1]["bar0"] > out[i]["bar0"] else out[i]["bar1"]
    return out


def _base_label(name: str) -> str:
    import re

    n = name.lower()
    for key in ("prechorus", "pre_chorus", "chorus", "verse", "bridge", "intro", "outro", "solo", "break",
                "interlude", "riff", "instrumental"):
        if key in n:
            return "prechorus" if key == "pre_chorus" else key
    return re.sub(r"[_\d]+[a-z]?$", "", n) or n


def pads_of(lanes: str) -> str:
    return "".join(c for c in lanes if c != "K")


def limit_pads(lanes: str, keep: int = 2) -> str:
    pads = pads_of(lanes)
    if len(pads) <= keep:
        return canon_drums(lanes)
    kept = sorted(pads, key=lambda c: PAD_PRIORITY.index(c))[:keep]
    # a lane cannot be cymbal and tom at once
    return canon_drums(("K" if "K" in lanes else "") + "".join(kept))


def fix_lane_clash(lanes: str) -> str:
    """Y and y (etc.) cannot both sound: keep the tom (a tom marker covers the whole pad)."""
    s = set(lanes)
    for c in "YBG":
        if c in s and c.lower() in s:
            s.discard(c)
    return canon_drums("".join(s))


# ============================================================================ quantisation
def _bar_index(tm: TempoMap, end_tick: int):
    starts, infos = [], []
    for bar, start, n, d in tm.bars(end_tick):
        starts.append(start)
        infos.append((bar, start, tm.bar_end_tick(bar), n, d))
    return starts, infos


def choose_grid(tm: TempoMap, bar: int, ticks: list[float]) -> int:
    """4 (16ths) or 3 (8th triplets) per beat, whichever snaps this bar's hits better."""
    if len(ticks) < 3:
        return 4
    errs = {}
    for pb in (4, 3):
        e = 0.0
        for t in ticks:
            s = tm.snap(t, pb)
            e += abs(s - t)
        errs[pb] = e / len(ticks)
    off8 = sum(1 for t in ticks if abs(tm.snap(t, 2) - t) > 30)
    return 3 if errs[3] < 0.6 * errs[4] and off8 >= 2 else 4


def swing_by_section(hits: list[dict], tm: TempoMap, secs: list[dict]) -> dict[int, float]:
    """{section bar0: median off-beat position} from the hits themselves.

    Off-beat hits are those between 0.40 and 0.75 of the beat (the straight 8th sits at
    0.50, the triplet 8th at 0.67; 16th 'a's at 0.75 and later are left out). Sections with
    fewer than SWING_MIN_HITS such hits take the song-wide value."""
    import statistics as st

    fr_by_bar: dict[int, list[float]] = defaultdict(list)
    for h in hits:
        if float(h.get("vel", 0.5)) < VEL_FLOOR.get(h["cls"], 0.1):
            continue
        t = tm.sec_to_tick_float(float(h["t"]))
        if t < 0:
            continue
        bar = tm.bar_of(int(t))
        frac = (t - tm.beat_start(int(t))) / tm.beat_len_at(int(t))
        if 0.40 <= frac < 0.82:
            fr_by_bar[bar].append(frac)

    def ratio(fs):
        # the swung 8th (0.58-0.70) must clearly outnumber both the straight 8th (0.42-0.56)
        # and the 16th 'a' (0.70-0.82): a syncopated straight-16th groove (smells_like_teen_
        # spirit) has its early-played 'a's around 0.70
        trip = [f for f in fs if 0.56 <= f < 0.705]
        half = [f for f in fs if 0.42 <= f < 0.56]
        quart = [f for f in fs if 0.705 <= f < 0.82]
        if len(trip) >= SWING_MIN_HITS and len(trip) >= 1.5 * max(len(half), len(quart)):
            return st.median(trip)
        if len(half) + len(trip) + len(quart) < SWING_MIN_HITS:
            return None
        return st.median(half) if half else 0.5

    allf = [f for v in fr_by_bar.values() for f in v]
    song = ratio(allf) or 0.5
    out = {}
    for s in secs:
        fs = [f for b in range(s["bar0"], s["bar1"]) for f in fr_by_bar.get(b, [])]
        r = ratio(fs)
        out[s["bar0"]] = round(r if r is not None else song, 3)
    out["song"] = round(song, 3)
    return out


def quantise_hits(hits: list[dict], tm: TempoMap, end_tick: int, forced_grid: dict | None = None) -> tuple[dict, dict]:
    """-> ({bar: {offset: {cls: vel}}}, {bar: per_beat}). `forced_grid` {bar: per_beat}
    overrides the per-bar choice (swung sections: 3)."""
    starts, infos = _bar_index(tm, end_tick)
    by_bar: dict[int, list[tuple[float, str, float]]] = defaultdict(list)
    for h in hits:
        cls = h["cls"]
        v = float(h.get("vel", 0.5))
        if v < VEL_FLOOR.get(cls, 0.1):
            continue
        t = tm.sec_to_tick_float(float(h["t"]))
        i = bisect.bisect_right(starts, t + 40) - 1       # a hit just before a bar line belongs to it
        if i < 0:
            continue
        by_bar[infos[i][0]].append((t, cls, v))
    grid, out = {}, {}
    for bar, lst in by_bar.items():
        pb = (forced_grid or {}).get(bar) or choose_grid(tm, bar, [x[0] for x in lst])
        grid[bar] = pb
        start = tm.bar_start_tick(bar)
        end = tm.bar_end_tick(bar)
        slots: dict[int, dict[str, float]] = defaultdict(dict)
        for t, cls, v in lst:
            s = tm.snap(max(t, start), pb)
            if s >= end:          # snapped onto the next bar line
                nb = bar + 1
                slot_map = out.setdefault(nb, {})
                slot_map.setdefault(0, {})
                slot_map[0][cls] = max(slot_map[0].get(cls, 0.0), v)
                continue
            off = s - start
            slots[off][cls] = max(slots[off].get(cls, 0.0), v)
        dst = out.setdefault(bar, {})
        for off, d in slots.items():
            cur = dst.setdefault(off, {})
            for c, v in d.items():
                cur[c] = max(cur.get(c, 0.0), v)
    return out, grid


# ============================================================================ class -> lane
def kit_lanes(slot: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for cls, v in slot.items():
        ln = KIT_LANE.get(cls)
        if ln:
            out[ln] = max(out.get(ln, 0.0), v)
    return out


def percussion_plan(qbars: dict, tm: TempoMap, tom_split: dict | None = None) -> dict:
    """Decide how perc_low/mid/high map onto the kit for this song (song-wide, consistent)."""
    n_bars = max(1, len(qbars))
    mid_pos, high_per_bar, mid_back = Counter(), [], 0
    mid_total = 0
    for bar, slots in qbars.items():
        beats = tm.beat_ticks_in_bar(bar)
        start = tm.bar_start_tick(bar)
        back = {b - start for i, b in enumerate(beats) if i % 2 == 1}     # beats 2 and 4
        hc = 0
        for off, d in slots.items():
            if "perc_mid" in d:
                mid_total += 1
                mid_pos[off] += 1
                if off in back:
                    mid_back += 1
            if "perc_high" in d:
                hc += 1
        high_per_bar.append(hc)
    high_dense = sum(1 for h in high_per_bar if h >= 4) >= 0.4 * n_bars
    backbeat_snare = mid_total > 0 and mid_back >= 0.25 * mid_total
    # a low drum playing a steady pulse (log drum / surdo ensembles): >= 4 hits in most bars.
    # Charting every low hit as kick gives a degenerate all-kick part, so the pulse is split
    # into a kit groove: low hits on beats 1/3 -> kick, on 2/4 -> snare (backbeat), 8th
    # off-beats -> yellow hat (the steady pulse), accented 16ths -> kick.
    low_per_bar = sorted(sum(1 for d in slots.values() if "perc_low" in d) for slots in qbars.values())
    low_dense = bool(low_per_bar) and low_per_bar[len(low_per_bar) // 2] >= 4
    return {"high_dense": high_dense, "low_dense": low_dense,
            "mid_backbeat_snare": backbeat_snare, "mid_back_share": round(mid_back / max(1, mid_total), 3),
            "tom_split": tom_split or {}}


def percussion_lanes(slot: dict[str, float], off: int, bar_beats_off: list[int], plan: dict,
                     tick: int) -> dict[str, float]:
    out: dict[str, float] = {}
    back = {b for i, b in enumerate(bar_beats_off) if i % 2 == 1}
    on_beat = off in set(bar_beats_off)
    loud = [v for v in slot.values() if v >= 0.75]
    louder = [v for v in slot.values() if v >= 0.92]
    if on_beat and (len(loud) >= 3 or (len(louder) >= 2 and off == 0)):   # ensemble accent
        out["G"] = max(loud)
        out["K"] = max(loud)
    for cls, v in slot.items():
        if cls == "perc_low":
            if plan.get("low_dense"):
                if on_beat:
                    lane = "R" if (off in back and not plan.get("mid_backbeat_snare")) else "K"
                elif off % 240 == 0:
                    lane = "Y"
                elif v >= 0.5:
                    lane = "K"
                else:
                    continue
                out[lane] = max(out.get(lane, 0.0), v)
            else:
                out["K"] = max(out.get("K", 0.0), v)
        elif cls == "perc_high":
            # a dense shaker/stick pulse is charted as its 8th-note pulse (one hand)
            if plan.get("high_dense") and off % 240 and v < 0.85:
                continue
            out["Y"] = max(out.get("Y", 0.0), v)
        elif cls == "perc_mid":
            # the sharp slap on the backbeat (or any loud accent) is the snare; the rest of
            # the mid drums are pitched figures across the blue/green toms
            if (plan.get("mid_backbeat_snare") and off in back) or v >= 0.8:
                out["R"] = max(out.get("R", 0.0), v)
                continue
            side = plan.get("tom_split", {}).get(tick)
            lane = side or ("b" if (off // 240) % 2 == 0 else "g")
            out[lane] = max(out.get(lane, 0.0), v)
    return out


def _tom_split_from_audio(slug: str, hits: list[dict], tm: TempoMap) -> dict:
    """Brightness of each perc_mid hit from the drums stem -> {tick(16th-snapped): 'b'|'g'}."""
    try:
        import numpy as np
        import soundfile as sf

        from rb3f import config
        f = config.song_dir(slug) / "stems" / "drums.wav"
        if not f.exists():
            return {}
        mids = [h for h in hits if h["cls"] == "perc_mid"]
        if len(mids) < 8:
            return {}
        info = sf.info(str(f))
        sr = info.samplerate
        x, _ = sf.read(str(f), dtype="float32", always_2d=True)
        y = x.mean(1)
        cents = []
        n = int(0.06 * sr)
        win = np.hanning(n)
        freqs = np.fft.rfftfreq(n, 1 / sr)
        for h in mids:
            i0 = int(float(h["t"]) * sr)
            seg = y[i0:i0 + n]
            if len(seg) < n:
                cents.append(0.0)
                continue
            sp = np.abs(np.fft.rfft(seg * win)) ** 2
            cents.append(float((sp * freqs).sum() / (sp.sum() + 1e-12)))
        med = float(np.median(cents))
        out = {}
        for h, c in zip(mids, cents):
            t = tm.snap(tm.sec_to_tick_float(float(h["t"])), 4)
            out[t] = "b" if c >= med else "g"
        return out
    except Exception:
        return {}


# ============================================================================ piece-stem evidence
def _slot_ticks(tm: TempoMap, bar: int, fracs) -> list[int]:
    """Bar offsets of the given beat fractions in every beat of `bar` (same rounding as snap)."""
    start = tm.bar_start_tick(bar)
    out = []
    for b0, b1 in tm.beat_spans_in_bar(bar):
        for f in fracs:
            out.append(b0 + int(round(f * (b1 - b0))) - start)
    return out


def _kit_bars(raw_lanes: dict, bars) -> list[int]:
    return [b for b in bars if any(("K" in d or "R" in d) for d in raw_lanes.get(b, {}).values())]


def pulse_plan(ev, tm: TempoMap, secs: list[dict], raw_lanes: dict, swing: dict,
               offsets: dict | None = None) -> dict[int, dict]:
    """Per section (bar0): the timekeeping pulse the hh/ride stems carry, or a reason why not.

    A pulse is accepted when, over the section's kit bars, (a) the cymbal stem is loud
    enough to be a played instrument (p90 RMS within PULSE_LEVEL_DB of the kick/snare
    stems: bleed into a silent stem sits 30+ dB under), (b) its attacks on the pulse slots
    are PULSE_CONTRAST times the attacks on the slots in between, and (c) PULSE_COVERAGE of
    the pulse slots carry an attack. Lane: Y from the hi-hat stem, B from the ride stem."""
    out: dict[int, dict] = {}
    if ev is None or not ev.ok:
        return out
    offsets = offsets or {}
    for s in secs:
        bars = list(range(s["bar0"], s["bar1"]))
        kb = _kit_bars(raw_lanes, bars)
        info: dict = {"pulse": None, "kit_bars": len(kb)}
        out[s["bar0"]] = info
        if len(kb) < 2:
            info["why"] = "no kit bars"
            continue
        t0 = tm.tick_to_sec(tm.bar_start_tick(s["bar0"]))
        t1 = tm.tick_to_sec(tm.bar_start_tick(s["bar1"]))
        kit_db = max(ev.level_db("kick", t0, t1), ev.level_db("snare", t0, t1))
        if kit_db < PULSE_KIT_MIN_DB:
            info["why"] = "kit stems silent"
            continue
        swung = swing.get(s["bar0"], 0.5) >= SWING_RATIO
        kinds = ["8s"] if swung else ["8", "16"]
        for stem, lane in (("hh", "Y"), ("ride", "B")):
            if not ev.has(stem):
                continue
            lvl = ev.level_db(stem, t0, t1)
            info[f"{stem}_db_under_kit"] = round(kit_db - lvl, 1)
            if lvl < kit_db - PULSE_LEVEL_DB:
                continue
            scale = ev.scale.get(stem, 0.0) or 1.0
            for kind in kinds:
                pf, bf, _sf = PULSE_KINDS[kind]
                P, Bt, per_bar, bleed, bar_bt = [], [], {}, [], {}
                for b in kb:
                    st0 = tm.bar_start_tick(b)
                    lag = offsets.get(b, 0.0)
                    pv = []
                    for o in _slot_ticks(tm, b, pf):
                        t = tm.tick_to_sec(st0 + o) + lag
                        v = ev.at(stem, t, 0.025, 0.025)
                        pv.append(v)
                        dr = max(ev.at(n, t, 0.025, 0.025) for n in ("kick", "snare", "toms"))
                        bleed.append(v / dr if dr > 0 else 99.0)
                    bv = [ev.at(stem, tm.tick_to_sec(st0 + o) + lag, 0.025, 0.025) for o in _slot_ticks(tm, b, bf)]
                    P += pv
                    Bt += bv
                    per_bar[b] = pv
                    bar_bt[b] = bv
                if not P:
                    continue
                mp, mb = _median(P), _median(Bt)
                thr = max(PULSE_ATTACK_REL * scale, PULSE_ATTACK_OVER * mb)
                cov = sum(1 for v in P if v >= thr) / len(P)
                contrast = mp / max(mb, 1e-3 * scale)
                own = _median(bleed)
                cand = {"kind": kind, "stem": stem, "lane": lane, "contrast": round(contrast, 2),
                        "coverage": round(cov, 2), "over_drums": round(min(own, 99.0), 2), "thr": thr,
                        "bars": [b for b, pv in per_bar.items() if pv and
                                 sum(1 for v in pv if v >= thr) / len(pv) >= PULSE_BAR_MIN]}
                info.setdefault("tried", []).append({k: v for k, v in cand.items() if k not in ("bars", "thr")})
                # (d) the attacks are the cymbal's own, not drum bleed: on the pulse slots the
                # cymbal stem is not dwarfed by a kick/snare/tom attack (uprising: 0.04)
                if own < PULSE_OVER_DRUMS:
                    continue
                if contrast < PULSE_CONTRAST or cov < PULSE_COVERAGE:
                    # a section that mixes groove bars with stops/stabs: the bars that on
                    # their own carry the pulse clearly may still get it (see below)
                    strong = [b for b, pv in per_bar.items() if pv and kind != "16"
                              and sum(1 for v in pv if v >= thr) / len(pv) >= PULSE_BAR_STRONG
                              and _median(pv) >= PULSE_CONTRAST * max(_median(bar_bt[b]), 1e-3 * scale)]
                    if strong:
                        info.setdefault("_bars_only", []).append({**cand, "bars": strong, "score": 0.0})
                    continue
                cand["score"] = cov * mp
                info.setdefault("_ok", []).append(cand)
        if not info.get("_ok"):
            info["why"] = "no steady pulse in the cymbal stems"
    # one timekeeping cymbal per song unless a section only has the other: the hh and ride
    # stems bleed into each other, so a section-by-section best score flips lanes on noise
    votes: Counter = Counter()
    for info in out.values():
        ok8 = [c for c in info.get("_ok", []) if c["kind"] != "16"]
        if ok8:
            top = max(ok8, key=lambda c: c["score"])
            votes[top["lane"]] += len(top["bars"])
    pref = votes.most_common(1)[0][0] if votes else None
    for info in out.values():
        ok = info.pop("_ok", [])
        bars_only = info.pop("_bars_only", [])
        base = [c for c in ok if c["kind"] != "16"]
        if not base:
            if ok:
                info["why"] = "16ths without an 8th pulse"
            single = [c for c in bars_only if c["lane"] == pref]
            if single and pref:
                c = max(single, key=lambda c: len(c["bars"]))
                info["pulse"] = {k: v for k, v in c.items() if k not in ("score", "thr")}
                info["pulse"]["bars_only"] = True
                info["why"] = "section-wide pulse unclear; stamped only in bars that carry it clearly"
            continue
        pick = [c for c in base if c["lane"] == pref] or base
        best = max(pick, key=lambda c: c["score"])
        up = [c for c in ok if c["kind"] == "16" and c["stem"] == best["stem"]]
        if up:
            best = up[0]          # 16ths only on top of an accepted 8th pulse of the same stem
        info["pulse"] = {k: v for k, v in best.items() if k not in ("score", "thr")}
        info["preferred_lane"] = pref
    return out


def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else 0.0


def stamp_pulse(pats: dict[int, dict], plan: dict[int, dict], tm: TempoMap, secs: list[dict]) -> dict:
    """Write the accepted pulse into the bars of each section (in place). The detector's own
    Y/B hits in a stamped bar are replaced; slots holding a tom or crash keep them."""
    stamped, sections = 0, 0
    for s in secs:
        p = (plan.get(s["bar0"]) or {}).get("pulse")
        if not p:
            continue
        sections += 1
        lane = p["lane"]
        sf = PULSE_KINDS[p["kind"]][2]
        for b in p["bars"]:
            pat = pats.get(b)
            if not pat:
                continue
            slots = _slot_ticks(tm, b, sf)
            tom_offs = {o for (o, ln) in pat if ln in "ybg"}
            # the hand on the toms in a fill half: no timekeeping there
            half = (tm.bar_end_tick(b) - tm.bar_start_tick(b)) // 2
            toms_first = sum(1 for o in tom_offs if o < half)
            toms_second = sum(1 for o in tom_offs if o >= half)
            new = {k: v for k, v in pat.items() if k[1] not in "YB"}
            for o in slots:
                if o in tom_offs or (toms_first >= 2 and o < half) or (toms_second >= 2 and o >= half):
                    continue
                v = max((pat.get((o, c), 0.0) for c in "YB"), default=0.0)
                new[(o, lane)] = max(0.5, v)
            pats[b] = new
            stamped += 1
    return {"sections": sections, "bars": stamped}


def crashes_from_stem(pats: dict[int, dict], ev, tm: TempoMap, bars, grid: dict, offsets: dict | None = None) -> int:
    """Crash gems where the crash stem has its own attack (8th or triplet slots): clearly
    above the ride/hh attack there and above the crash attack on the neighbouring slots (a
    ringing crash re-triggers weakly). Detected G without such an attack is removed."""
    if ev is None or not ev.has("crash"):
        return 0
    scale = ev.scale.get("crash", 0.0) or 1.0
    n = 0
    for b in bars:
        pat = pats.get(b)
        if pat is None:
            continue
        st0 = tm.bar_start_tick(b)
        lag = (offsets or {}).get(b, 0.0)
        fr = (0.0, 2 / 3) if grid.get(b) == 3 else (0.0, 0.5)
        offs = sorted(set(_slot_ticks(tm, b, fr)))
        val = {o: ev.at("crash", tm.tick_to_sec(st0 + o) + lag, 0.03, 0.03) for o in offs}

        def own_attack(o):
            t = tm.tick_to_sec(st0 + o) + lag
            c = ev.at("crash", t, 0.03, 0.03)
            other = max(ev.at("ride", t, 0.03, 0.03), ev.at("hh", t, 0.03, 0.03))
            drums = max(ev.at(n, t, 0.03, 0.03) for n in ("kick", "snare", "toms"))
            return c >= CRASH_STEM_REL * scale and c >= CRASH_STEM_OVER * other and c >= CRASH_OVER_DRUMS * drums

        keep = set()
        for i, o in enumerate(offs):
            c = val[o]
            if c < CRASH_STEM_REL * scale:
                continue
            # a new crash also has to stand out from the crash slot before it (a crash
            # played as a ride, or a re-triggered ring, is left to the detector)
            prev = val[offs[i - 1]] if i else ev.at("crash", tm.tick_to_sec(st0 - tm.beat_len_at(st0) // 2) + lag,
                                                    0.03, 0.03)
            if c >= CRASH_STEM_OVER * prev and own_attack(o):
                keep.add(o)
        for k in [k for k in pat if k[1] == "G" and k[0] not in keep]:
            # a detected crash stays only with its own crash-stem attack
            if not own_attack(k[0]) and not any(abs(k[0] - o) <= 40 for o in keep):
                del pat[k]
        for o in keep:
            if (o, "G") not in pat:
                pat[(o, "G")] = 0.7
                n += 1
    return n


# ============================================================================ grooves
def f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return 2 * len(a & b) / (len(a) + len(b))


def consensus(patterns: list[dict], strict: bool = False) -> dict:
    """Majority (off, lane) items over bars; vel = median. `strict`: more than half the bars
    (two bars: both), otherwise at least half (two bars: either, i.e. their union)."""
    cnt, vels = Counter(), defaultdict(list)
    for p in patterns:
        for k, v in p.items():
            cnt[k] += 1
            vels[k].append(v)
    n = len(patterns)
    out = {}
    for k, c in cnt.items():
        if (c * 2 > n or n == 1 if strict else c * 2 >= n) and c >= 1:
            vs = sorted(vels[k])
            out[k] = vs[len(vs) // 2]
    return out


def _flatten(slots: dict[int, dict[str, float]]) -> dict:
    return {(off, ln): v for off, d in slots.items() for ln, v in d.items()}


def _unflatten(p: dict) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = defaultdict(dict)
    for (off, ln), v in p.items():
        out[off][ln] = v
    return out


REG_STEM = {"strict": True, "two_bar_gain": TWO_BAR_GAIN, "min_per_phase": 3, "protect_figures": True}
# hand percussion / kit songs without piece stems keep the earlier settings (their charts
# were arranged from them; we_know_the_way regressed with the stricter ones)
REG_LEGACY = {"strict": False, "two_bar_gain": 0.06, "min_per_phase": 2, "protect_figures": False}


def regularise_section(bars, pats: dict[int, dict], bar_len: dict[int, int],
                       section_last: int | None = None, params: dict | None = None) -> tuple[dict[int, dict], dict]:
    """Replace bars matching the dominant 1- or 2-bar groove by it. Returns (new pats, info).

    `bars`: bar numbers of one section, or `(bar, index_in_section, is_last)` items of all
    sections of one group (so repeats of the same material get the same groove).
    `params`: REG_STEM (kit songs with piece-stem evidence, default) or REG_LEGACY.
    """
    prm = params or REG_STEM
    strict = prm["strict"]
    info = {"unit": 0, "fit": None, "regular": [], "half": [], "kept": [], "noisy": []}
    if bars and not isinstance(bars[0], tuple):
        b0 = bars[0]
        last = section_last if section_last is not None else bars[-1]
        bars = [(b, b - b0, b == last) for b in bars]
    rel = {b: r for b, r, _l in bars}
    lastf = {b: l for b, _r, l in bars}
    active = [b for b, _r, _l in bars if pats.get(b)]
    if len(active) < 3:
        info["kept"] = active
        return {b: pats[b] for b in active}, info
    # bars of the modal length only
    L = Counter(bar_len[b] for b in active).most_common(1)[0][0]
    use = [b for b in active if bar_len[b] == L]
    keys = {b: set(pats[b]) for b in use}
    c1 = consensus([pats[b] for b in use], strict)
    fit1 = sum(f1(keys[b], set(c1)) for b in use) / len(use)
    c2 = None
    fit2 = -1.0
    if len(use) >= 4:
        ev = [b for b in use if rel[b] % 2 == 0]
        od = [b for b in use if rel[b] % 2 == 1]
        if len(ev) >= prm["min_per_phase"] and len(od) >= prm["min_per_phase"]:
            c2 = (consensus([pats[b] for b in ev], strict), consensus([pats[b] for b in od], strict))
            fit2 = sum(f1(keys[b], set(c2[rel[b] % 2])) for b in use) / len(use)
    two = c2 is not None and fit2 >= fit1 + prm["two_bar_gain"]
    info["unit"] = 2 if two else 1
    info["fit"] = round(fit2 if two else fit1, 3)
    info["groove"] = c1
    if two:
        # a 2-bar figure whose one bar is a fill (groove bar, fill bar, ...): the bars of that
        # phase are fills even though they match their own consensus
        for ph in (0, 1):
            # toms required: a 2-bar snare figure is a groove; a tom bar every other bar
            # (evil_woman's outro) is a fill
            if fill_deviation(c2[ph], c2[1 - ph], toms_only=True) and not fill_deviation(c2[1 - ph], c2[ph]):
                info["fill_phase"] = ph
                info["groove"] = c2[1 - ph]
        info["phase"] = {b: rel[b] % 2 for b in use}
    out = {}
    for b in active:
        if b not in keys:
            out[b] = pats[b]
            info["kept"].append(b)
            continue
        g = c2[rel[b] % 2] if two else c1
        if not g:
            out[b] = pats[b]
            info["kept"].append(b)
            continue
        s = f1(keys[b], set(g))
        phrase_end = lastf[b] or (rel[b] % 4 == 3)
        toms = _has_toms(pats[b]) and not _has_toms(g)
        # a bar that adds its own tom or snare figure to the groove is played, not noise
        # (uprising: a descending-tom fill over a floor-tom groove scores F1 0.8 against it)
        deviates = prm["protect_figures"] and fill_deviation(pats[b], g)
        if not deviates and (s >= REG_SURE or (not toms and (s >= REG_MATCH or (s >= REG_NOISY and not phrase_end)))):
            out[b] = dict(g)
            info["regular" if s >= REG_MATCH else "noisy"].append(b)
            continue
        half = L // 2
        first = {k for k in keys[b] if k[0] < half}
        gfirst = {k for k in g if k[0] < half}
        if gfirst and f1(first, gfirst) >= 0.7:
            newp = {k: v for k, v in g.items() if k[0] < half}
            newp.update({k: v for k, v in pats[b].items() if k[0] >= half})
            out[b] = newp
            info["half"].append(b)
            continue
        out[b] = pats[b]
        info["kept"].append(b)
    return out, info


def _has_toms(p: dict) -> bool:
    return sum(1 for (_o, ln) in p if ln in "ybg") >= 2


def is_fill_pattern(p: dict, groove: dict | None) -> bool:
    """A bar kept as played is a fill when it plays its own tom or snare figure.

    With a groove: >= 2 tom items or >= 3 snare items that the groove does not have (a
    tom groove such as a floor-tom shuffle is not a fill by itself). Without one: >= 2 toms
    or 3 snares more than the (empty) groove."""
    if groove:
        return fill_deviation(p, groove)
    toms = sum(1 for (_o, ln) in p if ln in "ybg")
    snares = sum(1 for (_o, ln) in p if ln == "R")
    return toms >= 2 or snares >= 3


def _is_fill_legacy(p: dict, groove: dict | None) -> bool:
    """The earlier absolute rule (percussion / no piece stems): >= 2 toms or 3 more snares."""
    toms = sum(1 for (_o, ln) in p if ln in "ybg")
    snares = sum(1 for (_o, ln) in p if ln == "R")
    gsn = sum(1 for (_o, ln) in (groove or {}) if ln == "R")
    return toms >= 2 or snares >= gsn + 3


def fill_deviation(p: dict, groove: dict | None, from_off: int = 0, toms_only: bool = False) -> bool:
    """>= 2 tom items or >= 3 snare items (at or after `from_off`) not in the groove."""
    if not groove:
        return False
    g = set(groove)
    g_offs = {o for (o, ln) in g if ln in "KR"}
    new = [(o, ln) for (o, ln) in p if o >= from_off and (o, ln) not in g]
    # a tom on a slot where the groove already has its kick/snare counts half: a low tom
    # that comes with the kick is more often bleed than a fill
    toms = sum(0.5 if o in g_offs else 1.0 for o, ln in new if ln in "ybg")
    snares = sum(1 for _o, ln in new if ln == "R")
    if toms_only:
        return toms >= 3 or (toms >= 2 and snares >= 2)
    return toms >= 2 or snares >= 3


# ============================================================================ playability
def resolve_crossovers(gems: dict[int, str], tm: TempoMap) -> int:
    """Left-hand toms right of the right hand's hat: drop the hats beside the tom."""
    import bisect

    ticks = sorted(gems)
    fixed = 0
    for t in list(ticks):
        if t not in gems:                           # removed by an earlier fix in this pass
            continue
        ln = gems[t]
        if not any(c in ln for c in "bgB") or "Y" in ln or "R" in ln:
            continue
        win = tm.beat_len_at(t) // 2 + 1            # an 8th
        i = bisect.bisect_left(ticks, t)            # index in the *current* tick list
        prev = [u for u in ticks[max(0, i - 3):i] if t - u <= win and "Y" in gems[u]]
        nxt = [u for u in ticks[i + 1:i + 4] if u - t <= win and "Y" in gems[u]]
        if prev and nxt:
            for u in prev[-1:] + nxt[:1]:
                newl = gems[u].replace("Y", "")
                if newl:
                    gems[u] = newl
                else:
                    del gems[u]
            fixed += 1
            ticks = sorted(gems)
    return fixed


# ============================================================================ main
def cut_after_music_end(hits: list[dict], music_end) -> tuple[list[dict], int]:
    """Nothing is charted after the music has ended: a click or pop in the dead air after a fade
    is detected as a drum hit like any other. Hits within the validator's grace period after the
    beat grid's music_end are kept (a real final hit just past the estimate; it gets a warning)."""
    if not music_end:
        return hits, 0
    from rb3f.chart.five_qa import MUSIC_END_GRACE_S
    kept = [h for h in hits if h["t"] <= float(music_end) + MUSIC_END_GRACE_S]
    return kept, len(hits) - len(kept)


def build_expert(slug: str, tempo_map: TempoMap, analysis_dir=None, drums_json=None, sections_json=None,
                 beatgrid=None, stem_onsets=None, song_dir=None) -> dict:
    """Drums Expert for a song. Analysis dicts may be passed directly (tests).

    `stem_onsets` (rb3f.audio.drums.stem_onsets output) or `song_dir` (whose
    `stems/extra/drum_*.wav` are measured) supply the piece-stem evidence for kit songs;
    by default it comes from drums.json or the song folder of `slug`."""
    from rb3f import config
    from rb3f.audio import drums as audio_drums

    ad = Path(analysis_dir) if analysis_dir else config.song_dir(slug) / "analysis"
    dj = drums_json if drums_json is not None else load_json(ad / "drums.json", {})
    sj = sections_json if sections_json is not None else load_json(ad / "sections.json", {"sections": []})
    bg = beatgrid if beatgrid is not None else load_json(ad / "beatgrid.json", {})
    tm = tempo_map
    hits = sorted(dj.get("hits", []), key=lambda h: h["t"])
    report = {"kit": dj.get("kit", "kit"), "hits_in": len(hits)}
    if not hits:
        return {"X": [], "report": {**report, "error": "no drum hits"}}
    percussion = dj.get("kit") == "percussion" or any(h["cls"].startswith("perc_") for h in hits[:200])

    # ---- piece-stem evidence (kit songs): refined hits + attack lookup
    ev = None
    if not percussion:
        if stem_onsets is not None:
            dj2 = {k: v for k, v in dj.items() if k not in ("stem_onsets", "refine")}
            so = stem_onsets
            new, rinfo = audio_drums.refine_kit_hits(hits, so) if so else (hits, {})
        else:
            sd = song_dir if song_dir is not None else (config.song_dir(slug) if slug else None)
            so, new, rinfo = audio_drums.evidence_for_song(sd, dj)
        if so:
            ev = audio_drums.StemEvidence(so)
            hits = sorted(new, key=lambda h: h["t"])
            report["refine"] = rinfo
    report["stem_evidence"] = bool(ev and ev.ok)

    hits, dropped = cut_after_music_end(hits, bg.get("music_end"))
    report["after_music_end_dropped"] = dropped
    if not hits:
        return {"X": [], "report": {**report, "error": "no drum hits"}}

    last_sec = max(h["t"] for h in hits) + 2.0
    end_tick = tm.bar_start_tick(tm.bar_of(tm.sec_to_tick(last_sec)) + 2)
    secs = section_bars(sj.get("sections", []) if isinstance(sj, dict) else sj, tm)

    # ---- swing, measured per section from the hits (off-beats at 0.60-0.67 -> triplet slot)
    forced: dict[int, int] = {}
    if not percussion:
        swing = swing_by_section(hits, tm, secs)
        for s in secs:
            if swing.get(s["bar0"], 0.5) >= SWING_RATIO:
                for b in range(s["bar0"], s["bar1"]):
                    forced[b] = 3
        report["swing"] = {"song": swing.get("song"),
                           "swung_sections": [s["bar0"] for s in secs if swing.get(s["bar0"], 0.5) >= SWING_RATIO],
                           "by_section": {str(s["bar0"]): swing.get(s["bar0"]) for s in secs}}
    else:
        swing = {}
    qbars, grid = quantise_hits(hits, tm, end_tick, forced)
    report["triplet_bars"] = sorted(b for b, g in grid.items() if g == 3)

    # ---- class -> lane
    plan = None
    if percussion:
        plan = percussion_plan(qbars, tm, _tom_split_from_audio(slug, hits, tm) if slug else {})
        report["percussion_plan"] = {k: v for k, v in plan.items() if k != "tom_split"}
    pats: dict[int, dict] = {}
    raw_lanes: dict[int, dict] = {}
    for bar, slots in qbars.items():
        start = tm.bar_start_tick(bar)
        boffs = [b - start for b in tm.beat_ticks_in_bar(bar)]
        lane_slots = {}
        for off, d in slots.items():
            ls = percussion_lanes(d, off, boffs, plan, start + off) if percussion else kit_lanes(d)
            if ls:
                lane_slots[off] = ls
        raw_lanes[bar] = lane_slots
        pats[bar] = _flatten(lane_slots)

    # ---- crashes from the crash stem, timekeeping pulse from the hh/ride stems
    crash_bars: dict[int, dict] = {}
    if ev is not None:
        # (centring the lookups on a per-bar grid lag measured from the kick/snare attacks was
        # tried and lost on evil_woman / smells_like_teen_spirit: the +-25-35 ms windows suffice)
        report["stem_crashes_added"] = crashes_from_stem(pats, ev, tm, sorted(pats), grid)
        pplan = pulse_plan(ev, tm, secs, raw_lanes, swing)
        report["pulse"] = {str(b): ({"lane": i["pulse"]["lane"], "kind": i["pulse"]["kind"],
                                     "contrast": i["pulse"]["contrast"], "coverage": i["pulse"]["coverage"],
                                     "bars": len(i["pulse"]["bars"]), "kit_bars": i["kit_bars"]}
                                    if i.get("pulse") else {"none": i.get("why"), "kit_bars": i["kit_bars"]})
                           for b, i in pplan.items()}
        report["pulse_stamped"] = stamp_pulse(pats, pplan, tm, secs)
        # crashes follow the crash stem bar by bar: the groove consensus may use them to find
        # a 2-bar figure (crash bar / groove bar), but each bar keeps its own crashes
        for b, p in pats.items():
            crash_bars[b] = {k: v for k, v in p.items() if k[1] == "G"}

    # ---- sections and regularisation
    reg_params = REG_STEM if ev is not None else REG_LEGACY
    report["regularise"] = "stem" if ev is not None else "legacy"
    bar_len = {b: tm.bar_end_tick(b) - tm.bar_start_tick(b) for b in pats}
    sec_info, fill_bars, variation_bars = [], [], []
    new_pats = dict(pats)
    for s in secs:
        for b in range(s["bar0"], s["bar1"]):
            bar_len.setdefault(b, tm.bar_end_tick(b) - tm.bar_start_tick(b))
    # repeats of the same material (same sections.json group) share one groove when that fits
    # nearly as well as a groove per section
    groups: dict = defaultdict(list)
    for s in secs:
        groups[s["group"] if s.get("group") is not None else s["label"]].append(s)
    group_reg: dict[int, tuple] = {}
    for gk, members in groups.items():
        if len(members) < 2:
            continue
        items = [(b, b - m["bar0"], b == m["bar1"] - 1) for m in members for b in range(m["bar0"], m["bar1"])]
        reg_g, info_g = regularise_section(items, pats, bar_len, params=reg_params)
        fits = [regularise_section(list(range(m["bar0"], m["bar1"])), pats, bar_len, params=reg_params)[1]["fit"]
                for m in members]
        fits = [f for f in fits if f is not None]
        if info_g["fit"] is not None and fits and info_g["fit"] >= sum(fits) / len(fits) - GROUP_FIT_SLACK:
            for m in members:
                group_reg[m["bar0"]] = (reg_g, info_g, gk)
    for s in secs:
        bars = list(range(s["bar0"], s["bar1"]))
        if s["bar0"] in group_reg:
            reg_g, info_g, gk = group_reg[s["bar0"]]
            reg = {b: reg_g[b] for b in bars if b in reg_g}
            info = {k: ([b for b in v if s["bar0"] <= b < s["bar1"]] if isinstance(v, list) else v)
                    for k, v in info_g.items()}
            info["group"] = gk
            reg_bars = info_g["regular"]
        else:
            reg, info = regularise_section(bars, pats, bar_len, bars[-1], params=reg_params)
            reg_bars = info["regular"]
        for b in bars:
            if b in reg:
                new_pats[b] = reg[b]
        groove = None
        if info["unit"]:
            groove = info.get("groove") or (consensus([pats[b] for b in reg_bars], reg_params["strict"]) if reg_bars else None)
        for b in info["kept"] + info["half"]:
            p = new_pats.get(b, {})
            half = bar_len.get(b, 1920) // 2
            if reg_params is REG_LEGACY:
                is_fill = b in info["half"] or _is_fill_legacy(p, groove)
            elif b in info["half"]:
                is_fill = fill_deviation(p, groove, half) if groove else is_fill_pattern(
                    {k: v for k, v in p.items() if k[0] >= half}, None)
            else:
                is_fill = is_fill_pattern(p, groove)
            (fill_bars if is_fill else variation_bars).append(b)
        if info.get("fill_phase") is not None and reg_params is not REG_LEGACY:
            ph = info["fill_phase"]
            fill_bars += [b for b in info["regular"] + info["noisy"]
                          if s["bar0"] <= b < s["bar1"] and info["phase"].get(b) == ph]
        sec_info.append({"bar0": s["bar0"], "bars": len(bars), "label": s["label"], "unit": info["unit"],
                         "shared_groove": info.get("group"),
                         "fit": info["fit"], "regular": len(info["regular"]), "noisy": len(info["noisy"]),
                         "half": len(info["half"]), "kept": len(info["kept"])})
    report["sections"] = sec_info
    # crashes back in, each bar its own (the crash replaces the timekeeping cymbal on its slot)
    for b, cp in crash_bars.items():
        if b not in new_pats:
            continue
        p = {k: v for k, v in new_pats[b].items() if k[1] != "G"}
        pulse_lane = next((ln for (_o, ln) in p if ln in "YB"), None)
        for (o, ln), v in new_pats[b].items():
            # the groove's crash slot without a crash in this bar: the timekeeping cymbal
            if ln == "G" and (o, "G") not in cp and pulse_lane and o in {oo for (oo, _l) in p}:
                p[(o, pulse_lane)] = 0.5
        for (o, _ln), v in cp.items():
            p.pop((o, "Y"), None)
            p.pop((o, "B"), None)
            p[(o, "G")] = v
        new_pats[b] = p

    # ---- assemble gems
    gems: dict[int, str] = {}
    for bar, p in new_pats.items():
        start = tm.bar_start_tick(bar)
        for off, d in _unflatten(p).items():
            ln = fix_lane_clash(limit_pads("".join(d.keys())))
            if ln:
                gems[start + off] = ln

    # ---- crash + kick on section downbeats (when the audio has an accent there; with the
    # piece stems: only where the crash stem has its own attack, which put a G there above)
    crashes = 0
    for s in secs:
        b = s["bar0"]
        t = tm.bar_start_tick(b)
        raw = raw_lanes.get(b, {})
        acc = raw.get(0, {})
        if ev is not None:
            supported = "G" in gems.get(t, "") and bool(acc)
        else:
            near = [v for off, d in raw.items() if off <= 60 for v in d.values()]
            supported = bool(acc) and (("G" in acc) or ("K" in acc) or max(near or [0]) >= 0.5)
        if supported and tm.tick_to_sec(t) >= MIN_GEM_SEC:
            cur = gems.get(t, "")
            keep = "R" if "R" in cur else ""
            gems[t] = canon_drums("GK" + keep)
            crashes += 1
    report["section_crashes"] = crashes

    # ---- playability and lead-in
    report["crossovers_fixed"] = resolve_crossovers(gems, tm)
    min_tick = tm.sec_to_tick(MIN_GEM_SEC)
    music_start = bg.get("music_start") if isinstance(bg, dict) else None
    if music_start:
        min_tick = max(min_tick, tm.sec_to_tick(float(music_start) - 0.15))
    out = [[t, canon_drums(gems[t])] for t in sorted(gems) if t >= min_tick and gems[t]]
    report["gems"] = len(out)
    report["fill_bars"] = sorted(set(fill_bars))
    report["variation_bars"] = sorted(set(variation_bars))
    lane_count = Counter(c for _t, ln in out for c in ln)
    report["lanes"] = dict(lane_count)
    return {"X": out, "report": report}


# ============================================================================ metrics
def groove_regularity(gems, tm: TempoMap, sections=None) -> float:
    """Mean share of bars identical to the previous bar of the same section (0-1)."""
    by_bar: dict[int, set] = defaultdict(set)
    for g in gems:
        t, ln = int(g[0]), g[1]
        b = tm.bar_of(t)
        by_bar[b].add((t - tm.bar_start_tick(b), canon_drums(ln)))
    bars = sorted(by_bar)
    if len(bars) < 2:
        return 0.0
    same = sum(1 for a, b in zip(bars, bars[1:]) if b == a + 1 and by_bar[a] == by_bar[b])
    pairs = sum(1 for a, b in zip(bars, bars[1:]) if b == a + 1)
    return same / max(1, pairs)


def fills_per_minute(fill_bars: list[int], tm: TempoMap, gems) -> float:
    if not gems:
        return 0.0
    dur = tm.tick_to_sec(int(gems[-1][0])) - tm.tick_to_sec(int(gems[0][0]))
    return len(fill_bars) / max(1e-6, dur / 60.0)


# ============================================================================ evaluation vs a reference chart
def compare_to_reference(slug: str, ref_mid, offset_sec: float | None = None, tol_ms: float = 50.0) -> dict:
    """Score our drums Expert against a reference chart of the same recording.

    Reference times (chart seconds) are moved into our padded timeline with the beatgrid's
    `trim.source_offset_seconds`; then (a) per-lane onset F1 within `tol_ms`, (b) grid F1:
    reference hits snapped onto our 16th/triplet grid and matched tick-exactly (+-10 ticks),
    (c) groove regularity and fills per minute for both.
    """
    import json

    from rb3f import config
    from rb3f.midi_io import read_midi
    from rb3f.chart.reduce_drums import detect_fill_bars

    sd = config.song_dir(slug)
    bg = json.loads((sd / "analysis" / "beatgrid.json").read_text(encoding="utf-8"))
    tm = TempoMap.from_beatgrid(bg)
    if offset_sec is None:
        offset_sec = float((bg.get("trim") or {}).get("source_offset_seconds", bg.get("pad_seconds", 0.0)))
    ours = build_expert(slug, tm)
    ref = read_midi(ref_mid)
    rtm = ref.tempo()
    rX = [(rtm.tick_to_sec(g.tick) + offset_sec, g.lanes) for g in ref.parts["drums"].diffs["X"]]
    oX = [(tm.tick_to_sec(t), ln) for t, ln in ours["X"]]
    lo = max(min(t for t, _ in oX), min(t for t, _ in rX)) - 0.5
    hi = min(max(t for t, _ in oX), max(t for t, _ in rX)) + 0.5
    rX = [x for x in rX if lo <= x[0] <= hi]
    oX = [x for x in oX if lo <= x[0] <= hi]

    def f1_time(lane_set):
        p = sorted(t for t, ln in oX if any(c in ln for c in lane_set))
        r = sorted(t for t, ln in rX if any(c in ln for c in lane_set))
        used, tp = set(), 0
        for t in p:
            i = bisect.bisect_left(r, t - tol_ms / 1000)
            while i < len(r) and r[i] <= t + tol_ms / 1000:
                if i not in used:
                    used.add(i)
                    tp += 1
                    break
                i += 1
        pr = tp / len(p) if p else 0.0
        rc = tp / len(r) if r else 0.0
        return {"f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0, "p": round(pr, 3), "r": round(rc, 3),
                "ours": len(p), "ref": len(r)}

    lanes = {"K": "K", "R": "R", "Y": "Y", "B": "B", "G": "G", "toms": "ybg", "cymbals": "YBG", "any": "KRYBGybg"}
    time_f1 = {k: f1_time(v) for k, v in lanes.items()}
    # grid F1: reference hits on our grid
    trip = set(ours["report"].get("triplet_bars", []))
    ref_grid = []
    for t, ln in rX:
        f = tm.sec_to_tick_float(t)
        ref_grid.append([tm.snap(f, 3 if tm.bar_of(int(f)) in trip else 4), ln])
    from rb3f.chart.reduce_drums import score_against

    grid = score_against(ours["X"], ref_grid, tol=10)
    rbars = {}
    for t, ln in ref_grid:
        rbars.setdefault(t, "")
        rbars[t] += ln
    ref_on_grid = [[t, canon_drums(v)] for t, v in sorted(rbars.items())]
    dur_min = (hi - lo) / 60.0
    ref_fill_lanes = len(ref.parts["drums"].fills)
    rf = detect_fill_bars({t: ln for t, ln in ref_on_grid}, tm)
    of = detect_fill_bars({t: ln for t, ln in ours["X"]}, tm)
    return {"slug": slug, "offset_sec": offset_sec, "minutes": round(dur_min, 2), "time_f1_50ms": time_f1,
            "grid_f1": {k: v["f1"] for k, v in grid.items()},
            "regularity": {"ours": round(groove_regularity(ours["X"], tm), 3),
                           "ref": round(groove_regularity(ref_on_grid, tm), 3)},
            "fill_bars_per_min": {"ours_reported": round(len(ours["report"]["fill_bars"]) / dur_min, 2),
                                  "ours_tom_bars": round(len(of) / dur_min, 2),
                                  "ref_tom_bars": round(len(rf) / dur_min, 2),
                                  "ref_fill_lanes": round(ref_fill_lanes / dur_min, 2)},
            "gems": {"ours": len(oX), "ref": len(rX)}, "report": {k: ours["report"][k] for k in
                                                                 ("kit", "section_crashes", "crossovers_fixed")}}
