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
TWO_BAR_GAIN = 0.06          # 2-bar groove must beat the 1-bar one by this mean F1
GROUP_FIT_SLACK = 0.06       # a group-wide groove may fit this much worse than per-section ones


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


def quantise_hits(hits: list[dict], tm: TempoMap, end_tick: int) -> tuple[dict, dict]:
    """-> ({bar: {offset: {cls: vel}}}, {bar: per_beat})."""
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
        pb = choose_grid(tm, bar, [x[0] for x in lst])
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


# ============================================================================ grooves
def f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return 2 * len(a & b) / (len(a) + len(b))


def consensus(patterns: list[dict]) -> dict:
    """Majority (off, lane) items over bars; vel = median."""
    cnt, vels = Counter(), defaultdict(list)
    for p in patterns:
        for k, v in p.items():
            cnt[k] += 1
            vels[k].append(v)
    n = len(patterns)
    out = {}
    for k, c in cnt.items():
        if c * 2 >= n and c >= 1:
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


def regularise_section(bars, pats: dict[int, dict], bar_len: dict[int, int],
                       section_last: int | None = None) -> tuple[dict[int, dict], dict]:
    """Replace bars matching the dominant 1- or 2-bar groove by it. Returns (new pats, info).

    `bars`: bar numbers of one section, or `(bar, index_in_section, is_last)` items of all
    sections of one group (so repeats of the same material get the same groove).
    """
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
    c1 = consensus([pats[b] for b in use])
    fit1 = sum(f1(keys[b], set(c1)) for b in use) / len(use)
    c2 = None
    fit2 = -1.0
    if len(use) >= 4:
        ev = [b for b in use if rel[b] % 2 == 0]
        od = [b for b in use if rel[b] % 2 == 1]
        if len(ev) >= 2 and len(od) >= 2:
            c2 = (consensus([pats[b] for b in ev]), consensus([pats[b] for b in od]))
            fit2 = sum(f1(keys[b], set(c2[rel[b] % 2])) for b in use) / len(use)
    two = c2 is not None and fit2 >= fit1 + TWO_BAR_GAIN
    info["unit"] = 2 if two else 1
    info["fit"] = round(fit2 if two else fit1, 3)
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
        if s >= REG_SURE or (not toms and (s >= REG_MATCH or (s >= REG_NOISY and not phrase_end))):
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
    toms = sum(1 for (_o, ln) in p if ln in "ybg")
    snares = sum(1 for (_o, ln) in p if ln == "R")
    gsn = sum(1 for (_o, ln) in (groove or {}) if ln == "R")
    return toms >= 2 or snares >= gsn + 3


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
def build_expert(slug: str, tempo_map: TempoMap, analysis_dir=None, drums_json=None, sections_json=None,
                 beatgrid=None) -> dict:
    """Drums Expert for a song. Analysis dicts may be passed directly (tests)."""
    from rb3f import config

    ad = Path(analysis_dir) if analysis_dir else config.song_dir(slug) / "analysis"
    dj = drums_json if drums_json is not None else load_json(ad / "drums.json", {})
    sj = sections_json if sections_json is not None else load_json(ad / "sections.json", {"sections": []})
    bg = beatgrid if beatgrid is not None else load_json(ad / "beatgrid.json", {})
    tm = tempo_map
    hits = sorted(dj.get("hits", []), key=lambda h: h["t"])
    report = {"kit": dj.get("kit", "kit"), "hits_in": len(hits)}
    if not hits:
        return {"X": [], "report": {**report, "error": "no drum hits"}}
    last_sec = max(h["t"] for h in hits) + 2.0
    end_tick = tm.bar_start_tick(tm.bar_of(tm.sec_to_tick(last_sec)) + 2)
    qbars, grid = quantise_hits(hits, tm, end_tick)
    report["triplet_bars"] = sorted(b for b, g in grid.items() if g == 3)

    # ---- class -> lane
    percussion = dj.get("kit") == "percussion" or any(h["cls"].startswith("perc_") for h in hits[:200])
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

    # ---- sections and regularisation
    secs = section_bars(sj.get("sections", []) if isinstance(sj, dict) else sj, tm)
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
        reg_g, info_g = regularise_section(items, pats, bar_len)
        fits = [regularise_section(list(range(m["bar0"], m["bar1"])), pats, bar_len)[1]["fit"] for m in members]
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
        else:
            reg, info = regularise_section(bars, pats, bar_len, bars[-1])
        for b in bars:
            if b in reg:
                new_pats[b] = reg[b]
        groove = None
        if info["unit"]:
            groove = consensus([pats[b] for b in info["regular"]]) if info["regular"] else None
        for b in info["kept"] + info["half"]:
            p = new_pats.get(b, {})
            if b in info["half"] or is_fill_pattern(p, groove):
                fill_bars.append(b)
            else:
                variation_bars.append(b)
        sec_info.append({"bar0": s["bar0"], "bars": len(bars), "label": s["label"], "unit": info["unit"],
                         "shared_groove": info.get("group"),
                         "fit": info["fit"], "regular": len(info["regular"]), "noisy": len(info["noisy"]),
                         "half": len(info["half"]), "kept": len(info["kept"])})
    report["sections"] = sec_info

    # ---- assemble gems
    gems: dict[int, str] = {}
    for bar, p in new_pats.items():
        start = tm.bar_start_tick(bar)
        for off, d in _unflatten(p).items():
            ln = fix_lane_clash(limit_pads("".join(d.keys())))
            if ln:
                gems[start + off] = ln

    # ---- crash + kick on section downbeats (when the audio has an accent there)
    crashes = 0
    for s in secs:
        b = s["bar0"]
        t = tm.bar_start_tick(b)
        raw = raw_lanes.get(b, {})
        acc = raw.get(0, {})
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
