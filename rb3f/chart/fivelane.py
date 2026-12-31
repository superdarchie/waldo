"""Expert baseline for five-lane parts (guitar, bass, keys) from audio analysis (DESIGN §6).

    build_expert(slug, part, tempo_map) -> {"X", "solos", "trills", "tremolos", "report"}

Pipeline (each step is deterministic; see docs/FIVELANE_NOTES.md for parameters):

1. **Events** (`five_events.raw_events`): transcribed notes of the routed stem clustered into
   onset events (pitch set, strength from stem onset + velocity, held time), plus onset-only
   re-strikes of ringing chords. Keys: voice selection first (counter-line when keys and guitar
   come from related material; per-section most rhythmic line when keys is a fallback from the
   `other` stem).
2. **Quantise** (`five_events.quantise`): per-bar straight-16th or 8th-triplet grid by fit.
3. **Thin**: drop detector chatter (weak, no onset), then per section drop the weakest events
   until the density is at the corpus Expert NPS norm for the part (corpus/profile.json p50)
   scaled by section type and energy (choruses denser than verses).
4. **Motifs** (`motifs`): similar bars -> one consensus figure stamped on every instance.
5. **Lanes** (`lanes`): phrase rank maps / wrapping, chords where the stem is really polyphonic
   (root lane follows the chord-root order), accent 3-note chords, accent-driven strum patterns,
   long-run breaking, then the motif's canonical lanes are stamped on all instances.
6. **Sustains** only for genuinely held notes (>= 3/4 beat), 1/16 of air before the next gem,
   share capped at the corpus p75; **flags**: force-strum where a strummed chord would turn
   the next note into an auto-HOPO; **solos / trills / tremolos**.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rb3f.chart import lanes as L
from rb3f.chart import motifs as MO
from rb3f.chart.five_common import (LANES, SIXTEENTH, TPQ, as_lists, canon, check_rules, chord_legal,
                                    corpus_profile, is_natural_hopo)
from rb3f.chart.five_events import Event, load_analysis, quantise, raw_events, song_dir

DEFAULT_NPS = {"guitar": (2.54, 3.10, 3.71), "bass": (2.10, 2.86, 3.59), "keys": (0.89, 1.67, 2.35)}
DEFAULT_SUSTAIN_P50 = {"guitar": 0.105, "bass": 0.16, "keys": 0.17}
# Section density factors. Harmonix Expert guitar NPS by section type is flat (verse p50 3.44,
# chorus 3.20, CORPUS_FINDINGS §2), so the arc comes mostly from width (5 lanes in choruses,
# 4 elsewhere) with a mild density lift; targets are capped at the part's corpus p75.
SECTION_FACTOR = {"chorus": 1.08, "solo": 1.15, "verse": 0.95, "prechorus": 1.0, "bridge": 0.95,
                  "intro": 0.85, "outro": 0.9, "interlude": 1.0, "break": 0.6}
SECTION_WIDTH = {"chorus": 5, "solo": 5, "bridge": 5, "outro": 5}
MIN_GEM_SEC = 2.6                      # Magma: no gems before 2.5 s
PARAMS = {
    "floor_strength": 0.22,            # events weaker than this with no stem onset are chatter
    "restrike_floor": 0.30,
    "density_scale": 1.0,
    "motif_threshold": 0.62,
    "section_threshold": 0.5,          # bars at the same offset of a repeated section group
    "sustain_beats": 0.75,
    "chord_rel_vel": 0.6,
    "accent_share": 0.03,
    "max_run": 7,                      # corpus p90 of identical-gem runs (guitar 7, bass 8)
    "density_cap_factor": 1.1,         # busy parts may reach 1.1 x the corpus song p90 NPS
    "evidence_onset": 0.2,             # 'well-evidenced' event: stem onset >= this ...
    "evidence_strength": 0.35,         # ... and strength >= this
    "evidence_keep": 0.9,              # share of the evidenced density the target may rise to
    "orchestrate": True,               # fill silent-stem stretches where the band plays (five_orch)
    "pedal_max": {"guitar": 24, "bass": 28, "keys": 14},   # one-pitch runs longer -> root/octave
}


def _nps_norm(part: str):
    prof = corpus_profile()
    try:
        d = prof["subsets"]["harmonix"][part]["X"]["nps"]
        return float(d["p25"]), float(d["p50"]), float(d["p75"])
    except Exception:
        return DEFAULT_NPS[part]


def _sustain_cap(part: str) -> float:
    """Sustain share cap: the corpus p50 (guitar 0.11, bass 0.16, keys 0.17). It was the p75;
    players found the sustains too many and too long, and the arranged parts sustain less."""
    prof = corpus_profile()
    try:
        return float(prof["subsets"]["harmonix"][part]["X"]["sustain_ratio"]["p50"])
    except Exception:
        return DEFAULT_SUSTAIN_P50[part]


def _chord_cap(part: str) -> float:
    prof = corpus_profile()
    try:
        return float(prof["subsets"]["harmonix"][part]["X"]["chord_ratio"]["p75"])
    except Exception:
        return {"guitar": 0.56, "bass": 0.0, "keys": 0.77}[part]


def _seed(slug: str, part: str) -> int:
    return int(hashlib.sha1(f"{slug}/{part}".encode()).hexdigest()[:8], 16)


def _song_nps_p90(part: str) -> float:
    prof = corpus_profile()
    try:
        return float(prof["subsets"]["harmonix"][part]["X"]["nps"]["p90"])
    except Exception:
        return {"guitar": 4.55, "bass": 4.14, "keys": 3.28}[part]


# ----------------------------------------------------------------------------- audio gate
FADE_REL_DB = 40.0          # mix more than this below its loud level: the song has faded / ended
SUSTAIN_DROP_DB = 12.0      # a note is held until the stem falls this far below its attack


class AudioGate:
    """Stem and mix level lookups for one part (rb3f.audio.transcribe level helpers).

    `verdict(event)` -> None (keep) or the reason to drop it:
    * "silent": the stem is silent at the attack (more than 45 dB below the stem's own p95
      level, or below -75 dBFS) - the transcriber read noise or bleed;
    * "quiet": more than 30 dB below the stem's loud level and no stem onset backs the note;
    * "fade": the whole mix is more than 40 dB below its loud level (faded out / after the end).
    Thresholds come from the arranged evil_woman / uprising parts (every arranged gem is at most
    34 dB below its stem's p95, the noise gems the arrangers removed 60-80 dB below)."""

    def __init__(self, stem_path, mix_path=None):
        from rb3f.audio import transcribe as TR

        self.TR = TR
        self.ok = False
        self.mix_ok = False
        self.stem = str(stem_path) if stem_path else None
        try:
            if stem_path is not None and Path(stem_path).exists():
                self.t, self.db = TR.stem_level(stem_path)
                self.ref = TR.level_reference(self.db)
                self.ok = True
        except Exception as ex:  # pragma: no cover - unreadable audio
            self.err = f"{type(ex).__name__}: {ex}"
        try:
            if mix_path is not None and Path(mix_path).exists():
                self.mt, self.mdb = TR.stem_level(mix_path)
                self.mref = TR.level_reference(self.mdb)
                self.mix_ok = True
        except Exception:  # pragma: no cover
            pass

    def stem_rel(self, times) -> np.ndarray:
        if not self.ok:
            return np.zeros(len(list(times)))
        return self.TR.level_at(self.t, self.db, times) - self.ref

    def verdicts(self, events) -> list:
        times = [e.t for e in events]
        out = [None] * len(events)
        if self.ok:
            lv = self.TR.level_at(self.t, self.db, times)
            thr = self.TR.silence_threshold(self.ref)
            quiet = self.ref - self.TR.QUIET_REL_DB
            for k, (e, l) in enumerate(zip(events, lv)):
                if l < thr:
                    out[k] = "silent"
                elif l < quiet and e.onset <= 0 and e.strength < 0.5:
                    out[k] = "quiet"
        if self.mix_ok:
            ml = self.TR.level_at(self.mt, self.mdb, times)
            for k, l in enumerate(ml):
                if out[k] is None and l < self.mref - FADE_REL_DB:
                    out[k] = "fade"
        return out

    def hold_end(self, t0: float, limit: float) -> float:
        """Time the stem level first falls SUSTAIN_DROP_DB below the attack peak after t0
        (searched up to `limit`); `limit` when it never does or there is no stem."""
        if not self.ok:
            return limit
        i0 = int(np.searchsorted(self.t, t0))
        i1 = int(np.searchsorted(self.t, t0 + 0.12))
        if i0 >= len(self.db):
            return limit
        peak = float(self.db[i0:max(i1, i0 + 1)].max())
        j0 = max(i1, i0 + 1)
        j1 = int(np.searchsorted(self.t, limit))
        seg = self.db[j0:j1]
        below = np.where(seg < peak - SUSTAIN_DROP_DB)[0]
        return float(self.t[j0 + below[0]]) if len(below) else limit


def _orchestrate(q, tm, part, an, sd, gate, sections, bg, music_end, report):
    """Add orchestrated figures where the part's stem is silent while the band plays
    (five_orch, ARRANGER_NOTES "Every role plays"); returns the merged, sorted events."""
    from rb3f.chart import five_orch as OR

    if not PARAMS["orchestrate"]:
        return q
    others = {}
    for op in ("guitar", "bass", "keys"):
        if op != part and (an.get(f"notes_{op}") or {}).get("notes"):
            others[op] = AudioGate(_stem_file(sd, an[f"notes_{op}"], an, op))
    m_start = max(MIN_GEM_SEC, float(bg.get("music_start", 0.0)))
    orch = OR.orchestrate(q, tm, part, an, sd, gate, sections, m_start, min(music_end, 1e6), report, others)
    if not orch:
        return q
    taken = {e.tick for e in q}
    for e in orch:
        if e.tick in taken:
            continue
        taken.add(e.tick)
        if "held_ticks" not in e.extra:
            e.extra = dict(e.extra, held_ticks=max(0, tm.sec_to_tick(e.t + e.held) - e.tick))
        q.append(e)
    q.sort(key=lambda e: e.tick)
    return q


def _stem_file(sd, nj: dict, an: dict, part: str):
    f = nj.get("stem_file")
    if not f:
        st = an.get("stems") or {}
        r = (st.get("routing") or {}).get(part, {}) or {}
        f = ((st.get("stems") or {}).get(r.get("stem"), {}) or {}).get("file")
    return (Path(sd) / f) if f else None


def unsupported_ending(gems, tm, music_end, gate, onsets):
    """Return the tick of a detached, quiet final tap with no attack evidence."""
    if len(gems) < 3 or not gate.ok or gate.ref <= -80:
        return None
    prev, last = gems[-2:]
    tick = last[0]
    t = tm.tick_to_sec(tick)
    if (last[1] or len(last[2]) != 1 or not -0.25 <= music_end - t <= 3
            or t - tm.tick_to_sec(prev[0] + prev[1]) < 1.5):
        return None
    if any(abs(o["t"] - t) <= .18 and o.get("strength", .5) >= .2 for o in onsets):
        return None
    if not len(gate.t) or gate.t[-1] < t:
        return None
    peak = gate.TR.level_at(gate.t, gate.db, [t], pre=.13, post=.18)[0]
    before = gate.TR.level_at(gate.t, gate.db, [t - .25], pre=.1, post=.08)[0]
    if peak < gate.TR.silence_threshold(gate.ref) or (peak < gate.ref - 30 and peak < before + 4):
        return tick
    return None


def trim_trial_guitar(chart, root):
    """Apply the same end check to a saved comparison copy, protecting authored spans."""
    part = chart.parts.get("guitar")
    if not part or not part.diffs.get("X"):
        return None
    from rb3f import config

    analysis = root / "analysis"
    end = config.load_json(analysis / "beatgrid.json").get("music_end")
    nj = config.load_json(analysis / "notes_guitar.json", default={})
    if end is None or str(nj.get("stem_file", "stems/guitar.wav")).replace("\\", "/") != "stems/guitar.wav":
        return None
    tm = chart.tempo()
    tick = unsupported_ending(part.diffs["X"], tm, end, AudioGate(root / "stems/guitar.wav"), nj.get("onsets", []))
    if tick is None or any(s.tick <= tick < s.tick + s.dur for spans in
                           (part.overdrive, part.solos, part.trills, part.tremolos, part.bre) for s in spans):
        return None
    if any(len(gems) < 2 or gems[-1].tick != tick or gems[-1].dur
           for gems in part.diffs.values() if any(g.tick == tick for g in gems)):
        return None
    for gems in part.diffs.values():
        if gems and gems[-1].tick == tick:
            gems.pop()
    return round(tm.tick_to_sec(tick), 3)


def _gate(events, gate: AudioGate, report: dict, key: str = "silence") -> list:
    if not (gate.ok or gate.mix_ok):
        report.setdefault("fallbacks", []).append("no stem/mix audio: silence gate off")
        return events
    v = gate.verdicts(events)
    rep = report.setdefault(key, {"stem": gate.stem, "ref_db": round(gate.ref, 1) if gate.ok else None,
                                  "silent": 0, "quiet": 0, "fade": 0})
    out = []
    for e, why in zip(events, v):
        if why is None:
            out.append(e)
        else:
            rep[why] = rep.get(why, 0) + 1
    return out


# ----------------------------------------------------------------------------- sections
class Sections:
    def __init__(self, sj, tm, end_tick):
        self.items = []
        for s in (sj or {}).get("sections", []):
            t0, t1 = tm.sec_to_tick(float(s["t0"])), tm.sec_to_tick(float(s["t1"]))
            self.items.append({"t0": t0, "t1": t1, "label": str(s.get("label", "verse")),
                               "group": s.get("group"), "energy": float(s.get("energy", 0.7) or 0.0),
                               "vocal_ratio": s.get("vocal_ratio")})
        if not self.items:
            self.items = [{"t0": 0, "t1": end_tick, "label": "verse", "group": 0, "energy": 0.7, "vocal_ratio": None}]
        self.items.sort(key=lambda x: x["t0"])

    def at(self, tick):
        cur = self.items[0]
        for s in self.items:
            if s["t0"] <= tick:
                cur = s
        return cur

    def index(self, tick):
        k = 0
        for i, s in enumerate(self.items):
            if s["t0"] <= tick:
                k = i
        return k

    def starts(self):
        return [s["t0"] for s in self.items]


# ----------------------------------------------------------------------------- keys voices
def _skyline(notes, top=True, win=0.04):
    notes = sorted(notes, key=lambda n: float(n["t"]))
    t = np.array([float(n["t"]) for n in notes])
    out = []
    for i, n in enumerate(notes):
        a = np.searchsorted(t, t[i] - win)
        b = np.searchsorted(t, t[i] + win, side="right")
        ps = [int(notes[j]["pitch"]) for j in range(a, b)]
        if (top and int(n["pitch"]) >= max(ps)) or (not top and int(n["pitch"]) <= min(ps)):
            out.append(n)
    return out


def _keys_voice_events(an, part, tm, t_min, t_max, sections, report):
    """Pick the keys line (see module doc). Returns raw events."""
    nj = an.get("notes_keys") or {}
    routing = ((an.get("stems") or {}).get("routing") or {})
    kr = routing.get("keys", {}) or {}
    gr = routing.get("guitar", {}) or {}
    stem = kr.get("stem")
    fallback = bool(kr.get("fallback"))
    notes = nj.get("notes", [])
    full = raw_events(nj, part, t_min, t_max)
    # related to guitar? same stem, keys from guitar voicings, or heavy onset overlap
    g_ev = raw_events(an.get("notes_guitar") or {}, "guitar", t_min, t_max)
    gt = np.array([e.t for e in g_ev]) if g_ev else np.zeros(0)
    overlap = 0.0
    if len(gt) and full:
        hit = 0
        for e in full:
            i = np.searchsorted(gt, e.t)
            if any(0 <= j < len(gt) and abs(gt[j] - e.t) < 0.05 for j in (i - 1, i)):
                hit += 1
        overlap = hit / len(full)
    # related material: the same stem, keys derived from the guitar stem, or bleed so heavy that
    # almost every keys onset is a guitar onset with the same pitch classes
    pc_overlap = 0.0
    if len(gt) and full:
        same = 0
        for e in full:
            i = np.searchsorted(gt, e.t)
            for j in (i - 1, i):
                if 0 <= j < len(gt) and abs(gt[j] - e.t) < 0.05:
                    if {p % 12 for p, _ in e.pitches} <= {p % 12 for p, _ in g_ev[j].pitches}:
                        same += 1
                    break
        pc_overlap = same / len(full)
    related = stem == gr.get("stem") or stem == "guitar" or (overlap >= 0.8 and pc_overlap >= 0.6)
    report["keys_source"] = {"stem": stem, "fallback": fallback, "guitar_onset_overlap": round(overlap, 3),
                             "guitar_pitchclass_overlap": round(pc_overlap, 3), "related_to_guitar": bool(related)}
    if related:
        top = raw_events(dict(nj, notes=_skyline(notes, True)), part, t_min, t_max)
        out = []
        dropped = 0
        for e in top:
            i = np.searchsorted(gt, e.t)
            dup = False
            for j in (i - 1, i):
                if 0 <= j < len(gt) and abs(gt[j] - e.t) < 0.05:
                    gpc = {p % 12 for p, _ in g_ev[j].pitches}
                    if e.top % 12 in gpc and e.strength < 0.75:
                        dup = True
            if dup:
                dropped += 1
                continue
            out.append(e)
        report["keys_mode"] = "counter-line (top voice, guitar-duplicate onsets dropped: %d)" % dropped
        return out
    if fallback and stem not in (None, "piano"):
        voices = {"full": full,
                  "top": raw_events(dict(nj, notes=_skyline(notes, True)), part, t_min, t_max),
                  "low": raw_events(dict(nj, notes=_skyline(notes, False)), part, t_min, t_max)}
        chosen = []
        picks = []
        lo, mid, hi = _nps_norm(part)
        # score every voice per section, then decide per section group (same material = same line)
        scores = defaultdict(lambda: defaultdict(float))
        for s in sections.items:
            t0, t1 = tm.tick_to_sec(s["t0"]), tm.tick_to_sec(s["t1"])
            for name, evs in voices.items():
                sel = [e for e in evs if t0 <= e.t < t1]
                if len(sel) < 3:
                    continue
                nps = len(sel) / max(1e-3, t1 - t0)
                on = sum(e.onset > 0 for e in sel) / len(sel)
                ioi = np.diff([e.t for e in sel])
                reg = 1.0 / (1.0 + float(np.std(ioi) / (np.mean(ioi) + 1e-6)))
                dens = math.exp(-abs(math.log(max(nps, 0.05) / mid)))
                scores[s.get("group", id(s))][name] += (0.4 * on + 0.3 * reg + 0.3 * dens) * (t1 - t0)
        for s in sections.items:
            t0, t1 = tm.tick_to_sec(s["t0"]), tm.tick_to_sec(s["t1"])
            gs = scores.get(s.get("group", id(s)))
            if gs:
                name = max(sorted(gs), key=lambda k: gs[k])
                sel = [e for e in voices[name] if t0 <= e.t < t1]
                chosen.extend(sel)
                picks.append((s["label"], name))
        report["keys_mode"] = "fallback line per section: " + ", ".join(f"{a}:{b}" for a, b in picks)
        chosen.sort(key=lambda e: e.t)
        return chosen
    report["keys_mode"] = "direct"
    return full


# ----------------------------------------------------------------------------- per event analysis
HARMONICS = {0, 12, 19, 24, 28, 31, 34, 36}
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _root_pc(label: str):
    if not label or label[0] not in _PC:
        return None
    pc = _PC[label[0]]
    if len(label) > 1 and label[1] == "#":
        pc += 1
    elif len(label) > 1 and label[1] == "b":
        pc -= 1
    return pc % 12


def chord_root_pc(pcs: set, low_pc: int | None, label_pc: int | None) -> int | None:
    """Root pitch class of a voicing from its own pitch classes: the candidate with a fifth
    above scores 2, a third 1.5, being the lowest note 0.5, agreeing with chords.json 0.75
    (the label alone is unreliable: arrangers found mislabelled choruses and pushes)."""
    if not pcs:
        return label_pc
    best = None
    for r in sorted(pcs):
        s = 2.0 * ((r + 7) % 12 in pcs) + 1.5 * (((r + 4) % 12 in pcs) or ((r + 3) % 12 in pcs)) \
            + 0.5 * (r == low_pc) + 0.75 * (r == label_pc)
        if best is None or s > best[0]:
            best = (s, r)
    return best[1]


def _classify(events, part, chords_json, tm, poly: bool):
    chord_at = []
    if chords_json:
        for c in chords_json.get("chords", []):
            chord_at.append((float(c["t0"]), float(c["t1"]), str(c.get("label", "N"))))
    ct = [c[0] for c in chord_at]
    import bisect

    # chord anchors live in one fixed octave window per part (centred on the median lowest
    # strong pitch of the polyphonic events), so the same chord always gets the same anchor
    # whatever its inversion or octave (a drifting voice-leading octave put one chord on
    # several lanes)
    lows = [min(e.strong_pitches(PARAMS["chord_rel_vel"]) or [e.low]) for e in events if len(e.pitches) > 1]
    win = int(round(float(np.median(lows)))) - 6 if lows else 48
    for e in events:
        strong = e.strong_pitches(PARAMS["chord_rel_vel"])
        low = min(strong) if strong else e.low
        # strong pitches that are not overtones of the lowest strong pitch = real chord tones
        tones = [p for p in strong if (p - low) not in HARMONICS]
        span = (max(tones) - low) if tones else 0
        is_chord = poly and part != "bass" and len(tones) >= 1
        lab = "N"
        if chord_at:
            t = tm.tick_to_sec(e.tick)
            k = bisect.bisect_right(ct, t) - 1
            if 0 <= k < len(chord_at) and chord_at[k][0] <= t < chord_at[k][1]:
                lab = chord_at[k][2]
        mp = low
        if is_chord:
            pc = chord_root_pc({p % 12 for p in strong}, low % 12, _root_pc(lab))
            if pc is not None:
                mp = win + ((pc - win) % 12)
        # does the low note carry the attack (boom-chick)?
        if strong:
            vlow = max((v for p, v in e.pitches if p == min(strong)), default=0)
            vtop = max((v for p, v in e.pitches if p == max(strong)), default=0)
        else:
            vlow = vtop = 0
        mv = max((v for _p, v in e.pitches), default=1.0) or 1.0
        ev_ = sum(v for p, v in e.pitches if p in tones) / mv
        e.extra = dict(e.extra, mp=int(mp), chord=bool(is_chord), span=int(span), chord_label=lab, chord_ev=ev_,
                       low=int(low),
                       top_strong=bool(vtop >= vlow), bass_leads=bool(len(strong) == 1 and len(e.pitches) >= 1
                                                                          and strong[0] == e.low and is_chord is False))
    # chord share capped at the corpus p75 for the part: weakest chord evidence -> single note
    cap = _chord_cap(part)
    ch = [e for e in events if e.extra["chord"]]
    if events and len(ch) > cap * len(events):
        ch.sort(key=lambda e: -e.extra["chord_ev"])
        for e in ch[int(cap * len(events)):]:
            e.extra["chord"] = False
            e.extra["mp"] = e.extra["low"]
    # bass-led chord changes: a single low note directly followed by a chord of the same label
    for a, b in zip(events, events[1:]):
        if not a.extra["chord"] and b.extra["chord"] and a.extra["chord_label"] == b.extra["chord_label"] \
                and b.tick - a.tick <= tm.beat_len_at(a.tick) and a.extra["mp"] <= b.extra["mp"]:
            b.extra["after_bass"] = True


def _metric_weight(tm, tick):
    lvl = tm.metric_level(tick)
    return {"downbeat": 1.0, "beat": 0.8, "8th": 0.5, "16th": 0.25, "triplet": 0.3}.get(lvl, 0.1)


def _thin(events, part, tm, sections: Sections, report):
    fl, rf = PARAMS["floor_strength"], PARAMS["restrike_floor"]
    kept = []
    chatter = 0
    for e in events:
        if (e.kind == "restrike" and e.strength < rf) or (e.onset == 0 and e.strength < fl):
            chatter += 1
            continue
        kept.append(e)
    lo, mid, hi = _nps_norm(part)
    cap = _song_nps_p90(part) * PARAMS["density_cap_factor"]
    by_sec = defaultdict(list)
    for i, e in enumerate(kept):
        by_sec[sections.index(e.tick)].append(i)
    drop = set()
    dens = []
    for si, idx in by_sec.items():
        s = sections.items[si]
        dur = max(1e-3, tm.tick_to_sec(s["t1"]) - tm.tick_to_sec(s["t0"]))
        # use the active span of the part inside the section
        t_a = tm.tick_to_sec(kept[idx[0]].tick)
        t_b = tm.tick_to_sec(kept[idx[-1]].tick)
        act = max(min(dur, t_b - t_a + 1.0), 1.0)
        f = SECTION_FACTOR.get(s["label"], 1.0) * (0.9 + 0.2 * max(0.0, min(1.0, s["energy"])))
        target = min(hi, mid * f)
        # a part that really plays busily keeps its well-evidenced attacks (a piano riff that
        # plays throughout, a shuffle bass): the target rises to the density of events with a
        # stem onset and a clear strength, up to the corpus song p90 (x density_cap_factor)
        evid = sum(1 for i in idx if kept[i].onset >= PARAMS["evidence_onset"]
                   and kept[i].strength >= PARAMS["evidence_strength"] and kept[i].kind != "restrike")
        target = max(target, min(cap, PARAMS["evidence_keep"] * evid / act)) * PARAMS["density_scale"]
        supply = len(idx) / act
        if supply > target:
            n_keep = int(round(target * act))
            sc = sorted(idx, key=lambda i: -(kept[i].strength + 0.35 * _metric_weight(tm, kept[i].tick)
                                              + (0.15 if kept[i].kind == "note" else 0)
                                              + (0.1 if kept[i].onset > 0 else 0)))
            for i in sc[n_keep:]:
                drop.add(i)
        dens.append({"label": s["label"], "t0_sec": round(tm.tick_to_sec(s["t0"]), 2),
                     "supply_nps": round(supply, 2), "evidenced_nps": round(evid / act, 2),
                     "target_nps": round(target, 2)})
    report["thinning"] = {"chatter_dropped": chatter, "density_dropped": len(drop), "sections": dens}
    return [e for i, e in enumerate(kept) if i not in drop]


def _avoid_hopo_runs(gems):
    """Force strum where a chord would otherwise turn the following note into an auto-HOPO."""
    out = []
    prev = None
    for g in gems:
        fl = ""
        if prev is not None and is_natural_hopo(prev, g) and len(prev[2]) > 1:
            fl = "s"
        out.append([g[0], g[1], g[2], fl])
        prev = g
    return out


def _min_sustain(tm, tick) -> int:
    """Shortest sustain worth charting: max(1/8, 0.625 beat) - the corpus p10 of Harmonix
    guitar/bass sustain lengths (shorter tails are stumps)."""
    return max(2 * SIXTEENTH, int(0.625 * tm.beat_len_at(tick)))


def _sustain_caps(gems, events, tm, end_tick=None) -> list[int]:
    """Longest sustain each gem may carry: its measured hold (`held_ticks`, already limited by
    the stem envelope), 1/16 of air before the next gem, never past the music end; rounded down
    to 1/16, 0 when the remainder is stumpy (< max(1/8, 1/2 beat))."""
    n = len(gems)
    caps = []
    for i, (g, e) in enumerate(zip(gems, events)):
        held = int(e.extra.get("held_ticks", 0))
        nxt = gems[i + 1][0] if i + 1 < n else g[0] + held + SIXTEENTH
        d = min(held, nxt - SIXTEENTH - g[0])
        if end_tick is not None:
            d = min(d, end_tick - g[0])
        d = (max(0, d) // SIXTEENTH) * SIXTEENTH
        caps.append(int(d) if d >= _min_sustain(tm, g[0]) else 0)
    return caps


def _sustains(gems, events, tm, part, caps=None):
    """dur from held time: >= PARAMS sustain_beats, at most the gem's cap (`_sustain_caps`),
    share capped at the corpus p75 (longest kept)."""
    n = len(gems)
    if caps is None:
        caps = _sustain_caps(gems, events, tm)
    cand = []
    for i, (g, e) in enumerate(zip(gems, events)):
        bl = tm.beat_len_at(g[0])
        held = int(e.extra.get("held_ticks", 0))
        thr = PARAMS["sustain_beats"] * bl
        if tm.bpm_at(g[0]) <= 100:
            thr = min(thr, 0.5 * bl + 1)
        if held < thr or not caps[i]:
            continue
        cand.append((held, i, caps[i]))
    cap = int(math.ceil(_sustain_cap(part) * n))
    keep = sorted(cand, reverse=True)[:cap]
    out = [list(g) for g in gems]
    for _h, i, d in keep:
        out[i][1] = int(d)
    return out


def _trills_tremolos(gems, tm):
    trills, trems = [], []
    n = len(gems)
    i = 0
    while i < n - 1:
        j = i
        while j + 1 < n and 1000 * (tm.tick_to_sec(gems[j + 1][0]) - tm.tick_to_sec(gems[j][0])) < 160 \
                and gems[j + 1][0] - gems[j][0] <= SIXTEENTH:
            j += 1
        run = gems[i:j + 1]
        if len(run) >= 6:
            ls = [g[2] for g in run]
            if all(len(x) == 1 for x in ls) and len(set(ls)) == 2 and \
                    abs(LANES.index(ls[0]) - LANES.index(ls[1])) == 1 and all(a != b for a, b in zip(ls, ls[1:])):
                trills.append([run[0][0], run[-1][0] - run[0][0] + 10])
            elif len(set(ls)) == 1:
                trems.append([run[0][0], run[-2][0] - run[0][0] + 10])
        i = j + 1
    return trills, trems


def _solos(gems, part, sections: Sections, tm):
    if part == "bass":
        return []
    out = []
    if not gems:
        return out
    ticks = np.array([g[0] for g in gems])
    total_nps = len(gems) / max(1.0, tm.tick_to_sec(gems[-1][0]) - tm.tick_to_sec(gems[0][0]))
    for s in sections.items:
        a, b = np.searchsorted(ticks, s["t0"]), np.searchsorted(ticks, s["t1"])
        sel = gems[a:b]
        if len(sel) < 8:
            continue
        dur = max(1.0, tm.tick_to_sec(s["t1"]) - tm.tick_to_sec(s["t0"]))
        nps = len(sel) / dur
        single = sum(1 for g in sel if len(g[2]) == 1) / len(sel)
        vr = s.get("vocal_ratio")
        featured = s["label"] == "solo" or (vr is not None and vr < 0.1 and single >= 0.7 and nps >= 1.25 * total_nps
                                            and s["label"] in ("interlude", "bridge", "intro", "outro"))
        if featured and nps >= 0.8 * total_nps and single >= 0.5:
            t0 = sel[0][0]
            t1 = sel[-1][0] + max(sel[-1][1], 1)
            out.append([t0, t1 - t0])
    return out


def _finalise(gems, tm):
    """Legal Expert gems: sorted unique ticks, legal shapes, no overlaps, sustain air."""
    gems = sorted(gems, key=lambda g: g[0])
    out = []
    for g in gems:
        l = canon(g[2])
        if not chord_legal(l, "X"):
            l = l[0] + l[-1] if len(l) > 1 else l
            if not chord_legal(l, "X"):
                l = l[:1]
        if out and out[-1][0] == g[0]:
            continue
        out.append([int(g[0]), int(g[1]), l, g[3]])
    for i in range(len(out) - 1):
        t, d = out[i][0], out[i][1]
        if d and t + d > out[i + 1][0] - SIXTEENTH:
            d = out[i + 1][0] - SIXTEENTH - t
            out[i][1] = d if d >= 2 * SIXTEENTH else 0
    return out


def _stale_analysis(slug: str, part: str):
    """Warn when notes_<part>.json predates beatgrid.json and the re-padded stems: the notes are
    then on the old padded timeline (seen on test_mess / test_yourewelcome, 0.2 s / 0.04 s)."""
    d = song_dir(slug)
    nf = d / "analysis" / f"notes_{part}.json"
    bf = d / "analysis" / "beatgrid.json"
    try:
        nt = nf.stat().st_mtime
        if bf.stat().st_mtime > nt + 1:
            stems = list((d / "stems").glob("*.wav"))
            if stems and max(s.stat().st_mtime for s in stems) > nt + 1:
                return (f"STALE: notes_{part}.json is older than beatgrid.json and the stems (re-padded "
                        f"after transcription?) - re-run analyze; gems may be offset")
    except OSError:
        pass
    return None


# ----------------------------------------------------------------------------- main
def build_expert(slug: str, part: str, tempo_map) -> dict:
    if part not in ("guitar", "bass", "keys"):
        raise ValueError(f"five-lane part expected, got {part!r}")
    tm = tempo_map
    an = load_analysis(slug, part)
    report = {"part": part, "fallbacks": []}
    bg = an.get("beatgrid") or {}
    routing = ((an.get("stems") or {}).get("routing") or {}).get(part, {}) or {}
    report["routing"] = routing
    if routing.get("fallback"):
        report["fallbacks"].append(f"{part} from stem {routing.get('stem')}: {routing.get('why', '')}")
    nj = an.get("notes")
    end_tick = tm.end_tick or tm.sec_to_tick(float(bg.get("duration", 300)))
    sections = Sections(an.get("sections"), tm, end_tick)
    if an.get("sections") is None:
        report["fallbacks"].append("no sections.json: one section")
    if an.get("chords") is None:
        report["fallbacks"].append("no chords.json")
    empty = {"X": [], "solos": [], "trills": [], "tremolos": [], "report": report}
    no_notes = not nj or not nj.get("notes")
    if no_notes:
        report["fallbacks"].append(f"no notes_{part}.json notes: part orchestrated from other sources "
                                   f"where the band plays (see orchestration)")
        nj = {"notes": [], "onsets": [], **({k: v for k, v in (nj or {}).items() if k == "stem_file"})}
    t_min = max(MIN_GEM_SEC, float(bg.get("music_start", 0.0)) - 0.2)
    # nothing is charted after the music ends (beatgrid music_end = last audible music); fades
    # and silent tails before it are handled by the audio gate
    music_end = float(bg.get("music_end", 1e9))
    t_max = music_end
    stale = _stale_analysis(slug, part)
    if stale:
        report["fallbacks"].append(stale)
    from rb3f.chart.five_onsets import repair
    sd = song_dir(slug)
    if not no_notes:
        nj = repair(nj, sd, report)
    an["notes"] = an[f"notes_{part}"] = nj
    if no_notes:
        ev = []
    elif part == "keys":
        ev = _keys_voice_events(an, part, tm, t_min, t_max, sections, report)
    else:
        ev = raw_events(nj, part, t_min, t_max)
    report["raw_events"] = len(ev)
    ev = [e for e in ev if tm.tick_to_sec(int(tm.sec_to_tick_float(e.t))) >= MIN_GEM_SEC]
    gate = AudioGate(_stem_file(sd, nj, an, part), sd / "audio" / "mix.wav")
    ev = _gate(ev, gate, report)
    q = quantise(ev, tm, an.get("sections", {}).get("sections") if an.get("sections") else None, report=report)
    q = [e for e in q if tm.tick_to_sec(e.tick) >= 2.5]
    report["quantised_events"] = len(q)
    report["triplet_bars"] = len({tm.bar_of(e.tick) for e in q if e.grid == "t"})
    poly = (nj.get("polyphony_hint") == "poly") or (no_notes and part != "bass")
    music_end_tick = tm.sec_to_tick(music_end) if music_end < 1e8 else None
    for e in q:
        # held = transcribed duration, cut where the stem envelope has decayed SUSTAIN_DROP_DB
        # below the attack (a decaying note or a reverb tail before a rest is not "held")
        held = e.held
        if gate.ok and held > 0:
            held = min(held, gate.hold_end(e.t, e.t + held) - e.t)
        e.extra = dict(e.extra, held_ticks=max(0, tm.sec_to_tick(e.t + held) - e.tick))
    q = _thin(q, part, tm, sections, report)
    q = _orchestrate(q, tm, part, an, sd, gate, sections, bg, music_end, report)
    if not q:
        return empty
    _classify(q, part, an.get("chords"), tm, poly)
    # motifs
    sec_of_bar = {tm.bar_of(e.tick): sections.at(e.tick).get("group") for e in q}

    def mp(e):
        return e.extra["mp"]

    def set_mp(e, p):
        e.extra = dict(e.extra, mp=int(p))

    forced = MO.section_pairs(tm, sections.items)
    motifs = MO.find_motifs(q, tm, mp, sec_of_bar, PARAMS["motif_threshold"], forced=forced,
                            forced_threshold=PARAMS["section_threshold"])
    q = MO.stamp_events(q, motifs, tm, mp, set_mp)
    # slots filled from another instance must not land where this part's stem is silent
    if gate.ok:
        filled = [e for e in q if e.kind == "motif" and not e.extra.get("orch")]
        if filled:
            rel = gate.stem_rel([tm.tick_to_sec(e.tick) for e in filled])
            thr = gate.TR.silence_threshold(gate.ref) - gate.ref
            bad = {id(e) for e, r in zip(filled, rel) if r < thr}
            if bad:
                q = [e for e in q if id(e) not in bad]
                report["silence"]["motif_fill_silent"] = len(bad)
    bars_with = len({tm.bar_of(e.tick) for e in q})
    report["motifs"] = MO.motif_stats(motifs, bars_with)
    # lanes
    pitches = np.array([e.extra["mp"] for e in q]) if q else np.zeros(1)

    def register_of(p):
        return float((pitches < p).mean() + 0.5 * (pitches == p).mean())

    def section_info(tick):
        if tick == "starts":
            return sections.starts()
        s = sections.at(tick)
        w = SECTION_WIDTH.get(s["label"], 4)
        if part == "keys":
            w = 5
        return {"width": w, "label": s["label"]}

    def group_of(tick):
        s = sections.at(tick)
        return s.get("group") if s.get("group") is not None else s["label"]

    lanes = L.assign_stable(q, tm, part, section_info, register_of, group_of, report)
    report["pitch_lane_stability"] = L.pitch_lane_stability(q, lanes)
    lanes = L.add_accents(q, lanes, part, tm, sections.starts(), PARAMS["accent_share"])
    if part != "bass":
        lanes = L.strum_patterns(q, lanes, tm)
    lanes = L.break_long_runs(q, lanes, PARAMS["max_run"] if part != "bass" else 8,
                              PARAMS["pedal_max"][part], tm, 3 if part == "bass" else 2)
    gems = [[e.tick, 0, l, ""] for e, l in zip(q, lanes)]
    # transposed motif instances keep their own lanes: the pitch map already gives them the
    # right shape, and moving the canonical shape would put one pitch on two lanes
    gems = MO.stamp_lanes(gems, q, motifs, tm, transposed=False)
    caps = _sustain_caps(gems, q, tm, music_end_tick)
    gems = _sustains(gems, q, tm, part, caps)
    gems = MO.stamp_lanes(gems, q, motifs, tm, copy_dur=True, transposed=False, dur_caps=caps)
    gems = _finalise(gems, tm)
    if part == "guitar" and not routing.get("fallback") and q and not q[-1].extra.get("orch"):
        tick = unsupported_ending(gems, tm, music_end, gate, nj.get("onsets", []))
        if tick is not None:
            gems.pop()
            q = [event for event in q if event.tick != tick]
            report["unsupported_final_tap"] = tick
    gems = _avoid_hopo_runs(gems)
    trills, trems = _trills_tremolos(gems, tm)
    solos = _solos(gems, part, sections, tm)
    from rb3f.chart.five_orch import segments

    report["sources"] = segments(gems, q, tm, f"stem:{routing.get('stem') or nj.get('stem') or part}")
    report.update(_report(gems, q, tm, sections, part))
    viol = check_rules(gems, "X", part)
    report["violations"] = viol[:20]
    return {"X": gems, "solos": solos, "trills": trills, "tremolos": trems, "report": report}


def _report(gems, events, tm, sections: Sections, part):
    out = {}
    n = len(gems)
    out["gems"] = n
    if not n:
        return out
    t0, t1 = tm.tick_to_sec(gems[0][0]), tm.tick_to_sec(gems[-1][0] + gems[-1][1])
    out["nps"] = round(n / max(1e-3, t1 - t0), 3)
    out["chord_ratio"] = round(sum(len(g[2]) > 1 for g in gems) / n, 3)
    out["chord3_ratio"] = round(sum(len(g[2]) > 2 for g in gems) / n, 3)
    out["sustain_ratio"] = round(sum(g[1] > 0 for g in gems) / n, 3)
    by_t = {e.tick: e for e in events}
    out["onset_matched_share"] = round(sum(1 for g in gems if by_t.get(g[0]) is not None
                                           and by_t[g[0]].onset > 0) / n, 3)
    out["motif_filled_gems"] = sum(1 for g in gems if by_t.get(g[0]) is not None and by_t[g[0]].kind == "motif")
    hist = Counter(c for g in gems for c in g[2])
    tot = sum(hist.values())
    out["lane_hist"] = {c: round(hist[c] / tot, 3) for c in LANES}
    runs, cur = [], 1
    for a, b in zip(gems, gems[1:]):
        if a[2] == b[2] and b[0] - a[0] <= 2 * TPQ:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    out["longest_identical_run"] = max(runs)
    secs = []
    ticks = np.array([g[0] for g in gems])
    for s in sections.items:
        a, b = np.searchsorted(ticks, s["t0"]), np.searchsorted(ticks, s["t1"])
        sel = gems[a:b]
        dur = max(1e-3, tm.tick_to_sec(s["t1"]) - tm.tick_to_sec(s["t0"]))
        used = {c for g in sel for c in g[2]}
        secs.append({"label": s["label"], "t0_sec": round(tm.tick_to_sec(s["t0"]), 2), "gems": len(sel),
                     "nps": round(len(sel) / dur, 2), "chords": round(sum(len(g[2]) > 1 for g in sel) / len(sel), 2)
                     if sel else 0.0, "lanes_used": len(used)})
    out["sections"] = secs
    return out
