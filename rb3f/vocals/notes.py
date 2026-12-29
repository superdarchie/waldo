"""Pitch per syllable: stable sung pitch, melisma splits, spoken/talky detection, octave fixes.

For every syllable span the F0 contour (FCPE, 10 ms) is smoothed over ~one vibrato cycle and
cut into *stable regions* (pitch stays within +-TOL semitones of the region's running median
for at least MIN_STABLE). Transitions (scoops, falls) between regions are ignored.

* one stable pitch -> one note (pitch = median of the raw contour inside the region);
* several stable regions at different semitones, each >= MIN_MELISMA long -> melisma: the
  first note carries the syllable, the rest become `+` continuation notes;
* a syllable that is voiced but has little stable time (glides, rap, speech) is "unstable";
  words / phrases dominated by unstable syllables become unpitched (talkies);
* octave errors: a note > 8 st from its phrase median that lands within 5 st after a +-12
  shift is shifted.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from rb3f.vocals.common import HOP

TOL = 0.75              # semitones around a stable region's running median
MIN_STABLE = 0.07       # s
MIN_MELISMA = 0.11      # s, minimum length of each note of a melisma
MAX_NOTES_PER_SYL = 6


def _smooth_voiced(midi: np.ndarray, win: int) -> np.ndarray:
    v = ~np.isnan(midi)
    if v.sum() == 0:
        return midi
    x = np.where(v, midi, 0.0)
    num = uniform_filter1d(x, win, mode="nearest")
    den = uniform_filter1d(v.astype(float), win, mode="nearest")
    out = np.where(den > 0.2, num / np.maximum(den, 1e-6), np.nan)
    return np.where(v, out, np.nan)


def stable_regions(raw: np.ndarray, sm: np.ndarray, t0: float) -> list[dict]:
    """Stable pitch regions of one syllable's frames. Returns [{t0, t1, pitch (float)}]."""
    regs: list[list[int]] = []
    cur: list[int] = []
    for i, v in enumerate(sm):
        if np.isnan(v):
            if cur:
                regs.append(cur)
            cur = []
            continue
        if cur and abs(v - float(np.median(sm[cur]))) > TOL:
            regs.append(cur)
            cur = [i]
        else:
            cur.append(i)
    if cur:
        regs.append(cur)
    out = []
    for r in regs:
        if len(r) * HOP < MIN_STABLE:
            continue
        vals = raw[r]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        out.append({"i0": r[0], "i1": r[-1] + 1, "t0": t0 + r[0] * HOP, "t1": t0 + (r[-1] + 1) * HOP,
                    "pitch": float(np.median(vals))})
    # merge neighbours that round to the same semitone (vibrato / small wobble splits)
    merged: list[dict] = []
    for r in out:
        if merged and abs(r["pitch"] - merged[-1]["pitch"]) < 0.6:
            m = merged[-1]
            la, lb = m["t1"] - m["t0"], r["t1"] - r["t0"]
            m["pitch"] = (m["pitch"] * la + r["pitch"] * lb) / (la + lb)
            m["t1"], m["i1"] = r["t1"], r["i1"]
        else:
            merged.append(dict(r))
    return merged


def analyse_syllable(syl: dict, trk: dict) -> None:
    """Fill pitch / voiced / stability / notes of one syllable in place."""
    t0, t1 = syl["t0"], syl["t1"]
    a, b = int(round(t0 / HOP)), max(int(round(t0 / HOP)) + 1, int(round(t1 / HOP)))
    raw = trk["midi"][a:b]
    n = len(raw)
    voiced = ~np.isnan(raw)
    vf = float(voiced.mean()) if n else 0.0
    syl["voiced_frac"] = vf
    syl["voiced"] = bool(vf >= 0.25 and voiced.sum() * HOP >= 0.04)
    if not voiced.any():
        syl.update(pitch=None, stable_frac=0.0, notes=[])
        return
    sm = _smooth_voiced(raw, 15)                    # 150 ms: averages out vibrato
    regs = stable_regions(raw, sm, a * HOP)
    st_time = sum(r["t1"] - r["t0"] for r in regs)
    syl["stable_frac"] = float(st_time / max(HOP, voiced.sum() * HOP))
    if not regs:
        # no stable part: median of the voiced frames as a weak estimate
        syl["pitch"] = float(np.nanmedian(raw))
        syl["notes"] = []
        syl["pitch_spread"] = float(np.nanstd(raw))
        return
    syl["pitch_spread"] = float(np.nanstd(raw))
    # melisma: keep regions long enough to be sung notes
    long_regs = [r for r in regs if r["t1"] - r["t0"] >= MIN_MELISMA]
    if len(long_regs) >= 2:
        # collapse consecutive long regions at the same semitone
        notes: list[dict] = []
        for r in long_regs:
            if notes and round(notes[-1]["pitch"]) == round(r["pitch"]):
                notes[-1]["t1"] = r["t1"]
            else:
                notes.append({"t0": r["t0"], "t1": r["t1"], "pitch": r["pitch"]})
        notes = notes[:MAX_NOTES_PER_SYL]
    else:
        main = max(regs, key=lambda r: r["t1"] - r["t0"])
        notes = [{"t0": t0, "t1": t1, "pitch": main["pitch"]}]
    if len(notes) > 1:
        # note boundaries at the middle of the transitions; first starts at the syllable start
        notes[0]["t0"] = t0
        for x, y in zip(notes, notes[1:]):
            mid = (x["t1"] + y["t0"]) / 2
            x["t1"], y["t0"] = mid, mid
        notes[-1]["t1"] = t1
    syl["notes"] = [{"t0": round(nn["t0"], 3), "t1": round(nn["t1"], 3), "pitch": round(nn["pitch"], 2)}
                    for nn in notes]
    syl["pitch"] = round(float(notes[0]["pitch"] if len(notes) > 1 else notes[0]["pitch"]), 2)


def word_unpitched_score(w: dict) -> float | None:
    """0 = clearly sung, 1 = clearly spoken; None = too short to judge."""
    sy = [s for s in w["syllables"] if s["t1"] - s["t0"] >= 0.09]
    if not sy:
        return None
    vals = []
    for s in sy:
        if not s.get("voiced"):
            vals.append(0.8)
            continue
        stab = s.get("stable_frac", 0.0)
        spread = s.get("pitch_spread", 0.0)
        v = 1.0 - min(1.0, stab / 0.6)
        if spread > 1.6:
            v = max(v, min(1.0, (spread - 1.6) / 2.0 + 0.4))
        vals.append(v)
    return float(np.mean(vals))


FLAT_STEP = 0.15        # st per 10 ms: contour counts as "held" below this
FLAT_SPOKEN = 0.42      # held share below which a phrase is speech regardless of rate
FLAT_MID = 0.56         # centre of the held-share term of the speech score
RATE_MID = 4.3          # syllables per second, centre of the rate term


def phrase_speech_features(ph: dict, trk: dict) -> tuple[float, float]:
    """(held share of the voiced contour, syllables per second) of one phrase. Measured on the
    reference charts: rap/talky phrases ~0.43 held / 5.3 syl/s, sung phrases ~0.6 / 2.4-2.8."""
    sm = trk["midi_s"]
    k0, k1 = int(ph["t0"] / HOP), int(ph["t1"] / HOP) + 1
    seg = sm[k0:k1]
    d = np.abs(np.diff(seg))
    d = d[~np.isnan(d)]
    flat = float(np.mean(d < FLAT_STEP)) if len(d) >= 20 else 1.0
    n_syl = sum(len(w["syllables"]) for w in ph["words"])
    rate = n_syl / max(0.5, ph["t1"] - ph["t0"])
    return flat, rate


def decide_spoken(phrases: list[dict], trk: dict) -> None:
    """Phrase-level talky decision (never mix pitched and unpitched inside a word; avoid mixing
    inside a phrase). Sets phrase["spoken"] and each word's "unpitched"."""
    for ph in phrases:
        flat, rate = phrase_speech_features(ph, trk)
        scores = [word_unpitched_score(w) for w in ph["words"]]
        judged = [s for s in scores if s is not None]
        unst = float(np.mean(judged)) if judged else 0.0
        hinted = any(w.get("spoken_hint") for w in ph["words"])
        voiced = np.mean([s.get("voiced", False) for w in ph["words"] for s in w["syllables"]]) if ph["words"] else 1
        # linear speech score: low held share and fast delivery both point to rap / speech
        score = (FLAT_MID - flat) / 0.06 + (rate - RATE_MID) / 0.6
        spoken = (hinted or score > 1.0 or flat < FLAT_SPOKEN or (unst > 0.75 and flat < 0.5)
                  or voiced < 0.3)
        ph["spoken"] = bool(spoken)
        ph["speech_features"] = {"held": round(flat, 3), "syl_per_s": round(rate, 2), "unstable": round(unst, 3),
                                 "score": round(score, 2)}
        for w in ph["words"]:
            w["unpitched"] = bool(spoken)


def fix_octaves(phrases: list[dict]) -> int:
    """Shift single notes that sit an octave away from their phrase context."""
    fixed = 0
    for ph in phrases:
        if ph.get("spoken"):
            continue
        ps = [nn["pitch"] for w in ph["words"] for s in w["syllables"] for nn in s.get("notes", [])]
        if len(ps) < 3:
            continue
        med = float(np.median(ps))
        for w in ph["words"]:
            for s in w["syllables"]:
                for nn in s.get("notes", []):
                    d = nn["pitch"] - med
                    if abs(d) > 8:
                        alt = nn["pitch"] - 12 * np.sign(d)
                        if abs(alt - med) <= 5:
                            nn["pitch"] = round(float(alt), 2)
                            fixed += 1
                if s.get("notes"):
                    s["pitch"] = s["notes"][0]["pitch"]
    return fixed
