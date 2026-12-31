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
SPOKEN_MIN_RATE = 3.5   # a phrase slower than this is never judged spoken (unless lyrics.txt marks it);
                        # sung phrases run 2.4-2.8 syl/s, rap / talky ~5.3 (reference charts)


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


def decide_spoken(phrases: list[dict], trk: dict, policy: str = "auto") -> None:
    """Phrase-level talky decision (never mix pitched and unpitched inside a word; avoid mixing
    inside a phrase). Sets phrase["spoken"] and each word's "unpitched"."""
    for ph in phrases:
        if ph["words"] and all(w.get("placeholder") for w in ph["words"]):
            # pitch-only route: built from stable pitch regions only, sung by construction
            ph["spoken"] = False
            ph["speech_features"] = {"route": "pitch"}
            for w in ph["words"]:
                w["unpitched"] = False
            continue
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
        if spoken and not hinted and rate < SPOKEN_MIN_RATE and unst < 0.6:
            # (a phrase whose pitch never settles - unstable >= 0.6 - stays a talky however slow:
            # You're Welcome's slow spoken lines)
            # slow, held singing with heavy vibrato / scoops reads as "unheld"; speech and rap are
            # fast (reference talky phrases ~5.3 syl/s) - below SPOKEN_MIN_RATE it stays sung
            spoken = False
        # Fast sung syllables can trigger the rate term alone. Require positive
        # evidence of stable singing to overrule it. Keep explicit speech tags.
        if not hinted and (policy == "off" or
                           (policy == "conservative" and judged and unst < 0.3 and voiced >= 0.7)):
            spoken = False
        ph["spoken"] = bool(spoken)
        ph["speech_features"] = {"held": round(flat, 3), "syl_per_s": round(rate, 2), "unstable": round(unst, 3),
                                 "score": round(score, 2)}
        for w in ph["words"]:
            w["unpitched"] = bool(spoken)


TAIL_PAD = 0.02          # s kept after the last voiced frame
MIN_SYL = 0.06


def _voiced_idx(trk: dict, t0: float, t1: float) -> np.ndarray:
    a, b = int(round(t0 / HOP)), max(int(round(t0 / HOP)) + 1, int(round(t1 / HOP)))
    return np.where(trk["f0"][a:b] > 0)[0] + a


def _vfrac(trk: dict, t0: float, t1: float) -> float:
    n = max(1, int(round((t1 - t0) / HOP)))
    return len(_voiced_idx(trk, t0, t1)) / n


SILENT_REL = -40.0       # dB below the stem's p95 level: nothing audible
LEAD_SILENCE = 0.1       # s of silence at a syllable start that is cut off
INNER_SILENCE = 0.25     # s of silence inside a syllable that ends it (singer stopped)


def _silence_cut(trk: dict, t0: float, t1: float) -> tuple[float, float] | None:
    """New (t0, t1) for a syllable that starts in silence or has a long silence inside it, None if
    nothing changes. The tube must cover sound: leading silence is cut (an unvoiced but audible
    consonant is kept), and at an inner silence >= INNER_SILENCE the syllable keeps the side with
    more voiced time."""
    if "db" not in trk or "ref_db" not in trk:
        return None
    a, b = int(round(t0 / HOP)), max(int(round(t0 / HOP)) + 1, int(round(t1 / HOP)))
    db = trk["db"][a:b]
    if len(db) < 3:
        return None
    sil = (db < trk["ref_db"] + SILENT_REL) & ~(trk["f0"][a:b] > 0)
    n0, n1 = 0, len(sil)
    k = 0
    while k < len(sil) and sil[k]:
        k += 1
    if k * HOP >= LEAD_SILENCE and k < len(sil):
        n0 = k
    # inner silences
    from rb3f.vocals.coverage import runs

    inner = [(i, j) for i, j in runs(sil[n0:]) if (j - i) * HOP >= INNER_SILENCE and i > 0]
    if inner:
        i, j = inner[0]
        voiced = trk["f0"][a + n0:a + n1] > 0
        before, after = int(voiced[:i].sum()), int(voiced[j:].sum())
        if before >= after:
            n1 = n0 + i
        else:
            n0 = n0 + j
            rest = [(p, q) for p, q in runs(sil[n0:]) if (q - p) * HOP >= INNER_SILENCE and p > 0]
            if rest:
                n1 = n0 + rest[0][0]
    if n0 == 0 and n1 == len(sil):
        return None
    if (n1 - n0) * HOP < MIN_SYL:
        return None
    return (a + n0) * HOP, (a + n1) * HOP


TAIL_DROP_DB = 15.0      # a phrase-final vowel ends where its level falls this far below the syllable's median


def _tail_by_energy(w: dict, trk: dict, st: dict) -> None:
    """The last syllable of a phrase ends where its level drops TAIL_DROP_DB below the syllable's
    median (reverb and bleed keep the stem 'voiced' long after the singer stopped, which hid
    breaths and drew tubes into them)."""
    if "db" not in trk or not w.get("syllables"):
        return
    s = w["syllables"][-1]
    a, b = int(round(s["t0"] / HOP)), int(round(s["t1"] / HOP))
    db = trk["db"][a:b]
    if len(db) < 8:
        return
    med = float(np.median(db))
    loud = np.where(db >= med - TAIL_DROP_DB)[0]
    if not len(loud):
        return
    end = max(s["t0"] + MIN_SYL, min(s["t1"], (a + loud[-1] + 1) * HOP + TAIL_PAD))
    if end < s["t1"] - 0.03:
        st["trimmed_s"] += s["t1"] - end
        s["t1"] = end
        ns = [x for x in s.get("notes", []) if x["t0"] < end - 0.03]
        if ns:
            ns[-1]["t1"] = end
        s["notes"] = ns
        w["t1"] = end


def trim_to_voicing(phrases: list[dict], trk: dict) -> dict:
    """No tube without a voice (pitched phrases only; talkies keep their consonants):
    * every syllable / melisma note ends at its last voiced frame (+20 ms);
    * melisma continuation notes that are mostly unvoiced are removed;
    * a mostly unvoiced syllable is merged into its neighbour in the same word (lyric kept);
    * a single-syllable word that is mostly unvoiced is dropped;
    * phrase spans shrink to their words; empty phrases disappear."""
    st = {"trimmed_s": 0.0, "silence_cut_s": 0.0, "notes_removed": 0, "syllables_merged": 0, "words_dropped": 0,
          "phrases_dropped": 0}
    keep_ph = []
    for ph in phrases:
        if ph.get("spoken"):
            keep_ph.append(ph)
            continue
        new_words = []
        for w in ph["words"]:
            sy = w["syllables"]
            i = 0
            while len(sy) > 1 and i < len(sy):
                s = sy[i]
                if _vfrac(trk, s["t0"], s["t1"]) < 0.25:
                    if i > 0:
                        p = sy[i - 1]
                        p["text"], p["join"], p["t1"] = p["text"] + s["text"], s["join"], s["t1"]
                        p["notes"] = [dict(x) for x in p.get("notes", [])][:1]
                        del sy[i]
                    else:
                        q = sy[1]
                        q["text"], q["t0"] = s["text"] + q["text"], s["t0"]
                        q["notes"] = [dict(x) for x in q.get("notes", [])][:1]
                        del sy[0]
                    st["syllables_merged"] += 1
                    i = max(0, i - 1)
                    continue
                i += 1
            if len(sy) == 1 and _vfrac(trk, sy[0]["t0"], sy[0]["t1"]) < 0.2:
                st["words_dropped"] += 1
                continue
            for s in sy:
                cut = _silence_cut(trk, s["t0"], s["t1"])
                if cut is not None:
                    st["silence_cut_s"] = st.get("silence_cut_s", 0.0) + (s["t1"] - s["t0"]) - (cut[1] - cut[0])
                    s["t0"], s["t1"] = cut
                v = _voiced_idx(trk, s["t0"], s["t1"])
                if VOWEL_ONSET and len(v) and _starts_unvoiced(s.get("text", "")):
                    # RBN: the tube starts at the vowel, not the leading consonant. The aligner
                    # starts a syllable at its first consonant; an unvoiced one (s, t, k, f, sh,
                    # ch, h...) has no pitch, so the voice's first pitched frame is the vowel
                    t_v = v[0] * HOP
                    if 0.0 < t_v - s["t0"] <= VOWEL_MAX and s["t1"] - t_v >= MIN_SYL:
                        st["vowel_shift_s"] = st.get("vowel_shift_s", 0.0) + (t_v - s["t0"])
                        st["vowel_shifted"] = st.get("vowel_shifted", 0) + 1
                        s["t0"] = t_v
                if len(v):
                    end = max(s["t0"] + MIN_SYL, min(s["t1"], (v[-1] + 1) * HOP + TAIL_PAD))
                    st["trimmed_s"] += max(0.0, s["t1"] - end)
                    s["t1"] = end
                nn = [dict(x) for x in s.get("notes", []) if x["t0"] < s["t1"] - 0.03 and x["t1"] > s["t0"] + 0.03]
                for x in nn:
                    x["t0"] = max(x["t0"], s["t0"])
                out = []
                for k, x in enumerate(nn):
                    x["t1"] = min(x["t1"], s["t1"])
                    if k > 0 and _vfrac(trk, x["t0"], x["t1"]) < 0.4:
                        st["notes_removed"] += 1
                        continue
                    vv = _voiced_idx(trk, x["t0"], x["t1"])
                    if len(vv) and k < len(nn) - 1:
                        x["t1"] = max(x["t0"] + 0.05, min(x["t1"], (vv[-1] + 1) * HOP + TAIL_PAD))
                    out.append(x)
                if out:
                    out[0]["t0"] = s["t0"]
                    out[-1]["t1"] = s["t1"]
                    s["notes"] = out
                    s["pitch"] = out[0]["pitch"]
            w["t0"], w["t1"] = sy[0]["t0"], sy[-1]["t1"]
            new_words.append(w)
        ph["words"] = new_words
        if new_words:
            _tail_by_energy(new_words[-1], trk, st)
            ph["t0"], ph["t1"] = new_words[0]["t0"], new_words[-1]["t1"]
            keep_ph.append(ph)
        else:
            st["phrases_dropped"] += 1
    phrases[:] = keep_ph
    st["trimmed_s"] = round(st["trimmed_s"], 2)
    st["silence_cut_s"] = round(st.get("silence_cut_s", 0.0), 2)
    if "vowel_shift_s" in st:
        st["vowel_shift_s"] = round(st["vowel_shift_s"], 2)
    return st


VOWEL_ONSET = True
VOWEL_MAX = 0.15         # s: the longest leading unvoiced consonant moved off a tube


def _starts_unvoiced(text: str) -> bool:
    """Does the syllable's spelling start with a (possibly) unvoiced consonant? Vowels and voiced
    consonants are pitched from their first frame, so for them the shift finds nothing to move."""
    c = next((ch for ch in (text or "").lower() if ch.isalpha()), "")
    return bool(c) and c not in "aeiouy"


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
