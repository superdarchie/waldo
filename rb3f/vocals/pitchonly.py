"""Pitch-only route: confident sung lead vocal that no recognised or supplied word covers
(an unsupported language, vocables, choir / gang lines promoted from the backing stem) is charted
from the F0 contour alone, with a neutral placeholder syllable.

* passages = confident sung frames (rb3f.vocals.coverage) farther than COVER_PAD from every word;
* inside a passage, one placeholder *word* per articulated syllable: voiced runs split at energy
  dips (a re-articulated consonant) - pitch changes inside a run stay one syllable and become `+`
  melisma notes in rb3f.vocals.notes, as a charter would write a held "Ah + +";
* units with little confident (stable, loud) singing are skipped - no tube over noise;
* very long runs with many pitch steps are split at the steps (<= MAX_NOTES_PER_SYL per syllable).

Placeholder: `ah` (RB convention for wordless singing is a vocable: in the corpus "Oh" appears in
91 / 184 Harmonix charts, "Na" 78, "Ah" 36, "Ooh" 33; "ah" is used because it reads as a vocable,
not a lyric word). Words carry `route: "pitch"` and `placeholder: True`; tochart capitalises the
first one of each phrase.
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import HOP, log
from rb3f.vocals.coverage import MIN_PASSAGE, _interval_mask, runs

PLACEHOLDER = "ah"
COVER_PAD = 0.25        # s around a word that counts as covered
MERGE = 0.6             # s: uncovered confident runs closer than this are one passage
MIN_UNIT = 0.1          # s, shortest placeholder syllable
UNVOICED_SPLIT = 3      # frames (30 ms) of unvoicing that end a syllable
DIP_DB = 4.0            # energy dip that marks a re-articulation


def uncovered_passages(conf: np.ndarray, words: list[dict], pad: float = COVER_PAD) -> list[tuple[float, float]]:
    cov = _interval_mask(len(conf), [(w["t0"], w["t1"]) for w in words if w.get("t0") is not None], pad)
    unc = conf & ~cov
    gap = int(round(MERGE / HOP))
    out: list[list[int]] = []
    for a, b in runs(unc):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = b
            out[-1][2] += b - a
        else:
            out.append([a, b, b - a])
    return [(a * HOP, b * HOP) for a, b, n in out if n * HOP >= MIN_PASSAGE]


def syllable_units(trk: dict, t0: float, t1: float) -> list[tuple[float, float]]:
    """Articulated syllables in [t0, t1): voiced runs split at energy dips."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    a, b = max(0, int(t0 / HOP)), min(len(trk["f0"]), int(np.ceil(t1 / HOP)))
    if b - a < 5:
        return []
    v = trk["f0"][a:b] > 0
    # bridge unvoiced blips shorter than UNVOICED_SPLIT frames
    for i, j in runs(~v):
        if 0 < i and j < len(v) and j - i < UNVOICED_SPLIT:
            v[i:j] = True
    db = uniform_filter1d(trk["db"][a:b], 3)
    n = len(db)
    c = maximum_filter1d(db, 13, mode="nearest")
    pad = np.concatenate([np.full(6, c[0]), c, np.full(6, c[-1])])
    depth = np.minimum(pad[:n], pad[12:12 + n]) - db
    out = []
    for i, j in runs(v):
        cuts = [i]
        for k in range(i + 3, j - 3):
            if depth[k] >= DIP_DB and depth[k] >= depth[k - 1] and depth[k] >= depth[k + 1] and k - cuts[-1] >= 8:
                cuts.append(k)
        cuts.append(j)
        for x, y in zip(cuts, cuts[1:]):
            if (y - x) * HOP >= MIN_UNIT:
                out.append(((a + x) * HOP, (a + y) * HOP))
    return out


def _split_long(trk: dict, u: tuple[float, float], max_notes: int) -> list[tuple[float, float]]:
    """A run with more stable pitch regions than one syllable may carry -> split at pitch steps."""
    from rb3f.vocals.notes import MIN_MELISMA, _smooth_voiced, stable_regions

    a, b = int(u[0] / HOP), int(u[1] / HOP)
    raw = trk["midi"][a:b]
    regs = [r for r in stable_regions(raw, _smooth_voiced(raw, 15), a * HOP) if r["t1"] - r["t0"] >= MIN_MELISMA]
    if len(regs) <= max_notes:
        return [u]
    out, start = [], u[0]
    for k in range(max_notes, len(regs), max_notes):
        cut = (regs[k - 1]["t1"] + regs[k]["t0"]) / 2
        out.append((start, cut))
        start = cut
    out.append((start, u[1]))
    return [x for x in out if x[1] - x[0] >= MIN_UNIT]


def fill(words: list[dict], trk: dict, conf: np.ndarray, placeholder: str = PLACEHOLDER) -> tuple[list[dict], dict]:
    """Placeholder words for the uncovered confident singing. Returns (new words, stats)."""
    from rb3f.vocals.notes import MAX_NOTES_PER_SYL

    ws = sorted((w for w in words if w.get("t0") is not None), key=lambda w: w["t0"])
    starts = np.array([w["t0"] for w in ws]) if ws else np.zeros(0)
    new, n_pass, pass_s = [], 0, 0.0
    for p0, p1 in uncovered_passages(conf, ws):
        k = int(np.searchsorted(starts, p0))
        lo = max(p0 - 0.15, (ws[k - 1]["t1"] + 0.05) if k > 0 else 0.0)
        hi = min(p1 + 0.15, (ws[k]["t0"] - 0.05) if k < len(ws) else p1 + 0.15)
        if hi - lo < MIN_UNIT:
            continue
        units = []
        for u in syllable_units(trk, lo, hi):
            a, b = int(u[0] / HOP), int(np.ceil(u[1] / HOP))
            c = conf[a:b]
            if c.sum() * HOP >= 0.15 or (len(c) and c.mean() >= 0.5):
                units.extend(_split_long(trk, u, MAX_NOTES_PER_SYL))
        if not units:
            continue
        n_pass += 1
        pass_s += p1 - p0
        for u0, u1 in units:
            new.append({"text": placeholder, "t0": u0, "t1": u1, "conf": None, "sent_start": False, "seg": -1 - n_pass,
                        "line": None, "stanza": False, "spoken_hint": False, "route": "pitch", "placeholder": True,
                        "no_ctc": True, "lang": None, "voiced_frac": 1.0})
    if new:
        log(f"pitch-only: {len(new)} placeholder syllables in {n_pass} uncovered sung passages ({pass_s:.1f} s)")
    return new, {"passages": n_pass, "passage_s": round(pass_s, 2), "syllables": len(new)}
