"""Coverage of the lead vocal by the chart, both ways (numbers and times only, never text).

* **confident sung lead**: 10 ms frames of the lead analysis signal that are voiced, loud (within
  `LOUD_DB` of the stem's p95 level) and inside a stable pitch region at least `MIN_HOLD` long;
  runs of such frames closer than `MERGE` are one passage, passages with less than `MIN_PASSAGE`
  of confident frames are ignored (isolated blips, breaths, bleed).
* **uncovered**: confident frames outside every lead phrase (+-`PHRASE_TOL`) - singing the
  player is not asked to sing.
* **over silence**: charted note time where the stem is silent (`SILENT_DB` below its p95 level)
  for at least `MIN_SILENT` - a tube with nothing to sing.

`analyse(trk)` -> spans used by the pipeline (pitch-only route) and stored in
vocals.json["coverage"] so `rb3f validate` can check the *chart* against the audio without
re-running the pitch tracker (`chart_coverage`).
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import HOP

LOUD_DB = -26.0
SILENT_DB = -40.0
MIN_HOLD = 0.12
MERGE = 0.3
MIN_PASSAGE = 0.4
PHRASE_TOL = 0.15
MIN_SILENT = 0.15

# validator thresholds (picked from the audit of 13 songs, docs/VOCALS_NOTES.md §9)
WARN_UNCOVERED_S = 6.0          # total confident sung seconds outside every phrase
WARN_UNCOVERED_SPAN_S = 3.0     # ... or one passage with this much uncovered singing
WARN_SILENT_NOTE_S = 1.0        # total charted note time over stem silence
WARN_SILENT_ONE_S = 0.5         # ... or one note with this much silence under it


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(i0, i1)) runs of True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def stable_mask(trk: dict, min_hold: float = MIN_HOLD) -> np.ndarray:
    """Frames inside a stable pitch region (+-0.75 st around its running median) >= min_hold."""
    from rb3f.vocals.notes import _smooth_voiced, stable_regions

    midi = trk["midi"]
    out = np.zeros(len(midi), bool)
    for a, b in runs(~np.isnan(midi)):
        if (b - a) * HOP < min_hold:
            continue
        raw = midi[a:b]
        for r in stable_regions(raw, _smooth_voiced(raw, 15), a * HOP):
            if r["t1"] - r["t0"] >= min_hold:
                out[a + r["i0"]:a + r["i1"]] = True
    return out


def confident_mask(trk: dict) -> np.ndarray:
    """Confident sung frames (see module doc), isolated blips removed."""
    loud = trk["db"][:len(trk["midi"])] >= trk["ref_db"] + LOUD_DB
    conf = stable_mask(trk) & loud & (trk["f0"][:len(trk["midi"])] > 0)
    gap = int(round(MERGE / HOP))
    out = np.zeros_like(conf)
    rs = runs(conf)
    i = 0
    while i < len(rs):
        j = i
        while j + 1 < len(rs) and rs[j + 1][0] - rs[j][1] <= gap:
            j += 1
        a, b = rs[i][0], rs[j][1]
        if conf[a:b].sum() * HOP >= MIN_PASSAGE:
            out[a:b] = conf[a:b]
        i = j + 1
    return out


def silent_frames(trk: dict) -> np.ndarray:
    return trk["db"] < trk["ref_db"] + SILENT_DB


def passages(conf: np.ndarray, merge: float = MERGE) -> list[list[float]]:
    """Confident frames -> passages [t0, t1, confident seconds] (runs merged across `merge`)."""
    gap = int(round(merge / HOP))
    out: list[list[float]] = []
    for a, b in runs(conf):
        if out and a * HOP - out[-1][1] <= gap * HOP:
            out[-1][1] = b * HOP
            out[-1][2] += (b - a) * HOP
        else:
            out.append([a * HOP, b * HOP, (b - a) * HOP])
    return [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in out]


def _interval_mask(n: int, spans, tol: float = 0.0) -> np.ndarray:
    m = np.zeros(n, bool)
    for s in spans:
        a, b = int(max(0.0, s[0] - tol) / HOP), int(np.ceil((s[1] + tol) / HOP))
        m[max(0, a):min(n, b)] = True
    return m


def silence_under(spans_notes, silent: np.ndarray, min_silent: float = MIN_SILENT) -> tuple[float, float, list]:
    """(total s, worst single note s, [[t0, t1, s]]) of note time over stem silence runs >= min_silent."""
    k = int(round(min_silent / HOP))
    sil = np.zeros_like(silent)
    for a, b in runs(silent):
        if b - a >= k:
            sil[a:b] = True
    tot, worst, bad = 0.0, 0.0, []
    for t0, t1 in spans_notes:
        a, b = int(t0 / HOP), int(np.ceil(t1 / HOP))
        s = float(sil[max(0, a):max(0, min(len(sil), b))].sum() * HOP)
        if s > 0:
            tot += s
            worst = max(worst, s)
            bad.append([round(t0, 2), round(t1, 2), round(s, 2)])
    return round(tot, 2), round(worst, 2), bad


def note_spans_from_vocals(phrases: list[dict]) -> list[tuple[float, float]]:
    """Note spans (s) of vocals.json lead phrases: melisma notes, else syllables."""
    out = []
    for ph in phrases:
        for w in ph.get("words", []):
            for s in w.get("syllables", []):
                ns = s.get("notes") if not ph.get("spoken") else None
                if ns:
                    out.extend((float(n["t0"]), float(n["t1"])) for n in ns)
                elif s.get("t0") is not None:
                    out.append((float(s["t0"]), float(s["t1"])))
    return out


def analyse(trk: dict, phrases: list[dict] | None = None, conf: np.ndarray | None = None,
            sil: np.ndarray | None = None) -> dict:
    """Coverage block for vocals.json: confident runs, silent runs, and the two figures for the
    given lead phrases (vocals.json form, seconds). `conf` / `sil` override the masks (duets: both
    singers' solo singing is lead singing; silence = both stems silent)."""
    conf = confident_mask(trk) if conf is None else conf
    sil = silent_frames(trk) if sil is None else sil
    res = {"confident_sung_s": round(float(conf.sum() * HOP), 2),
           "confident_runs": [[round(a * HOP, 2), round(b * HOP, 2)] for a, b in runs(conf)],
           "silent_runs": [[round(a * HOP, 2), round(b * HOP, 2)] for a, b in runs(sil)
                           if (b - a) * HOP >= MIN_SILENT],
           "params": {"loud_db": LOUD_DB, "silent_db": SILENT_DB, "min_hold": MIN_HOLD, "phrase_tol": PHRASE_TOL,
                      "min_silent": MIN_SILENT}}
    if phrases is not None:
        res.update(figures(conf, sil, [(p["t0"], p["t1"]) for p in phrases], note_spans_from_vocals(phrases)))
    return res


def figures(conf: np.ndarray, sil: np.ndarray, phrase_spans, note_spans) -> dict:
    n = len(conf)
    cov = _interval_mask(n, phrase_spans, PHRASE_TOL)
    unc = conf & ~cov
    ps = [p for p in passages(unc, merge=1.0) if p[2] >= 0.5]
    tot, worst, bad = silence_under(note_spans, sil)
    return {"uncovered_sung_s": round(float(unc.sum() * HOP), 2),
            "uncovered_passages": ps,
            "notes_over_silence_s": tot, "worst_note_over_silence_s": worst, "notes_over_silence": bad[:200]}


def _mask_from_runs(n: int, rs) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in rs:
        m[int(round(a / HOP)):int(round(b / HOP))] = True
    return m


def chart_coverage(cov: dict, phrase_spans_s, note_spans_s) -> dict | None:
    """Recompute the two figures for a chart (spans already in seconds) from a stored coverage block."""
    if not cov or "confident_runs" not in cov:
        return None
    ends = [b for _a, b in cov["confident_runs"]] + [b for _a, b in cov.get("silent_runs", [])] + \
        [b for _a, b in note_spans_s] + [1.0]
    n = int(np.ceil(max(ends) / HOP)) + 10
    conf = _mask_from_runs(n, cov["confident_runs"])
    sil = _mask_from_runs(n, cov.get("silent_runs", []))
    return figures(conf, sil, phrase_spans_s, note_spans_s)


def harmony_coverage(cov: dict, harm_note_spans_s) -> dict | None:
    """Backing singing (not doubling the lead) with no HARM2/HARM3 note over it, from the stored runs."""
    if not cov or "backing_runs" not in cov:
        return None
    ends = [b for _a, b in cov["backing_runs"]] + [b for _a, b in harm_note_spans_s] + [1.0]
    n = int(np.ceil(max(ends) / HOP)) + 10
    sung = _mask_from_runs(n, cov["backing_runs"])
    hn = _interval_mask(n, harm_note_spans_s, 0.05)
    return {"backing_sung_s": round(float(sung.sum() * HOP), 1),
            "backing_with_harmony_note_s": round(float((sung & hn).sum() * HOP), 1),
            "backing_without_harmony_note_s": round(float((sung & ~hn).sum() * HOP), 1)}


def check_chart(chart, tm, I, cov: dict | None) -> dict | None:
    """Validator hook (called by rb3f.validate): warnings for sung passages with no phrase and for
    lead notes over stem silence. Positions only."""
    v = chart.parts.get("vocals")
    if v is None or not cov:
        return None
    ph = [(tm.tick_to_sec(s.tick), tm.tick_to_sec(s.tick + s.dur)) for s in v.phrases]
    ns = [(tm.tick_to_sec(n.tick), tm.tick_to_sec(n.tick + n.dur)) for n in v.notes]
    f = chart_coverage(cov, ph, ns)
    if f is None:
        return None
    big = [p for p in f["uncovered_passages"] if p[2] >= WARN_UNCOVERED_SPAN_S]
    if f["uncovered_sung_s"] >= WARN_UNCOVERED_S or big:
        worst = max(f["uncovered_passages"], key=lambda p: p[2]) if f["uncovered_passages"] else None
        I.warn("vocal_uncovered", f"{f['uncovered_sung_s']:.1f} s of confident sung lead vocal outside every phrase "
               f"({len(f['uncovered_passages'])} passages; largest {worst[2]:.1f} s)" if worst else
               f"{f['uncovered_sung_s']:.1f} s of confident sung lead vocal outside every phrase",
               "vocals", None, tm.sec_to_tick(worst[0]) if worst else None)
    if f["notes_over_silence_s"] >= WARN_SILENT_NOTE_S or f["worst_note_over_silence_s"] >= WARN_SILENT_ONE_S:
        for t0, t1, s in sorted(f["notes_over_silence"], key=lambda r: -r[2])[:10]:
            if s >= 0.2:
                I.warn("vocal_over_silence", f"note has {s:.2f} s of vocal-stem silence under it",
                       "vocals", None, tm.sec_to_tick(t0))
        if not any(s >= 0.2 for *_x, s in f["notes_over_silence"]):
            I.warn("vocal_over_silence", f"{f['notes_over_silence_s']:.2f} s of lead notes over vocal-stem silence",
                   "vocals", None)
    out = {k: f[k] for k in ("uncovered_sung_s", "notes_over_silence_s", "worst_note_over_silence_s")}
    hs = [(tm.tick_to_sec(n.tick), tm.tick_to_sec(n.tick + n.dur)) for k in ("harm2", "harm3")
          if chart.parts.get(k) is not None for n in chart.parts[k].notes]
    hc = harmony_coverage(cov, hs)
    if hc:
        out["harmony"] = hc
    return out
