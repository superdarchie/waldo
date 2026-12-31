"""Backing-vocal analysis (vocals.json "backing") and harmony-line selection for HARM2/HARM3.

Detection: basic-pitch 0.4.0 (ONNX, polyphonic) on stems/vocals_backing.wav, restricted to the
vocal range, plus the backing stem's level relative to the lead stem. Each note keeps a
`conf` (basic-pitch amplitude scaled by how audible the backing is at that moment).

Selection (used by tochart): a backing note becomes a harmony only where it overlaps a sung
lead note for most of its length, sits 2-12 semitones away from the lead (not a unison or
octave doubling), and belongs to a run of such notes inside the same phrase - a passage, not
an isolated blip. If the whole song ends up with very few harmony notes, harmonies are dropped.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from rb3f.vocals.common import HOP, frame_db, log


def backing_notes(backing_wav, x_back16: np.ndarray, lead_db: np.ndarray, lead_ref_db: float,
                  min_dur: float = 0.12, tracker: str = "fcpe") -> list[dict]:
    from pathlib import Path

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    onnx = Path(str(ICASSP_2022_MODEL_PATH))
    if onnx.suffix != ".onnx":
        onnx = onnx.parent / "nmp.onnx"
    bdb = frame_db(x_back16)
    act = bdb[bdb > -70]
    if len(act) == 0:
        return []
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, events = predict(str(backing_wav), str(onnx), onset_threshold=0.5, frame_threshold=0.35,
                               minimum_note_length=int(min_dur * 1000), minimum_frequency=80.0,
                               maximum_frequency=1050.0, melodia_trick=False)
    out = []
    for ev in events:
        s, e, p, a = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        if e - s < min_dur or not (40 <= p <= 86):
            continue
        k0, k1 = int(s / HOP), max(int(s / HOP) + 1, int(e / HOP))
        lvl = float(np.median(bdb[k0:k1])) if k1 <= len(bdb) else -90.0
        rel = lvl - lead_ref_db                         # vs. the lead's typical (p95) level
        audible = np.clip((rel + 30.0) / 18.0, 0.0, 1.0)  # -30 dB -> 0, -12 dB -> 1
        conf = float(np.clip(a, 0, 1) * audible)
        if conf < 0.05:
            continue
        out.append({"t": round(s, 3), "dur": round(e - s, 3), "pitch": p, "conf": round(conf, 3),
                    "rel_db": round(rel, 1)})
    n_bp = len(out)
    # second pass: the most salient backing line from an F0 tracker (basic-pitch fragments
    # vibrato-heavy sung notes and misses quiet overdubs)
    try:
        out.extend(_f0_line_notes(x_back16, bdb, lead_ref_db, min_dur, tracker))
    except Exception as e:                  # pragma: no cover - optional pass
        log(f"backing f0 pass skipped: {type(e).__name__}")
    out.sort(key=lambda n: (n["t"], n["pitch"]))
    log(f"backing: {n_bp} basic-pitch + {len(out) - n_bp} F0-line candidate notes on the backing stem")
    return out


def _f0_line_notes(xb: np.ndarray, bdb: np.ndarray, lead_ref_db: float, min_dur: float, tracker="fcpe") -> list[dict]:
    from rb3f.vocals.notes import _smooth_voiced, stable_regions
    from rb3f.vocals.pitch import track

    trk = track(xb, gate_db=-30.0, tracker=tracker)
    midi = trk["midi"]
    v = ~np.isnan(midi)
    out = []
    i, n = 0, len(midi)
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j < n and v[j]:
            j += 1
        if (j - i) * HOP >= min_dur:
            raw = midi[i:j]
            regs = stable_regions(raw, _smooth_voiced(raw, 15), i * HOP)
            for r in regs:
                if r["t1"] - r["t0"] < min_dur:
                    continue
                k0, k1 = int(r["t0"] / HOP), int(r["t1"] / HOP)
                rel = float(np.median(bdb[k0:k1])) - lead_ref_db
                audible = float(np.clip((rel + 30.0) / 18.0, 0.0, 1.0))
                conf = round(0.8 * audible, 3)
                p = int(round(r["pitch"]))
                if conf >= 0.05 and 40 <= p <= 86:
                    out.append({"t": round(r["t0"], 3), "dur": round(r["t1"] - r["t0"], 3), "pitch": p,
                                "conf": conf, "rel_db": round(rel, 1), "src": "f0"})
        i = j
    return out


def pick_harmonies(lead_notes: list[dict], backing: list[dict], min_conf: float = 0.3,
                   min_overlap: float = 0.5, min_run: int = 3, min_total_share: float = 0.03,
                   min_total: int = 12) -> tuple[list, list]:
    """lead_notes: [{t0, t1, pitch (int|None), phrase (int), idx}] in seconds.
    Returns (harm2, harm3): lists of (lead index, pitch) pairs; HARM2 = upper part, HARM3 = lower."""
    bk = sorted((b for b in backing if b["conf"] >= min_conf), key=lambda b: b["t"])
    starts = np.array([b["t"] for b in bk]) if bk else np.zeros(0)
    cand: list[list[tuple[int, float]]] = []
    for n in lead_notes:
        if n["pitch"] is None or n["t1"] - n["t0"] < 0.1:
            cand.append([])
            continue
        lo = np.searchsorted(starts, n["t0"] - 12.0)
        hi = np.searchsorted(starts, n["t1"])
        by_pitch: dict[int, list[float]] = {}
        for b in bk[lo:hi]:
            ov = min(n["t1"], b["t"] + b["dur"]) - max(n["t0"], b["t"])
            if ov <= 0:
                continue
            d = b["pitch"] - n["pitch"]
            if abs(d) < 2 or abs(d) > 12 or abs(d) % 12 == 0:
                continue
            acc = by_pitch.setdefault(b["pitch"], [0.0, 0.0])
            acc[0] = max(acc[0], ov)                      # the two detectors overlap: take the max
            acc[1] = max(acc[1], b["conf"])
        L_ = n["t1"] - n["t0"]
        cs = [(pp, ov * cf) for pp, (ov, cf) in by_pitch.items() if ov >= min_overlap * L_]
        cand.append(cs)
    up = [max((c for c in cs if c[0] > n["pitch"]), key=lambda c: c[1], default=None) if cs else None
          for n, cs in zip(lead_notes, cand)]
    dn = [max((c for c in cs if c[0] < n["pitch"]), key=lambda c: c[1], default=None) if cs else None
          for n, cs in zip(lead_notes, cand)]

    def runs(sel):
        keep = [False] * len(sel)
        i = 0
        while i < len(sel):
            if sel[i] is None:
                i += 1
                continue
            j = i
            ph = lead_notes[i]["phrase"]
            # allow one-note holes inside a run
            while j + 1 < len(sel) and lead_notes[j + 1]["phrase"] == ph and (
                    sel[j + 1] is not None or (j + 2 < len(sel) and sel[j + 2] is not None
                                               and lead_notes[j + 2]["phrase"] == ph)):
                j += 1
            cnt = sum(1 for k in range(i, j + 1) if sel[k] is not None)
            if cnt >= min_run:
                for k in range(i, j + 1):
                    keep[k] = sel[k] is not None
            i = j + 1
        return [(k, sel[k][0]) for k in range(len(sel)) if keep[k]]

    h_up, h_dn = runs(up), runs(dn)
    pitched = sum(1 for n in lead_notes if n["pitch"] is not None)
    need = max(min_total, min_total_share * pitched)
    if len(h_up) < need and len(h_dn) < need:
        log(f"harmony: too little clean backing harmony ({len(h_up)} upper / {len(h_dn)} lower notes) - leaving harmonies out")
        return [], []
    # two parts: the more populated line is HARM2; the other must also be substantial
    if len(h_up) >= len(h_dn):
        h2, h3 = h_up, (h_dn if len(h_dn) >= need else [])
    else:
        h2, h3 = h_dn, (h_up if len(h_up) >= need else [])
    # RB3 colour convention: HARM2 = higher, HARM3 = lower when both exist
    if h3:
        h2, h3 = h_up, h_dn
    log(f"harmony: HARM2 {len(h2)} notes, HARM3 {len(h3)} notes")
    return h2, h3
