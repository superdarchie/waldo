"""Lead singer gender guess with a confidence (never overwrites a stated value; see tochart).

Two cues from the lead stem:
* **pitch**: median sung MIDI pitch. Tenors and altos share 58-67, so pitch alone decides only
  outside PITCH_MALE..PITCH_FEMALE;
* **vocal-tract length** from the spectral envelope: LPC formants (order 18 at 16 kHz) on loud,
  stable, voiced frames whose F0 is low enough for the harmonics to sample the envelope
  (<= MAX_F0_HZ), formant dispersion dF from F1-F3 (Fi ~ (2i-1)/2 * dF), VTL = c / (2 dF).
  Speech literature: adult male ~16.5-18 cm, adult female ~14-15.5 cm. Singing raises F1 and
  strong vibrato blurs the envelope, so only the median over many frames is used.

`guess(x16, trk) -> {"gender": "male"|"female"|None, "confidence": 0..1, "unsure": bool, cues}`.
The thresholds are inferred from published speech values and checked on the 13 project songs
(all male leads) and one female voice (baby_its_cold_outside's second singer); no larger labelled
set exists here (the corpus library's vocal_gender does not separate by pitch - see VOCALS_NOTES).
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import HOP, SR16

PITCH_MALE = 58.0         # median below: male regardless of timbre
PITCH_FEMALE = 67.0       # median above: female regardless of timbre
VTL_MALE = 16.2           # cm, at or above: male-like (project male leads: 16.3-18.4 from F1-F3)
VTL_FEMALE = 15.2         # cm, at or below: female-like (the one female voice measured: 15.3)
MAX_F0_HZ = 330.0
C_CM = 35000.0


def formants(x16: np.ndarray, trk: dict, max_frames: int = 1500, order: int = 18) -> dict | None:
    import librosa

    from rb3f.vocals.coverage import stable_mask

    st = stable_mask(trk)
    f0 = trk["f0"][:len(st)]
    loud = trk["db"][:len(st)] >= trk["ref_db"] - 15.0
    idx = np.where(st & loud & (f0 > 0) & (f0 <= MAX_F0_HZ))[0]
    if len(idx) < 50:
        return None
    if len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).astype(int)]
    win = int(0.04 * SR16)
    ham = np.hamming(win)
    F = []
    for k in idx:
        c = int(k * HOP * SR16)
        seg = x16[max(0, c - win // 2):c + win // 2]
        if len(seg) < win or np.max(np.abs(seg)) < 1e-4:
            continue
        seg = np.append(seg[0], seg[1:] - 0.97 * seg[:-1]) * ham
        try:
            a = librosa.lpc(seg.astype(np.float64), order=order)
        except Exception:
            continue
        r = [z for z in np.roots(a) if np.imag(z) > 0]
        fr = np.angle(r) * SR16 / (2 * np.pi)
        bw = -0.5 * SR16 / np.pi * np.log(np.abs(r))
        cand = sorted(f for f, b in zip(fr, bw) if 200 < f < 5000 and b < 400)
        if len(cand) >= 4:
            F.append(cand[:4])
    if len(F) < 30:
        return None
    F = np.array(F)
    med = np.median(F, axis=0)
    # least-squares dispersion over F1-F3: Fi = (2i-1)/2 * dF. F4 is unreliable in sung vowels
    # (measured: it does not separate the voices here, F3 does most of the work)
    k = np.array([0.5, 1.5, 2.5])
    dF = float(np.sum(k * med[:3]) / np.sum(k * k))
    return {"F": [round(float(v)) for v in med], "dF": round(dF, 1), "vtl_cm": round(C_CM / (2 * dF), 2),
            "frames": len(F)}


def guess(x16: np.ndarray, trk: dict, median_pitch: float | None) -> dict:
    fm = None
    try:
        fm = formants(x16, trk)
    except Exception:
        fm = None
    cues = {"median_pitch": None if median_pitch is None else round(float(median_pitch), 1), "formants": fm}
    # pitch score: +1 male ... -1 female, 0 in the overlap centre
    if median_pitch is None:
        sp = 0.0
    else:
        mid = (PITCH_MALE + PITCH_FEMALE) / 2
        sp = float(np.clip((mid - median_pitch) / ((PITCH_FEMALE - PITCH_MALE) / 2), -1.5, 1.5))
    sv = 0.0
    if fm is not None:
        mid = (VTL_MALE + VTL_FEMALE) / 2
        sv = float(np.clip((fm["vtl_cm"] - mid) / ((VTL_MALE - VTL_FEMALE) / 2), -1.5, 1.5))
    # outside the pitch overlap pitch decides; inside it the tract length carries most weight
    if median_pitch is not None and (median_pitch < PITCH_MALE or median_pitch > PITCH_FEMALE):
        score = sp + 0.5 * sv
    else:
        score = 0.4 * sp + (1.0 * sv if fm is not None else 0.0)
    conf = float(np.clip(abs(score) / 1.0, 0.0, 1.0))
    unsure = conf < 0.5
    g = None if median_pitch is None and fm is None else ("male" if score >= 0 else "female")
    return {"gender": g, "confidence": round(conf, 2), "unsure": bool(unsure), "score": round(score, 2),
            "pitch_score": round(sp, 2), "vtl_score": round(sv, 2), "cues": cues}
