"""chords.json: global key + beat-synchronous major/minor chords (chroma templates + HMM/Viterbi).

Harmonic input = mix - drums - vocals (stems) when available; the bass stem adds a root bonus.
Key = Krumhansl-Schmuckler correlation of the duration-weighted chroma profile.
"""
from __future__ import annotations

import numpy as np

from rb3f.audio import read_audio

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
HOP = 512


def templates():
    T, labels, roots = [], [], []
    for r in range(12):
        for q, iv in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            v = np.zeros(12)
            v[r] = 1.0
            v[(r + iv[1]) % 12] = 0.8
            v[(r + iv[2]) % 12] = 0.8
            T.append(v / np.linalg.norm(v))
            labels.append(NAMES[r] + q)
            roots.append(r)
    return np.array(T), labels, np.array(roots)


def estimate_key(chroma_total: np.ndarray, all_scores: bool = False):
    best, name, scores = -2, "C major", {}
    for r in range(12):
        for prof, q in ((KS_MAJ, "major"), (KS_MIN, "minor")):
            c = np.corrcoef(np.roll(prof, r), chroma_total)[0, 1]
            scores[f"{NAMES[r]} {q}"] = float(c)
            if c > best:
                best, name = c, f"{NAMES[r]} {q}"
    return (name, scores) if all_scores else name


def key_from_chords(segs: list[dict], ks: dict) -> str:
    """Key = diatonic-chord coverage of the chord sequence (+ tonic weight) with Krumhansl as tie-breaker.

    Pure chroma Krumhansl tends to land a fifth away on pop songs (IV/V heavy); the chord histogram
    is more robust there."""
    dur = {}
    for s in segs:
        if s["label"] != "N":
            dur[s["label"]] = dur.get(s["label"], 0.0) + s["t1"] - s["t0"]
    total = sum(dur.values()) or 1.0
    best, name = -1e9, None
    for r in range(12):
        maj = [NAMES[r], NAMES[(r + 2) % 12] + "m", NAMES[(r + 4) % 12] + "m", NAMES[(r + 5) % 12],
               NAMES[(r + 7) % 12], NAMES[(r + 9) % 12] + "m"]
        cover = sum(dur.get(c, 0.0) for c in maj) / total
        for q, tonic, dom in (("major", maj[0], maj[4]), ("minor", maj[5], NAMES[(r + 4) % 12])):
            # minor: relative minor tonic; harmonic-minor V (major) also counts
            extra = dur.get(dom, 0.0) / total if q == "minor" else 0.0
            sc = cover + extra + 0.6 * dur.get(tonic, 0.0) / total + 0.15 * ks.get(f"{tonic.rstrip('m')} {q}", 0.0)
            if sc > best:
                best, name = sc, f"{tonic.rstrip('m')} {q}"
    return name or max(ks, key=ks.get)


def chords(paths, beats: list[dict], music_start: float, music_end: float) -> dict:
    import librosa

    sr = 22050
    mix, _ = read_audio(paths.mix, mono=True, sr=sr)
    harm = mix
    bass = None
    if paths.stem("drums").exists() and paths.stem("vocals").exists():
        d, _ = read_audio(paths.stem("drums"), mono=True, sr=sr)
        v, _ = read_audio(paths.stem("vocals"), mono=True, sr=sr)
        harm = mix - d - v
        if paths.stem("bass").exists():
            bass, _ = read_audio(paths.stem("bass"), mono=True, sr=sr)
    chroma = librosa.feature.chroma_cqt(y=harm, sr=sr, hop_length=HOP, n_chroma=12, bins_per_octave=36)
    rms = librosa.feature.rms(y=harm, hop_length=HOP)[0]
    bchroma = None
    if bass is not None:
        bchroma = librosa.feature.chroma_cqt(y=bass, sr=sr, hop_length=HOP, fmin=librosa.note_to_hz("E1"),
                                             n_octaves=3, bins_per_octave=36)
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=HOP)
    bt = [e["t"] for e in beats]
    segs = [(bt[i], bt[i + 1]) for i in range(len(bt) - 1)]
    X, B, E = [], [], []
    for a, b in segs:
        sel = (ft >= a) & (ft < b)
        if not sel.any():
            X.append(np.zeros(12))
            B.append(np.zeros(12))
            E.append(0.0)
            continue
        X.append(np.median(chroma[:, sel], 1))
        B.append(np.median(bchroma[:, sel], 1) if bchroma is not None else np.zeros(12))
        E.append(float(np.sqrt(np.mean(rms[sel] ** 2))))
    X, B, E = np.array(X), np.array(B), np.array(E)
    T, labels, roots = templates()
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    em = Xn @ T.T                                              # (beats, 24)
    if bchroma is not None:
        Bn = B / (B.max(1, keepdims=True) + 1e-9)
        em = em + 0.25 * Bn[:, roots]
    edb = 20 * np.log10(np.maximum(E, 1e-6))
    ref = np.percentile(edb[edb > -100], 90) if np.any(edb > -100) else 0
    silent = (edb < ref - 35) | np.array([b <= music_start or a >= music_end for a, b in segs])
    nscore = np.where(silent, 2.0, 0.35)
    em = np.concatenate([em, nscore[:, None]], 1)
    labels = labels + ["N"]
    # Viterbi
    K = em.shape[1]
    beta = 12.0
    logE = beta * em
    stay = np.log(0.88)
    move = np.log(0.12 / (K - 1))
    dp = logE[0].copy()
    bp = np.zeros((len(em), K), int)
    for i in range(1, len(em)):
        trans = dp[:, None] + np.where(np.eye(K, dtype=bool), stay, move)
        bp[i] = np.argmax(trans, 0)
        dp = trans[bp[i], np.arange(K)] + logE[i]
    path = np.zeros(len(em), int)
    path[-1] = int(np.argmax(dp))
    for i in range(len(em) - 1, 0, -1):
        path[i - 1] = bp[i, path[i]]
    out = []
    for i, k in enumerate(path):
        a, b = segs[i]
        if out and out[-1]["label"] == labels[k]:
            out[-1]["t1"] = round(b, 4)
        else:
            out.append({"t0": round(a, 4), "t1": round(b, 4), "label": labels[k]})
    w = np.array([(b - a) * (not s) for (a, b), s in zip(segs, silent)])
    ks_key, ks = estimate_key((X * w[:, None]).sum(0) if w.sum() > 0 else X.sum(0), all_scores=True)
    key = key_from_chords(out, ks)
    return {"key": key, "chords": out, "method": "CQT chroma (mix - drums - vocals) + bass-root bonus, "
                                                  "24 maj/min templates + N, Viterbi (p_stay 0.88/beat)"}
