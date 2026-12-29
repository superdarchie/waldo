"""sections.json: bar-synchronous self-similarity segmentation + repetition groups + heuristic labels.

Features per bar: chroma (CQT of the mix minus drums), MFCC 1-13 (timbre), RMS; song-mean removed.
Boundaries: checkerboard novelty on the bar SSM, plus vocal on/off and energy jumps, min 4 bars,
snapped to bar lines. Groups: diagonal (lag-aligned) chroma similarity between segments, greedy
agglomeration. Labels: repeated high-energy vocal group -> chorus, other repeated vocal group ->
verse, short distinct segment before a chorus -> prechorus, instrumental -> intro/interlude/solo/
outro/break, unique late vocal segment -> bridge.
"""
from __future__ import annotations

import numpy as np

from rb3f.audio import frame_rms_db, read_audio

HOP = 512


def bar_features(mix_path, harm, beats: list[dict], music_start: float, music_end: float):
    import librosa

    y, sr = read_audio(mix_path, mono=True, sr=22050)
    h = harm if harm is not None else y
    bars = [e["t"] for e in beats if e["beat"] == 1]
    bar_no = [e["bar"] for e in beats if e["beat"] == 1]
    # keep bars overlapping the music
    keep = [i for i in range(len(bars) - 1) if bars[i + 1] > music_start + 0.5 and bars[i] < music_end - 0.5]
    chroma = librosa.feature.chroma_cqt(y=h, sr=sr, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=HOP, n_mfcc=14)[1:]
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=HOP)
    C, M, R, T0, T1, B = [], [], [], [], [], []
    for i in keep:
        a, b = bars[i], bars[i + 1]
        sel = (ft >= a) & (ft < b)
        if sel.sum() == 0:
            continue
        C.append(chroma[:, sel].mean(1))
        M.append(mfcc[:, sel].mean(1))
        R.append(float(np.sqrt(np.mean(rms[sel] ** 2))))
        T0.append(a)
        T1.append(b)
        B.append(bar_no[i])
    return np.array(C), np.array(M), np.array(R), np.array(T0), np.array(T1), np.array(B)


def _cos_ssm(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return Xn @ Xn.T


def novelty(S: np.ndarray, w: int = 4) -> np.ndarray:
    n = len(S)
    g = np.outer(np.hanning(2 * w + 2)[1:-1], np.hanning(2 * w + 2)[1:-1])
    k = g * np.kron([[1, -1], [-1, 1]], np.ones((w, w)))
    Sp = np.pad(S, w, mode="edge")
    nov = np.array([(Sp[i:i + 2 * w, i:i + 2 * w] * k).sum() for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + 1e-9)


def segment(slug_paths, beats, music_start, music_end, vocal_spans, guitar_db=None):
    p = slug_paths
    harm = None
    try:
        mix, sr = read_audio(p.mix, mono=True, sr=22050)
        if p.stem("drums").exists():
            d, _ = read_audio(p.stem("drums"), mono=True, sr=22050)
            v, _ = read_audio(p.stem("vocals"), mono=True, sr=22050)
            harm = mix - d - 0.7 * v
    except Exception:
        harm = None
    C, M, R, T0, T1, B = bar_features(p.mix, harm, beats, music_start, music_end)
    n = len(T0)
    if n < 4:
        return [{"t0": round(music_start, 3), "t1": round(music_end, 3), "label": "verse", "group": 0, "energy": 1.0}]
    Cz = C - C.mean(0)
    Mz = (M - M.mean(0)) / (M.std(0) + 1e-9)
    # 2-bar delay embedding for chroma (sequences, not single chords)
    Cd = np.concatenate([Cz, np.vstack([Cz[1:], Cz[-1:]])], 1)
    Sc = _cos_ssm(Cd)
    Sm = _cos_ssm(Mz)
    S = 0.6 * Sc + 0.4 * Sm
    nov = 0.5 * novelty(S, 4) + 0.5 * novelty(S, 8)
    # vocal on/off and energy jumps as extra evidence
    voc = np.array([_overlap(a, b, vocal_spans) / (b - a) for a, b in zip(T0, T1)])
    edb = 20 * np.log10(np.maximum(R, 1e-6))
    ev = np.zeros(n)
    for i in range(1, n):
        ev[i] = 0.5 * min(1.0, abs(voc[i] - voc[i - 1]) * 1.5) + 0.5 * min(1.0, abs(edb[i] - edb[i - 1]) / 6.0)
    score = nov + 0.5 * ev
    # phrase prior: boundaries on 4-bar multiples from the first music bar are slightly preferred
    prior = np.array([0.15 if (i % 4 == 0) else 0.0 for i in range(n)])
    score = score + prior
    cand = [i for i in range(2, n - 2) if score[i] >= score[i - 1] and score[i] >= score[i + 1] and score[i] > 0.35]
    cand.sort(key=lambda i: -score[i])
    bounds = [0, n]
    for i in cand:
        if all(abs(i - b) >= 4 for b in bounds):
            bounds.append(i)
    bounds = sorted(bounds)
    segs = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    # group segments by lag-aligned similarity
    def sim(a, b):
        (a0, a1), (b0, b1) = a, b
        L = min(a1 - a0, b1 - b0)
        diag = np.mean([Sc[a0 + k, b0 + k] for k in range(L)])
        tim = float(np.dot(Mz[a0:a1].mean(0), Mz[b0:b1].mean(0)) /
                    (np.linalg.norm(Mz[a0:a1].mean(0)) * np.linalg.norm(Mz[b0:b1].mean(0)) + 1e-9))
        lr = L / max(a1 - a0, b1 - b0)
        return (0.7 * diag + 0.3 * tim) * (0.6 + 0.4 * lr)
    groups = []
    gid = []
    for s in segs:
        best, bs = None, 0.45
        for g, members in enumerate(groups):
            v = np.mean([sim(s, segs[m]) for m in members])
            if v > bs:
                best, bs = g, v
        if best is None:
            groups.append([len(gid)])
            gid.append(len(groups) - 1)
        else:
            groups[best].append(len(gid))
            gid.append(best)
    energy = np.array([float(np.mean(edb[a:b])) for a, b in segs])
    en = (energy - energy.min()) / (np.ptp(energy) + 1e-9)
    svoc = np.array([float(np.mean(voc[a:b])) for a, b in segs])
    if guitar_db is None and p.stem("guitar").exists():
        g, gsr = read_audio(p.stem("guitar"), mono=True, sr=22050)
        gt, gdb = frame_rms_db(g, gsr, hop_s=0.1, win_s=0.2)
        med = np.median(gdb[gdb > -60]) if np.any(gdb > -60) else -60
        guitar_db = np.array([float(np.mean(gdb[(gt >= T0[a]) & (gt < T1[b - 1])]) - med) - 3.0
                              if np.any((gt >= T0[a]) & (gt < T1[b - 1])) else -99 for a, b in segs])
    labels = label_segments(segs, gid, en, svoc, guitar_db)
    # merge consecutive segments of the same group and label (repeated 4-bar phrases of one section)
    m_segs, m_gid, m_lab = [], [], []
    for sg, g, lb in zip(segs, gid, labels):
        if m_segs and m_gid[-1] == g and m_lab[-1] == lb:
            m_segs[-1] = (m_segs[-1][0], sg[1])
        else:
            m_segs.append(sg)
            m_gid.append(g)
            m_lab.append(lb)
    segs, gid, labels = m_segs, m_gid, m_lab
    en = np.array([float(np.mean(edb[a:b])) for a, b in segs])
    en = (en - en.min()) / (np.ptp(en) + 1e-9) if len(en) > 1 else np.ones(1)
    svoc = np.array([float(np.mean(voc[a:b])) for a, b in segs])
    out = []
    for k, (a, b) in enumerate(segs):
        out.append({"t0": round(float(T0[a]), 3), "t1": round(float(T1[b - 1]), 3), "label": labels[k],
                    "group": int(gid[k]), "energy": round(float(en[k]), 3),
                    "bar0": int(B[a]), "bars": int(b - a), "vocal_ratio": round(float(svoc[k]), 2)})
    return out


def _overlap(a, b, spans):
    return sum(max(0.0, min(b, s1) - max(a, s0)) for s0, s1 in spans)


def label_segments(segs, gid, en, voc, guitar_db=None):
    n = len(segs)
    labels = [None] * n
    gs = {}
    for k, g in enumerate(gid):
        gs.setdefault(g, []).append(k)
    vocal_groups = {g: m for g, m in gs.items() if np.mean(voc[m]) >= 0.3}
    rep = {g: m for g, m in vocal_groups.items() if len(m) >= 2}
    chorus = None
    if rep:
        chorus = max(rep, key=lambda g: np.mean(en[rep[g]]) + 0.15 * len(rep[g]) + 0.1 * np.mean(voc[rep[g]]))
    elif vocal_groups:
        chorus = max(vocal_groups, key=lambda g: np.mean(en[vocal_groups[g]]))
    for k in gs.get(chorus, []):
        labels[k] = "chorus"
    first_ch = min(gs[chorus]) if chorus is not None else n
    verse = None
    others = {g: m for g, m in rep.items() if g != chorus}
    if others:
        verse = min(others, key=lambda g: min(others[g]))
        for k in others[verse]:
            labels[k] = "verse"
    for k in range(n):
        if labels[k]:
            continue
        if voc[k] < 0.2:
            if k == 0:
                labels[k] = "intro"
            elif k == n - 1:
                labels[k] = "outro"
            elif en[k] < 0.25:
                labels[k] = "break"
            elif guitar_db is not None and guitar_db[k] > 0:
                labels[k] = "solo"
            else:
                labels[k] = "interlude"
            continue
        nxt = labels[k + 1] if k + 1 < n else None
        if nxt == "chorus" and (segs[k][1] - segs[k][0]) <= 8 and gid[k] != verse:
            labels[k] = "prechorus"
        elif k > first_ch and len(gs[gid[k]]) == 1:
            labels[k] = "bridge"
        elif k == n - 1 and k > first_ch:
            labels[k] = "outro"
        else:
            labels[k] = "verse"
    # prechorus groups: a repeated non-chorus group that always precedes chorus
    return labels
