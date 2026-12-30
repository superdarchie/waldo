"""sections.json: phrase-level song structure from repetition, instrumentation and vocals.

Pipeline (everything is bar-synchronous; bar numbers come from the beat grid and are never changed):

1. Features per bar (`extract_features`): half-bar chroma of the mix minus drums/vocals (chord
   sequence), MFCC timbre, the level of every stem (instrumentation), a 16-step drum onset pattern,
   lead/backing vocal activity, and (when `analysis/vocals.json` exists) the sung words, used only
   as bags for lyric-repetition scores and never written out.
2. Boundary evidence per bar line (`boundary_evidence`): checkerboard novelty on the combined bar
   self-similarity matrix (2/4/8-bar kernels), repetition-structure novelty (lag matrix of the chord
   sequence), stem entries/exits, drum-pattern changes and vocal-block starts/ends.
3. Segmentation (`dp_segment`): semi-Markov dynamic programming over bar lines. Each segment
   pays a length prior learnt from the Harmonix corpus (8 >> 4 > 16 > 12 > 2/6/10 > odd), each
   boundary earns its evidence, so phrase lengths that are multiples of 2/4/8 win unless the
   music clearly changes somewhere else (the 3-bar stops of a turnaround, a 2-bar bridge).
4. Groups (`group_segments`): lag-aligned chord-sequence similarity + instrumentation + timbre,
   minus penalties for different amounts of singing / backing vocals / loudness; average-linkage
   clustering. Same group = same musical material.
5. Roles (`label_roles`): the vocal material that comes back most (separate occurrences, the same
   words when the lyrics are known), loudest and with the most backing vocals is the chorus;
   other vocal material is verse (different words over repeated music); a short phrase that leads
   into the chorus at least twice is prechorus; everything before the first / after the last
   verse-or-chorus is intro / outro; instrumental blocks in between are break (band out), solo
   (guitar or keys up) or interlude; a one-off vocal block between choruses is bridge.
6. Sections (`assemble`): consecutive phrases with one role are cut into practice sections with the
   lengths Harmonix uses (`merge_phrases`: 8 >> 4 > 16/12/10/6, strong boundaries always cut),
   numbered (`verse_1`, `chorus_1`; continuations `verse_1a`, `verse_1b`) with names from
   research/rb3_practice_sections_all.txt, and given a confidence. Low-confidence sections get a
   neutral label (`section`, practice name `prc_a1`, `prc_b1` ... by material), and a song whose
   overall confidence is low falls back to a regular 8-bar grid aligned to the strongest phrase
   phase (`fallback_grid`).

Output entries keep the old keys (t0, t1, label, group, energy, bar0, bars, vocal_ratio) and add
`confidence` (0-1), `prc` (practice-section name from the RB3 list), `phrases` (bar numbers of the
phrase starts inside the section) and `neutral` (true for neutral labels). See
docs/SECTIONS_NOTES.md for the measurements behind the constants.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

HOP = 512
SR_FEAT = 22050
STEMS = ("drums", "bass", "guitar", "keys", "vocals", "vocals_backing")
LEAD_STEMS = ("guitar", "keys")

# Phrase-length prior of the segmentation DP (log-odds against 8 bars). Harmonix practice sections
# (115 charts): 8: 48 %, 4: 13 %, 16: 6.5 %, 10: 5.7 %, 6: 5.6 %, 12: 5.3 %, 9: 3.2 %, 5: 2.4 %,
# 7/11: 1.8 %, 14: 1.5 %, 2: 0.7 %. Phrases are shorter than sections, so 4 and 2 are raised.
LEN_PRIOR = {1: -4.0, 2: -1.7, 3: -2.2, 4: -0.55, 5: -2.4, 6: -1.5, 7: -2.4, 8: 0.0, 9: -2.6, 10: -1.6,
             11: -2.8, 12: -0.9, 13: -3.0, 14: -1.9, 15: -3.0, 16: -0.7}
MAX_SEG = 32
EDGE_BONUS = 1.0               # a 1-2 bar pickup / ring-out at the song edges costs less
W_BOUNDARY = 2.4               # weight of the boundary evidence against the length prior
MAX_SECTION_BARS = 16          # a final ring-out is folded into the outro up to this length
STRONG_BOUNDARY = 0.8          # evidence at a phrase start that always starts a new section
NEUTRAL_BELOW = 0.50           # section confidence below this -> neutral label
FALLBACK_BELOW = 0.50          # song confidence below this -> 8-bar grid fallback

ROLE_LABELS = ("intro", "verse", "prechorus", "chorus", "bridge", "solo", "interlude", "break", "outro",
               "section")             # "section" = neutral (low confidence)
PRC_BASE = {"intro": "intro", "verse": "verse", "prechorus": "prechorus", "chorus": "chorus",
            "bridge": "bridge", "solo": "gtr_solo", "interlude": "interlude", "break": "break",
            "outro": "outro"}


# ============================================================================ features
@dataclass
class BarFeatures:
    """Per-bar features of the bars that overlap the music (row k = bar `bars[k]`)."""

    bars: np.ndarray                       # bar numbers (beat grid)
    t0: np.ndarray                         # bar start (s, padded audio)
    t1: np.ndarray                         # bar end
    chroma: np.ndarray                     # (n, 24) half-bar chroma (two 12-bin halves)
    mfcc: np.ndarray                       # (n, 13) MFCC 1-13 bar means
    rms_db: np.ndarray                     # (n,) mix level, dBFS
    stems: dict = field(default_factory=dict)   # name -> (n,) stem level per bar, dBFS
    drum_pat: np.ndarray | None = None     # (n, 16) drum-stem onset strength on 16 steps per bar
    voc: np.ndarray | None = None          # (n,) any-vocal activity 0..1 (lead, backing or stem)
    voc_back: np.ndarray | None = None     # (n,) backing-vocal activity 0..1
    words: list | None = None              # per bar: list of normalised sung words (never output)
    grid_conf: float = 1.0                 # beat grid confidence
    voc_lead: np.ndarray | None = None     # (n,) lead-vocal activity only (None: not separated)

    @property
    def n(self) -> int:
        return len(self.bars)


def bar_grid(beats: list[dict], music_start: float, music_end: float):
    """Bars overlapping the music -> (bar numbers, t0, t1, beat times per bar)."""
    downs = [(e["bar"], e["t"]) for e in beats if e["beat"] == 1]
    all_t = np.array([e["t"] for e in beats])
    out_b, out0, out1, out_beats = [], [], [], []
    for i in range(len(downs) - 1):
        b, a = downs[i]
        z = downs[i + 1][1]
        if z > music_start + 0.5 and a < music_end - 0.5:
            out_b.append(b)
            out0.append(a)
            out1.append(z)
            out_beats.append([float(t) for t in all_t[(all_t >= a - 1e-6) & (all_t < z - 1e-6)]] or [a])
    return np.array(out_b, int), np.array(out0), np.array(out1), out_beats


def _frames_in(ft, a, b):
    sel = (ft >= a) & (ft < b)
    if not sel.any():
        sel = np.zeros(len(ft), bool)
        sel[min(len(ft) - 1, int(np.searchsorted(ft, a)))] = True
    return sel


def _level_db(x, sr, t0, t1):
    """Mean power in dBFS of x over each [t0, t1)."""
    hop = int(sr * 0.05)
    n = len(x) // hop
    if n == 0:
        return np.full(len(t0), -120.0)
    p = (x[:n * hop].astype(np.float64) ** 2).reshape(n, hop).mean(1)
    c = np.concatenate([[0.0], np.cumsum(p)])
    i0 = np.clip((np.asarray(t0) / 0.05).astype(int), 0, n - 1)
    i1 = np.clip((np.asarray(t1) / 0.05).astype(int), 1, n)
    i1 = np.maximum(i1, i0 + 1)
    return 10 * np.log10(np.maximum((c[i1] - c[i0]) / (i1 - i0), 1e-12))


def _span_cover(t0, t1, spans):
    out = np.zeros(len(t0))
    for k, (a, b) in enumerate(zip(t0, t1)):
        out[k] = sum(max(0.0, min(b, s1) - max(a, s0)) for s0, s1 in spans) / max(1e-6, b - a)
    return np.clip(out, 0, 1)


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def _vocal_words(vocals_json: dict | None, t0, t1):
    if not vocals_json:
        return None
    words = [[] for _ in t0]
    for ph in (vocals_json.get("lead") or {}).get("phrases", []):
        for w in ph.get("words", []):
            if w.get("t0") is None:
                continue
            k = int(np.searchsorted(t0, float(w["t0"]), side="right") - 1)
            if 0 <= k < len(t0) and float(w["t0"]) < t1[k]:
                tok = _norm_word(str(w.get("text", "")))
                if tok:
                    words[k].append(tok)
    return words if any(words) else None


def extract_features(paths, beats, music_start, music_end, vocal_spans, stems_json=None,
                     vocals_json=None, grid_conf: float = 1.0) -> BarFeatures:
    import librosa

    from rb3f.audio import read_audio

    B, T0, T1, BT = bar_grid(beats, music_start, music_end)
    y, sr = read_audio(paths.mix, mono=True, sr=SR_FEAT)
    stem_audio = {}
    for s in STEMS:
        f = paths.stem(s)
        if f.exists():
            try:
                stem_audio[s], _ = read_audio(f, mono=True, sr=SR_FEAT)
            except Exception:
                pass
    h = y.copy()
    for s, g in (("drums", 1.0), ("vocals", 0.8)):
        if s in stem_audio:
            m = min(len(h), len(stem_audio[s]))
            h[:m] -= g * stem_audio[s][:m]
    chroma = librosa.feature.chroma_cqt(y=h, sr=sr, hop_length=HOP)
    mf = librosa.feature.mfcc(y=y, sr=sr, hop_length=HOP, n_mfcc=14)[1:]
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=HOP)
    n = len(B)
    C = np.zeros((n, 24))
    M = np.zeros((n, 13))
    for k in range(n):
        bt = BT[k]
        mid = bt[len(bt) // 2] if len(bt) >= 2 else (T0[k] + T1[k]) / 2
        C[k, :12] = chroma[:, _frames_in(ft, T0[k], mid)].mean(1)
        C[k, 12:] = chroma[:, _frames_in(ft, mid, T1[k])].mean(1)
        M[k] = mf[:, _frames_in(ft, T0[k], T1[k])].mean(1)
    rms = _level_db(y, sr, T0, T1)
    levels = {}
    for s, x in stem_audio.items():
        d = _level_db(x, sr, T0, T1)
        levels[s] = d
    # drum onset pattern: 4 steps per beat, resampled to 16 per bar
    pat = None
    if "drums" in stem_audio:
        oe = librosa.onset.onset_strength(y=stem_audio["drums"], sr=sr, hop_length=HOP)
        ot = librosa.frames_to_time(np.arange(len(oe)), sr=sr, hop_length=HOP)
        pat = np.zeros((n, 16))
        for k in range(n):
            edges = list(BT[k]) + [T1[k]]
            pts = []
            for a, b in zip(edges[:-1], edges[1:]):
                pts += [a + (b - a) * q / 4 for q in range(4)]
            v = np.interp(pts, ot, oe)
            v = np.interp(np.linspace(0, len(v) - 1, 16), np.arange(len(v)), v)
            pat[k] = v
    # vocal activity: covered share of the bar, gated by the stem being near its sung level
    voc = _span_cover(T0, T1, vocal_spans or [])
    voc_back = None
    voc_lead = None
    sj = stems_json or {}
    sst = sj.get("stems", {}) if isinstance(sj, dict) else {}
    if sst.get("vocals_lead", {}).get("active_spans"):
        voc_lead = _span_cover(T0, T1, sst["vocals_lead"]["active_spans"])
        voc = np.maximum(voc_lead, voc)
    if sst.get("vocals_backing", {}).get("active_spans") is not None:
        voc_back = _span_cover(T0, T1, sst["vocals_backing"]["active_spans"])
        voc = np.maximum(voc, voc_back)
    if "vocals" in levels:
        lv = levels["vocals"]
        ref = np.percentile(lv[voc > 0.5], 75) if np.sum(voc > 0.5) >= 4 else np.percentile(lv, 90)
        gate = np.clip((lv - (ref - 14.0)) / 6.0, 0, 1)       # bleed sits >= 14 dB under the singing
        voc = voc * gate
        if voc_lead is not None:
            voc_lead = voc_lead * gate
    words = _vocal_words(vocals_json, T0, T1)
    return BarFeatures(bars=B, t0=T0, t1=T1, chroma=C, mfcc=M, rms_db=rms, stems=levels, drum_pat=pat,
                       voc=voc, voc_back=voc_back, words=words, grid_conf=grid_conf, voc_lead=voc_lead)


# ============================================================================ similarity
def _rownorm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _cos_ssm(X):
    Xn = _rownorm(X)
    return Xn @ Xn.T


def _zs(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def stem_activity(F: BarFeatures) -> dict:
    """name -> (n,) 0..1 activity, relative to each stem's own loud level (bleed stays low)."""
    out = {}
    for s, d in F.stems.items():
        top = np.percentile(d, 90)
        if top < -60:
            out[s] = np.zeros(F.n)
            continue
        out[s] = np.clip((d - (top - 28.0)) / 16.0, 0, 1)
    return out


def feature_matrices(F: BarFeatures) -> dict:
    """Per-bar feature blocks used for the SSMs."""
    C = F.chroma - F.chroma.mean(0)
    Cd = np.concatenate([C, np.vstack([C[1:], C[-1:]])], 1)        # 2-bar chord sequence
    act = stem_activity(F)
    keys = [s for s in STEMS if s in act]
    A = np.stack([act[s] for s in keys], 1) if keys else np.zeros((F.n, 1))
    D = None
    if F.drum_pat is not None:
        P = F.drum_pat / (F.drum_pat.max(1, keepdims=True) + 1e-9)
        D = P - P.mean(0)
    return {"harm": Cd, "timbre": _zs(F.mfcc), "inst": A, "drum": D, "inst_keys": keys}


def combined_ssm(F: BarFeatures, fm: dict | None = None):
    fm = fm or feature_matrices(F)
    Sh = _cos_ssm(fm["harm"])
    St = _cos_ssm(fm["timbre"])
    A = fm["inst"]
    Si = 1.0 - np.abs(A[:, None, :] - A[None, :, :]).mean(2) * 2.0
    S = 0.45 * Sh + 0.25 * St + 0.3 * Si
    if fm["drum"] is not None:
        Sd = _cos_ssm(fm["drum"])
        S = 0.85 * S + 0.15 * Sd
    return S, Sh


# ============================================================================ boundary evidence
def novelty(S: np.ndarray, w: int = 4) -> np.ndarray:
    """Checkerboard novelty; value k = boundary before row k (past k-w..k-1, future k..k+w-1)."""
    n = len(S)
    g = np.outer(np.hanning(2 * w + 2)[1:-1], np.hanning(2 * w + 2)[1:-1])
    k = g * np.kron([[1, -1], [-1, 1]], np.ones((w, w)))
    Sp = np.pad(S, w, mode="edge")
    nov = np.array([(Sp[i:i + 2 * w, i:i + 2 * w] * k).sum() for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + 1e-9)


def structure_novelty(Sh: np.ndarray, knn: float = 0.12, smooth: float = 1.5) -> np.ndarray:
    """Serra-style structure features: novelty of the (smoothed) time-lag recurrence rows."""
    n = len(Sh)
    if n < 6:
        return np.zeros(n)
    k = max(2, int(round(knn * n)))
    R = np.zeros_like(Sh)
    for i in range(n):
        idx = np.argsort(-Sh[i])[:k + 1]
        R[i, idx] = 1
    R = np.minimum(R, R.T)              # mutual neighbours
    L = np.zeros((n, n))
    for i in range(n):
        for l in range(1, n):
            j = i + l
            if j < n:
                L[i, l] = R[i, j]
            j2 = i - l
            if j2 >= 0:
                L[i, l] = max(L[i, l], R[i, j2])
    # smooth along time
    r = int(3 * smooth)
    ker = np.exp(-0.5 * (np.arange(-r, r + 1) / smooth) ** 2)
    ker /= ker.sum()
    Lp = np.pad(L, ((r, r), (0, 0)), mode="edge")
    Ls = np.stack([np.convolve(Lp[:, c], ker, mode="valid") for c in range(n)], 1)
    d = np.zeros(n)
    d[1:] = np.linalg.norm(Ls[1:] - Ls[:-1], axis=1)
    return d / (d.max() + 1e-9)


def level_changes(act: dict, n: int) -> np.ndarray:
    """Stem entries/exits on bar lines (soft OR over stems), value k = boundary before bar k."""
    out = np.zeros(n)
    for s, a in act.items():
        if s == "vocals":
            continue
        sc = np.zeros(n)
        for k in range(1, n):
            before = a[max(0, k - 2):k].mean()
            after = a[k:k + 2].mean()
            step = abs(a[k] - a[k - 1])
            # the change must happen on this bar line (step) and persist (2-bar means)
            sc[k] = max(0.0, min(1.0, 1.3 * min(step, abs(after - before)) - 0.1))
        out = 1 - (1 - out) * (1 - 0.85 * sc)
    return out


def drum_changes(F: BarFeatures, fm: dict) -> np.ndarray:
    n = F.n
    out = np.zeros(n)
    if fm["drum"] is None:
        return out
    P = _rownorm(F.drum_pat / (F.drum_pat.max(1, keepdims=True) + 1e-9))
    for k in range(2, n - 1):
        a = P[max(0, k - 2):k].mean(0)
        b = P[k:k + 2].mean(0)
        out[k] = 1 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return np.clip(out / (np.percentile(out, 97) + 1e-9), 0, 1)


def vocal_edges(voc: np.ndarray) -> np.ndarray:
    n = len(voc)
    out = np.zeros(n)
    for k in range(1, n):
        pre = voc[max(0, k - 2):k].mean()
        post = voc[k:k + 2].mean()
        if post > 0.4 and pre < 0.2:            # vocal block starts (pickups allowed in bar k-1)
            out[k] = min(1.0, (post - pre) * 1.4)
        elif pre > 0.4 and post < 0.15:         # vocal block ends
            out[k] = 0.7 * min(1.0, (pre - post) * 1.4)
    return out


def boundary_evidence(F: BarFeatures, fm: dict | None = None):
    """(n,) evidence 0..1 that a section starts at bar k, plus the components."""
    fm = fm or feature_matrices(F)
    S, Sh = combined_ssm(F, fm)
    nov = (0.3 * novelty(S, 2) + 0.4 * novelty(S, 4) + 0.3 * novelty(S, 8))
    nov = np.clip(nov / (np.percentile(nov, 95) + 1e-9), 0, 1)
    stru = structure_novelty(Sh)
    stru = np.clip(stru / (np.percentile(stru, 95) + 1e-9), 0, 1)
    act = stem_activity(F)
    inst = level_changes(act, F.n)
    drum = drum_changes(F, fm)
    voc = vocal_edges(F.voc if F.voc is not None else np.zeros(F.n))
    b = 0.32 * nov + 0.18 * stru + 0.25 * inst + 0.10 * drum + 0.15 * voc
    b = np.clip(b / (np.percentile(b, 97) + 1e-9), 0, 1.2)
    b[0] = 0.0
    return b, {"novelty": nov, "structure": stru, "instruments": inst, "drums": drum, "vocals": voc}, S, Sh


# ============================================================================ segmentation
def length_prior(L: int) -> float:
    if L in LEN_PRIOR:
        return LEN_PRIOR[L]
    if L % 8 == 0:
        return -1.2 - 0.05 * (L - 16)
    if L % 4 == 0:
        return -2.2 - 0.05 * (L - 16)
    return -3.4 - 0.05 * (L - 16)


def dp_segment(b: np.ndarray, n: int | None = None, w_b: float = W_BOUNDARY, max_len: int = MAX_SEG,
               prior=length_prior) -> list[tuple[int, int]]:
    """Best segmentation of rows 0..n into [s, e) phrases: sum of prior(len) + w_b * b[start]."""
    n = len(b) if n is None else n
    if n <= 0:
        return []
    best = np.full(n + 1, -np.inf)
    arg = np.zeros(n + 1, int)
    best[0] = 0.0
    for e in range(1, n + 1):
        for L in range(1, min(max_len, e) + 1):
            s = e - L
            v = best[s] + prior(L) + (w_b * b[s] if s > 0 else 0.0)
            # a short leftover at the song edges (pickup bar, last ringing bar) costs less
            if (s == 0 or e == n) and L <= 2:
                v += EDGE_BONUS
            if v > best[e]:
                best[e], arg[e] = v, s
    segs = []
    e = n
    while e > 0:
        s = arg[e]
        segs.append((s, e))
        e = s
    return segs[::-1]


# ============================================================================ grouping
def segment_similarity(segs, Sh, fm: dict, voc: np.ndarray, back: np.ndarray | None = None,
                       energy: np.ndarray | None = None) -> np.ndarray:
    """Pairwise similarity of segments (same material ~ 1, unrelated <= 0.3).

    Chord sequence (lag-aligned), instrumentation and timbre, minus penalties for a different
    amount of singing, of backing vocals and of loudness: a verse and a chorus over the same riff
    differ mostly in those."""
    m = len(segs)
    A = fm["inst"]
    T = fm["timbre"]
    out = np.eye(m)
    for i in range(m):
        a0, a1 = segs[i]
        for j in range(i + 1, m):
            b0, b1 = segs[j]
            La, Lb = a1 - a0, b1 - b0
            L = min(La, Lb)
            best = -1.0
            for o in (0, -1, 1):                 # tolerate a 1-bar offset inside the overlap
                ks = [k for k in range(L) if 0 <= b0 + k + o < len(Sh) and b0 <= b0 + k + o < b1]
                if len(ks) >= max(1, L // 2):
                    v = float(np.mean([Sh[a0 + k, b0 + k + o] for k in ks])) - (0.05 if o else 0.0)
                    best = max(best, v)
            harm = best
            ia, ib = A[a0:a1].mean(0), A[b0:b1].mean(0)
            inst = 1.0 - float(np.abs(ia - ib).mean()) * 2.0
            ta, tb = T[a0:a1].mean(0), T[b0:b1].mean(0)
            tim = float(np.dot(ta, tb) / (np.linalg.norm(ta) * np.linalg.norm(tb) + 1e-9))
            dv = abs(float(voc[a0:a1].mean()) - float(voc[b0:b1].mean()))
            pen = 0.6 * max(0.0, dv - 0.2)
            if back is not None:
                pen += 0.5 * max(0.0, abs(float(back[a0:a1].mean()) - float(back[b0:b1].mean())) - 0.25)
            if energy is not None:
                pen += 0.5 * max(0.0, abs(float(energy[a0:a1].mean()) - float(energy[b0:b1].mean())) - 0.15)
            lr = L / max(La, Lb)
            s = (0.55 * harm + 0.25 * inst + 0.2 * tim - pen) * (0.75 + 0.25 * lr)
            out[i, j] = out[j, i] = s
    return out


def group_segments(sim: np.ndarray, thr: float = 0.42) -> list[int]:
    """Average-linkage agglomerative clustering; group ids in order of first appearance."""
    m = len(sim)
    clusters = [[i] for i in range(m)]
    while len(clusters) > 1:
        best, bi, bj = -9.0, -1, -1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                v = float(np.mean([sim[a, b] for a in clusters[i] for b in clusters[j]]))
                if v > best:
                    best, bi, bj = v, i, j
        if best < thr:
            break
        clusters[bi] = clusters[bi] + clusters[bj]
        del clusters[bj]
    gid = [0] * m
    order = sorted(clusters, key=min)
    for g, c in enumerate(order):
        for i in c:
            gid[i] = g
    return gid


# ============================================================================ roles
def _lyric_sim(wa: list, wb: list) -> float | None:
    if len(wa) < 3 or len(wb) < 3:
        return None
    ga = {tuple(wa[i:i + 2]) for i in range(len(wa) - 1)} | set((w,) for w in wa)
    gb = {tuple(wb[i:i + 2]) for i in range(len(wb) - 1)} | set((w,) for w in wb)
    return len(ga & gb) / max(1, min(len(ga), len(gb)))


@dataclass
class SegInfo:
    voc: np.ndarray            # per segment vocal ratio
    back: np.ndarray           # per segment backing-vocal ratio
    energy: np.ndarray         # 0..1 mix level
    lead: np.ndarray           # per segment lead-instrument prominence (guitar/keys), 0..1
    drums: np.ndarray          # per segment drum activity 0..1
    band: np.ndarray           # per segment mean activity of all non-vocal stems
    words: list | None         # per segment word lists (or None)
    lead_voc: np.ndarray | None = None   # per segment lead-vocal ratio (None: not separated)


def seg_info(F: BarFeatures, segs) -> SegInfo:
    act = stem_activity(F)
    voc = F.voc if F.voc is not None else np.zeros(F.n)
    back = F.voc_back if F.voc_back is not None else np.zeros(F.n)
    edb = F.rms_db
    en_bar = (edb - np.percentile(edb, 5)) / (np.percentile(edb, 95) - np.percentile(edb, 5) + 1e-9)
    m = len(segs)
    lead = np.zeros(m)
    for s in LEAD_STEMS:
        if s in F.stems:
            d = F.stems[s]
            med = np.median(d[act[s] > 0.5]) if np.sum(act[s] > 0.5) >= 4 else np.median(d)
            for k, (a, b) in enumerate(segs):
                lead[k] = max(lead[k], float(np.clip((d[a:b].mean() - med) / 6.0, 0, 1)) * act[s][a:b].mean())
    drums = np.array([act["drums"][a:b].mean() if "drums" in act else 0.7 for a, b in segs])
    nonv = [s for s in act if not s.startswith("vocals")]
    band = np.array([np.mean([act[s][a:b].mean() for s in nonv]) if nonv else 0.7 for a, b in segs])
    words = None
    if F.words:
        words = [sum((F.words[k] for k in range(a, b)), []) for a, b in segs]
    return SegInfo(voc=np.array([voc[a:b].mean() for a, b in segs]),
                   back=np.array([back[a:b].mean() for a, b in segs]),
                   energy=np.array([float(np.clip(en_bar[a:b].mean(), 0, 1)) for a, b in segs]),
                   lead=lead, drums=drums, band=band, words=words,
                   lead_voc=(np.array([F.voc_lead[a:b].mean() for a, b in segs])
                             if getattr(F, "voc_lead", None) is not None else None))


def _runs(members) -> int:
    """Number of separate occurrences (maximal runs of consecutive segment indices)."""
    r, prev = 0, None
    for k in sorted(members):
        if prev is None or k != prev + 1:
            r += 1
        prev = k
    return r


def lyric_matrix(info: SegInfo, m: int):
    if info.words is None:
        return None
    L = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(i + 1, m):
            v = _lyric_sim(info.words[i], info.words[j])
            if v is not None:
                L[i, j] = L[j, i] = v
    return L


LYRIC_SAME = 0.55          # bag-of-words(+bigrams) overlap above this: the same words come back
LYRIC_DIFF = 0.30          # below this: different words over the same music


def _instrumental_label(info: SegInfo, ks: list[int], segs) -> tuple[str, float]:
    w = np.array([segs[k][1] - segs[k][0] for k in ks], float)
    drums = float(np.average(info.drums[ks], weights=w))
    band = float(np.average(info.band[ks], weights=w))
    lead = float(np.average(info.lead[ks], weights=w))
    if drums < 0.35 or band < 0.35:
        return "break", 0.65
    if lead > 0.35 and w.sum() >= 4:
        return "solo", 0.45 + 0.3 * min(1.0, lead)
    return "interlude", 0.55


def label_roles(segs, gid, info: SegInfo, debug: dict | None = None, evidence=None):
    """Roles per phrase segment -> (labels, label_conf).

    chorus = the vocal material that comes back most (separate occurrences, same words when the
    lyrics are known), loudest and with the most backing vocals; verse = other vocal material
    (different words over repeated music); prechorus = a short vocal phrase that leads into the
    chorus at least twice; intro / outro = everything before the first / after the last
    verse-or-chorus; instrumental blocks in between = break (band out) / solo (lead instrument
    up) / interlude; a one-off vocal block after the first chorus = bridge."""
    m = len(segs)
    labels: list = [None] * m
    conf = np.full(m, 0.5)
    groups: dict = {}
    for k, g in enumerate(gid):
        groups.setdefault(g, []).append(k)
    is_voc = info.voc >= 0.3
    vocal_idx = [k for k in range(m) if is_voc[k]]
    if not vocal_idx:
        # instrumental piece: intro / numbered interludes / outro
        for k in range(m):
            labels[k] = "intro" if k == 0 and m > 2 else ("outro" if k == m - 1 and m > 2 else "interlude")
        return labels, np.full(m, 0.45)
    first_v = vocal_idx[0]
    L = lyric_matrix(info, m)
    nwords = [len(w) for w in info.words] if info.words is not None else [0] * m
    # words are trusted only where the lead voice carries the phrase (ASR on backing vocals and
    # gang choruses is unreliable)
    has_ly = [bool(L is not None and nwords[k] >= 6 and is_voc[k]
                   and (info.lead_voc is None or info.lead_voc[k] >= 0.5)) for k in range(m)]
    lyrics_ok = sum(has_ly) >= 3

    # ---- chorus candidates: lyric clusters (same words) and repeated vocal music groups
    cands = []
    if lyrics_ok:
        parent = list(range(m))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(m):
            for j in range(i + 1, m):
                if has_ly[i] and has_ly[j] and L[i, j] >= LYRIC_SAME:
                    parent[find(i)] = find(j)
        cl: dict = {}
        for k in range(m):
            if has_ly[k]:
                cl.setdefault(find(k), []).append(k)
        lcl = [sorted(c) for c in cl.values() if len(c) >= 2]
        # a chorus often spans several phrases: chain clusters that always follow each other, when
        # the leading run is a full phrase (>= 8 bars; shorter lead-ins are prechoruses)
        for a in lcl:
            for b in lcl:
                if a is b:
                    continue
                sa = set(a)
                if not all(x - 1 in sa for x in b):
                    continue
                lead_in = []
                for x in b:
                    j = x - 1
                    while j - 1 in sa and j - 1 not in b:
                        j -= 1
                    lead_in.append(segs[x][0] - segs[j][0])
                if min(lead_in) >= 8:
                    parent[find(a[0])] = find(b[0])
        cl = {}
        for k in range(m):
            if has_ly[k]:
                cl.setdefault(find(k), []).append(k)
        cands += [sorted(c) for c in cl.values() if len(c) >= 2]
    for g, mem in groups.items():
        vm = [k for k in mem if is_voc[k]]
        if len(vm) >= 2:
            cands.append(vm)

    def score(mem):
        bars = sum(segs[k][1] - segs[k][0] for k in mem)
        runs = _runs(mem)
        sc = (0.8 * float(np.mean(info.energy[mem])) + 0.5 * float(np.mean(info.back[mem]))
              + 0.15 * float(np.mean(info.voc[mem])) + 0.35 * min(runs, 3))
        if lyrics_ok:
            pairs = [L[a, b] for i, a in enumerate(mem) for b in mem[i + 1:] if not np.isnan(L[a, b])]
            if pairs:
                sc += 1.0 * float(np.mean(pairs)) - 0.8 * float(np.mean(np.array(pairs) < LYRIC_DIFF))
        if min(mem) == first_v:
            sc -= 0.25                       # the first vocal block is usually a verse
        if runs < 2:
            sc -= 0.9                        # a chorus comes back after other material
        if bars < 4:
            sc -= 0.5
        return sc

    chorus: set = set()
    margin = 0.0
    if cands:
        sc = sorted(((score(c), i) for i, c in enumerate(cands)), reverse=True)
        if debug is not None:
            debug["chorus_candidates"] = [(round(s, 2), [int(segs[k][0]) for k in cands[i]]) for s, i in sc]
        best = cands[sc[0][1]]
        others = [s for s, i in sc[1:] if not set(cands[i]) & set(best)]
        margin = sc[0][0] - (others[0] if others else sc[0][0] - 0.8)
        if _runs(best) >= 2 or len(cands) == 1:
            chorus = set(best)
    if chorus:
        # music-group mates of chorus phrases join unless their words say otherwise
        chorus_ly = [c for c in chorus if has_ly[c]]
        for g, mem in groups.items():
            if not any(k in chorus for k in mem):
                continue
            for k in mem:
                if k in chorus or not is_voc[k]:
                    continue
                contra = bool(lyrics_ok and has_ly[k] and chorus_ly
                              and all(np.isnan(L[k, c]) or L[k, c] < LYRIC_DIFF + 0.05 for c in chorus_ly))
                if not contra:
                    chorus.add(k)
        # a vocal phrase that repeats its words and always follows a chorus phrase is chorus too
        if lyrics_ok:
            for k in range(m):
                if k in chorus or not has_ly[k] or k - 1 not in chorus:
                    continue
                twins = [j for j in range(m)
                         if j != k and has_ly[j] and not np.isnan(L[k, j]) and L[k, j] >= LYRIC_SAME]
                if twins and all(j - 1 in chorus for j in twins):
                    chorus.add(k)
        # a long, equally loud vocal group glued to the chorus every time is the other half of it
        # (short ones in front of it are prechoruses, handled below)
        ch_en = float(np.mean(info.energy[sorted(chorus)]))
        for mem in list(groups.values()) + cands:
            vm = [k for k in mem if is_voc[k] and k not in chorus]
            if len(vm) < 2:
                continue
            glued = [k for k in vm if (k + 1 in chorus or k - 1 in chorus or k + 1 in vm or k - 1 in vm)]
            runs = []
            for k in sorted(vm):
                if runs and k == runs[-1][-1] + 1:
                    runs[-1].append(k)
                else:
                    runs.append([k])
            touching = [r for r in runs if r[0] - 1 in chorus or r[-1] + 1 in chorus]
            run_bars = [segs[r[-1]][1] - segs[r[0]][0] for r in touching]
            if len(touching) < 2 or len(touching) < len(runs) or min(run_bars) < 8 or len(glued) < len(vm):
                continue
            if float(np.mean(info.energy[vm])) < ch_en - 0.12:
                continue
            if lyrics_ok:
                pairs = [L[a, b] for i, a in enumerate(vm) for b in vm[i + 1:] if not np.isnan(L[a, b])]
                if pairs and float(np.max(pairs)) < LYRIC_SAME:
                    continue                 # different words each time: a verse leading in
            chorus.update(vm)
        lyr = [L[a, b] for a in chorus_ly for b in chorus_ly if a < b and not np.isnan(L[a, b])]
        c = 0.4 + 0.4 * min(1.0, max(0.0, margin) / 0.8) + (0.2 * float(np.mean(lyr)) if lyr else 0.0)
        vbars = sum(segs[k][1] - segs[k][0] for k in vocal_idx)
        if sum(segs[k][1] - segs[k][0] for k in chorus) > 0.6 * vbars:
            c *= 0.75                        # "everything is chorus" is rarely right
        for k in chorus:
            labels[k] = "chorus"
            conf[k] = min(1.0, c)
    ch_idx = sorted(chorus)
    first_ch = ch_idx[0] if ch_idx else m
    last_ch = ch_idx[-1] if ch_idx else -1

    # ---- prechorus: short vocal phrases leading into the chorus (>= 2 times, same material)
    for g, mem in groups.items():
        leads = [k for k in mem if labels[k] is None and is_voc[k] and k + 1 < m and labels[k + 1] == "chorus"
                 and segs[k][1] - segs[k][0] <= 6 and segs[k + 1][0] == segs[k][1]]
        if len(leads) >= 2:
            for k in leads:
                labels[k] = "prechorus"
                conf[k] = 0.5 + 0.1 * min(3, len(leads))

    # ---- verse: vocal material whose music repeats (or whose words do not), between intro and outro
    verse_groups = set()
    for g, mem in groups.items():
        free = [k for k in mem if labels[k] is None and is_voc[k]]
        if len(free) >= 2 and _runs(free) >= 2:        # comes back after other material
            verse_groups.add(g)
    core = [k for k in range(m) if labels[k] in ("chorus", "prechorus")
            or (labels[k] is None and is_voc[k] and gid[k] in verse_groups)]
    if not core:
        core = vocal_idx
    first_core, last_core = core[0], core[-1]
    for k in range(m):
        if labels[k] is not None or not is_voc[k] or k < first_core or k > last_core:
            continue
        if gid[k] in verse_groups:
            diff = lyrics_ok and has_ly[k] and all(np.isnan(L[k, j]) or L[k, j] < LYRIC_DIFF
                                                   for j in range(m) if j != k and has_ly[j])
            labels[k], conf[k] = "verse", 0.6 + (0.25 if diff else 0.0)
        elif first_ch < k < last_ch and len(groups[gid[k]]) == 1:
            labels[k], conf[k] = "bridge", 0.5
        else:
            labels[k], conf[k] = "verse", 0.45

    # ---- before the first / after the last verse-or-chorus: intro / outro
    for k in range(m):
        if labels[k] is None and k < first_core:
            labels[k], conf[k] = "intro", 0.85 - 0.3 * float(info.voc[k])
        elif labels[k] is None and k > last_core:
            labels[k], conf[k] = "outro", 0.8 - 0.3 * float(info.voc[k])
    # ---- instrumental blocks in between, labelled as a whole
    k = 0
    while k < m:
        if labels[k] is not None:
            k += 1
            continue
        j = k
        while j < m and labels[j] is None:
            j += 1
        # split the block where the music clearly changes (drums out, then the riff, ...)
        subs = [[k]]
        for i in range(k + 1, j):
            sub_bars = segs[subs[-1][-1]][1] - segs[subs[-1][0]][0]
            if evidence is not None and evidence[i] >= STRONG_BOUNDARY and sub_bars >= 4:
                subs.append([i])
            else:
                subs[-1].append(i)
        for block in subs:
            lab, c = _instrumental_label(info, block, segs)
            for i in block:
                labels[i], conf[i] = lab, c
        k = j
    return labels, np.clip(conf, 0, 1)


# ============================================================================ assembly
def group_cohesion(sim: np.ndarray, gid: list[int]) -> np.ndarray:
    m = len(gid)
    out = np.full(m, 0.5)
    for i in range(m):
        same = [sim[i, j] for j in range(m) if j != i and gid[j] == gid[i]]
        other = [sim[i, j] for j in range(m) if gid[j] != gid[i]]
        if same:
            out[i] = float(np.clip(0.5 + (np.mean(same) - (max(other) if other else 0.0)) * 1.5, 0, 1))
        else:
            out[i] = float(np.clip(0.6 - (max(other) if other else 0.0) * 0.5, 0, 1))
    return out


# Harmonix practice-section lengths (share of 1515 sections in 115 charts): log(share / share(8)).
SECTION_PRIOR = {2: -4.2, 3: -4.5, 4: -1.3, 5: -3.0, 6: -2.15, 7: -3.3, 8: 0.0, 9: -2.7, 10: -2.1, 11: -3.3,
                 12: -2.2, 13: -4.5, 14: -3.5, 15: -3.9, 16: -2.0, 17: -4.8, 18: -4.2, 19: -4.8, 20: -4.2}
SPLIT_COST = 1.0               # extra cost of cutting one run of phrases into two practice sections


def section_prior(L: int) -> float:
    if L in SECTION_PRIOR:
        return SECTION_PRIOR[L]
    if L < 2:
        return -5.0
    return -6.0 - 0.3 * (L - 21)               # > 20 bars: < 1 % of Harmonix sections


def split_run(lengths: list[int]) -> list[int]:
    """Best cut of consecutive phrase lengths into sections (indices where sections start)."""
    n = len(lengths)
    pos = np.concatenate([[0], np.cumsum(lengths)])
    best = np.full(n + 1, -np.inf)
    arg = np.zeros(n + 1, int)
    best[0] = 0.0
    for e in range(1, n + 1):
        for s in range(e):
            v = best[s] + section_prior(int(pos[e] - pos[s])) - (SPLIT_COST if s > 0 else 0.0)
            if v > best[e]:
                best[e], arg[e] = v, s
    cuts, e = [], n
    while e > 0:
        cuts.append(int(arg[e]))
        e = arg[e]
    return sorted(cuts)


def merge_phrases(segs, labels, gid, conf, evidence=None, lyrics=None):
    """Consecutive phrases with one role -> practice sections.

    Runs of same-role phrases are cut at strong boundaries and where a chorus starts over (same
    material, >= 8 bars, the same words when they are known: the next numbered chorus); each run
    is then cut on phrase boundaries into the section lengths Harmonix uses (8 >> 4 > 16/12/10/6).
    Sections after the first of a run are continuations (same number, next letter: verse_1a,
    verse_1b). Returns [{s, e, label, phrases[], groups[], confs[], cont, first}]"""
    runs = []                                  # [[k...], new_number]
    for k, ((s, e), lab, g) in enumerate(zip(segs, labels, gid)):
        cur = runs[-1] if runs else None
        same = bool(cur and labels[cur[0][0]] == lab)
        if same:
            c0 = cur[0][0]
            run_bars = segs[cur[0][-1]][1] - segs[c0][0]
            repeat = bool(lab == "chorus" and g == gid[c0] and run_bars >= 8 and e - s >= 8)
            if repeat and lyrics is not None:
                v = lyrics[c0, k]
                repeat = bool(np.isnan(v) or v >= LYRIC_SAME)
            strong = bool(evidence is not None and evidence[k] >= STRONG_BOUNDARY and run_bars >= 4)
            if repeat or strong:
                runs.append([[k], repeat])
                continue
            cur[0].append(k)
        else:
            runs.append([[k], True])
    out = []
    for ks, new_number in runs:
        lens = [segs[k][1] - segs[k][0] for k in ks]
        cuts = split_run(lens) if sum(lens) > 8 else [0]
        cuts = cuts + [len(ks)]
        for j in range(len(cuts) - 1):
            part = ks[cuts[j]:cuts[j + 1]]
            out.append({"s": segs[part[0]][0], "e": segs[part[-1]][1], "label": labels[part[0]],
                        "phrases": [segs[k][0] for k in part], "groups": [gid[k] for k in part],
                        "confs": [conf[k] for k in part], "phrase_len": lens[cuts[j]],
                        "cont": bool(j > 0 or not new_number), "first": part[0]})
    return out


RUN_CAPACITY = {"intro": 5, "outro": 4, "verse": 6, "solo": 8}     # letters available in the RB3 list


def fold_tail(secs: list[dict], max_bars: int = 2) -> list[dict]:
    """The last chord ringing out (<= 2 bars) belongs to the outro before it."""
    if len(secs) >= 2 and secs[-1]["e"] - secs[-1]["s"] <= max_bars and secs[-2]["label"] == "outro" \
            and secs[-1]["label"] == "outro" and secs[-1]["e"] - secs[-2]["s"] <= MAX_SECTION_BARS:
        a, b = secs[-2], secs.pop()
        a["e"] = b["e"]
        for key in ("phrases", "groups", "confs"):
            a[key] = a[key] + b[key]
    return secs


def cap_runs(secs: list[dict]) -> list[dict]:
    """A run of continuation sections (intro_a, intro_b, ...) longer than the letters the practice
    list offers is shortened by merging the adjacent pair with the fewest bars."""
    i = 0
    while i < len(secs):
        j = i + 1
        while j < len(secs) and secs[j]["label"] == secs[i]["label"] and secs[j].get("cont"):
            j += 1
        cap = RUN_CAPACITY.get(secs[i]["label"], 4)
        while j - i > cap:
            k = min(range(i, j - 1), key=lambda x: secs[x + 1]["e"] - secs[x]["s"])
            a, b = secs[k], secs[k + 1]
            a["e"] = b["e"]
            for key in ("phrases", "groups", "confs"):
                a[key] = a[key] + b[key]
            del secs[k + 1]
            j -= 1
        i = j
    return secs


def _valid_names() -> set:
    try:
        from rb3f.validate import valid_section_names

        return set(valid_section_names() or ())
    except Exception:  # pragma: no cover - validate is owned elsewhere
        return set()


def number_sections(labels: list[str], cont: list[bool] | None = None) -> list:
    """Role labels -> practice-section names from the RB3 list.

    verse / chorus / prechorus are numbered by occurrence (verse_1, verse_2 ...); a section that
    continues the previous one (cont) gets letters (verse_1a, verse_1b). intro / outro get letters
    when there are several (intro_a, intro_b). Others are plain when unique, numbered otherwise.
    `section` (neutral) entries come back as None for the caller to fill."""
    from collections import Counter

    cont = cont or [False] * len(labels)
    names = _valid_names()
    occ, occ_count, runs = [], Counter(), []
    for i, lab in enumerate(labels):
        if cont[i] and i and labels[i - 1] == lab:
            occ.append(occ[-1])
            runs[-1].append(i)
        else:
            occ_count[lab] += 1
            occ.append(occ_count[lab])
            runs.append([i])
    run_pos = {}
    for r in runs:
        for j, i in enumerate(r):
            run_pos[i] = (len(r), j)
    totals = Counter(labels)
    letters = "abcdefghijk"
    out = []
    for i, lab in enumerate(labels):
        if lab == "section":
            out.append(None)
            continue
        base = PRC_BASE.get(lab, "verse")
        n_run, j = run_pos[i]
        num = min(occ[i], 9)
        let = letters[min(j, RUN_CAPACITY.get(lab, 4) - 1)] if n_run > 1 else ""
        if lab in ("intro", "outro"):
            k = sum(1 for x in labels[:i] if x == lab)
            cands = [f"prc_{base}" if totals[lab] == 1
                     else f"prc_{base}_{letters[min(k, RUN_CAPACITY[lab] - 1)]}"]
        elif lab in ("verse", "chorus", "prechorus") or occ_count[lab] > 1:
            if occ[i] > 9:                       # the list stops at _9: continue as _9b, _9c, _9d
                cands = [f"prc_{base}_9{letters[min(occ[i] - 9, 3)]}"]
            else:
                cands = [f"prc_{base}_{num}{let}", f"prc_{base}_{num}"]
        else:
            cands = [f"prc_{base}" + (f"_{let}" if let else ""), f"prc_{base}"]
        cands.append(f"prc_{base}")
        out.append(next((c for c in cands if not names or c in names), cands[-1]))
    return out


def neutral_names(groups: list[int]) -> list[str]:
    """Neutral practice names by material: first group -> prc_a1, prc_a2 ..., next -> prc_b1 ..."""
    letters = "abcdefghijk"
    order: dict = {}
    seen: dict = {}
    out = []
    for g in groups:
        if g not in order:
            order[g] = len(order)
        L = letters[min(order[g], len(letters) - 1)]
        seen[L] = seen.get(L, 0) + 1
        out.append(f"prc_{L}{min(seen[L], 9)}")
    return out


def phrase_phase(b: np.ndarray, period: int = 8, start: int = 0) -> int:
    """Grid offset (0..period-1) whose bar lines collect the most boundary evidence."""
    n = len(b)
    best, arg = -1.0, 0
    for o in range(period):
        idx = [k for k in range(start + o, n, period) if k > 0]
        v = float(np.mean(b[idx])) if idx else 0.0
        if v > best:
            best, arg = v, o
    return arg


def fallback_grid(F: BarFeatures, b: np.ndarray, period: int = 8):
    """Neutral 8-bar grid aligned to the detected phrase phase; intro/outro kept when instrumental."""
    n = F.n
    voc = F.voc if F.voc is not None else np.zeros(n)
    first_v = next((k for k in range(n) if voc[k] > 0.4), n)
    last_v = max((k for k in range(n) if voc[k] > 0.4), default=-1)
    o = phrase_phase(b, period)
    cuts = sorted({k for k in range(o, n, period) if 0 < k < n})
    # intro: instrumental opening up to the grid line at/just before the first vocal bar
    intro_end = max([c for c in cuts if c <= first_v] or [0])
    if intro_end and first_v - intro_end > 2:
        cuts.append(first_v - (first_v - intro_end) % 2)
    cuts = sorted(set(c for c in cuts if 0 < c < n))
    edges = [0] + cuts + [n]
    out = []
    for s, e in zip(edges[:-1], edges[1:]):
        if e - s < 3 and out:              # glue a stub to the previous block
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    labs = []
    for s, e in out:
        if voc[s:e].mean() < 0.15 and e <= first_v + 1:
            labs.append("intro")
        elif voc[s:e].mean() < 0.15 and s >= last_v:
            labs.append("outro")
        else:
            labs.append("section")
    return out, labs


def _section_dicts(F, b, secs, conf_sec, neutral_flags, prc, groups, en_bars):
    out = []
    for k, sec in enumerate(secs):
        s, e = sec["s"], sec["e"]
        voc = F.voc if F.voc is not None else np.zeros(F.n)
        out.append({"t0": round(float(F.t0[s]), 3), "t1": round(float(F.t1[e - 1]), 3), "label": sec["label"],
                    "group": int(groups[k]), "energy": round(float(np.mean(en_bars[s:e])), 3),
                    "bar0": int(F.bars[s]), "bars": int(e - s), "vocal_ratio": round(float(voc[s:e].mean()), 2),
                    "confidence": round(float(conf_sec[k]), 2), "prc": prc[k],
                    "phrases": [int(F.bars[p]) for p in sec["phrases"]], "neutral": bool(neutral_flags[k])})
    return out


def _bar_energy(F: BarFeatures) -> np.ndarray:
    edb = F.rms_db
    return np.clip((edb - np.percentile(edb, 5)) / (np.percentile(edb, 95) - np.percentile(edb, 5) + 1e-9), 0, 1)


def assemble(F: BarFeatures, b, segs, labels, gid, lconf, sim, lyrics=None) -> tuple[list[dict], float]:
    """Phrases -> section dicts with confidence, practice names and neutral fallbacks."""
    coh = group_cohesion(sim, gid) if len(segs) > 1 else np.ones(len(segs))
    bconf = np.array([1.0 if s == 0 else float(np.clip(b[s] / 0.7, 0, 1)) for s, _e in segs])
    seg_conf = 0.45 * lconf + 0.25 * bconf + 0.30 * coh
    ev = np.array([b[s] for s, _e in segs])
    secs = cap_runs(fold_tail(merge_phrases(segs, labels, gid, seg_conf, evidence=ev, lyrics=lyrics)))
    conf_sec = []
    groups = []
    for sec in secs:
        bars = [pe - ps for ps, pe in segs if sec["s"] <= ps < sec["e"]]
        c = float(np.average(sec["confs"], weights=bars))
        c *= 0.85 + 0.15 * F.grid_conf                 # an unsteady beat grid lowers everything
        conf_sec.append(c)
        wsum: dict = {}                                # majority material of the section
        for (ps, pe), g in zip(segs, gid):
            if sec["s"] <= ps < sec["e"]:
                wsum[g] = wsum.get(g, 0) + (pe - ps)
        groups.append(max(wsum, key=wsum.get))
    bars_total = sum(sec["e"] - sec["s"] for sec in secs)
    song_conf = float(sum(c * (sec["e"] - sec["s"]) for c, sec in zip(conf_sec, secs)) / max(1, bars_total))
    neutral = [c < NEUTRAL_BELOW and sec["label"] not in ("intro", "outro") for c, sec in zip(conf_sec, secs)]
    for sec, nflag in zip(secs, neutral):
        if nflag:
            sec["label"] = "section"
    prc = number_sections([sec["label"] for sec in secs], [sec.get("cont", False) for sec in secs])
    it = iter(neutral_names([g for g, nflag in zip(groups, neutral) if nflag]))
    prc = [p if p is not None else next(it) for p in prc]
    return _section_dicts(F, b, secs, conf_sec, neutral, prc, groups, _bar_energy(F)), song_conf


def analyse_phrases(F: BarFeatures, debug: dict | None = None):
    """Evidence, phrase segmentation, groups and roles (no assembly)."""
    fm = feature_matrices(F)
    b, comp, S, Sh = boundary_evidence(F, fm)
    segs = dp_segment(b)
    voc = F.voc if F.voc is not None else np.zeros(F.n)
    sim = segment_similarity(segs, Sh, fm, voc, F.voc_back, _bar_energy(F))
    gid = group_segments(sim)
    info = seg_info(F, segs)
    labels, lconf = label_roles(segs, gid, info, debug=debug, evidence=np.array([b[s] for s, _e in segs]))
    return {"fm": fm, "b": b, "components": comp, "Sh": Sh, "segs": segs, "sim": sim, "gid": gid,
            "info": info, "labels": labels, "lconf": lconf}


def segment_features(F: BarFeatures, force_fallback: bool = False) -> dict:
    """Pure part of the analysis (testable on synthetic BarFeatures).
    -> {"sections": [...], "confidence": song confidence, "fallback": bool, "phrases": [...]}"""
    n = F.n
    if n < 4:
        return {"sections": [{"t0": round(float(F.t0[0]), 3) if n else 0.0,
                              "t1": round(float(F.t1[-1]), 3) if n else 0.0, "label": "section", "group": 0,
                              "energy": 1.0, "bar0": int(F.bars[0]) if n else 1, "bars": n, "vocal_ratio": 0.0,
                              "confidence": 0.0, "prc": "prc_a1", "phrases": [int(F.bars[0])] if n else [],
                              "neutral": True}], "confidence": 0.0, "fallback": True, "phrases": [], "evidence": {}}
    A = analyse_phrases(F)
    b, segs, gid, labels = A["b"], A["segs"], A["gid"], A["labels"]
    sections, song_conf = assemble(F, b, segs, labels, gid, A["lconf"], A["sim"],
                                   lyrics=lyric_matrix(A["info"], len(segs)))
    phrases = [{"bar0": int(F.bars[s]), "bars": int(e - s), "group": int(g), "role": lab,
                "evidence": round(float(b[s]), 2)} for (s, e), g, lab in zip(segs, gid, labels)]
    fallback = force_fallback or song_conf < FALLBACK_BELOW
    if fallback:
        voc = F.voc if F.voc is not None else np.zeros(n)
        gsegs, glabs = fallback_grid(F, b)
        gsim = segment_similarity(gsegs, A["Sh"], A["fm"], voc, F.voc_back, _bar_energy(F))
        ggid = group_segments(gsim, thr=0.5)
        secs = [{"s": s, "e": e, "label": lab, "phrases": [s], "groups": [g], "confs": [song_conf]}
                for (s, e), lab, g in zip(gsegs, glabs, ggid)]
        prc = number_sections([x["label"] for x in secs])
        nn = iter(neutral_names([g for g, x in zip(ggid, secs) if x["label"] == "section"]))
        prc = [p if p is not None else next(nn) for p in prc]
        sections = _section_dicts(F, b, secs, [song_conf] * len(secs), [x["label"] == "section" for x in secs],
                                  prc, ggid, _bar_energy(F))
    return {"sections": sections, "confidence": round(song_conf, 3), "fallback": bool(fallback), "phrases": phrases,
            "evidence": {k: [round(float(x), 3) for x in v] for k, v in {"total": b, **A["components"]}.items()}}


def segment(slug_paths, beats, music_start, music_end, vocal_spans, guitar_db=None, return_all: bool = False):
    """sections.json entries for one song (see module docstring). `guitar_db` is ignored (kept for
    the old signature); stem levels are measured here. With return_all, the whole analysis dict."""
    import json

    p = slug_paths

    def lj(path):
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        except Exception:
            return None

    stems_json = lj(p.analysis / "stems.json")
    vocals_json = lj(p.analysis / "vocals.json")
    bg = lj(p.beatgrid) or {}
    gconf = float((bg.get("confidence") or {}).get("overall", 1.0) or 1.0)
    F = extract_features(p, beats, music_start, music_end, vocal_spans, stems_json, vocals_json, gconf)
    res = segment_features(F)
    return res if return_all else res["sections"]
