"""Group words into RB3 phrases (about one breath) and attach singer hints.

Dynamic programming over the breaks between consecutive words (never mid-word):
cost(phrase) = length term (target ~8 beats, corpus p50 7.8, p10 4.4, p90 13.5)
             - gap reward at the break (longer silences are better places to breathe)
             - lyric-line / stanza reward (lyrics.txt mode) + penalty for breaking inside a line
             - singer-change reward (voice timbre / register differs across the gap)
Gaps longer than HARD_GAP always break.

Singer hints: per-phrase voice features (median pitch + mean MFCC of the lead stem) are
clustered; the hint is "v<k>-<register>" (register low/mid/high from the phrase median pitch).
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import HOP

TARGET_BEATS = 8.0
MAX_BEATS = 17.0
MIN_BEATS = 1.5
HARD_GAP = 1.6          # s
MAX_SEC = 9.0
SINGER_D = 1.0          # voice-feature distance (pitch/12 + MFCC/20) that counts as a probable singer change
SIGMA = 1.25            # beats
PHRASE_COST = 1.0
GAP_UNIT = 0.35         # s of rest worth one cost unit at a break


def beat_pos_fn(beat_times: np.ndarray):
    idx = np.arange(len(beat_times), dtype=float)

    def f(t):
        return np.interp(t, beat_times, idx)
    return f


def word_features(words: list[dict], mfcc: np.ndarray | None, midi: np.ndarray) -> list[np.ndarray | None]:
    out = []
    for w in words:
        a, b = int(w["t0"] / HOP), int(w["t1"] / HOP) + 1
        seg = midi[a:b]
        v = ~np.isnan(seg)
        if v.sum() < 5:
            out.append(None)
            continue
        w["_med"] = float(np.median(seg[v]))
        f = [w["_med"] / 12.0]
        if mfcc is not None:
            m = mfcc[:, a:b][:, v[: mfcc[:, a:b].shape[1]]] if mfcc.shape[1] >= b else mfcc[:, a:min(b, mfcc.shape[1])]
            if m.size:
                f.extend((m.mean(axis=1)[1:13] / 20.0).tolist())
        out.append(np.array(f))
    return out


def group(words: list[dict], beat_times: np.ndarray, feats: list | None = None,
          beats_per_bar: int = 4) -> list[list[int]]:
    n = len(words)
    if n == 0:
        return []
    bpb = float(beats_per_bar)
    PERIODS = ((2 * bpb, 0.0), (bpb, 1.5), (3 * bpb, 1.5), (4 * bpb, 3.0), (1.5 * bpb, 2.0))
    bp = beat_pos_fn(beat_times)
    starts = np.array([bp(w["t0"]) for w in words])
    ends = np.array([bp(w["t1"]) for w in words])
    gaps = np.array([words[i + 1]["t0"] - words[i]["t1"] for i in range(n - 1)] + [10.0])

    def break_reward(i):           # break after word i
        g = gaps[i]
        r = min(g, 1.2) / GAP_UNIT
        if words[i + 1 if i + 1 < n else i].get("line") is not None and i + 1 < n:
            if words[i + 1]["line"] != words[i]["line"]:
                r += 4.0 + (3.0 if words[i + 1].get("stanza") else 0.0)
            else:
                r -= 3.0
        if feats is not None and i + 1 < n and feats[i] is not None and feats[i + 1] is not None and g > 0.12:
            d = float(np.linalg.norm(feats[i] - feats[i + 1]))
            if d > SINGER_D:
                r += min(2.5, (d - SINGER_D) * 3)
        if words[i].get("text", "").endswith(("?", "!")):
            r += 1.0
        return r

    rew = np.array([break_reward(i) for i in range(n)])

    def len_cost(i, j):
        """Phrase words[i:j]. Charted phrases are metrically regular: the *period* (first word
        to the next phrase's first word) is mostly one or two bars - measured on Harmonix charts
        (phrase p50 7.8 beats). Sung length is used for the last phrase before a long rest."""
        sung = ends[j - 1] - starts[i]
        if j < n and gaps[j - 1] < HARD_GAP:
            P = starts[j] - starts[i]
        else:
            P = sung + 0.5
        c = min(w + ((P - T) / SIGMA) ** 2 for T, w in PERIODS)
        if sung > MAX_BEATS:
            c += (sung - MAX_BEATS) * 1.5
        if sung < MIN_BEATS:
            c += (MIN_BEATS - sung) * 2.0
        return c, sung

    INF = 1e18
    best = np.full(n + 1, INF)
    prev = np.full(n + 1, -1, dtype=int)
    best[0] = 0.0
    for j in range(1, n + 1):                 # phrase = words[i:j]
        for i in range(j - 1, -1, -1):
            if i < j - 1 and gaps[i] > HARD_GAP:          # a phrase cannot contain a hard gap
                break
            sec = words[j - 1]["t1"] - words[i]["t0"]
            c, sung = len_cost(i, j)
            if (sung > MAX_BEATS * 1.6 or sec > MAX_SEC * 1.5) and i < j - 1:
                break
            if sec > MAX_SEC:
                c += (sec - MAX_SEC) * 2.0
            c += PHRASE_COST
            c -= rew[j - 1]
            if best[i] + c < best[j]:
                best[j] = best[i] + c
                prev[j] = i
    out = []
    j = n
    while j > 0:
        i = prev[j]
        out.append(list(range(i, j)))
        j = i
    return out[::-1]


def register(m: float | None) -> str:
    if m is None:
        return "unk"
    return "low" if m < 57 else ("mid" if m < 64 else "high")


def singer_hints(phrases: list[dict], feats_by_phrase: list[np.ndarray | None],
                 word_feats: list[list[np.ndarray | None]] | None = None, max_k: int = 6) -> dict:
    """Cluster phrase voice features (median pitch + mean MFCC, standardised; pitch weighted x2)
    into 1..max_k voices (Ward linkage, k by silhouette, 1 voice if no k scores >= 0.25).
    Voices are numbered from the lowest median pitch: hint "v<k>-<register>".
    With `word_feats`, each word is assigned to the nearest voice centroid and each phrase gets
    `singer_mix` = share of its words that sound like a different voice (singer change inside
    a phrase)."""
    idx = [i for i, f in enumerate(feats_by_phrase) if f is not None]
    for ph in phrases:
        ph["singer_hint"] = None
    if len(idx) < 4:
        for i in idx:
            phrases[i]["singer_hint"] = f"v1-{register(phrases[i].get('median_pitch'))}"
        return {"k": 1 if idx else 0}
    X = np.array([feats_by_phrase[i] for i in idx])
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    w = np.ones(X.shape[1])
    w[0] = 2.0
    Z = (X - mu) / sd * w
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    best_k, best_s, best_lab = 1, 0.25, np.zeros(len(idx), int)
    for k in range(2, min(max_k, len(idx) - 1) + 1):
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
        if min(np.bincount(lab)) < 2:
            continue
        s = float(silhouette_score(Z, lab))
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    # order voices by median pitch
    med = {c: float(np.median([X[j, 0] for j in range(len(idx)) if best_lab[j] == c])) for c in set(best_lab)}
    order = {c: r for r, c in enumerate(sorted(med, key=med.get))}
    cents = {order[c]: Z[best_lab == c].mean(axis=0) for c in set(best_lab)}
    for j, i in enumerate(idx):
        phrases[i]["singer_hint"] = f"v{order[best_lab[j]] + 1}-{register(phrases[i].get('median_pitch'))}"
        phrases[i]["_voice"] = order[best_lab[j]]
    if word_feats is not None and best_k > 1:
        for i, ph in enumerate(phrases):
            wf = [f for f in word_feats[i] if f is not None]
            if not wf or "_voice" not in ph:
                continue
            zs = (np.array(wf) - mu) / sd * w
            near = [min(cents, key=lambda c: float(np.linalg.norm(z - cents[c]))) for z in zs]
            ph["singer_mix"] = round(float(np.mean([v != ph["_voice"] for v in near])), 2)
    for ph in phrases:
        ph.pop("_voice", None)
    return {"k": best_k, "silhouette": round(best_s, 3)}
