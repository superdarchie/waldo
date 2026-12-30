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


# Cost model (round 5; tuned on the 115 Harmonix charts' own word timing, see VOCALS_NOTES §12;
# SENT_REWARD raised to 2.5 in round 7 against the owner's lyric line breaks on five of our songs,
# recognition-path line-break F1 0.597 -> 0.637, see §14):
# breaks follow rests first - a rest is worth REST_W cost units at REST_FULL s and more up to
# REST_CAP - a break on a rest shorter than CUT_GAP cuts a sung line (CUT_COST), and the bar grid
# is only a gentle prior on the phrase *period* (start to next start).
PARAMS = {
    "REST_W": 5.0, "REST_FULL": 0.6, "REST_MIN": 0.1, "REST_W2": 1.0, "REST_CAP": 1.6,
    "CUT_GAP": 0.1, "CUT_COST": 3.0,
    "LEN_W": 0.5, "SIGMA": 1.25,
    "LINE_REWARD": 8.0, "STANZA_REWARD": 3.0, "INLINE_COST": 6.0, "INLINE_FREE_GAP": 1.5,
    "SEG_REWARD": 1.0, "SENT_REWARD": 2.5, "QE_REWARD": 1.0,
    "TINY_COST": 2.0, "TINY_SYL": 2, "LONG_BEATS": 12.0, "LONG_W": 1.0,
    "PHRASE_COST": 1.5,
}


def rest_reward(g: float, P: dict = PARAMS) -> float:
    """Reward for a phrase break on a sung rest of g seconds (negative below CUT_GAP)."""
    if g < P["CUT_GAP"]:
        return -P["CUT_COST"]
    r = P["REST_W"] * min(1.0, max(0.0, (g - P["REST_MIN"]) / (P["REST_FULL"] - P["REST_MIN"])))
    r += P["REST_W2"] * min(1.0, max(0.0, (g - P["REST_FULL"]) / (P["REST_CAP"] - P["REST_FULL"])))
    return r


def _syl_count(w: dict) -> int:
    return len(w["syllables"]) if w.get("syllables") else 1


def group(words: list[dict], beat_times: np.ndarray, feats: list | None = None,
          beats_per_bar: int = 4, params: dict | None = None, bias: dict | None = None) -> list[list[int]]:
    """Breath-length phrases over the words (never mid-word). `bias` maps a word index i to an
    extra reward for a break after word i (repetition consistency pass)."""
    P = {**PARAMS, **(params or {})}
    n = len(words)
    if n == 0:
        return []
    bpb = float(beats_per_bar)
    PERIODS = ((2 * bpb, 0.0), (bpb, 1.5), (3 * bpb, 1.5), (4 * bpb, 3.0), (1.5 * bpb, 2.0))
    bp = beat_pos_fn(beat_times)
    starts = np.array([bp(w["t0"]) for w in words])
    ends = np.array([bp(w["t1"]) for w in words])
    gaps = np.array([words[i + 1]["t0"] - words[i]["t1"] for i in range(n - 1)] + [10.0])
    syl = np.cumsum([0] + [_syl_count(w) for w in words])
    has_lines = any(w.get("line") is not None for w in words)

    def break_reward(i):           # break after word i
        if i + 1 >= n:
            return 0.0
        g = gaps[i]
        # the rest heard in the audio (unvoiced / quiet frames at the word boundary, see
        # words.rest_evidence) - word ends are extended through voicing, which hides breaths
        g_r = max(g, float(words[i].get("rest_after") or 0.0))
        r = rest_reward(g_r, P)
        a, b = words[i], words[i + 1]
        if has_lines and a.get("line") is not None and b.get("line") is not None:
            if b["line"] != a["line"]:
                r += P["LINE_REWARD"] + (P["STANZA_REWARD"] if b.get("stanza") else 0.0) + max(0.0, -r)
            elif g < P["INLINE_FREE_GAP"]:
                r -= P["INLINE_COST"]        # a supplied line is split only at a long pause
        else:
            if a.get("seg") is not None and b.get("seg") is not None and a["seg"] != b["seg"] and g > 0.05:
                r += P["SEG_REWARD"]         # the recogniser started a new segment here
            if b.get("sent_start") and g > 0.05:
                r += P["SENT_REWARD"]
        if feats is not None and feats[i] is not None and feats[i + 1] is not None and g > 0.12:
            d = float(np.linalg.norm(feats[i] - feats[i + 1]))
            if d > SINGER_D:
                r += min(2.5, (d - SINGER_D) * 3)
        if a.get("text", "").endswith(("?", "!")):
            r += P["QE_REWARD"]
        if (a.get("route") == "pitch") != (b.get("route") == "pitch"):
            r += 3.0                # placeholder vocables and real words: separate phrases where possible
        if bias:
            r += bias.get(i, 0.0)
        return r

    rew = np.array([break_reward(i) for i in range(n)])
    # duets: a phrase belongs to one singer (words carry "singer" only in duet songs)
    sbreak = [words[i].get("singer") != words[i + 1].get("singer") for i in range(n - 1)] + [False]

    def len_cost(i, j):
        """Phrase words[i:j]: a gentle prior on the period (first word to the next phrase's first
        word; Harmonix p50 7.8 beats, mostly one or two bars), sung length for the last phrase
        before a long rest."""
        sung = ends[j - 1] - starts[i]
        if j < n and gaps[j - 1] < HARD_GAP:
            Pd = starts[j] - starts[i]
        else:
            Pd = sung + 0.5
        c = P["LEN_W"] * min(w + ((Pd - T) / P["SIGMA"]) ** 2 for T, w in PERIODS)
        if sung > MAX_BEATS:
            c += (sung - MAX_BEATS) * 1.5
        if sung > P["LONG_BEATS"]:                # Harmonix: 2 % of phrases are longer than 13.5 beats
            c += (sung - P["LONG_BEATS"]) * P["LONG_W"]
        if sung < MIN_BEATS:
            c += (MIN_BEATS - sung) * 2.0
        if syl[j] - syl[i] <= P["TINY_SYL"]:
            before = gaps[i - 1] if i > 0 else 10.0
            if not (before >= 1.0 and gaps[j - 1] >= 1.0):
                c += P["TINY_COST"]          # one- or two-syllable phrase between other singing
        return c, sung

    INF = 1e18
    best = np.full(n + 1, INF)
    prev = np.full(n + 1, -1, dtype=int)
    best[0] = 0.0
    for j in range(1, n + 1):                 # phrase = words[i:j]
        for i in range(j - 1, -1, -1):
            if i < j - 1 and (gaps[i] > HARD_GAP or sbreak[i]):   # no hard gap / singer change inside
                break
            sec = words[j - 1]["t1"] - words[i]["t0"]
            c, sung = len_cost(i, j)
            if (sung > MAX_BEATS * 1.6 or sec > MAX_SEC * 1.5) and i < j - 1:
                break
            if sec > MAX_SEC:
                c += (sec - MAX_SEC) * 2.0
            c += P["PHRASE_COST"]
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


# ----------------------------------------------------------------------------- repeated lines
REPEAT_MIN = 6           # words in a repeated melodic-rhythmic run
REPEAT_BIAS = 3.0        # reward / penalty that pulls every occurrence to the same boundaries


def _word_pitch(w: dict) -> float | None:
    if w.get("syllables"):
        ps = [s.get("pitch") for s in w["syllables"] if s.get("pitch") is not None]
        return float(ps[0]) if ps else None
    return w.get("pitch")


def repeats(words: list[dict], beat_times: np.ndarray, L: int = REPEAT_MIN) -> list[tuple[int, int, int]]:
    """Repeated runs (i, j, k): words[i:i+k] and words[j:j+k] have the same pitch intervals (+-1 st)
    and the same rhythm (inter-onset beats within 0.3 beat / 15 %), k >= L, non-overlapping."""
    n = len(words)
    if n < 2 * L:
        return []
    bp = beat_pos_fn(beat_times)
    on = np.array([bp(w["t0"]) for w in words])
    ioi = np.diff(on)
    pit = [_word_pitch(w) for w in words]
    iv = [None if (a is None or b is None) else b - a for a, b in zip(pit, pit[1:])]

    def same(a, b):                      # step a vs step b (word a -> a+1, b -> b+1)
        x, y = iv[a], iv[b]
        if x is None or y is None:
            ok_p = x is None and y is None
        else:
            ok_p = abs(x - y) <= 1.0
        return ok_p and abs(ioi[a] - ioi[b]) <= max(0.3, 0.15 * max(ioi[a], ioi[b]))

    out = []
    used = set()
    for i in range(n - L):
        for j in range(i + L, n - L + 1):
            if (i, j) in used:
                continue
            k = 0
            while j + k < n - 1 and i + k < j - 1 and same(i + k, j + k):
                k += 1
            k += 1                           # k steps match -> k + 1 words
            if k >= L and sum(1 for q in range(i, i + k - 1) if iv[q] not in (None, 0.0)) >= 2:
                out.append((i, j, k))
                for q in range(k):
                    used.add((i + q, j + q))
    return out


def consistent_group(words: list[dict], beat_times: np.ndarray, feats: list | None = None,
                     beats_per_bar: int = 4, params: dict | None = None) -> tuple[list[list[int]], dict]:
    """group() twice: the second pass rewards, in every occurrence of a repeated line, the boundary
    offsets that most occurrences (weighted by the rest found there) chose in the first pass, and
    penalises the others - so a repeated line is segmented the same way each time it returns."""
    g1 = group(words, beat_times, feats, beats_per_bar, params)
    reps = repeats(words, beat_times)
    if not reps:
        return g1, {"repeats": 0, "biased_breaks": 0}
    starts = {g[0] for g in g1 if g[0] > 0}
    rests = [max(words[i + 1]["t0"] - words[i]["t1"], float(words[i].get("rest_after") or 0.0))
             for i in range(len(words) - 1)] + [10.0]
    vote: dict = {}
    disputed: set = set()
    for i, j, k in reps:
        for o in range(1, k):
            a, b = (i + o) in starts, (j + o) in starts
            # each occurrence votes for its own choice; the audible rest breaks near-ties
            v = (1.0 if a else -1.0) + (1.0 if b else -1.0) + 0.5 * (rests[i + o - 1] + rests[j + o - 1] - 0.5)
            for idx in (i + o - 1, j + o - 1):
                vote[idx] = vote.get(idx, 0.0) + v
            if a != b:
                disputed.update((i + o - 1, j + o - 1))
    # disputed offsets of a repeated line follow the majority of its occurrences (all of them)
    bias = {}
    for idx in disputed:
        v = vote.get(idx, 0.0)
        if abs(v) > 1e-9:
            bias[idx] = REPEAT_BIAS * float(np.sign(v))
    g2 = group(words, beat_times, feats, beats_per_bar, params, bias=bias)
    return g2, {"repeats": len(reps), "biased_breaks": len(bias)}
