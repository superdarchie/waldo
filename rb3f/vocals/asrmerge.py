"""Two recognisers, one word list (docs/ASR2_NOTES.md, VOCALS_NOTES §17).

Whisper (lead stem) supplies the clip / segment structure, the language search and rough word
times; Qwen3-ASR (full vocal stem, same clips) supplies the primary reading - it was the better
text on the owner's lyrics files (WER 0.136 vs 0.191) and never runs away. Per clip:

* a Whisper **loop** (one n-gram repeated far beyond what the audio holds: more words than the
  pitch track has sung notes for) is cut to as many words as there are sung notes before
  Whisper is trusted anywhere;
* the two word sequences are aligned (difflib on normalised tokens). Qwen's words are used;
  a Qwen word that matches a Whisper word takes the Whisper word's time (Qwen has no
  timestamps); the others are interpolated between such anchors, then the CTC aligner places
  every word (`t_est` words skip the "moved too far" guard);
* where Qwen's repetition collapse fired, or Qwen has a **deletion run** against Whisper
  (>= DEL_RUN Whisper-only words: a refrain it collapsed), Whisper's words are used for that
  stretch;
* every word carries `agree` (both recognisers read the same word there) and `src`.

Pure functions; no transcript text is logged - counts only.
"""
from __future__ import annotations

import difflib
import re

DEL_RUN = 4              # Whisper-only words in a row that Qwen left out: a collapsed refrain
LOOP_MIN_WORDS = 8       # a loop is a run of >= 8 words made of one repeated n-gram ...
LOOP_MIN_REPS = 4        # ... repeated >= 4 times ...
LOOP_SLACK = (1.5, 3)    # ... with more words than 1.5 x sung notes + 3 over its span


def norm(w: str) -> str:
    s = (w or "").lower().strip()
    s = re.sub(r"in'$", "ing", s)
    return re.sub(r"[^a-z0-9']", "", s).strip("'")


def loop_runs(toks: list[str], min_words: int = LOOP_MIN_WORDS, min_reps: int = LOOP_MIN_REPS) -> list[tuple[int, int]]:
    """[(i0, i1)) runs of one n-gram (n = 1..4) repeated back to back >= min_reps times and
    covering >= min_words tokens."""
    out = []
    i = 0
    n_t = len(toks)
    while i < n_t:
        best = None
        for n in range(1, 5):
            g = toks[i:i + n]
            if len(g) < n or not all(g):
                break
            r = 1
            while toks[i + r * n:i + (r + 1) * n] == g:
                r += 1
            if r >= min_reps and r * n >= min_words and (best is None or r * n > best[1] - best[0]):
                best = (i, i + r * n)
        if best:
            out.append(best)
            i = best[1]
        else:
            i += 1
    return out


def whisper_loops(words: list[dict], notes_in) -> set[int]:
    """Indices of Whisper words inside a loop the audio cannot hold. `notes_in(t0, t1)` returns
    the number of sung notes (pitch-track onsets) in a span."""
    toks = [norm(w["w"]) for w in words]
    bad: set[int] = set()
    for a, b in loop_runs(toks):
        t0, t1 = float(words[a]["t0"]), float(words[b - 1]["t1"])
        k = notes_in(t0, t1)
        if (b - a) > LOOP_SLACK[0] * k + LOOP_SLACK[1]:
            bad.update(range(a, b))
    return bad


def trim_loops(words: list[dict], notes_in) -> tuple[list[dict], int]:
    """Whisper's words with every loop cut down to what the audio holds: the repeated n-gram is
    kept for as many words as the pitch track has sung notes in the loop's span (a real refrain
    keeps its content; the pipeline re-times refrains one word per note). Returns (words, cut)."""
    toks = [norm(w["w"]) for w in words]
    keep = list(range(len(words)))
    cut = 0
    for a, b in loop_runs(toks):
        t0, t1 = float(words[a]["t0"]), float(words[b - 1]["t1"])
        k = notes_in(t0, t1)
        if (b - a) > LOOP_SLACK[0] * k + LOOP_SLACK[1]:
            n_keep = max(1, min(b - a, k))
            drop = set(range(a + n_keep, b))
            keep = [i for i in keep if i not in drop]
            cut += len(drop)
            step = (t1 - t0) / n_keep                    # spread the kept words over the loop's span
            for m, i in enumerate(range(a, a + n_keep)):
                words[i] = dict(words[i], t0=round(t0 + m * step, 3), t1=round(t0 + (m + 1) * step, 3), loop=True)
    return [words[i] for i in keep], cut


def _interp_times(out: list[dict], c0: float, c1: float) -> None:
    """Words without an anchor time get times spread between the neighbouring anchors (by count)."""
    idx = [i for i, w in enumerate(out) if w.get("_anchor")]
    n = len(out)
    k = 0
    while k < n:
        if out[k].get("_anchor"):
            k += 1
            continue
        j = k
        while j < n and not out[j].get("_anchor"):
            j += 1
        prev = max((i for i in idx if i < k), default=None)
        nxt = min((i for i in idx if i >= j), default=None)
        if prev is None and nxt is None:
            k = j                                   # no anchors: keep Qwen's own estimates
            continue
        lo = out[prev]["t1"] if prev is not None else max(c0, out[nxt]["t0"] - 0.4 * (j - k))
        hi = out[nxt]["t0"] if nxt is not None else min(c1, out[prev]["t1"] + 0.4 * (j - k))
        hi = max(hi, lo + 0.05 * (j - k))
        step = (hi - lo) / (j - k)
        for m in range(k, j):
            out[m]["t0"] = round(lo + step * (m - k), 3)
            out[m]["t1"] = round(lo + step * (m - k + 1), 3)
        k = j


def merge_clip(wh: list[dict], qw: list[dict], rep_fixed: bool, loops: "set[int] | int", c0: float, c1: float
               ) -> tuple[list[dict], dict]:
    """One clip: Whisper words `wh` (with times), Qwen words `qw` (estimated times) -> words
    {"w", "t0", "t1", "p", "agree", "src", "t_est"} and counts."""
    st = {"whisper": len(wh), "qwen": len(qw), "loop_words": loops if isinstance(loops, int) else len(loops),
          "agree": 0, "flagged": 0,
          "from_whisper": 0, "deletion_runs": 0, "whisper_only_dropped": 0, "repetition_fixed": bool(rep_fixed)}
    wok = wh if isinstance(loops, int) else [w for i, w in enumerate(wh) if i not in loops]
    if not qw:
        out = [dict(w, agree=None, src="whisper") for w in wok]     # nothing to compare with
        st["from_whisper"] = len(out)
        return out, st
    if rep_fixed and wok:
        # Qwen collapsed a repetition here: Whisper's words for the clip, still flagged against Qwen
        sm = difflib.SequenceMatcher(None, [norm(w["w"]) for w in wok], [norm(w["w"]) for w in qw], autojunk=False)
        same = {i for a, b, n in sm.get_matching_blocks() for i in range(a, a + n)}
        out = [dict(w, agree=i in same, src="whisper") for i, w in enumerate(wok)]
        st.update(agree=len(same), flagged=len(out) - len(same), from_whisper=len(out))
        return out, st
    wt = [norm(w["w"]) for w in wok]
    qt = [norm(w["w"]) for w in qw]
    sm = difflib.SequenceMatcher(None, wt, qt, autojunk=False)
    out: list[dict] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                # same word: Whisper's token (its case and punctuation are the sentence / phrase
                # cues the segmenter was tuned on) at Whisper's time
                out.append({"w": wok[i]["w"], "t0": wok[i]["t0"], "t1": wok[i]["t1"],
                            "p": max(float(qw[j].get("p", 0.5)), float(wok[i].get("p", 0.5))),
                            "agree": True, "src": "qwen", "_anchor": True})
            continue
        if op == "delete" or (op == "replace" and (i2 - i1) - (j2 - j1) >= DEL_RUN):
            if i2 - i1 >= DEL_RUN:
                # a stretch Qwen left out (its refrain collapse): Whisper's words
                st["deletion_runs"] += 1
                for i in range(i1, i2):
                    out.append(dict(wok[i], agree=False, src="whisper", _anchor=True))
                    st["from_whisper"] += 1
                continue
            st["whisper_only_dropped"] += i2 - i1  # a few Whisper-only words: Qwen's reading wins
            if op == "delete":
                continue
        for j in range(j1, j2):                    # replace / insert: Qwen's words, flagged
            out.append({"w": re.sub(r"[.,;:]+$", "", qw[j]["w"]) or qw[j]["w"], "t0": qw[j]["t0"], "t1": qw[j]["t1"],
                        "p": float(qw[j].get("p", 0.5)),
                        "agree": False, "src": "qwen", "t_est": True})
    _interp_times(out, c0, c1)
    st["agree"] = sum(1 for w in out if w["agree"])
    st["flagged"] = len(out) - st["agree"]
    for w in out:
        w.pop("_anchor", None)
    return out, st


def merge(whisper: dict, qwen: dict, notes_in) -> tuple[dict, dict]:
    """Whisper's first-pass result + Qwen's result (same clips) -> a Whisper-shaped result whose
    segments carry the merged words (segment structure and filter fields from Whisper; a clip
    Whisper left empty gets one segment from Qwen). Returns (merged result, stats)."""
    clips = whisper.get("clips") or qwen.get("clips") or []

    def clip_of(s):                    # older stored transcripts carry no clip index: by time
        if s.get("clip") is not None:
            return s["clip"]
        mid = 0.5 * (float(s["t0"]) + float(s["t1"]))
        return next((k for k, (a, b) in enumerate(clips) if a <= mid < b),
                    min(range(len(clips)), key=lambda k: abs(mid - 0.5 * sum(clips[k]))) if clips else None)
    segs = [dict(s, clip=clip_of(s)) for s in whisper.get("segments") or []]
    q_by_clip = {s.get("clip"): s for s in qwen.get("segments") or []}
    tot = {"clips": len(clips), "whisper": 0, "qwen": 0, "loop_words": 0, "agree": 0, "flagged": 0,
           "from_whisper": 0, "deletion_runs": 0, "whisper_only_dropped": 0, "repetition_fixed_clips": 0}
    out_segs: list[dict] = []
    for ci, (c0, c1) in enumerate(clips):
        ws = [s for s in segs if s.get("clip") == ci]
        wh = [dict(w, _seg=k) for k, s in enumerate(ws) for w in (s.get("words") or [])]
        q = q_by_clip.get(ci) or {}
        wh, n_cut = trim_loops(wh, notes_in) if wh else ([], 0)
        words, st = merge_clip(wh, list(q.get("words") or []), bool(q.get("repetition_fixed")), n_cut, c0, c1)
        for k in tot:
            if k in st and not isinstance(st[k], bool):
                tot[k] += st[k]
        tot["repetition_fixed_clips"] += bool(q.get("repetition_fixed"))
        if not ws:
            if words:
                out_segs.append({"t0": c0, "t1": c1, "clip": ci, "lang": q.get("lang"),
                                 "avg_logprob": q.get("avg_logprob"), "no_speech_prob": None,
                                 "compression_ratio": None, "temperature": 0.0, "filter_pass": True,
                                 "source": "qwen", "words": [{k: v for k, v in w.items() if k != "_seg"} for w in words]})
            continue
        # each word to the Whisper segment holding its time (else the nearest one)
        buckets: list[list[dict]] = [[] for _ in ws]
        for w in words:
            mid = 0.5 * (float(w["t0"]) + float(w["t1"]))
            k = next((k for k, s in enumerate(ws) if float(s["t0"]) <= mid < float(s["t1"])), None)
            if k is None:
                k = min(range(len(ws)), key=lambda k: min(abs(mid - float(ws[k]["t0"])), abs(mid - float(ws[k]["t1"]))))
            buckets[k].append({kk: v for kk, v in w.items() if kk != "_seg"})
        for s, b in zip(ws, buckets):
            if not b:
                continue
            n_q = sum(1 for w in b if w.get("src") == "qwen")
            # Whisper's hallucination filter judged Whisper's decode; words mostly read by Qwen
            # (checked against the voiced audio later like every word) pass it
            out_segs.append(dict(s, words=sorted(b, key=lambda w: float(w["t0"])), filter_pass=n_q >= 0.5 * len(b)))
    tot["flagged_share"] = round(tot["flagged"] / max(1, tot["agree"] + tot["flagged"]), 3)
    res = {k: v for k, v in whisper.items() if k not in ("segments", "retry", "redecode", "qwen")}
    res["segments"] = out_segs
    res["merged"] = True
    return res, tot


def flagged_windows(words: list[dict], win: float = 20.0, step: float = 10.0, min_share: float = 0.4,
                    min_words: int = 8) -> list[list[float]]:
    """[[t0, t1, flagged share, words]] for 20 s windows where many words are doubtful
    (the two recognisers disagreed)."""
    ws = [w for w in words if w.get("agree") is not None and w.get("t0") is not None]
    if not ws:
        return []
    end = max(float(w["t1"]) for w in ws)
    out = []
    t = 0.0
    while t < end:
        inside = [w for w in ws if t <= float(w["t0"]) < t + win]
        if len(inside) >= min_words:
            sh = sum(1 for w in inside if not w["agree"]) / len(inside)
            if sh >= min_share:
                if out and out[-1][1] >= t:                 # merge overlapping windows
                    out[-1][1] = round(t + win, 1)
                    out[-1][2] = max(out[-1][2], round(sh, 2))
                    out[-1][3] = max(out[-1][3], len(inside))
                else:
                    out.append([round(t, 1), round(t + win, 1), round(sh, 2), len(inside)])
        t += step
    return out
