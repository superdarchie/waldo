"""How vocal phrase markers relate to what is sung (numbers only).

`phrase_stats(notes, phrases, tm)` works on chart ticks: `notes` = (tick, dur, pitch, lyric, flags)
tuples (model VocalNote or chart.json lists), `phrases` = (tick, dur). Per phrase: length in beats
and seconds, notes and syllables, lead-in / tail (marker edge to first / last note), the sung rest
before / after it (last note of the previous phrase to the first of this one), and the longest rest
*inside* it. Per song: shares of boundaries on a rest, phrases spanning a breath, tiny and overlong
phrases, and `repeat_consistency` - for repeated melodic-rhythmic lines (same pitch intervals and
inter-onset rhythm over >= 6 words, rb3f.vocals.phrases.repeats), the share of repeat pairs whose
phrase boundaries fall at the same places.

`corpus_stats()` runs the same on the Harmonix charts in corpus/mid (author "Harmonix" in
library.json); the medians are kept as constants in rb3f.vocals.phrases.
"""
from __future__ import annotations

import bisect
from collections import defaultdict

import numpy as np

BREATH_S = 0.5          # a rest this long inside a phrase is a breath the marker spans
CUT_S = 0.1             # a boundary on a rest shorter than this cuts a sung line


def _fields(n):
    if hasattr(n, "tick"):
        return n.tick, n.dur, n.pitch, n.lyric or "", n.flags or ""
    return int(n[0]), int(n[1]), n[2], n[3] or "", n[4] or ""


def phrase_stats(notes, phrases, tm) -> dict:
    ns = sorted((_fields(n) for n in notes), key=lambda x: x[0])
    ph = sorted((int(p[0]), int(p[1])) if not hasattr(p, "tick") else (p.tick, p.dur) for p in phrases)
    starts = [n[0] for n in ns]
    sec = tm.tick_to_sec
    rows = []
    for k, (s, d) in enumerate(ph):
        i0, i1 = bisect.bisect_left(starts, s), bisect.bisect_left(starts, s + d)
        inside = ns[i0:i1]
        if not inside:
            continue
        rows.append({"k": k, "i0": i0, "i1": i1, "beats": d / tm.tpq, "sec": sec(s + d) - sec(s),
                     "notes": len(inside), "syl": sum(1 for x in inside if "+" not in x[4] and x[3] != "+"),
                     "lead_in": sec(inside[0][0]) - sec(s), "tail": sec(s + d) - sec(inside[-1][0] + inside[-1][1]),
                     "inner_rest": max([sec(b[0]) - sec(a[0] + a[1]) for a, b in zip(inside, inside[1:])], default=0.0),
                     "first": inside[0], "last": inside[-1]})
    for a, b in zip(rows, rows[1:]):
        r = sec(b["first"][0]) - sec(a["last"][0] + a["last"][1])
        a["rest_after"] = b["rest_before"] = r
    bnd = [r["rest_after"] for r in rows if "rest_after" in r]
    q = lambda xs, p: float(np.percentile(xs, p)) if len(xs) else None
    res = {"phrases": len(rows), "notes": len(ns)}
    for key in ("beats", "sec", "notes", "syl", "lead_in", "tail", "inner_rest"):
        xs = [r[key] for r in rows]
        res[key] = {"p10": q(xs, 10), "p50": q(xs, 50), "p90": q(xs, 90)}
    n = max(1, len(rows))
    res["boundary_rest_p50"] = q(bnd, 50)
    res["boundary_on_rest_250ms"] = round(float(np.mean([r >= 0.25 for r in bnd])), 3) if bnd else None
    res["boundary_cuts_line"] = round(float(np.mean([r < CUT_S for r in bnd])), 3) if bnd else None
    res["spans_breath"] = round(sum(1 for r in rows if r["inner_rest"] >= BREATH_S) / n, 3)
    # a breath inside the phrase that is longer than one of its own boundary rests: the boundary is misplaced
    res["breath_inside_longer_than_edges"] = round(sum(
        1 for r in rows if r["inner_rest"] >= BREATH_S
        and r["inner_rest"] > min(r.get("rest_before", 9.0), r.get("rest_after", 9.0))) / n, 3)
    res["tiny_le2"] = round(sum(1 for r in rows if r["syl"] <= 2) / n, 3)
    res["long_gt_13_5_beats"] = round(sum(1 for r in rows if r["beats"] > 13.5) / n, 3)
    res["long_gt_8s"] = round(sum(1 for r in rows if r["sec"] > 8.0) / n, 3)
    res["lead_in_le_100ms"] = round(sum(1 for r in rows if r["lead_in"] <= 0.1) / n, 3)
    res["tail_le_100ms"] = round(sum(1 for r in rows if r["tail"] <= 0.1) / n, 3)
    res["repeat_consistency"], res["repeat_pairs"] = repeat_consistency(ns, ph, tm)
    return res


def _syllables(ns):
    return [x for x in ns if "+" not in x[4] and x[3] != "+"]


def repeat_consistency(ns, ph, tm) -> tuple[float | None, int]:
    """Share of repeated runs (rb3f.vocals.phrases.repeats: >= 6 words with the same pitch
    intervals +-1 st and rhythm) whose phrase boundaries sit at the same word offsets; runs without
    a boundary in either occurrence are not counted."""
    from rb3f.vocals.phrases import repeats

    words = chart_words(ns, tm)
    if len(words) < 12:
        return None, 0
    end = max(w["t1"] for w in words) + 10
    beats, t = [], 0
    while tm.tick_to_sec(t) < end:
        beats.append(tm.tick_to_sec(t))
        t += tm.tpq
    st = phrase_starts(words, ph)
    tot = same = 0
    for i, j, k in repeats(words, np.array(beats)):
        pa = {o for o in range(1, k) if i + o in st}
        pb = {o for o in range(1, k) if j + o in st}
        if pa or pb:
            tot += 1
            same += pa == pb
    return (round(same / tot, 3) if tot else None), tot


def corpus_stats(author: str = "Harmonix", limit: int | None = None) -> dict:
    """Per-chart stats over the corpus subset, then medians of each song-level figure."""
    import json
    import os

    from rb3f import config
    from rb3f.midi_io import read_midi
    from rb3f.timing import TempoMap

    lib = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
    files = [config.CORPUS / "mid" / os.path.basename(x["mid"]) for x in lib if x.get("mid") and x.get("author") == author]
    per = []
    for f in files[:limit]:
        if not f.exists():
            continue
        try:
            ch = read_midi(str(f))
        except Exception:
            continue
        v = ch.parts.get("vocals")
        if v is None or not v.notes or not v.phrases:
            continue
        per.append(phrase_stats(v.notes, v.phrases, TempoMap.from_chart(ch)))
    return {"charts": len(per), **aggregate(per)}


def aggregate(per: list[dict]) -> dict:
    out = defaultdict(dict)
    for key in ("beats", "sec", "notes", "syl", "lead_in", "tail", "inner_rest"):
        for p in ("p10", "p50", "p90"):
            xs = [r[key][p] for r in per if r[key][p] is not None]
            out[key][p] = round(float(np.median(xs)), 3) if xs else None
    for key in ("boundary_rest_p50", "boundary_on_rest_250ms", "boundary_cuts_line", "spans_breath",
                "breath_inside_longer_than_edges", "tiny_le2", "long_gt_13_5_beats", "long_gt_8s", "lead_in_le_100ms",
                "tail_le_100ms", "repeat_consistency"):
        xs = [r[key] for r in per if r.get(key) is not None]
        out[key] = {"p10": round(float(np.percentile(xs, 10)), 3), "p50": round(float(np.median(xs)), 3),
                    "p90": round(float(np.percentile(xs, 90)), 3)} if xs else None
    return dict(out)


# ----------------------------------------------------------------------------- segmenter benchmark
def chart_words(notes, tm) -> list[dict]:
    """Corpus chart notes -> word dicts like the pipeline's (t0, t1 in seconds, text placeholder only:
    no lyric text is kept). Syllables ending in - or = join the next note; + notes extend the
    previous syllable."""
    ns = sorted((_fields(n) for n in notes), key=lambda x: x[0])
    words, cur = [], None
    for t, d, p, lyr, fl in ns:
        cont = "+" in fl or lyr.strip() == "+"
        t0, t1 = tm.tick_to_sec(t), tm.tick_to_sec(t + max(1, d))
        if cont and cur is not None:
            cur["t1"] = t1
            cur["_ticks"].append(t)
            continue
        if cur is None or not cur.get("_open"):
            cur = {"text": "x", "t0": t0, "t1": t1, "_ticks": [t], "_open": False, "pitch": p}
            words.append(cur)
        else:
            cur["t1"] = t1
            cur["_ticks"].append(t)
        core = lyr.rstrip("#^$%")
        cur["_open"] = core.endswith("-") or core.endswith("=")
        if lyr.rstrip("$").endswith(("?", "!")):
            cur["text"] = "x?"
    return words


def phrase_starts(words, phrases) -> set[int]:
    """Indices of words that start a phrase (first tick inside a marker that the previous word is not in)."""
    ph = sorted((int(p[0]), int(p[1])) if not hasattr(p, "tick") else (p.tick, p.dur) for p in phrases)
    def which(t):
        for k, (s, d) in enumerate(ph):
            if s <= t < s + d:
                return k
        return -1
    ids = [which(w["_ticks"][0]) for w in words]
    return {i for i in range(1, len(words)) if ids[i] != ids[i - 1]}


def boundary_f1(pred: set[int], ref: set[int]) -> tuple[float, float, float]:
    if not pred and not ref:
        return 1.0, 1.0, 1.0
    tp = len(pred & ref)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(ref) if ref else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)
