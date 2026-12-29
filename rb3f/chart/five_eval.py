"""Evaluation helpers for five-lane charting.

* `corpus_parts()` loads every Harmonix-authored chart in corpus/mid (authors from
  corpus/library.json) and yields the guitar/bass/keys parts that have all four difficulties.
* `split_holdout()` is the fixed 75/25 song split used whenever parameters are fitted.
* `compare_diff()` scores a predicted difficulty against the real one.
* `eval_reducer()` runs `reduce_all` on every real Expert chart and aggregates the scores.

Run: `python -I -m rb3f.chart.five_eval reducer [--holdout]`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rb3f.chart.five_common import LIDX, ROOT, as_lists, canon, check_rules, root

_CACHE: dict = {}


def harmonix_library() -> list[dict]:
    lib = json.loads((ROOT / "corpus" / "library.json").read_text(encoding="utf-8"))
    return [x for x in lib if x.get("author") == "Harmonix" and x.get("decrypt") == "decrypted" and x.get("mid")]


def load_chart(mid_rel: str):
    from rb3f.midi_io import read_midi

    if mid_rel not in _CACHE:
        _CACHE[mid_rel] = read_midi(ROOT / mid_rel)
    return _CACHE[mid_rel]


def corpus_parts(parts=("guitar", "bass", "keys")):
    """Yield (shortname, part, chart, FivePart) for Harmonix charts with all four diffs."""
    for x in harmonix_library():
        try:
            ch = load_chart(x["mid"])
        except Exception:
            continue
        for p in parts:
            P = ch.parts.get(p)
            if P is None or getattr(P, "kind", "") != "five":
                continue
            if not all(P.diffs.get(d) for d in "XHME"):
                continue
            yield x["shortname"], p, ch, P


def is_holdout(name: str, frac: float = 0.25) -> bool:
    h = int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 1000) < frac * 1000


def compare_diff(pred, real, diff: str, part: str) -> dict:
    """Onset P/R/F1 (exact tick), lane agreement and chord-size agreement on matched onsets,
    contour agreement (direction between consecutive matched gems), density ratio, violations."""
    P = {int(g[0]): g for g in as_lists(pred)}
    R = {int(g[0]): g for g in as_lists(real)}
    m = sorted(set(P) & set(R))
    tp = len(m)
    prec = tp / len(P) if P else 0.0
    rec = tp / len(R) if R else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lane_eq = sum(1 for t in m if canon(P[t][2]) == canon(R[t][2]))
    size_eq = sum(1 for t in m if len(canon(P[t][2])) == len(canon(R[t][2])))
    sus_eq = sum(1 for t in m if (P[t][1] > 0) == (R[t][1] > 0))
    # contour: sign of root-lane motion between consecutive matched onsets
    c_ok = c_n = 0
    for a, b in zip(m, m[1:]):
        dr = (root(R[b][2]) - root(R[a][2]))
        dp = (root(P[b][2]) - root(P[a][2]))
        sr = (dr > 0) - (dr < 0)
        sp = (dp > 0) - (dp < 0)
        c_n += 1
        c_ok += sr == sp
    viol = check_rules(pred, diff, part)
    return {"n_pred": len(P), "n_real": len(R), "tp": tp, "precision": prec, "recall": rec, "f1": f1,
            "lane_agree": lane_eq / tp if tp else 0.0, "size_agree": size_eq / tp if tp else 0.0,
            "sustain_agree": sus_eq / tp if tp else 0.0,
            "contour_agree": c_ok / c_n if c_n else 0.0, "density_ratio": len(P) / len(R) if R else 0.0,
            "violations": len(viol), "_lane_n": lane_eq, "_size_n": size_eq, "_c_ok": c_ok, "_c_n": c_n,
            "_sus_n": sus_eq}


def aggregate(rows: list[dict]) -> dict:
    """Micro-averaged metrics over many compare_diff() rows (plus median song F1)."""
    if not rows:
        return {}
    tp = sum(r["tp"] for r in rows)
    npred = sum(r["n_pred"] for r in rows)
    nreal = sum(r["n_real"] for r in rows)
    prec = tp / npred if npred else 0
    rec = tp / nreal if nreal else 0
    f1s = sorted(r["f1"] for r in rows)
    return {"songs": len(rows), "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0,
            "median_song_f1": round(f1s[len(f1s) // 2], 4),
            "lane_agree": round(sum(r["_lane_n"] for r in rows) / tp, 4) if tp else 0,
            "size_agree": round(sum(r["_size_n"] for r in rows) / tp, 4) if tp else 0,
            "sustain_agree": round(sum(r["_sus_n"] for r in rows) / tp, 4) if tp else 0,
            "contour_agree": round(sum(r["_c_ok"] for r in rows) / max(1, sum(r["_c_n"] for r in rows)), 4),
            "density_ratio": round(npred / nreal, 4) if nreal else 0,
            "violations": sum(r["violations"] for r in rows),
            "songs_with_violations": sum(1 for r in rows if r["violations"])}


def eval_reducer(reducer=None, subset: str = "all", parts=("guitar", "bass", "keys"), oracle_onsets=False,
                 **kw) -> dict:
    """Run the reducer on every real Expert chart; returns {diff: {part|all: aggregate}}."""
    from rb3f.timing import TempoMap

    if reducer is None:
        from rb3f.chart.reduce_five import reduce_all as reducer
    rows = defaultdict(list)
    for name, part, ch, P in corpus_parts(parts):
        ho = is_holdout(name)
        if subset == "holdout" and not ho or subset == "train" and ho:
            continue
        tm = TempoMap.from_chart(ch)
        X = as_lists(P.diffs["X"])
        if oracle_onsets:
            kw["_oracle"] = {d: [g[0] for g in P.diffs[d]] for d in "HME"}
        red = reducer(X, tm, part, **kw)
        for d in "HME":
            r = compare_diff(red[d], P.diffs[d], d, part)
            r["song"] = name
            rows[(d, part)].append(r)
            rows[(d, "all")].append(r)
    out = {}
    for (d, p), rr in rows.items():
        out.setdefault(d, {})[p] = aggregate(rr)
    return out


def real_violations() -> dict:
    """Rule-violation counts of the real Harmonix charts themselves (sanity baseline)."""
    c = Counter()
    for name, part, ch, P in corpus_parts():
        for d in "XHME":
            v = check_rules(P.diffs[d], d, part)
            c[(d, part)] += len(v)
    return {f"{d}/{p}": n for (d, p), n in sorted(c.items())}


# ----------------------------------------------------------------------------- expert baseline
TEST_SONGS = {"test_starman": "O610443DAVIDBOWIESTARMAN", "test_mess": "O285625156MESSNOAHKAHAN",
              "test_yourewelcome": "O780098DWAYNETHEROCKJOHNSON", "where_you_are": None}


def _match(a: list, b: list, tol: float) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of two sorted time lists within tol (returns index pairs)."""
    out = []
    j = 0
    used = set()
    for i, t in enumerate(a):
        while j < len(b) and b[j] < t - tol:
            j += 1
        best = None
        for k in range(j, len(b)):
            if b[k] > t + tol:
                break
            if k in used:
                continue
            if best is None or abs(b[k] - t) < abs(b[best] - t):
                best = k
        if best is not None:
            used.add(best)
            out.append((i, best))
    return out


def _f1(n_match, n_a, n_b):
    p = n_match / n_a if n_a else 0.0
    r = n_match / n_b if n_b else 0.0
    return round(p, 4), round(r, 4), round(2 * p * r / (p + r), 4) if p + r else 0.0


def chart_stats(gems, tm) -> dict:
    """Corpus-comparable statistics of one five-lane difficulty."""
    import numpy as np

    g = as_lists(gems)
    n = len(g)
    if n < 2:
        return {"gems": n}
    t = [tm.tick_to_sec(x[0]) for x in g]
    nps = n / max(1e-3, t[-1] - t[0])
    runs, cur = [], 1
    for a, b in zip(g, g[1:]):
        if a[2] == b[2] and b[0] - a[0] <= 2 * 480:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    r2 = [r for r in runs if r >= 2] or [1]
    lh = Counter(c for x in g for c in x[2])
    tot = sum(lh.values())
    trans = Counter()
    for a, b in zip(g, g[1:]):
        trans[(LIDX[a[2][0]], LIDX[b[2][0]])] += 1
    tt = sum(trans.values())
    # bar recurrence: exact (rel tick, lanes) pattern occurs in another bar
    bars = defaultdict(list)
    for x in g:
        b = tm.bar_of(x[0])
        bars[b].append((x[0] - tm.bar_start_tick(b), x[2]))
    pats = Counter(tuple(v) for v in bars.values())
    recur = sum(1 for v in bars.values() if pats[tuple(v)] > 1) / len(bars)
    keys_sorted = sorted(bars)
    prev_same = sum(1 for a, b in zip(keys_sorted, keys_sorted[1:]) if bars[a] == bars[b]) / max(1, len(bars) - 1)
    return {"gems": n, "nps": round(nps, 3), "chord_ratio": round(sum(len(x[2]) > 1 for x in g) / n, 3),
            "sustain_ratio": round(sum(x[1] > 0 for x in g) / n, 3),
            "run_p50": float(np.percentile(r2, 50)), "run_p90": float(np.percentile(r2, 90)), "run_max": max(runs),
            "same_lane_repeat": round(sum(1 for a, b in zip(g, g[1:]) if a[2] == b[2]) / (n - 1), 3),
            "lane_hist": [round(lh[c] / tot, 3) for c in "GRYBO"],
            "trans": {k: v / tt for k, v in trans.items()}, "bar_recur": round(recur, 3),
            "bar_eq_prev": round(prev_same, 3)}


def _tvd_sim(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    return round(1 - 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys), 4)


def eval_expert(slug: str, parts=("guitar", "bass", "keys"), result=None) -> dict:
    """Run build_expert on a prepared test song and compare with the human Expert chart."""
    from rb3f.chart.fivelane import build_expert
    from rb3f.timing import TempoMap

    bg = json.loads((ROOT / "songs" / slug / "analysis" / "beatgrid.json").read_text(encoding="utf-8"))
    tm = TempoMap.from_beatgrid(bg)
    off = bg.get("trim", {}).get("source_offset_seconds", bg.get("pad_seconds", 0.0))
    prefix = TEST_SONGS.get(slug)
    mids = sorted((ROOT / "corpus" / "mid").glob(f"{prefix}__*.mid")) if prefix else []
    human = load_chart(str(mids[0].relative_to(ROOT))) if mids else None
    htm = TempoMap.from_chart(human) if human else None
    out = {}
    for part in parts:
        res = (result or {}).get(part) or build_expert(slug, part, tm)
        ours = res["X"]
        row = {"ours": chart_stats(ours, tm), "report": {k: res["report"].get(k) for k in
                                                         ("motifs", "onset_matched_share", "keys_mode", "fallbacks")}}
        if human is not None and part in human.parts and human.parts[part].diffs.get("X"):
            H = as_lists(human.parts[part].diffs["X"])
            hs = [htm.tick_to_sec(x[0]) + off for x in H]
            os_ = [tm.tick_to_sec(x[0]) for x in ours]
            # only the span where both have music (first..last gem of the human chart)
            lo, hi = hs[0] - 1.0, hs[-1] + 1.0
            oi = [i for i, t in enumerate(os_) if lo <= t <= hi]
            m50 = _match([os_[i] for i in oi], hs, 0.05)
            row["f1_50ms"] = _f1(len(m50), len(oi), len(hs))
            # grid: human onset snapped onto our grid (nearest 16th or 8th-triplet), exact tick
            hticks = []
            for t in hs:
                f = tm.sec_to_tick_float(t)
                c4, c3 = tm.snap(f, 4), tm.snap(f, 3)
                hticks.append(c4 if abs(c4 - f) <= abs(c3 - f) else c3)
            ot = {ours[i][0] for i in oi}
            ht = set(hticks)
            row["f1_grid"] = _f1(len(ot & ht), len(ot), len(ht))
            # contour agreement over consecutive matched pairs
            ok = nn = 0
            same_ok = same_n = 0
            pairs = [(oi[a], b) for a, b in m50]
            for (a1, b1), (a2, b2) in zip(pairs, pairs[1:]):
                if b2 != b1 + 1:
                    continue
                dh = LIDX[H[b2][2][0]] - LIDX[H[b1][2][0]]
                do = LIDX[ours[a2][2][0]] - LIDX[ours[a1][2][0]]
                nn += 1
                ok += ((dh > 0) - (dh < 0)) == ((do > 0) - (do < 0))
                if dh != 0 and do != 0:
                    same_n += 1
                    same_ok += (dh > 0) == (do > 0)
            row["contour_agree"] = round(ok / nn, 4) if nn else None
            row["direction_agree_moving"] = round(same_ok / same_n, 4) if same_n else None
            row["chord_agree_matched"] = round(sum((len(ours[oi[a]][2]) > 1) == (len(H[b][2]) > 1)
                                                   for a, b in m50) / len(m50), 4) if m50 else None
            hst = chart_stats(H, htm)
            row["human"] = hst
            row["lane_hist_sim"] = round(1 - 0.5 * sum(abs(a - b) for a, b in zip(row["ours"]["lane_hist"],
                                                                                  hst["lane_hist"])), 4)
            row["transition_sim"] = _tvd_sim(row["ours"]["trans"], hst["trans"])
        out[part] = row
    return out


def _fmt_expert(res: dict) -> str:
    lines = []
    for part, r in res.items():
        o, h = r["ours"], r.get("human", {})
        lines.append(f"{part}: F1@50ms {r.get('f1_50ms')} F1grid {r.get('f1_grid')} contour {r.get('contour_agree')} "
                     f"dir(moving) {r.get('direction_agree_moving')} chord-agree {r.get('chord_agree_matched')} "
                     f"laneSim {r.get('lane_hist_sim')} transSim {r.get('transition_sim')}")
        for k in ("gems", "nps", "chord_ratio", "sustain_ratio", "run_p90", "run_max", "same_lane_repeat",
                  "bar_recur", "bar_eq_prev", "lane_hist"):
            lines.append(f"    {k:17} ours {o.get(k)!s:28} human {h.get(k)!s}")
        lines.append(f"    report {r['report']}")
    return "\n".join(lines)


def _fmt(res: dict) -> str:
    keys = ["songs", "precision", "recall", "f1", "median_song_f1", "lane_agree", "size_agree", "sustain_agree",
            "contour_agree", "density_ratio", "violations"]
    lines = ["diff part   " + " ".join(f"{k[:9]:>9}" for k in keys)]
    for d in "HME":
        for p, a in sorted(res.get(d, {}).items()):
            lines.append(f"{d:4} {p:6} " + " ".join(f"{a.get(k, 0):>9}" for k in keys))
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "violations":
        print(json.dumps(real_violations(), indent=1))
    elif args and args[0] == "expert":
        slugs = args[1:] or [s for s in TEST_SONGS if (ROOT / "songs" / s / "analysis" / "beatgrid.json").exists()]
        for s in slugs:
            if s.startswith("--"):
                continue
            print("=" * 20, s)
            print(_fmt_expert(eval_expert(s)))
    elif args and args[0] == "reducer":
        sub = "holdout" if "--holdout" in args else "train" if "--train" in args else "all"
        res = eval_reducer(subset=sub, oracle_onsets="--oracle" in args)
        print(_fmt(res))
        if "--json" in args:
            print(json.dumps(res, indent=1))
