"""Evaluate audio-analysis output against a human RB chart (+ multitrack truth stems).

python -I -m rb3f.audio.evaluate test_starman [...]
Writes songs/<slug>/analysis/eval.json. Reference = corpus/mid/<FOLDER>__<short>.mid (BEAT track for
beats, PART DRUMS notes 96-100 for drums); truth stems from corpus/audio_tests/<slug>/.
"""
from __future__ import annotations

import sys

import numpy as np

from rb3f import config
from rb3f.audio import SR, Paths, read_audio
from rb3f.audio.testprep import OUT, TESTS


# ----------------------------------------------------------------------------- midi
def midi_ref(path):
    import mido

    mid = mido.MidiFile(str(path))
    tpq = mid.ticks_per_beat
    tempo = [(0, 500000)]
    tsig = []
    tracks = {}
    for tr in mid.tracks:
        name, tick, ev = None, 0, []
        for m in tr:
            tick += m.time
            if m.type == "track_name":
                name = m.name
            elif m.type == "set_tempo":
                tempo.append((tick, m.tempo))
            elif m.type == "time_signature":
                tsig.append((tick, m.numerator, m.denominator))
            elif m.type == "note_on" and m.velocity > 0:
                ev.append((tick, m.note))
            elif m.type in ("text", "marker") and (m.text.startswith("[prc_") or m.text.startswith("[section")):
                ev.append((tick, m.text))
        tracks[name or f"track{len(tracks)}"] = ev
    tempo = sorted(set(tempo))
    # tick -> seconds
    seg = []
    t_acc, last_tick, last_tempo = 0.0, 0, 500000
    for tk, tp in tempo:
        t_acc += (tk - last_tick) / tpq * last_tempo / 1e6
        seg.append((tk, t_acc, tp))
        last_tick, last_tempo = tk, tp

    def sec(tick):
        i = max(0, np.searchsorted([s[0] for s in seg], tick, side="right") - 1)
        tk, ts, tp = seg[i]
        return ts + (tick - tk) / tpq * tp / 1e6

    beat = tracks.get("BEAT", [])
    ref_beats = [(sec(t), n == 12) for t, n in beat if isinstance(n, int) and n in (12, 13)]
    drums = [(sec(t), n) for t, n in tracks.get("PART DRUMS", []) if isinstance(n, int) and 96 <= n <= 100]
    sections = [(sec(t), n.strip("[]")) for t, n in tracks.get("EVENTS", []) if isinstance(n, str)]
    toms = [(t, n) for t, n in tracks.get("PART DRUMS", []) if 110 <= n <= 112]
    return {"beats": ref_beats, "drums": drums, "sections": sections, "tpq": tpq, "tsig": tsig,
            "tempo_bpm": [(sec(t), 60e6 / tp) for t, tp in tempo]}


# ----------------------------------------------------------------------------- beats
def _offset(bg: dict) -> float:
    """padded_t - source_t."""
    return bg.get("trim", {}).get("source_offset_seconds", bg["pad_seconds"])


def eval_beats(bg: dict, ref: dict, _alt: bool = True) -> dict:
    pad = _offset(bg)
    est = np.array([b["t"] - pad for b in bg["beats"] if not b["synthetic"]])
    est_down = np.array([b["t"] - pad for b in bg["beats"] if not b["synthetic"] and b["beat"] == 1])
    rb = np.array([t for t, _ in ref["beats"]])
    rd = np.array([t for t, d in ref["beats"] if d])
    # evaluate over the span both cover
    lo, hi = max(est[0], rb[0]) - 0.1, min(est[-1], rb[-1]) + 0.1
    r = rb[(rb >= lo) & (rb <= hi)]
    e = est[(est >= lo) & (est <= hi)]
    err = np.array([e[np.argmin(np.abs(e - x))] - x for x in r])
    off = float(np.median(err))
    res = {"ref_beats": int(len(r)), "est_beats": int(len(e)), "tempo_ratio_est_over_ref": round(len(e) / max(1, len(r)), 3),
           "abs_err_ms_median": round(float(np.median(np.abs(err))) * 1000, 1),
           "abs_err_ms_p95": round(float(np.percentile(np.abs(err), 95)) * 1000, 1),
           "median_signed_offset_ms": round(off * 1000, 1),
           "abs_err_ms_median_after_offset": round(float(np.median(np.abs(err - off))) * 1000, 1),
           "abs_err_ms_p95_after_offset": round(float(np.percentile(np.abs(err - off), 95)) * 1000, 1),
           "within_70ms": round(float(np.mean(np.abs(err) < 0.07)), 3)}
    res["beat_f1_70ms"] = round(_f1(e, r, 0.07)[2], 3)
    # local half/double-time: ratio per 16 reference beats
    ratios = []
    for i in range(0, len(r) - 16, 16):
        a, b = r[i], r[i + 16]
        ratios.append(((e >= a) & (e < b)).sum() / 16)
    ratios = np.array(ratios)
    res["windows_16beats"] = int(len(ratios))
    res["windows_double_time"] = int(np.sum(ratios > 1.6))
    res["windows_half_time"] = int(np.sum(ratios < 0.65))
    # bar phase
    rdd = rd[(rd >= lo) & (rd <= hi)]
    ed = est_down[(est_down >= lo) & (est_down <= hi)]
    if len(rdd) and len(ed):
        hit = np.array([np.min(np.abs(ed - x)) < 0.07 for x in rdd])
        res["ref_downbeats_matched"] = round(float(hit.mean()), 3)
        # downbeat phase in reference beats: where do our downbeats fall in the ref bar?
        pos = []
        for x in ed:
            i = np.argmin(np.abs(r - x))
            if abs(r[i] - x) < 0.07:
                j = np.searchsorted(rdd, r[i] + 1e-6) - 1
                if j >= 0:
                    pos.append(int(np.sum((r >= rdd[j] - 1e-6) & (r < r[i] - 1e-6))))
        if pos:
            v, c = np.unique(pos, return_counts=True)
            res["est_downbeat_position_in_ref_bar"] = {int(a): int(b) for a, b in zip(v, c)}
    # reference meter
    res["ref_time_signatures"] = [(n, d) for _, n, d in ref["tsig"]][:6]
    res["est_time_signatures"] = [(t["num"], t["den"]) for t in bg["time_signatures"]][:6]
    tb = [b for _, b in ref["tempo_bpm"]]
    res["ref_bpm_median"] = round(float(np.median(tb)), 2) if tb else None
    res["est_bpm"] = bg["tempo"]["bpm"]
    tw = np.diff([t for t, _ in ref["tempo_bpm"]] + [rb[-1]])
    if len(tw) == len(tb) and tw.sum() > 0:
        res["ref_bpm_time_weighted"] = round(float(np.average(tb, weights=np.maximum(tw, 0))), 2)
    if _alt and res["tempo_ratio_est_over_ref"] < 0.6:
        # score the recorded x2 alternative (interpolated midpoints) against the reference too
        bb = bg["beats"]
        dbl = []
        for x, y in zip(bb, bb[1:]):
            dbl.append(dict(x))
            m = dict(x)
            m.update({"t": (x["t"] + y["t"]) / 2, "beat": 0})
            dbl.append(m)
        res["as_double_time"] = {k: v for k, v in eval_beats({**bg, "beats": dbl}, ref, _alt=False).items()
                                 if k.startswith(("abs_err", "within", "beat_f1", "tempo_ratio", "median_signed"))}
    return res


def _f1(est, ref, tol):
    est, ref = np.sort(np.asarray(est)), np.sort(np.asarray(ref))
    used = np.zeros(len(est), bool)
    tp = 0
    for x in ref:
        if len(est) == 0:
            break
        i = np.searchsorted(est, x)
        best, bd = None, tol
        for j in (i - 2, i - 1, i, i + 1):
            if 0 <= j < len(est) and not used[j] and abs(est[j] - x) <= bd:
                best, bd = j, abs(est[j] - x)
        if best is not None:
            used[best] = True
            tp += 1
    p = tp / max(1, len(est))
    r = tp / max(1, len(ref))
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _collapse(ts, tol=0.015):
    ts = np.sort(np.asarray(ts))
    out = []
    for t in ts:
        if not out or t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def eval_drums(dj: dict, bg: dict, ref: dict) -> dict:
    pad = _offset(bg)
    hits = [(h["t"] - pad, h["cls"]) for h in dj["hits"]]
    rd = ref["drums"]
    if not rd:
        return {"note": "no reference drums"}
    lo, hi = min(t for t, _ in rd) - 1.0, max(t for t, _ in rd) + 1.0
    est_all = _collapse([t for t, c in hits if lo <= t <= hi])
    ref_all = _collapse([t for t, _ in rd])
    kick_cls = {"kick"} if dj["kit"] == "kit" else {"perc_low"}
    snare_cls = {"snare"} if dj["kit"] == "kit" else {"perc_mid"}
    res = {"kit": dj["kit"], "ref_gems": len(rd), "est_hits": len(hits)}
    for name, est, ref_t in (
        ("overall_onsets", est_all, ref_all),
        ("kick", _collapse([t for t, c in hits if c in kick_cls]), _collapse([t for t, n in rd if n == 96])),
        ("snare", _collapse([t for t, c in hits if c in snare_cls]), _collapse([t for t, n in rd if n == 97])),
    ):
        p, r, f = _f1(est, ref_t, 0.05)
        best = max(((o,) + _f1(est + o, ref_t, 0.05) for o in np.arange(-0.03, 0.031, 0.005)), key=lambda z: z[3])
        res[name] = {"P": round(p, 3), "R": round(r, 3), "F1": round(f, 3), "n_ref": int(len(ref_t)), "n_est": int(len(est)),
                     "best_offset_ms": round(best[0] * 1000), "F1_best_offset": round(best[3], 3)}
    if dj["kit"] != "kit":
        # also report the class-agnostic match for each perc cluster vs kick/snare
        for c in ("perc_low", "perc_mid", "perc_high"):
            est = _collapse([t for t, cl in hits if cl == c])
            res[f"{c}_vs_kick_F1"] = round(_f1(est, _collapse([t for t, n in rd if n == 96]), 0.05)[2], 3)
            res[f"{c}_vs_snare_F1"] = round(_f1(est, _collapse([t for t, n in rd if n == 97]), 0.05)[2], 3)
    return res


def eval_sections(sj: dict, bg: dict, ref: dict) -> dict:
    pad = _offset(bg)
    est = np.array([s["t0"] - pad for s in sj["sections"]][1:])
    rs = np.array([t for t, _ in ref["sections"]])
    rs = rs[(rs > (sj["sections"][0]["t0"] - pad) + 1.0)]
    out = {"n_ref": int(len(rs)), "n_est": int(len(est)), "ref_labels": [n for _, n in ref["sections"]]}
    for tol in (0.5, 3.0):
        p, r, f = _f1(est, rs, tol)
        out[f"boundary_F1_{tol}s"] = {"P": round(p, 3), "R": round(r, 3), "F1": round(f, 3)}
    out["est"] = [f"{s['label']}{s['group']}@{s['t0'] - pad:.1f}" for s in sj["sections"]]
    return out


# ----------------------------------------------------------------------------- separation
def eval_sep(p: Paths, bg: dict, truth_dir) -> dict:
    pad = int(round(_offset(bg) * SR))
    head = int(round(bg.get("trim", {}).get("head_seconds", 0.0) * SR))
    pairs = {"drums": "drum", "bass": "bass", "guitar": "guitar", "vocals": "vocals", "keys": "keys",
             "backing": "backing"}
    res = {}
    for est_name, tname in pairs.items():
        tf = truth_dir / f"truth_{tname}.wav"
        if not tf.exists() or not p.stem(est_name).exists():
            continue
        t, _ = read_audio(tf)
        t = t[head:]
        e, _ = read_audio(p.stem(est_name))
        e = e[pad + head:pad + head + len(t)]
        n = min(len(e), len(t))
        t, e = t[:n].astype(np.float64), e[:n].astype(np.float64)
        sdr = 10 * np.log10(np.sum(t ** 2) / max(1e-12, np.sum((t - e) ** 2)))
        corr = float(np.corrcoef(t.ravel(), e.ravel())[0, 1])
        # chunked (1 s) median SDR over chunks where the truth is non-silent
        L = SR
        cs = []
        for i in range(0, n - L, L):
            tt, ee = t[i:i + L], e[i:i + L]
            if np.sum(tt ** 2) > 1e-6 * L:
                cs.append(10 * np.log10(np.sum(tt ** 2) / max(1e-12, np.sum((tt - ee) ** 2))))
        res[est_name] = {"truth": tname, "SDR_global_db": round(float(sdr), 2),
                         "SDR_median_1s_db": round(float(np.median(cs)), 2) if cs else None,
                         "corr": round(corr, 3), "truth_rms_db": round(float(10 * np.log10(np.mean(t ** 2) + 1e-12)), 1)}
    return res


def evaluate(slug: str) -> dict:
    p = Paths(slug)
    folder, short = TESTS[slug][0], TESTS[slug][1]
    ref = midi_ref(config.CORPUS / "mid" / f"{folder}__{short}.mid")
    bg = config.load_json(p.beatgrid)
    out = {"beats": eval_beats(bg, ref)}
    if (p.analysis / "drums.json").exists():
        out["drums"] = eval_drums(config.load_json(p.analysis / "drums.json"), bg, ref)
    if (p.analysis / "sections.json").exists():
        out["sections"] = eval_sections(config.load_json(p.analysis / "sections.json"), bg, ref)
    out["separation"] = eval_sep(p, bg, OUT / slug)
    if p.log.exists():
        out["timings"] = config.load_json(p.log)
    if (p.analysis / "stems.json").exists():
        out["routing"] = {k: v["stem"] + (" (fallback)" if v["fallback"] else "")
                          for k, v in config.load_json(p.analysis / "stems.json")["routing"].items()}
    config.save_json(p.analysis / "eval.json", out)
    return out


if __name__ == "__main__":
    import json

    for s in sys.argv[1:] or list(TESTS):
        r = evaluate(s)
        r.pop("timings", None)
        print(s, json.dumps(r, indent=1))
