"""drums.json: class-labelled drum hits.

Kit path  : ADTOF-pytorch Frame_RNN (5 classes: kick snare toms hihat cymbal, 100 fps) on the drums
            stem, then a Riley & Dixon (2025) style expansion with the MDX23C DrumSep piece stems:
            cymbal -> crash/ride by the louder piece stem (and -> tom when the toms stem dominates),
            hihat -> open/closed by sustain, toms -> high/mid/low by song-wide pitch clustering,
            velocity from the piece-stem RMS in a 50 ms window.
Percussion: when the drums stem is not a kit (no kick+backbeat-snare groove), onsets of the
            drums stem are clustered song-wide (k-means on spectral centroid / low / high band
            ratios) into perc_low / perc_mid / perc_high, ordered by brightness, so the same
            instrument always gets the same class.
Synthetic : no active drums stem -> the same clustering on onsets of the other (non-vocal) stems.
"""
from __future__ import annotations

import numpy as np

from rb3f.audio import free_gpu, frame_rms_db, read_audio

ADTOF_LABELS = ["kick", "snare", "tom", "hihat", "cymbal"]   # LABELS_5 = [35, 38, 47, 42, 49]
CLASSES = ["kick", "snare", "hihat_closed", "hihat_open", "tom_high", "tom_mid", "tom_low", "ride", "crash",
           "perc_low", "perc_mid", "perc_high"]


def adtof_peaks(path) -> tuple[dict, np.ndarray]:
    import torch
    from adtof_pytorch import (FRAME_RNN_THRESHOLDS, LABELS_5, PeakPicker, calculate_n_bins, create_frame_rnn_model,
                               get_default_weights_path, load_audio_for_model, load_pytorch_weights)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_frame_rnn_model(calculate_n_bins())
    model.eval()
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        model = load_pytorch_weights(model, get_default_weights_path(), strict=False)
    model.to(dev)
    x = load_audio_for_model(str(path)).to(dev)
    with torch.no_grad():
        act = model(x).cpu().numpy()
    del model, x
    free_gpu()
    peaks = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=100).pick(act, labels=LABELS_5)[0]
    lab = dict(zip(LABELS_5, ADTOF_LABELS))
    return {lab[k]: np.array(sorted(v)) for k, v in peaks.items()}, act[0]


def _win_rms(x: np.ndarray, sr: int, t: float, a: float, b: float) -> float:
    i0, i1 = max(0, int((t + a) * sr)), max(0, int((t + b) * sr))
    seg = x[i0:i1]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


def _centroid(x: np.ndarray, sr: int, t: float, dur: float = 0.08) -> tuple[float, float, float]:
    i0 = max(0, int((t - 0.005) * sr))
    seg = x[i0:i0 + int(dur * sr)]
    if len(seg) < 64:
        return 1000.0, 0.0, 0.0
    seg = seg * np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg, n=4096)) ** 2
    f = np.fft.rfftfreq(4096, 1 / sr)
    tot = spec.sum() + 1e-12
    cen = float((spec * f).sum() / tot)
    low = float(spec[f < 200].sum() / tot)
    high = float(spec[f > 5000].sum() / tot)
    return cen, low, high


def _kmeans_1d_order(feats: np.ndarray, k: int, key: np.ndarray, seed: int = 0) -> tuple[np.ndarray, list]:
    from sklearn.cluster import KMeans

    k = min(k, len(feats))
    if k <= 1:
        return np.zeros(len(feats), int), [0]
    z = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
    order = np.argsort([key[km.labels_ == c].mean() for c in range(k)])   # low -> high
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    return rank[km.labels_], [int((km.labels_ == c).sum()) for c in order]


def groove_stats(peaks: dict, beats: list[dict], active_spans: list) -> dict:
    """How kit-like is the detected pattern? Kick + backbeat snare coverage over active bars."""
    bar_of, beats_by_bar = {}, {}
    for e in beats:
        beats_by_bar.setdefault(e["bar"], []).append(e)
    times = np.array([e["t"] for e in beats])

    def nearest(t):
        i = int(np.argmin(np.abs(times - t)))
        return beats[i], abs(times[i] - t)

    snare = peaks.get("snare", np.array([]))
    kick = peaks.get("kick", np.array([]))
    on_backbeat = 0
    bars_with = {}
    for t in snare:
        e, d = nearest(t)
        if d < 0.07 and e["beat"] in (2, 4):
            on_backbeat += 1
            bars_with.setdefault(e["bar"], set()).add("s")
    for t in kick:
        e, d = nearest(t)
        if d < 0.07:
            bars_with.setdefault(e["bar"], set()).add("k")

    def active(t):
        return any(a <= t <= b for a, b in active_spans)

    act_bars = [b for b, es in beats_by_bar.items() if active(es[0]["t"]) and not es[0].get("synthetic")]
    both = sum(1 for b in act_bars if bars_with.get(b, set()) >= {"s", "k"})
    return {"snare_hits": int(len(snare)), "kick_hits": int(len(kick)),
            "snare_backbeat_ratio": round(on_backbeat / max(1, len(snare)), 3),
            "active_bars": len(act_bars), "kick_backbeat_bar_coverage": round(both / max(1, len(act_bars)), 3)}


def kit_hits(peaks: dict, pieces: dict, sr: int) -> list[dict]:
    hits = []
    E = lambda name, t, a=-0.01, b=0.05: _win_rms(pieces[name], sr, t, a, b) if name in pieces else 0.0
    for t in peaks.get("kick", []):
        hits.append({"t": float(t), "cls": "kick", "e": E("kick", t)})
    for t in peaks.get("snare", []):
        hits.append({"t": float(t), "cls": "snare", "e": E("snare", t)})
    for t in peaks.get("hihat", []):
        early, late = E("hh", t, -0.005, 0.04), E("hh", t, 0.09, 0.22)
        hits.append({"t": float(t), "cls": "hihat_open" if early > 0 and late / early > 0.5 else "hihat_closed",
                     "e": early})
    tom_t = list(peaks.get("tom", []))
    for t in peaks.get("cymbal", []):
        cr, ri, to = E("crash", t, -0.005, 0.08), E("ride", t, -0.005, 0.08), E("toms", t, -0.005, 0.08)
        if to > 3.0 * (cr + ri) and to > 0:
            tom_t.append(t)
            continue
        hits.append({"t": float(t), "cls": "crash" if cr >= ri else "ride", "e": max(cr, ri)})
    if tom_t:
        tom_t = np.array(sorted(tom_t))
        src = pieces.get("toms")
        feats = np.array([_centroid(src, sr, t)[0] if src is not None else 300.0 for t in tom_t])
        logc = np.log(np.maximum(feats, 30.0))
        if len(tom_t) >= 6:
            rank, _ = _kmeans_1d_order(logc[:, None], 3, logc)
            k = rank.max() + 1
            names = {3: ["tom_low", "tom_mid", "tom_high"], 2: ["tom_low", "tom_high"], 1: ["tom_mid"]}[k]
        else:
            rank = np.ones(len(tom_t), int)
            names = ["tom_low", "tom_mid", "tom_high"]
        for t, r in zip(tom_t, rank):
            hits.append({"t": float(t), "cls": names[r], "e": E("toms", t)})
    return hits


def percussion_hits(y: np.ndarray, sr: int, onset_list: list[dict]) -> tuple[list[dict], dict]:
    ts = np.array([o["t"] for o in onset_list])
    if len(ts) == 0:
        return [], {}
    feats = np.array([_centroid(y, sr, t) for t in ts])
    logc = np.log(np.maximum(feats[:, 0], 30.0))
    X = np.stack([logc, feats[:, 1], feats[:, 2]], 1)
    rank, sizes = _kmeans_1d_order(X, 3, logc)
    k = rank.max() + 1
    names = {3: ["perc_low", "perc_mid", "perc_high"], 2: ["perc_low", "perc_high"], 1: ["perc_mid"]}[k]
    hits = [{"t": float(t), "cls": names[r], "e": _win_rms(y, sr, t, -0.005, 0.05)} for t, r in zip(ts, rank)]
    cents = {names[r]: round(float(np.exp(np.median(logc[rank == r])))) for r in range(k)}
    return hits, {"cluster_sizes": dict(zip(names, sizes)), "median_centroid_hz": cents}


def finish(hits: list[dict]) -> list[dict]:
    hits.sort(key=lambda h: (h["t"], h["cls"]))
    by = {}
    for h in hits:
        by.setdefault(h["cls"], []).append(h["e"])
    ref = {c: (np.percentile(v, 95) or 1.0) for c, v in by.items()}
    out = []
    for h in hits:
        v = h["e"] / ref[h["cls"]] if ref[h["cls"]] > 0 else 0.5
        out.append({"t": round(h["t"], 4), "cls": h["cls"], "vel": round(float(np.clip(v, 0.05, 1.0)), 3)})
    return out


def transcribe_drums(paths, beats: list[dict], drums_route: dict, stems_info: dict, mode: str = "auto") -> dict:
    from rb3f.audio.transcribe import onsets

    src = drums_route.get("stem", "drums")
    if src == "drums" and not drums_route.get("fallback"):
        y2, sr = read_audio(paths.stem("drums"))
        y = y2.mean(1)
        peaks, _ = adtof_peaks(paths.stem("drums"))
        spans = stems_info.get("drums", {}).get("active_spans", [])
        stats = groove_stats(peaks, beats, spans)
        if mode == "auto":
            kit = stats["kick_backbeat_bar_coverage"] >= 0.35 and stats["snare_backbeat_ratio"] >= 0.35
        else:
            kit = mode == "kit"
        if kit:
            pieces = {}
            for n in ("kick", "snare", "toms", "hh", "ride", "crash"):
                f = paths.extra / f"drum_{n}.wav"
                if f.exists():
                    pieces[n] = read_audio(f, mono=True)[0]
            hits = finish(kit_hits(peaks, pieces, sr))
            note = ("ADTOF 5-class on drums stem; cymbal->crash/ride and hihat open/closed from DrumSep stems; "
                    "toms ranked by pitch" + ("" if pieces else " (no DrumSep stems: defaults)"))
            extra = {}
        else:
            ons = onsets(y, sr, delta=0.05)
            raw, extra = percussion_hits(y, sr, ons)
            hits = finish(raw)
            note = ("non-kit percussion: drums-stem onsets clustered song-wide by brightness into "
                    "perc_low/mid/high (low = log drum / bass drum like, high = shaker/clap like)")
        out = {"hits": hits, "kit": "kit" if kit else "percussion", "source_stem": "drums",
               "class_map_note": note, "groove_stats": stats, "adtof_counts": {k: int(len(v)) for k, v in peaks.items()},
               **({"percussion_clusters": extra} if extra else {})}
    else:
        # synthesise a groove source from rhythmic onsets of the non-vocal stems
        acc, sr = None, 44100
        for n in ("bass", "guitar", "keys", "backing"):
            f = paths.stem(n)
            if f.exists():
                x, sr = read_audio(f, mono=True)
                acc = x if acc is None else acc + x
        ons = onsets(acc, sr, delta=0.1)
        raw, extra = percussion_hits(acc, sr, ons)
        hits = finish(raw)
        out = {"hits": hits, "kit": "percussion", "source_stem": "synth(bass+guitar+keys+backing)",
               "class_map_note": "no drums in the recording: rhythmic onsets of the other stems clustered into "
                                 "perc_low/mid/high as a groove source (synthetic)", "percussion_clusters": extra}
    present = sorted({h["cls"] for h in out["hits"]}, key=CLASSES.index)
    out["classes"] = present
    return out
