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

Stem evidence (kit path): `stem_onsets` measures an onset-strength envelope (positive mel
flux of the linear magnitude, so a silent stem stays near zero) on every DrumSep piece stem
and keeps its peaks plus a coarse RMS track. It is stored in drums.json as `stem_onsets`
(beat-grid independent). `refine_kit_hits` then re-reads the ADTOF hits against it:
crash only where the crash stem has its own attack (a ringing crash no longer turns the ride
pulse into crashes), ride vs hi-hat by which stem carries the attack, toms only where the
tom stem rises clearly above the kick/snare bleed it normally carries, tom pitch from the
tom stem's spectral peak (one drum stays one lane). The chart stage reads the same evidence
to stamp the timekeeping pulse (`rb3f.chart.drums.pulse_plan`).
"""
from __future__ import annotations

import bisect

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


# ============================================================================ piece-stem evidence
PIECES = ("kick", "snare", "toms", "hh", "ride", "crash")
ONSET_HOP = 256
RMS_RATE = 20                  # coarse RMS track, values per second
STEM_ONSETS_VERSION = 1
STEM_ONSETS_FILE = "drum_stem_onsets.json"   # in analysis/, written by transcribe_drums
REFINE_VERSION = 1
# refine_kit_hits thresholds (calibrated on evil_woman / uprising against the hand charts,
# docs/DRUMS_QA_NOTES.md section 5)
CRASH_REL = 0.25               # crash attack >= this share of the crash stem's loud attacks
CRASH_OVER_CYM = 1.5           # ... and this much stronger than the ride/hh attack there
TOM_BLEED_X = 3.0              # tom attack >= this many times the song's kick/snare bleed level
TOM_REL = 0.12                 # ... and >= this share of the tom stem's loud attacks
TOM_REL_ALONE = 0.04           # a tom detected without a kick/snare hit needs only this much
PITCH_SPLIT_SEMITONES = 2.5    # tom pitch clusters further apart than this are different drums
PITCH_SPREAD_SPLIT = 7.0       # no gap, but p10-p90 wider than this: k-means split (one drum's
                               # measured pitch spreads ~4 semitones, uprising 88-112 Hz)


def onset_envelope(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(flux, rms) per ONSET_HOP frame. Flux is the positive mel-band difference of the
    *linear* magnitude (square-root compressed), so it scales with the stem's level."""
    import librosa

    S = np.abs(librosa.stft(np.ascontiguousarray(x, dtype=np.float32), n_fft=2048, hop_length=ONSET_HOP,
                            center=True))
    M = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=64)
    M = np.sqrt(np.sqrt(M))
    flux = np.maximum(0.0, np.diff(M, axis=1, prepend=M[:, :1])).sum(0)
    n = len(x) // ONSET_HOP * ONSET_HOP
    rms = np.sqrt(np.mean(np.asarray(x[:n], dtype=np.float64).reshape(-1, ONSET_HOP) ** 2, axis=1))
    return flux.astype(np.float32), rms.astype(np.float32)


def stem_onsets(pieces: dict, sr: int) -> dict:
    """Peaks of each piece stem's onset envelope + a coarse RMS track (JSON-ready).

    {"version", "hop_s", "rms_rate", "stems": {name: [[t, strength], ...]},
     "rms_db": {name: [db at RMS_RATE]}, "scale": {name: p95 of peak strengths}}"""
    out = {"version": STEM_ONSETS_VERSION, "hop_s": round(ONSET_HOP / sr, 6), "rms_rate": RMS_RATE,
           "stems": {}, "rms_db": {}, "scale": {}}
    for name in PIECES:
        x = pieces.get(name)
        if x is None or len(x) < 4096:
            continue
        env, rms = onset_envelope(x, sr)
        if len(env) < 5:
            continue
        floor = max(1e-3, 0.01 * float(np.percentile(env, 99.9)))
        loc = (env[2:-2] >= env[1:-3]) & (env[2:-2] >= env[:-4]) & (env[2:-2] > env[3:-1]) & \
              (env[2:-2] >= env[4:]) & (env[2:-2] >= floor)
        idx = np.nonzero(loc)[0] + 2
        hop = ONSET_HOP / sr
        pk = [[round(float(i * hop), 3), float(f"{env[i]:.3g}")] for i in idx]
        out["stems"][name] = pk
        out["scale"][name] = float(f"{np.percentile([p[1] for p in pk], 95):.3g}") if pk else 0.0
        step = max(1, int(round(sr / ONSET_HOP / RMS_RATE)))
        m = len(rms) // step * step
        r = np.sqrt(np.mean(rms[:m].reshape(-1, step) ** 2, axis=1)) if m else np.zeros(0)
        out["rms_db"][name] = [round(float(v), 1) for v in 20 * np.log10(r + 1e-9)]
    return out


def load_piece_stems(extra_dir) -> tuple[dict, int]:
    """DrumSep piece stems (`stems/extra/drum_<name>.wav`) as mono arrays."""
    from pathlib import Path

    pieces, sr = {}, 44100
    for n in PIECES:
        f = Path(extra_dir) / f"drum_{n}.wav"
        if f.exists():
            pieces[n], sr = read_audio(f, mono=True)
    return pieces, sr


class StemEvidence:
    """Lookup helper over `stem_onsets` output."""

    def __init__(self, so: dict | None):
        so = so or {}
        self.ok = bool(so.get("stems"))
        self.t, self.s = {}, {}
        for n, pk in (so.get("stems") or {}).items():
            self.t[n] = [p[0] for p in pk]
            self.s[n] = [p[1] for p in pk]
        self.scale = dict(so.get("scale") or {})
        self.rms = {n: np.asarray(v, float) for n, v in (so.get("rms_db") or {}).items()}
        self.rate = float(so.get("rms_rate") or RMS_RATE)

    def has(self, name: str) -> bool:
        return name in self.t

    def at(self, name: str, t: float, before: float = 0.035, after: float = 0.035) -> float:
        """Strongest attack of a stem in [t - before, t + after] (0 when none)."""
        ts = self.t.get(name)
        if not ts:
            return 0.0
        i = bisect.bisect_left(ts, t - before)
        best = 0.0
        while i < len(ts) and ts[i] <= t + after:
            best = max(best, self.s[name][i])
            i += 1
        return best

    def level_db(self, name: str, t0: float, t1: float, q: float = 90) -> float:
        """Percentile of a stem's RMS (dB) over [t0, t1)."""
        r = self.rms.get(name)
        if r is None or not len(r):
            return -120.0
        a, b = max(0, int(t0 * self.rate)), max(0, int(t1 * self.rate))
        seg = r[a:max(a + 1, b)]
        return float(np.percentile(seg, q)) if len(seg) else -120.0


def _tom_pitch(x: np.ndarray, sr: int, t: float) -> float:
    """Frequency (Hz) of the strongest spectral peak 50-400 Hz in 20-120 ms after the hit."""
    i0 = int((t + 0.02) * sr)
    seg = x[max(0, i0):max(0, i0) + int(0.1 * sr)]
    if len(seg) < 256:
        return 0.0
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=16384))
    f = np.fft.rfftfreq(16384, 1 / sr)
    band = (f >= 50) & (f <= 400)
    return float(f[band][int(np.argmax(sp[band]))])


def _pitch_clusters(p: np.ndarray, max_k: int = 3) -> np.ndarray:
    """Rank (0 = lowest) of each tom pitch; clusters split only at gaps wider than
    PITCH_SPLIT_SEMITONES, so one drum played throughout stays one cluster."""
    st = 12 * np.log2(np.maximum(p, 30.0) / 440.0)
    order = np.argsort(st)
    s = st[order]
    gaps = np.diff(s)
    n = len(s)
    # candidate split points: big gaps whose both sides hold >= 8 % of the hits
    cand = [i for i in np.argsort(-gaps) if gaps[i] > PITCH_SPLIT_SEMITONES
            and min(i + 1, n - i - 1) >= max(2, 0.08 * n)]
    cuts = sorted(cand[:max_k - 1])
    spread = float(np.percentile(st, 90) - np.percentile(st, 10)) if n >= 5 else 0.0
    if not cuts and spread >= PITCH_SPREAD_SPLIT:
        # no clear gap but a wide, continuous pitch range (melodic log drums): split it
        k = 3 if spread >= 1.6 * PITCH_SPREAD_SPLIT and n >= 9 else 2
        rank, _ = _kmeans_1d_order(st[:, None], k, st)
        return rank
    rank_sorted = np.zeros(n, int)
    for c in cuts:
        rank_sorted[c + 1:] += 1
    rank = np.empty(n, int)
    rank[order] = rank_sorted
    return rank


def refine_kit_hits(hits: list[dict], so: dict | None, tom_audio=None, sr: int = 44100) -> tuple[list[dict], dict]:
    """Re-read kit hits (finished drums.json hits) against the piece-stem evidence.

    Returns (new hits, info). Without evidence the hits come back unchanged."""
    ev = StemEvidence(so)
    info = {"refined": False}
    if not ev.ok or not hits:
        return hits, info
    info["refined"] = REFINE_VERSION
    cym = [n for n in ("crash", "ride", "hh") if ev.has(n)]
    out, moved = [], {"crash->ride": 0, "crash->hh": 0, "ride->hh": 0, "hh->ride": 0, "ride->crash": 0,
                      "tom_bleed_dropped": 0, "cymbal_no_attack": 0}
    # kick/snare bleed level in the tom stem: median tom/(kick|snare) attack ratio at the
    # kick and snare hits
    ratios = []
    for h in hits:
        if h["cls"] in ("kick", "snare"):
            dr = max(ev.at("kick", h["t"]), ev.at("snare", h["t"]))
            if dr > 0:
                ratios.append(ev.at("toms", h["t"]) / dr)
    bleed = float(np.median(ratios)) if ratios else 0.0
    info["tom_bleed_ratio"] = round(bleed, 3)
    cscale = ev.scale.get("crash", 0.0)
    tscale = ev.scale.get("toms", 0.0)
    ks_times = sorted(h["t"] for h in hits if h["cls"] in ("kick", "snare"))
    toms_kept = []
    for h in hits:
        cls, t = h["cls"], h["t"]
        if cls in ("crash", "ride", "hihat_closed", "hihat_open") and cym:
            s = {n: ev.at(n, t) for n in cym}
            other = max(s.get("ride", 0.0), s.get("hh", 0.0))
            is_crash = s.get("crash", 0.0) >= CRASH_REL * cscale and s.get("crash", 0.0) >= CRASH_OVER_CYM * other
            if cls == "crash" and not is_crash:
                if other <= 0:
                    moved["cymbal_no_attack"] += 1       # a ringing crash: no attack anywhere
                    continue
                else:
                    # hh and ride bleed into each other: only a clear 2x difference moves a hit
                    cls = "hihat_closed" if s.get("hh", 0.0) > 2.0 * s.get("ride", 0.0) else "ride"
                    moved["crash->ride" if cls == "ride" else "crash->hh"] += 1
            elif cls == "ride":
                if is_crash and s.get("crash", 0.0) >= 2 * CRASH_OVER_CYM * other:
                    cls = "crash"
                    moved["ride->crash"] += 1
                elif s.get("hh", 0.0) > 2.0 * s.get("ride", 0.0):
                    cls = "hihat_closed"
                    moved["ride->hh"] += 1
            elif cls.startswith("hihat") and s.get("ride", 0.0) > 2.0 * s.get("hh", 0.0) and not is_crash:
                cls = "ride"
                moved["hh->ride"] += 1
            out.append({**h, "cls": cls})
            continue
        if cls.startswith("tom_") and ev.has("toms"):
            tv = ev.at("toms", t)
            dr = max(ev.at("kick", t), ev.at("snare", t))
            # bleed shows up as a tom detection *with* a kick/snare detection; a tom detected
            # on its own only needs some attack on the tom stem
            with_ks = any(abs(u - t) <= 0.03 for u in ks_times[max(0, bisect.bisect_left(ks_times, t - 0.03)):
                                                                bisect.bisect_left(ks_times, t + 0.031)])
            if tv < (TOM_REL if with_ks else TOM_REL_ALONE) * tscale or \
                    (with_ks and dr > 0 and tv < TOM_BLEED_X * bleed * dr):
                moved["tom_bleed_dropped"] += 1
                continue
            toms_kept.append(len(out))
        out.append(dict(h))
    # tom pitch from the tom stem: one drum played throughout stays one lane
    if tom_audio is not None and len(toms_kept) >= 4:
        pitches = np.array([_tom_pitch(tom_audio, sr, out[i]["t"]) for i in toms_kept])
        rank = _pitch_clusters(pitches)
        k = int(rank.max()) + 1
        med = [float(np.median(pitches[rank == r])) for r in range(k)]
        if k == 1:
            names = ["tom_low" if med[0] < 120 else "tom_mid"]
        elif k == 2:
            names = ["tom_low", "tom_high"] if med[1] / max(med[0], 1) > 1.6 else (
                ["tom_low", "tom_mid"] if med[0] < 120 else ["tom_mid", "tom_high"])
        else:
            names = ["tom_low", "tom_mid", "tom_high"]
        for i, r in zip(toms_kept, rank):
            out[i]["cls"] = names[r]
        info["tom_pitch_hz"] = {names[r]: round(med[r]) for r in range(k)}
    info["changes"] = {k: v for k, v in moved.items() if v}
    out.sort(key=lambda h: (h["t"], h["cls"]))
    return out, info


_EVIDENCE_CACHE: dict = {}


def evidence_for_song(song_dir, dj: dict) -> tuple[dict | None, list[dict], dict]:
    """(stem_onsets, kit hits refined against them, refine info) for the chart stage.

    Uses drums.json's own `stem_onsets` / refinement when present; otherwise measures the
    DrumSep stems in `song_dir/stems/extra` (read-only, cached per file set in memory).
    Non-kit songs and songs without piece stems come back unchanged."""
    from pathlib import Path

    hits = list(dj.get("hits", []))
    if dj.get("kit", "kit") != "kit":
        return None, hits, {}
    so = dj.get("stem_onsets")
    if so is None and song_dir and dj.get("stem_onsets_file"):
        f = Path(song_dir) / "analysis" / dj["stem_onsets_file"]
        if f.exists():
            import json

            so = json.loads(f.read_text(encoding="utf-8"))
    done = (dj.get("refine") or {}).get("refined") == REFINE_VERSION
    if so and done:
        return so, hits, dj.get("refine", {})
    extra = Path(song_dir) / "stems" / "extra" if song_dir else None
    tom_audio, sr = None, 44100
    if extra is not None and extra.exists():
        files = [extra / f"drum_{n}.wav" for n in PIECES]
        key = tuple((str(f), f.stat().st_mtime_ns) for f in files if f.exists())
        if key:
            if key not in _EVIDENCE_CACHE:
                pieces, sr = load_piece_stems(extra)
                _EVIDENCE_CACHE.clear()
                _EVIDENCE_CACHE[key] = (so or stem_onsets(pieces, sr), pieces.get("toms"), sr)
            so, tom_audio, sr = _EVIDENCE_CACHE[key]
    if not so:
        return None, hits, {}
    if done:
        return so, hits, dj.get("refine", {})
    new, info = refine_kit_hits(hits, so, tom_audio, sr)
    return so, new, info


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
            extra = {}
            so = stem_onsets(pieces, sr) if pieces else None
            if so:
                hits, rinfo = refine_kit_hits(hits, so, pieces.get("toms"), sr)
                # ~0.5 MB of peaks: kept beside drums.json, which other tools read whole
                from rb3f import config

                config.save_json(paths.analysis / STEM_ONSETS_FILE, so, indent=None)
                extra = {"stem_onsets_file": STEM_ONSETS_FILE, "refine": rinfo}
            note = ("ADTOF 5-class on drums stem; cymbal->crash/ride and hihat open/closed from DrumSep stems; "
                    "toms ranked by pitch" + ("; refined against DrumSep stem attacks" if so else "")
                    + ("" if pieces else " (no DrumSep stems: defaults)"))
        else:
            ons = onsets(y, sr, delta=0.05)
            raw, extra = percussion_hits(y, sr, ons)
            hits = finish(raw)
            note = ("non-kit percussion: drums-stem onsets clustered song-wide by brightness into "
                    "perc_low/mid/high (low = log drum / bass drum like, high = shaker/clap like)")
        out = {"hits": hits, "kit": "kit" if kit else "percussion", "source_stem": "drums",
               "class_map_note": note, "groove_stats": stats, "adtof_counts": {k: int(len(v)) for k, v in peaks.items()},
               **(extra if kit else ({"percussion_clusters": extra} if extra else {}))}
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
