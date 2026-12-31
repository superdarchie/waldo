"""Reference-free check of the vocal chart against the lead stem (numbers and pictures, no text).

`rb3f vocals-check <slug> [--out DIR]` reads the vocal parts from chart/chart.json (so it also
judges hand edits), tracks the lead stem with **torchcrepe** (bundled `full` weights; independent
of the FCPE tracker that built the notes) and reports:

* per pitched note: ok / octave (sung pitch +-12 or 24 st away, within OK_ST) / wrong (further than
  OK_ST) / silent (voiced share < SILENT_SHARE); talkies: ok / silent;
* per phrase: sung time inside the marker vs the marker length;
* uncovered sung time (voiced, loud frames outside every phrase);
* per WINDOW_S window: flags, and a PNG for every flagged window in `<song>/qa/vocals/`
  (default) - sung pitch dots over note boxes coloured by verdict, phrases shaded, time ticks only;
  no lyric text is drawn or written.

The report (`check.json`, with a hash of the vocal parts) is read by `rb3f validate`: warnings for
flagged windows, and one warning when the report is older than the chart.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rb3f.vocals.common import HOP, SR16, frame_db, log, read_mono, release_gpu, torch_device

OK_ST = 1.5
SILENT_SHARE = 0.3
WINDOW_S = 20.0
BAD_SHARE = 0.3          # window flag: share of pitched notes that are octave / wrong / silent
UNCOVERED_WIN_S = 3.0    # window flag: sung seconds outside phrases
LOW_SUNG_RATIO = 0.25    # phrase flag: sung time / marker length


def vocals_hash(chart) -> str:
    h = hashlib.sha1()
    for k in ("vocals", "harm2", "harm3"):
        v = chart.parts.get(k)
        if v is None:
            continue
        h.update(k.encode())
        for n in sorted(v.notes, key=lambda n: n.tick):
            h.update(f"{n.tick},{n.dur},{n.pitch};".encode())
        for s in sorted(v.phrases, key=lambda s: s.tick):
            h.update(f"P{s.tick},{s.dur};".encode())
    return h.hexdigest()[:16]


def lead_audio(song_dir: Path) -> np.ndarray:
    """Lead stem at 16 kHz, with the backing mixed in over the spans vocals.json promoted (as the
    analysis did); for a duet the full vocal stem (PART VOCALS alternates between the singers).
    Read only - nothing is cached or written."""
    st = song_dir / "stems"
    vj = song_dir / "analysis" / "vocals.json"
    spans, duet = [], False
    if vj.exists():
        try:
            sm = json.loads(vj.read_text(encoding="utf-8")).get("summary") or {}
            spans = sm.get("backing_promoted_spans") or []
            duet = bool((sm.get("duet") or {}).get("detected"))
        except Exception:
            spans = []
    if duet and (st / "vocals.wav").exists():
        return read_mono(st / "vocals.wav")      # duet: PART VOCALS alternates between the two stems
    name = "vocals_lead" if (st / "vocals_lead.wav").exists() else "vocals"
    x = read_mono(st / f"{name}.wav")
    if spans and (st / "vocals_backing.wav").exists():
        from scipy.ndimage import uniform_filter1d

        b = read_mono(st / "vocals_backing.wav")
        n = min(len(x), len(b))
        g = np.zeros(n, np.float32)
        for a, c in spans:
            g[int(a * SR16):int(c * SR16)] = 1.0
        x = (x[:n] + uniform_filter1d(g, 1601) * b[:n]).astype(np.float32)
    return x


def crepe_track(x16: np.ndarray, device: str | None = None) -> dict:
    import torch
    import torchcrepe

    dev = device or torch_device(1200)
    hop = int(SR16 * HOP)
    f0s, pers = [], []
    chunk = SR16 * 30
    with torch.no_grad():
        for a in range(0, len(x16), chunk):
            seg = torch.from_numpy(x16[a:a + chunk].astype(np.float32)).unsqueeze(0)
            if seg.shape[1] < hop * 4:
                continue
            f, p = torchcrepe.predict(seg, SR16, hop, 65.0, 1100.0, "full", return_periodicity=True,
                                      batch_size=512, device=dev, pad=True)
            f0s.append(f[0].cpu().numpy())
            pers.append(p[0].cpu().numpy())
    release_gpu()
    f0 = np.concatenate(f0s) if f0s else np.zeros(0)
    per = np.concatenate(pers) if pers else np.zeros(0)
    db = frame_db(x16)
    n = min(len(f0), len(db))
    f0, per, db = f0[:n], per[:n], db[:n]
    act = db[db > -70]
    ref = float(np.percentile(act, 95)) if len(act) else -20.0
    voiced = (per >= 0.5) & (db >= ref - 35.0)
    midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f0, 1e-6) / 440.0), np.nan)
    return {"midi": midi, "voiced": voiced, "db": db, "ref_db": ref, "tracker": "torchcrepe full (bundled weights)"}


def _verdict(sung: np.ndarray, voiced: np.ndarray, pitch: int | None) -> str:
    if len(voiced) == 0 or voiced.mean() < SILENT_SHARE:
        return "silent"
    if pitch is None:
        return "ok"
    m = float(np.nanmedian(sung[voiced]))
    d = m - pitch
    if abs(d) <= OK_ST:
        return "ok"
    for k in (12, 24):
        if abs(abs(d) - k) <= OK_ST:
            return "octave"
    return "wrong"


def check(chart, tm, trk: dict) -> dict:
    v = chart.parts.get("vocals")
    n_fr = len(trk["midi"])
    fr = lambda t: max(0, min(n_fr, int(round(t / HOP))))
    notes = []
    for n in sorted(v.notes, key=lambda n: n.tick):
        t0, t1 = tm.tick_to_sec(n.tick), tm.tick_to_sec(n.tick + max(1, n.dur))
        a, b = fr(t0), max(fr(t0) + 1, fr(t1))
        talky = n.pitch is None or any(c in (n.flags or "") for c in "#^")
        verdict = _verdict(trk["midi"][a:b], trk["voiced"][a:b], None if talky else n.pitch)
        notes.append({"t0": round(t0, 3), "t1": round(t1, 3), "pitch": None if talky else n.pitch, "talky": talky,
                      "verdict": verdict})
    phrases = []
    inph = np.zeros(n_fr, bool)
    for s in sorted(v.phrases, key=lambda s: s.tick):
        t0, t1 = tm.tick_to_sec(s.tick), tm.tick_to_sec(s.tick + s.dur)
        a, b = fr(t0), max(fr(t0) + 1, fr(t1))
        inph[a:b] = True
        sung = float(trk["voiced"][a:b].sum() * HOP)
        phrases.append({"t0": round(t0, 3), "t1": round(t1, 3), "sung_s": round(sung, 2),
                        "ratio": round(sung / max(HOP, t1 - t0), 2)})
    unc = trk["voiced"] & ~inph
    from scipy.ndimage import binary_opening

    unc = binary_opening(unc, np.ones(20, bool))          # >= 0.2 s of continuous singing
    pitched = [x for x in notes if not x["talky"]]
    cnt = {k: sum(1 for x in pitched if x["verdict"] == k) for k in ("ok", "octave", "wrong", "silent")}
    cnt["talky_ok"] = sum(1 for x in notes if x["talky"] and x["verdict"] == "ok")
    cnt["talky_silent"] = sum(1 for x in notes if x["talky"] and x["verdict"] == "silent")
    dur = n_fr * HOP
    windows = []
    for w0 in np.arange(0.0, dur, WINDOW_S):
        w1 = w0 + WINDOW_S
        wn = [x for x in pitched if w0 <= x["t0"] < w1]
        bad = sum(1 for x in wn if x["verdict"] != "ok")
        u = float(unc[fr(w0):fr(w1)].sum() * HOP)
        lowp = [p for p in phrases if w0 <= p["t0"] < w1 and p["ratio"] < LOW_SUNG_RATIO]
        flags = []
        if len(wn) >= 3 and bad / len(wn) >= BAD_SHARE:
            flags.append(f"{bad}/{len(wn)} notes octave/wrong/silent")
        if u >= UNCOVERED_WIN_S:
            flags.append(f"{u:.1f} s sung outside phrases")
        if lowp:
            flags.append(f"{len(lowp)} phrases mostly unsung")
        windows.append({"t0": round(float(w0), 1), "t1": round(float(w1), 1), "notes": len(wn), "bad": bad,
                        "uncovered_s": round(u, 1), "flags": flags})
    return {"tracker": trk.get("tracker"), "notes": cnt, "pitched_notes": len(pitched),
            "bad_share": round((cnt["octave"] + cnt["wrong"] + cnt["silent"]) / max(1, len(pitched)), 3),
            "uncovered_s": round(float(unc.sum() * HOP), 1),
            "phrase_sung_ratio_p50": round(float(np.median([p["ratio"] for p in phrases])), 2) if phrases else None,
            "phrases_mostly_unsung": sum(1 for p in phrases if p["ratio"] < LOW_SUNG_RATIO),
            "windows": windows, "_notes": notes, "_phrases": phrases}


COLORS = {"ok": (60, 170, 90), "octave": (235, 150, 40), "wrong": (215, 60, 60), "silent": (150, 150, 150)}


def draw(path: Path, trk: dict, rep: dict, w0: float, w1: float, px_s: int = 50, lo: int = 36, hi: int = 84) -> None:
    """PNG of one window: phrases shaded, note boxes coloured by verdict, sung pitch dots, time ticks."""
    from PIL import Image, ImageDraw

    W, H, top, st_px = int((w1 - w0) * px_s), 300, 10, 5
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    X = lambda t: int((t - w0) * px_s)
    Y = lambda m: int(top + (hi - m) * st_px)
    for p in rep["_phrases"]:
        if p["t1"] > w0 and p["t0"] < w1:
            d.rectangle([X(max(w0, p["t0"])), 0, X(min(w1, p["t1"])), H - 20], fill=(232, 236, 245))
    for s in range(int(w0), int(w1) + 1):                 # 1 s ticks, 5 s ticks longer
        d.line([X(s), H - 20, X(s), H - (8 if s % 5 else 2)], fill=(90, 90, 90))
    for m in range(lo, hi + 1, 12):                       # octave lines (C)
        d.line([0, Y(m), W, Y(m)], fill=(225, 225, 225))
    for x in rep["_notes"]:
        if x["t1"] <= w0 or x["t0"] >= w1:
            continue
        c = COLORS[x["verdict"]]
        if x["talky"]:
            ym = Y((lo + hi) / 2)
            d.rectangle([X(x["t0"]), ym - 3, X(x["t1"]), ym + 3], outline=c)
        else:
            y = Y(min(hi, max(lo, x["pitch"])))
            d.rectangle([X(x["t0"]), y - 2, X(x["t1"]), y + 2], fill=c)
    a, b = int(w0 / HOP), min(len(trk["midi"]), int(w1 / HOP))
    for k in range(a, b, 2):
        m = trk["midi"][k]
        if not np.isnan(m) and lo <= m <= hi:
            xx, yy = X(k * HOP), Y(m)
            d.point([(xx, yy), (xx + 1, yy)], fill=(40, 80, 200))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def backing_audio(song_dir: Path) -> np.ndarray | None:
    f = Path(song_dir) / "stems" / "vocals_backing.wav"
    return read_mono(f) if f.exists() else None


def check_harmony(chart, tm, trk_b: dict) -> dict:
    """Harmony parts against the backing stem. The tracker follows the DOMINANT backing voice only,
    so a harmony note is ok (dominant voice within OK_ST, octave allowed), other (backing sings,
    but another pitch - may be a quieter voice of the chord), or silent (no backing singing).
    Also: seconds of dominant backing singing with no harmony note."""
    n_fr = len(trk_b["midi"])
    fr = lambda t: max(0, min(n_fr, int(round(t / HOP))))
    res = {}
    under = np.zeros(n_fr, bool)
    for k in ("harm1", "harm2", "harm3"):          # harm1 exists only in the duet layout
        p = chart.parts.get(k)
        if p is None or not p.notes:
            continue
        cnt = {"ok": 0, "other": 0, "silent": 0}
        for n in p.notes:
            t0, t1 = tm.tick_to_sec(n.tick), tm.tick_to_sec(n.tick + max(1, n.dur))
            a, b = fr(t0), max(fr(t0) + 1, fr(t1))
            under[a:b] = True
            v = _verdict(trk_b["midi"][a:b], trk_b["voiced"][a:b], n.pitch)
            cnt["ok" if v in ("ok", "octave") else ("silent" if v == "silent" else "other")] += 1
        res[k] = {**cnt, "notes": len(p.notes)}
    from scipy.ndimage import binary_opening

    sung = binary_opening(trk_b["voiced"], np.ones(20, bool))
    res["backing_sung_s"] = round(float(sung.sum() * HOP), 1)
    res["backing_without_harmony_note_s"] = round(float((sung & ~under).sum() * HOP), 1)
    return res


def run(song_dir: Path, out_dir: Path | None = None, png: bool = True) -> dict:
    from rb3f.model import Chart
    from rb3f.timing import TempoMap

    song_dir = Path(song_dir)
    cp = song_dir / "chart" / "chart.json"
    ch = Chart.load(cp)
    tm = TempoMap.from_chart(ch)
    trk = crepe_track(lead_audio(song_dir))
    rep = check(ch, tm, trk)
    xb = backing_audio(song_dir)
    if "harm1" in ch.parts and (song_dir / "stems" / "vocals.wav").exists():
        xb = read_mono(song_dir / "stems" / "vocals.wav")     # duet layout: both singers' own lines
    if xb is not None and any(ch.parts.get(k) is not None for k in ("harm2", "harm3")):
        rep["harmony"] = check_harmony(ch, tm, crepe_track(xb))
    rep["chart_vocals_hash"] = vocals_hash(ch)
    vjp = song_dir / "analysis" / "vocals.json"
    if vjp.exists():                       # words the two recognisers read differently (no lyrics.txt)
        agr = (json.loads(vjp.read_text(encoding="utf-8")).get("summary") or {}).get("asr_agreement") or {}
        if agr:
            rep["recognisers"] = {"flagged_share": agr.get("charted_flagged_share"),
                                  "doubtful_windows": agr.get("doubtful_windows") or []}
            for t0, t1, sh, n in rep["recognisers"]["doubtful_windows"]:
                log(f"vocal check: words doubtful at {t0:.0f}-{t1:.0f} s ({sh:.0%} of {n} words read differently "
                    "by the two recognisers)")
    out = Path(out_dir) if out_dir else song_dir / "qa" / "vocals"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("window_*.png"):
        f.unlink()
    if png:
        for w in rep["windows"]:
            if w["flags"]:
                f = out / f"window_{int(w['t0']):04d}s.png"
                draw(f, trk, rep, w["t0"], w["t1"])
                w["png"] = f.name
    keep = {k: v for k, v in rep.items() if not k.startswith("_")}
    (out / "check.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")
    log(f"vocal check: {rep['pitched_notes']} pitched notes - ok {rep['notes']['ok']}, octave {rep['notes']['octave']}, "
        f"wrong {rep['notes']['wrong']}, silent {rep['notes']['silent']}; uncovered {rep['uncovered_s']} s; "
        f"{sum(1 for w in rep['windows'] if w['flags'])} flagged windows -> {out}"
        + (f"; harmony {rep['harmony']}" if rep.get("harmony") else ""))
    return keep


def warnings_from_report(rep: dict, chart, tm, I) -> None:
    """Validator hook: flagged windows (and a stale report) as warnings."""
    if not rep:
        return
    if rep.get("chart_vocals_hash") != vocals_hash(chart):
        I.warn("vocal_check_stale", "vocal check report is older than the vocal chart (re-run rb3f vocals-check)",
               "vocals", None)
        return
    for w in rep.get("windows", []):
        if w.get("flags"):
            I.warn("vocal_check", "; ".join(w["flags"]) + (f" (see qa/vocals/{w['png']})" if w.get("png") else ""),
                   "vocals", None, tm.sec_to_tick(w["t0"]))
