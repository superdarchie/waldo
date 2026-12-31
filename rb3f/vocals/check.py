"""Reference-free check of the vocal chart against the lead stem (numbers and pictures, no text).

`rb3f vocals-check <slug> [--out DIR]` reads the vocal parts from chart/chart.json (so it also
judges hand edits), tracks the lead stem with **torchcrepe** (bundled `full` weights; independent
of the FCPE tracker that built the notes) and reports:

* per pitched note: ok / octave (sung pitch +-12 or 24 st away, within OK_ST) / wrong (further than
  OK_ST) / silent (voiced share < SILENT_SHARE); talkies: ok / silent;
* per phrase: sung time inside the marker vs the marker length;
* uncovered sung time outside phrases, actual time under notes and gaps inside phrases;
* pitch agreement weighted by sung time, with and without octave folding;
* per WINDOW_S window: flags, and a PNG for every flagged window in `<song>/qa/vocals/`
  (default) - sung pitch dots over note boxes coloured by verdict, phrases shaded, time ticks only;
  no lyric text is drawn or written.

The report (`check.json`, with a hash of the vocal parts) is read by `rb3f validate`: warnings for
flagged windows, and one warning when the report is older than the chart.
"""
from __future__ import annotations

import hashlib
import json
from functools import cached_property
from pathlib import Path

import numpy as np

from rb3f.vocals.common import HOP, SR16, frame_db, log, read_mono, release_gpu, torch_device
from rb3f.vocals.coverage import runs

OK_ST = 1.5
SILENT_SHARE = 0.3
WINDOW_S = 20.0
BAD_SHARE = 0.3          # window flag: share of pitched notes that are octave / wrong / silent
UNCOVERED_WIN_S = 3.0    # window flag: sung seconds outside phrases
LOW_SUNG_RATIO = 0.25    # phrase flag: sung time / marker length
NOTE_GAP_S = 1.0         # uninterrupted voicing inside a phrase with no note


def vocals_hash(chart) -> str:
    h = hashlib.sha1()
    for k in ("vocals", "harm1", "harm2", "harm3"):
        v = chart.parts.get(k)
        if v is None:
            continue
        h.update(k.encode())
        for n in sorted(v.notes, key=lambda n: n.tick):
            h.update(f"{n.tick},{n.dur},{n.pitch},{n.flags},{n.lyric == '+'};".encode())
        for s in sorted(v.phrases, key=lambda s: s.tick):
            h.update(f"P{s.tick},{s.dur};".encode())
    return h.hexdigest()[:16]


def lead_audio(song_dir: Path, analysis: dict | None = None) -> np.ndarray:
    """Lead stem at 16 kHz, with the backing mixed in over the spans vocals.json promoted (as the
    analysis did); for a duet the full vocal stem (PART VOCALS alternates between the singers).
    Read only - nothing is cached or written."""
    st = song_dir / "stems"
    vj = song_dir / "analysis" / "vocals.json"
    spans, duet = [], False
    if analysis is not None or vj.exists():
        try:
            if analysis is None:
                analysis = json.loads(vj.read_text(encoding="utf-8"))
            sm = analysis.get("summary") or {}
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
            # pad=True includes the endpoint of a whole chunk. It is the first
            # frame of the next chunk, not an extra 10 ms of audio.
            frames = (seg.shape[1] + hop - 1) // hop
            f0s.append(f[0, :frames].cpu().numpy())
            pers.append(p[0, :frames].cpu().numpy())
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


def _playability(notes, trk, inph):
    """Time-weighted diagnostics. Each frame contributes at most once, even on a melisma."""
    voiced = trk["voiced"]
    target = np.full(len(voiced), np.nan)
    talky = np.zeros(len(voiced), bool)
    for n in notes:
        a = max(0, round(n["t0"] / HOP))
        b = max(a + 1, round(n["t1"] / HOP))
        if n["talky"]:
            talky[a:b] = True
        else:
            target[a:b] = n["pitch"]
    pitched = np.isfinite(target)
    under = pitched | talky
    diff = trk["midi"] - target
    exact = voiced & (np.abs(diff) <= OK_ST)
    folded = voiced & (np.abs((diff + 6) % 12 - 6) <= OK_ST)
    missing = voiced & ~under
    gaps = runs(missing & inph)
    longest = max(gaps, key=lambda g: g[1] - g[0], default=(0, 0))

    def seconds(mask):
        return round(float(mask.sum()) * HOP, 2)

    def share(hit, base):
        return round(float(hit.sum() / base.sum()), 3) if base.any() else None

    cont = sum(n["continuation"] for n in notes)
    return {"syllables": len(notes) - cont, "continuations": cont,
            "voiced_s": seconds(voiced), "voiced_under_note_s": seconds(voiced & under),
            "voiced_without_note_s": seconds(missing), "inside_phrase_without_note_s": seconds(missing & inph),
            "longest_inside_gap_s": round((longest[1] - longest[0]) * HOP, 2),
            "unvoiced_under_note_s": seconds(~voiced & under), "talky_s": seconds(talky),
            "voiced_under_pitch_s": seconds(voiced & pitched),
            "same_register_share": share(exact, voiced & pitched),
            "octave_folded_share": share(folded, voiced & pitched),
            "octave_folded_voiced_recall": share(folded, voiced)}, gaps


# corpus/profile.json is tracked reference data that belongs to this code (like
# rb3f/chart/five_common.py's copy): read it from this checkout, not from the data root.
REFERENCE_PROFILE = Path(__file__).resolve().parents[2] / "corpus" / "profile.json"


def authoring_profile(chart, tm) -> dict:
    """Descriptive reference ranges only. A style outlier is not a validation error."""
    from rb3f import config
    from rb3f.corpus_profile import analyse_vocals

    profile = config.load_json(REFERENCE_PROFILE, default={})
    ref = profile.get("subsets", {}).get("harmonix", {}).get("vocals") or {}
    metrics = analyse_vocals(chart, tm)
    if not ref or not metrics:
        return {}
    fields = {}
    for name in ("phrase_sec", "notes_per_phrase", "phrase_gap_sec", "note_beats",
                 "pitch_range", "talky_share", "slide_share", "nps", "harm2_coverage", "harm3_coverage"):
        if name.endswith("_coverage") and not metrics[name[:5] + "_notes"]:
            continue
        value = metrics.get(name)
        dist = ref.get(name)
        if value is None or not dist:
            continue
        pooled = isinstance(value, list)
        if pooled and not value:
            continue
        fields[name] = {"value": round(float(np.median(value) if pooled else value), 4),
                        "statistic": "median" if pooled else "song",
                        "reference": {k: dist[k] for k in ("p10", "p50", "p90", "n")}}
    return {"reference_songs": ref["songs"], "metrics": fields}


def check(chart, tm, trk: dict) -> dict:
    return _check_part(chart.parts["vocals"], tm, trk)


def solo_gaps(chart, track, mix_db):
    """Find continuous Solo targets with no clear lead pitch, including tails of good notes."""
    from rb3f.vocals.coverage import MIN_SILENT, SILENT_DB

    tm = chart.tempo()
    length = min(len(track["voiced"]), len(mix_db))
    active = mix_db[mix_db > -70]
    mix_ref = float(np.percentile(active, 95)) if len(active) else -20.0
    quiet = ((mix_db[:length] < mix_ref + SILENT_DB)
             & (track["db"][:length] < track["ref_db"] + SILENT_DB))
    pitched = np.zeros(length, bool)
    speech = np.zeros(length, bool)
    for note in chart.parts["vocals"].notes:
        a = max(0, round(tm.tick_to_sec(note.tick) / HOP))
        b = max(a, round(tm.tick_to_sec(note.tick + note.dur) / HOP))
        talky = note.pitch is None or any(flag in (note.flags or "") for flag in "#^")
        (speech if talky else pitched)[a:b] = True
    # Audible speech, phrase padding and empty rests never count as missing pitch.
    suspect = (pitched & ~track["voiced"][:length]) | (speech & quiet)
    groups = []
    for a, b in runs(suspect):
        if groups and (a - groups[-1][1]) * HOP <= .08:
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
    findings = []
    for a, b in groups:
        duration = float(suspect[a:b].sum()) * HOP
        silent = float((suspect[a:b] & quiet[a:b]).sum()) * HOP
        if duration < .30 and silent < MIN_SILENT:
            continue
        findings.append(dict(start=round(a * HOP, 2), end=round(b * HOP, 2),
                             bar=tm.bar_of(tm.sec_to_tick(a * HOP)), quiet_s=round(silent, 2),
                             unvoiced_s=round(duration, 2)))
    return sorted(findings, key=lambda r: (-r["quiet_s"], -r["unvoiced_s"], r["start"]))


def review_solo(song_dir: Path):
    """Read-only review. No edits, package operation or connection to the console."""
    from rb3f.model import Chart

    def stamp(t):
        return f"{int(t // 60)}:{t % 60:05.2f}"

    chart = Chart.load(song_dir / "chart/chart.json")
    if not getattr(chart.parts.get("vocals"), "notes", []):
        raise ValueError("The local chart has no Solo notes.")
    log(f"Checking {song_dir.name} Solo against the vocal stems. This can take a few minutes.")
    mix_db = frame_db(read_mono(song_dir / "stems/vocals.wav"))
    findings = solo_gaps(chart, crepe_track(lead_audio(song_dir)), mix_db)
    log(f"Possible Solo gaps: {len(findings)}. Showing up to ten, ranked by quiet time.")
    for r in findings[:10]:
        log(f"{stamp(r['start'])} - {stamp(r['end'])}  bar {r['bar']}  "
            f"{r['unvoiced_s']:.2f}s without clear pitch, {r['quiet_s']:.2f}s quiet in both checks")
    log("Listen before editing. A missing pitch can also be breath or a quiet voice.")


def _check_part(v, tm, trk: dict) -> dict:
    n_fr = len(trk["midi"])
    fr = lambda t: max(0, min(n_fr, int(round(t / HOP))))
    notes = []
    for n in sorted(v.notes, key=lambda n: n.tick):
        t0, t1 = tm.tick_to_sec(n.tick), tm.tick_to_sec(n.tick + max(1, n.dur))
        a, b = fr(t0), max(fr(t0) + 1, fr(t1))
        talky = n.pitch is None or any(c in (n.flags or "") for c in "#^")
        verdict = _verdict(trk["midi"][a:b], trk["voiced"][a:b], None if talky else n.pitch)
        notes.append({"t0": round(t0, 3), "t1": round(t1, 3), "pitch": None if talky else n.pitch, "talky": talky,
                      "continuation": "+" in (n.flags or "") or getattr(n, "lyric", "") == "+", "verdict": verdict})
    phrases = []
    inph = np.zeros(n_fr, bool)
    for s in sorted(v.phrases, key=lambda s: s.tick):
        t0, t1 = tm.tick_to_sec(s.tick), tm.tick_to_sec(s.tick + s.dur)
        a, b = fr(t0), max(fr(t0) + 1, fr(t1))
        inph[a:b] = True
        sung = float(trk["voiced"][a:b].sum() * HOP)
        phrases.append({"t0": round(t0, 3), "t1": round(t1, 3), "sung_s": round(sung, 2),
                        "ratio": round(sung / max(HOP, t1 - t0), 2)})
    playability, gaps = _playability(notes, trk, inph)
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
        for a, b in gaps:
            if (b - a) * HOP >= NOTE_GAP_S and a * HOP < w1 and b * HOP > w0:
                flags.append(f"{a * HOP:.2f}-{b * HOP:.2f} s sung inside phrase without a note")
        if lowp:
            flags.append(f"{len(lowp)} phrases mostly unsung")
        windows.append({"t0": round(float(w0), 1), "t1": round(float(w1), 1), "notes": len(wn), "bad": bad,
                        "uncovered_s": round(u, 1), "flags": flags})
    return {"tracker": trk.get("tracker"), "notes": cnt, "pitched_notes": len(pitched),
            "bad_share": round((cnt["octave"] + cnt["wrong"] + cnt["silent"]) / max(1, len(pitched)), 3),
            "uncovered_s": round(float(unc.sum() * HOP), 1), "playability": playability,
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
            if n.pitch is None or any(c in (getattr(n, "flags", "") or "") for c in "#^"):
                cnt["talky"] = cnt.get("talky", 0) + 1
                continue
            v = _verdict(trk_b["midi"][a:b], trk_b["voiced"][a:b], n.pitch)
            cnt["ok" if v in ("ok", "octave") else ("silent" if v == "silent" else "other")] += 1
        res[k] = {**cnt, "notes": len(p.notes)}
    from scipy.ndimage import binary_opening

    sung = binary_opening(trk_b["voiced"], np.ones(20, bool))
    res["backing_sung_s"] = round(float(sung.sum() * HOP), 1)
    res["backing_without_harmony_note_s"] = round(float((sung & ~under).sum() * HOP), 1)
    return res


def check_duet(chart, tm, lead: dict, backing: dict) -> dict:
    """Evaluate each part against its own stem. Route solo notes by chart identity
    only, never by which tracker agrees better. Unisons can be ambiguous."""
    from rb3f.model import VocalPart

    solo = chart.parts["vocals"]
    keys = {k: {(n.tick, n.pitch) for n in chart.parts[k].notes} for k in ("harm1", "harm2")}
    by_part = {"harm1": [], "harm2": []}
    ambiguous = unmatched = 0
    for n in solo.notes:
        owners = [k for k in keys if (n.tick, n.pitch) in keys[k]]
        if len(owners) == 1:
            by_part[owners[0]].append(n)
        elif owners:
            ambiguous += 1
        else:
            unmatched += 1
    result = {"ambiguous_solo_notes": ambiguous, "unmatched_solo_notes": unmatched}
    for k, trk in (("harm1", lead), ("harm2", backing)):
        part = VocalPart(notes=chart.parts[k].notes, phrases=solo.phrases)
        full = _check_part(part, tm, trk)
        own = _check_part(VocalPart(notes=by_part[k]), tm, trk)
        result[k] = {"notes": full["notes"], "playability": full["playability"],
                     "solo_notes": own["notes"], "solo_octave_folded_share": own["playability"]["octave_folded_share"]}
    return result


class ReferenceTracks:
    """One song's independent measurements. Reuse the baseline signal across all variants."""

    def __init__(self, song_dir: Path, analysis: dict):
        self.song_dir = song_dir
        self.stems = song_dir / "stems"
        self.summary = analysis.get("summary") or {}
        self.use_mix = bool((self.summary.get("duet") or {}).get("detected") and self.has("vocals"))

    def has(self, name):
        return (self.stems / f"{name}.wav").exists()

    @cached_property
    def mix(self):
        return crepe_track(read_mono(self.stems / "vocals.wav"))

    @cached_property
    def singer_a(self):
        return crepe_track(read_mono(self.stems / "vocals_lead.wav"))

    @cached_property
    def backing(self):
        return crepe_track(backing_audio(self.song_dir))

    @cached_property
    def lead(self):
        if self.use_mix:
            return self.mix
        if not self.summary.get("backing_promoted_spans"):
            return self.singer_a if self.has("vocals_lead") else self.mix
        return crepe_track(lead_audio(self.song_dir, {"summary": self.summary}))


def harmony_counts(chart, tm):
    """Time with pitched targets on all three lanes, including charts without stems."""
    counts = {}
    changes = {}
    for slot, key in enumerate(("harm1", "harm2", "harm3")):
        part = chart.parts.get(key, chart.parts["vocals"] if slot == 0 else None)
        counts[key] = len(part.notes) if part else 0
        for n in part.notes if part else []:
            if n.pitch is None or any(c in (n.flags or "") for c in "#^") or n.dur <= 0:
                continue
            for tick, change in ((n.tick, 1), (n.tick + n.dur, -1)):
                changes.setdefault(tick, [0, 0, 0])[slot] += change
    active = [0, 0, 0]
    prev = total = 0
    for tick in sorted(changes):
        if min(active) > 0:
            total += tm.tick_to_sec(tick) - tm.tick_to_sec(prev)
        active = [a + delta for a, delta in zip(active, changes[tick])]
        prev = tick
    return dict(counts, three_part_s=round(total, 3))


def playtest_windows(chart, tm, reference, flags):
    """Describe the same four seconds for each variant. Never score an isolated part against a chord."""
    scores = []
    duet = (reference.summary.get("duet") or {}).get("detected")
    for flag in flags:
        key = flag["part"]
        at = flag["at_s"]
        part = chart.parts.get(key)
        a, b = max(0, at - 2), at + 2
        trk = reference.lead if key == "vocals" else None
        if duet and key == "harm1" and reference.has("vocals_lead"):
            trk = reference.singer_a
        if duet and key == "harm2" and reference.has("vocals_backing"):
            trk = reference.backing
        notes = []
        for n in part.notes if part else []:
            start = tm.tick_to_sec(n.tick)
            end = tm.tick_to_sec(n.tick + max(1, n.dur))
            if start >= b or end <= a:
                continue
            talky = n.pitch is None or any(c in (n.flags or "") for c in "#^")
            notes.append(dict(t0=max(a, start)-a, t1=min(end, b)-a, talky=talky,
                              pitch=n.pitch, continuation="+" in (n.flags or "")))
        score = {}
        if trk is not None:
            frames = slice(round(a / HOP), round(b / HOP))
            cropped = {k: trk[k][frames] for k in ("midi", "voiced")}
            if len(cropped["voiced"]):
                score, _ = _playability(notes, cropped, np.ones_like(cropped["voiced"], bool))
        scores.append({**flag, "part_present": bool(part), "notes_in_window": len(notes),
                       "target_s": round(sum(n["t1"] - n["t0"] for n in notes), 2),
                       **{k: score.get(k) for k in ("voiced_s", "voiced_without_note_s", "unvoiced_under_note_s",
                                                    "octave_folded_voiced_recall")}})
    return scores


def run(song_dir: Path, out_dir: Path | None = None, png: bool = True, candidate: str | Path | None = None,
        reference: ReferenceTracks | None = None, flags=()) -> dict:
    from rb3f.model import Chart, part_from_json
    from rb3f.timing import TempoMap

    song_dir = Path(song_dir)
    cp = song_dir / "chart" / "chart.json"
    ch = Chart.load(cp)
    tm = TempoMap.from_chart(ch)
    vjp = Path(candidate) if candidate else song_dir / "analysis" / "vocals.json"
    vj = json.loads(vjp.read_text(encoding="utf-8")) if candidate or vjp.exists() else {}
    sm = vj.get("summary") or {}
    if candidate:
        from rb3f.vocals.tochart import parts_from_vocals

        parts, _ = parts_from_vocals(vj, tm)
        for k in ("vocals", "harm1", "harm2", "harm3"):
            if parts.get(k) is None:
                ch.parts.pop(k, None)
            else:
                ch.parts[k] = part_from_json(parts[k])
    reference = reference or ReferenceTracks(song_dir, vj)
    trk = reference.lead
    rep = check(ch, tm, trk)
    rep["harmony_counts"] = harmony_counts(ch, tm)
    if flags:
        rep["playtests"] = playtest_windows(ch, tm, reference, flags)
    rep["authoring"] = authoring_profile(ch, tm)
    if ("coverage" in (vj.get("duet") or {}) and {"harm1", "harm2"} <= ch.parts.keys()
            and reference.has("vocals_lead") and reference.has("vocals_backing")):
        rep["duet"] = check_duet(ch, tm, reference.singer_a, reference.backing)
    if "harm1" in ch.parts and reference.has("vocals"):
        # Keep the mixed-voice diagnostic for comparison with old reports.
        rep["harmony"] = check_harmony(ch, tm, reference.mix)
        rep["harmony_reference"] = "mixed vocals"
    elif reference.has("vocals_backing") and any(ch.parts.get(k) is not None for k in ("harm2", "harm3")):
        rep["harmony"] = check_harmony(ch, tm, reference.backing)
        rep["harmony_reference"] = "backing"
    rep["chart_vocals_hash"] = vocals_hash(ch)
    agr = sm.get("asr_agreement") or {}
    if agr:
        rep["recognisers"] = {"flagged_share": agr.get("charted_flagged_share"),
                              "doubtful_windows": agr.get("doubtful_windows") or []}
        for t0, t1, sh, n in rep["recognisers"]["doubtful_windows"]:
            log(f"vocal check: words doubtful at {t0:.0f}-{t1:.0f} s ({sh:.0%} of {n} words read differently "
                "by the two recognisers)")
    rep["source"] = "candidate" if candidate else "chart"
    rep["analysis_settings"] = {k: sm.get(k) for k in ("pitch_tracker", "octaves", "talkies", "note_model", "harmony_routing")}
    out = Path(out_dir) if out_dir else song_dir / "qa" / ("vocals_candidate" if candidate else "vocals")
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
    pm = rep["playability"]
    log(f"vocal check: {rep['pitched_notes']} pitched notes - ok {rep['notes']['ok']}, octave {rep['notes']['octave']}, "
        f"wrong {rep['notes']['wrong']}, silent {rep['notes']['silent']}; outside phrases {rep['uncovered_s']} s; "
        f"voiced without a note {pm['voiced_without_note_s']} s; folded recall {pm['octave_folded_voiced_recall']}; "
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
