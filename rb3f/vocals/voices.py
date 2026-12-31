"""Ensemble numbers (several lead voices): voice streams, solo-line selection, voice roles.

Enabled with `rb3f vocals <slug> --voices on` (or `"ensemble": true` in song.json); single-singer
songs never take this path.

Voice streams: the lead stem is split by the BS-Roformer "Chorus Male-Female" model by Sucial
(`model_chorus_bs_roformer_ep_267_sdr_24.1275.ckpt`, through the audio area's isolated separation
env / worker) into two streams. Measured on where_you_are, the model's male/female labels are NOT
reliable voice identities (low adult female and gang passages land in either stream), so the two
streams are only used to tell *simultaneous* lines apart:

* a stream is active in a frame when it is voiced and within DOMINANCE dB of the louder stream;
* an overlap = both streams active with pitches >= 2 st apart (not unison / octave doubling);
* each phrase follows ONE stream (chosen by the phrase's voice role, below); in overlap frames
  its pitch comes from that stream, frames where only the other stream sings are unvoiced for
  the lead (no tube for a voice that is not the one being followed), and words that match the
  other stream's activity instead of the followed one are moved off the solo line.

Voice roles (phrase level), guided by the expected cast of an ensemble number - adult male
lead (default), child, young adult female, older female, group:
* `group`  - the phrase lies mostly in a span where the backing (choir) was promoted;
* `older_woman` - low/mid register inside the song's quiet middle passage (longest stretch of
  low-energy sections in sections.json, not at the edges);
* `child` / `young_woman` - high register (lead median >= 63, or a stream with median >= 63 that
  is clearly in front) before / after that passage;
* `adult_male` - everything else.
Followed stream: adult_male -> the lower-pitched stream when the streams differ, else the louder;
child / young_woman -> the higher stream; older_woman / group -> the louder stream.
These are heuristics for human review, reported per bar range; they are not voice identification.
"""
from __future__ import annotations

import numpy as np

from rb3f import config
from rb3f.vocals.common import HOP, SongPaths, log, read_mono, wait_for_gpu

MODEL = "model_chorus_bs_roformer_ep_267_sdr_24.1275.ckpt"
STREAMS = ("male", "female")      # model stem names; used as stream A / B only
DOMINANCE = 9.0
MIN_OVERLAP = 0.3
HIGH = 63.0
FRONT_DB = 6.0
OTHER_REG = 3.0         # st between the other stream and the followed voice's median = a different voice


def split_voices(p: SongPaths, src_name: str = "vocals_lead", force: bool = False) -> dict:
    from rb3f.audio import separate as sep

    out = p.work / "voices"
    files = {v: out / f"{v}.wav" for v in STREAMS}
    src = p.stem(src_name)
    if not force and all(f.exists() and f.stat().st_mtime >= src.stat().st_mtime for f in files.values()):
        return files
    out.mkdir(parents=True, exist_ok=True)
    wait_for_gpu(2500, timeout_s=3600)
    log(f"voice split: {MODEL} on {src.name}")
    res = sep._run_worker([{"model": MODEL, "input": str(src), "out_dir": str(out), "autocast": False}], out)[0]
    for v in STREAMS:
        got = sep._pick(res["outputs"], v)
        if got is None:
            raise RuntimeError(f"voice split produced no '{v}' stem")
        if got != str(files[v]):
            import os

            os.replace(got, files[v])
    log(f"voice split done in {res.get('wall_s')} s")
    return files


def stream_tracks(files: dict, n_frames: int, tracker: str = "fcpe") -> dict:
    from rb3f.vocals import pitch

    trks = {}
    for v, f in files.items():
        t = pitch.track(read_mono(f), gate_db=-35.0, tracker=tracker)
        for k, fill in (("f0", 0.0), ("midi", np.nan), ("db", -120.0)):
            a = t[k]
            if len(a) < n_frames:
                a = np.concatenate([a, np.full(n_frames - len(a), fill)])
            t[k] = a[:n_frames]
        t["midi_s"] = pitch.smooth_midi(t["midi"], 5)
        trks[v] = t
    ref = max(t["ref_db"] for t in trks.values())
    loud = np.maximum(trks[STREAMS[0]]["db"], trks[STREAMS[1]]["db"])
    for v in STREAMS:
        t = trks[v]
        t["active"] = (t["f0"] > 0) & (t["db"] > ref - 30.0) & (t["db"] > loud - DOMINANCE)
    a, b = trks[STREAMS[0]], trks[STREAMS[1]]
    d = np.abs(np.nan_to_num(a["midi_s"] - b["midi_s"], nan=0.0))
    dd = np.abs(((a["midi_s"] - b["midi_s"]) + 6) % 12 - 6)
    differ = (d >= 2.0) & (np.nan_to_num(dd, nan=0.0) >= 1.5)
    from scipy.ndimage import binary_closing, binary_opening

    ov = a["active"] & b["active"] & differ
    ov = binary_opening(binary_closing(ov, np.ones(9, bool)), np.ones(8, bool))
    trks["overlap"] = ov
    return trks


def spans(mask: np.ndarray, min_len: float, merge: float = 0.15) -> list[list[float]]:
    out, on = [], None
    for i, m in enumerate(mask):
        if m and on is None:
            on = i
        elif not m and on is not None:
            out.append([on * HOP, i * HOP])
            on = None
    if on is not None:
        out.append([on * HOP, len(mask) * HOP])
    merged: list[list[float]] = []
    for s in out:
        if merged and s[0] - merged[-1][1] < merge:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [[round(a, 2), round(b, 2)] for a, b in merged if b - a >= min_len]


def quiet_passage(p: SongPaths, dur: float) -> list[float] | None:
    sj = p.analysis / "sections.json"
    if not sj.exists():
        return None
    secs = config.load_json(sj).get("sections", [])
    best, cur = None, None
    for s in secs:
        if s.get("energy", 1.0) < 0.35:
            cur = [s["t0"], s["t1"]] if cur is None else [cur[0], s["t1"]]
            if cur[1] - cur[0] >= 20.0 and cur[0] > 0.15 * dur and cur[1] < 0.9 * dur:
                if best is None or cur[1] - cur[0] > best[1] - best[0]:
                    best = list(cur)
        else:
            cur = None
    return best


def _stat(t: dict, a: int, b: int) -> dict:
    act = t["active"][a:b]
    m = t["midi"][a:b][act]
    return {"db": float(np.median(t["db"][a:b])) if b > a else -120.0, "act": float(act.mean()) if b > a else 0.0,
            "med": float(np.nanmedian(m)) if len(m) and not np.all(np.isnan(m)) else None}


def phrase_role(ph: dict, trks: dict, quiet: list | None, promoted: list, mid_time: float) -> dict:
    a, b = int(ph["t0"] / HOP), max(int(ph["t0"] / HOP) + 1, int(ph["t1"] / HOP))
    st = {v: _stat(trks[v], a, b) for v in STREAMS}
    lead_med = ph.get("median_pitch")
    hi_v = max(STREAMS, key=lambda v: st[v]["med"] if st[v]["med"] is not None else -1)
    lo_v = [v for v in STREAMS if v != hi_v][0]
    loud_v = max(STREAMS, key=lambda v: st[v]["db"])
    other = [v for v in STREAMS if v != loud_v][0]
    front = st[loud_v]["db"] - st[other]["db"] >= FRONT_DB and st[loud_v]["act"] >= st[other]["act"]
    prom = sum(max(0.0, min(ph["t1"], c) - max(ph["t0"], s0)) for s0, c in promoted) / max(0.1, ph["t1"] - ph["t0"])
    in_quiet = quiet is not None and quiet[0] - 1.0 <= ph["t0"] and ph["t1"] <= quiet[1] + 1.0
    clearly_front = st[loud_v]["db"] - st[other]["db"] >= 8.0 and st[loud_v]["act"] >= 0.7
    high = (lead_med is not None and lead_med >= HIGH) or (
        st[hi_v]["med"] is not None and st[hi_v]["med"] >= HIGH and loud_v == hi_v and clearly_front
        and (lead_med is None or lead_med >= HIGH - 1 or st[hi_v]["med"] - lead_med >= 7))
    if prom >= 0.5:
        role, follow = "group", loud_v
    elif in_quiet and not high:
        role, follow = "older_woman", loud_v
    elif high:
        role = "child" if (quiet is not None and ph["t1"] <= quiet[0] + 1.0) or (quiet is None and ph["t0"] < mid_time) \
            else "young_woman"
        follow = hi_v
    else:
        role = "adult_male"
        differ = st[hi_v]["med"] is not None and st[lo_v]["med"] is not None and st[hi_v]["med"] - st[lo_v]["med"] >= 3
        follow = lo_v if differ else loud_v
    ov = float(trks["overlap"][a:b].mean()) if b > a else 0.0
    return {"role": role, "follow": follow, "other": [v for v in STREAMS if v != follow][0], "overlap_share": round(ov, 3),
            "streams": {v: {k: (None if x is None else round(x, 2)) for k, x in st[v].items()} for v in STREAMS}}


def adjusted_track(lead: dict, trks: dict, follow: str, other: str, t0: float, t1: float) -> tuple[dict, dict]:
    """Copy of the lead track where, inside [t0, t1]: overlap frames take the followed stream's
    pitch, and frames in which only the other stream sings are unvoiced. Returns (track, counts)."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in lead.items()}
    a, b = max(0, int(t0 / HOP) - 20), min(len(lead["f0"]), int(t1 / HOP) + 20)
    F, O = trks[follow], trks[other]
    if F["active"][a:b].mean() < 0.25:           # followed stream barely present: keep the lead track
        return out, {"overlap_frames": 0, "blanked_frames": 0}
    # followed voice's pitch wherever it sings and the mixed-lead tracker sits on another line
    # (always in overlaps; elsewhere when the lead track is >= 1.5 st away from that voice)
    off_line = np.nan_to_num(np.abs(lead["midi_s"][a:b] - F["midi_s"][a:b]), nan=99.0) >= 1.5
    ov = F["active"][a:b] & (trks["overlap"][a:b] | off_line)
    idx = np.where(ov)[0] + a
    for k in ("f0", "midi", "midi_s"):
        out[k][idx] = F[k][idx]
    # the other voice alone (followed voice silent) at a clearly different pitch -> no lead tube
    near_f = np.nan_to_num(np.abs(lead["midi_s"][a:b] - O["midi_s"][a:b]), nan=99) < 1.0
    # ...and only when that stream sings in a different register from the followed voice's line
    # (the separator sometimes moves ONE voice between its two outputs; that must not be blanked)
    fm = F["midi"][a:b][F["active"][a:b]]
    f_med = float(np.nanmedian(fm)) if len(fm) else np.nan
    other_reg = np.nan_to_num(np.abs(O["midi_s"][a:b] - f_med), nan=0.0) >= OTHER_REG
    solo_o = O["active"][a:b] & ~F["active"][a:b] & near_f & other_reg
    # only where the followed voice sings around it (within 0.6 s) - not the other voice's own phrase
    from scipy.ndimage import maximum_filter1d

    f_near = maximum_filter1d(F["active"][a:b].astype(np.uint8), 121) > 0
    blank = np.where(solo_o & f_near & ~ov)[0] + a
    out["f0"][blank] = 0.0
    out["midi"][blank] = np.nan
    out["midi_s"][blank] = np.nan
    return out, {"overlap_frames": int(len(idx)), "blanked_frames": int(len(blank))}


def word_matches(w: dict, trks: dict, follow: str, other: str, f_median: float | None = None) -> str:
    """'keep' (followed voice), 'other' (sung by the other stream) or 'unknown'."""
    a, b = int(max(0, w["t0"]) / HOP), max(int(w["t0"] / HOP) + 2, int(w["t1"] / HOP))
    F, O = trks[follow], trks[other]
    if not trks["overlap"][max(0, a - 10):b + 10].any() and F["active"][a:b].mean() >= 0.2:
        return "keep"
    cf, co = float(F["active"][a:b].mean()), float(O["active"][a:b].mean())

    def onset(t):
        k0, k1 = max(1, a - 8), min(len(t["active"]) - 1, a + 12)
        return float(any(t["active"][k] and not t["active"][k - 1] for k in range(k0, k1)))
    sf, so = cf + 0.3 * onset(F), co + 0.3 * onset(O)
    if cf >= 0.35 and sf >= so - 0.1:
        return "keep"
    om = O["midi"][a:b][O["active"][a:b]]
    o_med = float(np.nanmedian(om)) if len(om) else np.nan
    different = f_median is None or np.isnan(o_med) or abs(o_med - f_median) >= OTHER_REG
    if co >= 0.5 and cf < 0.25 and so > sf + 0.2:
        return "other" if different else "keep"      # same register: the same voice moved stems
    return "unknown" if cf < 0.35 and different else "keep"


def other_stream_notes(trks: dict, other: str, t0: float, t1: float, min_dur: float = 0.12) -> list[dict]:
    """Stable notes of the non-followed stream inside overlap frames of [t0, t1] (harmony candidates)."""
    from rb3f.vocals.notes import _smooth_voiced, stable_regions

    O = trks[other]
    a, b = int(t0 / HOP), int(t1 / HOP)
    m = (trks["overlap"][a:b] & O["active"][a:b])
    out = []
    i = 0
    while i < len(m):
        if not m[i]:
            i += 1
            continue
        j = i
        while j < len(m) and m[j]:
            j += 1
        raw = O["midi"][a + i:a + j]
        for r in stable_regions(raw, _smooth_voiced(raw, 15), (a + i) * HOP):
            if r["t1"] - r["t0"] >= min_dur:
                out.append({"t": round(r["t0"], 3), "dur": round(r["t1"] - r["t0"], 3), "pitch": int(round(r["pitch"])),
                            "conf": 0.8, "rel_db": 0.0, "src": f"stream-{other}"})
        i = j
    return out
