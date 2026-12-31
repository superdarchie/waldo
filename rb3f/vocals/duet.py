"""Duets: two singers who trade lines, the karaoke separator having put one in the lead stem (A)
and the other in the backing stem (B).

Detection (`detect`, from the audio; `song.json: "duet": true/false` overrides it both ways):
* A solo = lead frames that sing with no backing singing within +-SOLO_PAD; B solo = backing
  frames that sing (confidence and loudness measured against the *lead's* p95, so quiet "oohs"
  never count) with no lead singing within +-SOLO_PAD; solo passages = runs merged across 0.3 s,
  >= 0.5 s;
* a stem "sings" in a frame when it is confident and not >= DOMINANCE dB quieter than the other
  stem (the other voice's bleed);
* a duet needs: >= MIN_SOLO_S of solo singing from each stem, >= MIN_TURNS alternations between
  A-solo and B-solo passages, >= MIN_B_PASSAGES backing solo passages that are lines (median
  >= MIN_B_PASSAGE s), and registers >= MIN_REGISTER_ST apart (median pitch of the solo sets).
Measured on 13 songs (docs/VOCALS_NOTES.md §11): only baby_its_cold_outside passes.

Solo line (`solo_line`): both singers' words are cut into turns (`segments`, at rests >= 0.6 s);
turns are taken in time order, a turn that overlaps the line already running is split - its words before the
running phrase ends are the *other* singer singing at the same time (-> HARM2 line with her own
words), the rest continues the solo line. PART VOCALS therefore alternates between the singers and
is one line at every moment. HARM1 and HARM2 keep the singers' separate lines.
"""
from __future__ import annotations

import numpy as np

from rb3f.vocals.common import HOP
from rb3f.vocals.coverage import confident_mask, runs

SOLO_PAD = 0.25          # s: the other stem must be inactive this close to a solo frame
DOMINANCE = 12.0         # dB: a confident frame this much quieter than the other stem is bleed
MIN_SOLO_S = 15.0
MIN_TURNS = 12           # baby_its_cold_outside 25; the other 12 songs <= 9
MIN_B_PASSAGES = 12      # baby 23; others <= 13 (shout_pts_1_2, same register as its lead)
MIN_B_PASSAGE = 0.8
MIN_REGISTER_ST = 4.0


def _dilate(m: np.ndarray, pad: float) -> np.ndarray:
    from scipy.ndimage import maximum_filter1d

    k = 2 * int(round(pad / HOP)) + 1
    return maximum_filter1d(m.astype(np.uint8), k) > 0


def _passages(m: np.ndarray, merge: float = 0.3, min_len: float = 0.5) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    g = int(round(merge / HOP))
    for a, b in runs(m):
        if out and a - out[-1][1] <= g:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if (b - a) * HOP >= min_len]


def without(trk: dict, mask: np.ndarray) -> dict:
    """Copy of a track with the frames in `mask` (the other singer alone) unvoiced."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in trk.items()}
    m = np.zeros(len(trk["f0"]), bool)
    m[:min(len(mask), len(m))] = mask[:len(m)]
    out["f0"][m] = 0.0
    for k in ("midi", "midi_s"):
        if k in out:
            out[k][m] = np.nan
    return out


def masks(lead: dict, back: dict) -> dict:
    """Frame masks of the two singers (lead analysis track, backing track) on a common length."""
    n = min(len(lead["f0"]), len(back["f0"]))
    ref = lead["ref_db"]
    b2 = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in back.items()}
    b2["ref_db"] = ref                                      # backing loudness judged against the lead
    l2 = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in lead.items()}
    cl, cb = confident_mask(l2), confident_mask(b2)
    # a stem "sings" where it is confident and not just the other voice's bleed (>= DOMINANCE dB
    # quieter than the other stem in that frame)
    la = cl & (l2["db"] >= b2["db"] - DOMINANCE)
    ba = cb & (b2["db"] >= l2["db"] - DOMINANCE)
    return {"n": n, "cl": cl, "cb": cb, "a_solo": la & ~_dilate(ba, SOLO_PAD), "b_solo": ba & ~_dilate(la, SOLO_PAD),
            "overlap": la & ba, "lead_active": la, "back_active": ba}


def stats(lead: dict, back: dict) -> dict:
    m = masks(lead, back)
    pa, pb = _passages(m["a_solo"]), _passages(m["b_solo"])
    seq = sorted([(a, "A") for a, _ in pa] + [(a, "B") for a, _ in pb])
    turns = sum(1 for x, y in zip(seq, seq[1:]) if x[1] != y[1])
    lm = lead["midi"][:m["n"]][m["a_solo"]]
    bm = back["midi"][:m["n"]][m["b_solo"]]
    med_a = float(np.nanmedian(lm)) if len(lm) else None
    med_b = float(np.nanmedian(bm)) if len(bm) else None
    return {"a_solo_s": round(float(m["a_solo"].sum() * HOP), 1), "b_solo_s": round(float(m["b_solo"].sum() * HOP), 1),
            "overlap_s": round(float(m["overlap"].sum() * HOP), 1), "b_passages": len(pb),
            "b_passage_median_s": round(float(np.median([(b - a) * HOP for a, b in pb])), 2) if pb else 0.0,
            "turns": turns, "median_pitch_a": None if med_a is None else round(med_a, 1),
            "median_pitch_b": None if med_b is None else round(med_b, 1)}


def detect(st: dict, override: bool | None = None) -> tuple[bool, str]:
    if override is not None:
        return bool(override), "song.json duet=" + ("true" if override else "false")
    reasons = []
    if st["a_solo_s"] < MIN_SOLO_S or st["b_solo_s"] < MIN_SOLO_S:
        reasons.append("solo time")
    if st["turns"] < MIN_TURNS:
        reasons.append("turns")
    if st["b_passages"] < MIN_B_PASSAGES:
        reasons.append("few backing solo passages")
    if st["b_passage_median_s"] < MIN_B_PASSAGE:
        reasons.append("backing passages short")
    if st["median_pitch_a"] is None or st["median_pitch_b"] is None or \
            abs(st["median_pitch_a"] - st["median_pitch_b"]) < MIN_REGISTER_ST:
        reasons.append("same register")
    return (not reasons), ("audio: two alternating solo voices" if not reasons else "not a duet: " + ", ".join(reasons))


# ----------------------------------------------------------------------------- solo line
SEGMENT_GAP = 0.6        # s: a singer's rest this long ends their turn (the other may take the line)


def trim_handoffs(words_a: list[dict], words_b: list[dict], tracks: dict, masks: dict) -> int:
    """Resolve short false overlaps before routing a whole reply to harmony.

    The aligner can put the end of A's last syllable in the silence after A
    stopped singing. Require a confident attack by B and no A pitch in the
    cut. Real simultaneous singing and explicit speech keep their boundaries.
    """
    from rb3f.vocals.notes import MIN_SYL, TAIL_PAD, analyse_syllable

    words = sorted(words_a + words_b, key=lambda w: w["t0"])
    changed = 0
    for prev, reply in zip(words, words[1:]):
        if prev["singer"] == reply["singer"] or prev.get("spoken_hint") or reply.get("spoken_hint"):
            continue
        start = reply["t0"]
        if not 0.1 < prev["t1"] - start <= 0.35 or not prev.get("syllables"):
            continue
        last = prev["syllables"][-1]
        if last["t0"] + MIN_SYL > start - TAIL_PAD:
            continue
        active = masks["lead_active" if reply["singer"] == "A" else "back_active"]
        a = round(start / HOP)
        b = round(min(reply["t1"], start + 0.20) / HOP)
        if active[a:b].sum() * HOP < MIN_SYL:
            continue
        trk = tracks[prev["singer"]]
        i, j = round(last["t0"] / HOP), round(last["t1"] / HOP)
        voiced = np.flatnonzero(trk["f0"][i:j] > 0)
        if len(voiced) * HOP < MIN_SYL or j > len(trk["f0"]):
            continue
        end = (i + int(voiced[-1]) + 1) * HOP + TAIL_PAD
        if end > start - TAIL_PAD:
            continue
        prev["t1"] = last["t1"] = end
        analyse_syllable(last, trk)
        changed += 1
    return changed


def segments(words: list[dict], singer: str, gap: float = SEGMENT_GAP) -> list[dict]:
    """One singer's words cut into turns at rests >= gap."""
    out: list[dict] = []
    for w in sorted(words, key=lambda w: w["t0"]):
        if out and w["t0"] - out[-1]["t1"] < gap:
            out[-1]["words"].append(w)
            out[-1]["t1"] = max(out[-1]["t1"], w["t1"])
        else:
            out.append({"t0": w["t0"], "t1": w["t1"], "words": [w], "singer": singer})
    return out


def solo_line(phr_a: list[dict], phr_b: list[dict], margin: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Turns (each {"t0","t1","words","singer"}) of both singers -> (solo words in time order,
    other-singer lines sung at the same time as the solo line). Turns are taken in time order; a
    word of a turn that starts while the other singer's turn is running goes to the other line
    only if it is sung at the same time as one of that turn's words - in the running singer's
    rests it is the solo line (whoever sings, a single player sings it)."""
    items = sorted(phr_a + phr_b, key=lambda p: (p["t0"], p["t1"]))
    solo: list[dict] = []
    other: list[dict] = []
    run_end, run_singer, run_words = -1.0, None, []

    def add_other(w):
        if other and other[-1]["singer"] == w["singer"] and w["t0"] - other[-1]["t1"] < 1.0:
            other[-1]["words"].append(w)
            other[-1]["t1"] = max(other[-1]["t1"], w["t1"])
        else:
            other.append({"t0": w["t0"], "t1": w["t1"], "words": [w], "singer": w["singer"]})

    for ph in items:
        ws = sorted(ph["words"], key=lambda w: w["t0"])
        if not ws:
            continue
        if ph["singer"] == run_singer or ph["t0"] >= run_end - margin:
            solo.extend(ws)
            if ph["singer"] == run_singer:
                run_words = run_words + ws
                run_end = max(run_end, ws[-1]["t1"])
            else:
                run_words, run_end = list(ws), ws[-1]["t1"]
            run_singer = ph["singer"]
            continue
        after = []
        for w in ws:
            if w["t0"] >= run_end - margin:
                after.append(w)
            elif any(a["t0"] < w["t1"] - margin and w["t0"] < a["t1"] - margin for a in run_words):
                add_other(w)                      # sung together with the running line
            else:
                solo.append(w)                    # in the running singer's rest
        if after:
            solo.extend(after)
            run_words, run_end, run_singer = list(after), after[-1]["t1"], ph["singer"]
    solo.sort(key=lambda w: w["t0"])
    # a solo word may still overlap the previous one at a hand-over: the later starter waits
    keep = []
    for w in solo:
        if keep and w["t0"] < keep[-1]["t1"] - margin and w["singer"] != keep[-1]["singer"]:
            add_other(w)
            continue
        if keep and w["t0"] < keep[-1]["t1"]:
            keep[-1]["t1"] = max(keep[-1]["t0"] + 0.05, w["t0"] - 0.02)
        keep.append(w)
    other.sort(key=lambda q: q["t0"])
    return keep, other


def coverage_report(m: dict, phrase_spans, lead_note_spans, harm_note_spans, tol: float = 0.15) -> dict:
    """Seconds of each singer's solo singing inside / outside PART VOCALS phrases, and of the
    simultaneous singing that HARM2 lines carry."""
    from rb3f.vocals.coverage import _interval_mask

    n = m["n"]
    ph = _interval_mask(n, phrase_spans, tol)
    lead_note_spans = list(lead_note_spans)
    actual = _interval_mask(n, lead_note_spans)
    ln = _interval_mask(n, lead_note_spans, 0.05)
    hn = _interval_mask(n, harm_note_spans, 0.05)
    r = lambda x: round(float(x.sum() * HOP), 1)
    return {"a_solo_s": r(m["a_solo"]), "a_solo_charted_s": r(m["a_solo"] & ph),
            "a_solo_without_note_s": r(m["a_solo"] & ~actual),
            "b_solo_s": r(m["b_solo"]), "b_solo_charted_s": r(m["b_solo"] & ph),
            "b_solo_without_note_s": r(m["b_solo"] & ~actual),
            "overlap_s": r(m["overlap"]), "overlap_in_phrases_s": r(m["overlap"] & ph),
            "overlap_lead_note_s": r(m["overlap"] & ln), "overlap_second_line_s": r(m["overlap"] & hn)}


def _norm(t: str) -> str:
    return "".join(c for c in (t or "").lower() if c.isalpha())


def doubling(w: dict, solo_words: list[dict]) -> bool:
    """A simultaneous word that only doubles the solo line: within 1 st of it (unison - usually the
    solo voice bleeding into the other stem), or the same word an octave away."""
    ov = [x for x in solo_words if x["t0"] < w["t1"] and w["t0"] < x["t1"]]
    if not ov:
        return False
    d = []
    for s in w.get("syllables", []):
        for x in ov:
            for y in x.get("syllables", []):
                if y["t0"] < s["t1"] and s["t0"] < y["t1"] and y.get("pitch") is not None and s.get("pitch") is not None:
                    d.append(abs(s["pitch"] - y["pitch"]))
    if not d:
        return False
    med = float(np.median(d))
    if med < 1.0:
        return True
    same = any(_norm(x["text"]) == _norm(w["text"]) for x in ov)
    return same and abs(med - 12.0) < 1.0
