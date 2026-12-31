"""Compare our vocal chart with a human reference chart (numbers only - no lyric text ever leaves
this module; lyric comparisons are computed in memory).

Time bases: the reference MIDI's ticks -> seconds through its own tempo map; ours through the
TempoMap fitted to beatgrid.json (padded audio). The constant offset between the two audio
files is estimated from the vocal note onsets (histogram of pairwise differences, refined
by the median of the matched pairs) and removed before scoring.

Metrics: note-onset P/R/F1 at 100 ms; pitch accuracy (+-1 st, exact and octave-folded) on
onset-matched pitched pairs and on overlap-matched pairs; phrase start/end F1 at 500 ms;
syllable count agreement per reference phrase; share of reference talky notes that we also
marked unpitched; lyric-token match rate on matched pairs; harmony coverage of lead notes.
"""
from __future__ import annotations

import json

import numpy as np

from rb3f import config
from rb3f.midi_io import read_midi
from rb3f.timing import TempoMap
from rb3f.vocals.common import HOP
from rb3f.vocals.lyrics import strip_for_compare


def _notes_sec(part, tm: TempoMap, t_add: float = 0.0) -> list[dict]:
    out = []
    for n in part.notes if hasattr(part, "notes") else part["notes"]:
        tick, dur, pitch, lyric, flags = (n.tick, n.dur, n.pitch, n.lyric, n.flags) if hasattr(n, "tick") else n
        t0 = tm.tick_to_sec(tick) + t_add
        t1 = tm.tick_to_sec(tick + max(1, dur)) + t_add
        talky = bool(flags and ("#" in flags or "^" in flags))
        cont = bool(flags and "+" in flags) or lyric == "+"
        out.append({"t0": t0, "t1": t1, "pitch": None if (talky or pitch is None) else int(pitch),
                    "talky": talky or pitch is None, "cont": cont, "lyric": lyric or ""})
    out.sort(key=lambda x: x["t0"])
    return out


def _phrases_sec(part, tm: TempoMap, t_add: float = 0.0) -> list[tuple[float, float]]:
    ph = part.phrases if hasattr(part, "phrases") else part["phrases"]
    out = []
    for s in ph:
        tick, dur = (s.tick, s.dur) if hasattr(s, "tick") else (s[0], s[1])
        out.append((tm.tick_to_sec(tick) + t_add, tm.tick_to_sec(tick + dur) + t_add))
    return sorted(out)


def estimate_offset(ref_on: np.ndarray, est_on: np.ndarray, span: float = 60.0) -> float:
    d = (est_on[None, :] - ref_on[:, None]).ravel()
    d = d[np.abs(d) < span]
    if len(d) == 0:
        return 0.0
    bins = np.arange(-span, span + 0.02, 0.02)
    h, e = np.histogram(d, bins)
    k = int(np.argmax(np.convolve(h, np.ones(3), "same")))
    c = (e[k] + e[k + 1]) / 2
    near = d[np.abs(d - c) < 0.08]
    return float(np.median(near)) if len(near) else float(c)


def _match(ref: list[float], est: list[float], window: float):
    import mir_eval

    if not ref or not est:
        return []
    return mir_eval.util.match_events(np.array(ref), np.array(est), window)


def _prf(n_ref: int, n_est: int, n_match: int) -> dict:
    n_ref, n_est, n_match = int(n_ref), int(n_est), int(n_match)
    p = n_match / n_est if n_est else 0.0
    r = n_match / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "n_ref": n_ref, "n_est": n_est}


def _pitch_ok(a: int, b: int, fold: bool) -> bool:
    d = a - b
    if fold:
        d = (d + 6) % 12 - 6
    return abs(d) <= 1


def _pitch_stats(pairs) -> dict:
    pp = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pp:
        return {"n": 0}
    return {"n": len(pp), "within1_exact": round(np.mean([_pitch_ok(a, b, False) for a, b in pp]), 3),
            "within1_octave_folded": round(np.mean([_pitch_ok(a, b, True) for a, b in pp]), 3),
            "exact_semitone": round(np.mean([a == b for a, b in pp]), 3)}


def pitch_time_score(ref_notes, est_notes) -> dict:
    """Pitched time on a shared 10 ms grid for two monophonic parts.

    The union includes early/late estimates. Missing notes and talkies over
    reference singing lower recall. Extra pitches lower precision.
    """
    bounds = [n for seq in (ref_notes, est_notes) for n in seq if n["pitch"] is not None]
    first = min((round(n["t0"] / HOP) for n in bounds), default=0)
    last = max((round(n["t1"] / HOP) for n in bounds), default=0)

    def frames(seq):
        f = np.full(last - first, np.nan)
        for n in seq:
            if n["pitch"] is not None:
                a, b = round(n["t0"] / HOP) - first, round(n["t1"] / HOP) - first
                f[a:b] = n["pitch"]
        return f

    ref, est = frames(ref_notes), frames(est_notes)
    nr, ne = np.count_nonzero(np.isfinite(ref)), np.count_nonzero(np.isfinite(est))
    delta = est - ref
    return {"hop_s": HOP, "within1_same_register": _prf(nr, ne, np.count_nonzero(np.abs(delta) <= 1)),
            "within1_octave_folded": _prf(nr, ne, np.count_nonzero(np.abs((delta + 6) % 12 - 6) <= 1))}


def score(ref_notes, ref_phr, est_notes, est_phr, ref_h=None, est_h=None) -> dict:
    res: dict = {}
    r_on = [n["t0"] for n in ref_notes]
    e_on = [n["t0"] for n in est_notes]
    m = _match(r_on, e_on, 0.1)
    res["onset_100ms"] = _prf(len(r_on), len(e_on), len(m))
    m50 = _match(r_on, e_on, 0.05)
    res["onset_50ms_f1"] = _prf(len(r_on), len(e_on), len(m50))["f1"]
    res["pitch_onset_matched"] = _pitch_stats([(est_notes[j]["pitch"], ref_notes[i]["pitch"]) for i, j in m])
    res["pitch_time"] = pitch_time_score(ref_notes, est_notes)
    # overlap matching: each pitched reference note vs the estimated note overlapping it most
    pairs = []
    k = 0
    for rn in ref_notes:
        if rn["pitch"] is None:
            continue
        best, bo = None, 0.0
        while k < len(est_notes) and est_notes[k]["t1"] < rn["t0"] - 2:
            k += 1
        for en in est_notes[k:k + 40]:
            if en["t0"] > rn["t1"]:
                break
            ov = min(en["t1"], rn["t1"]) - max(en["t0"], rn["t0"])
            if ov > bo:
                best, bo = en, ov
        if best is not None and bo >= 0.3 * (rn["t1"] - rn["t0"]):
            pairs.append((best["pitch"], rn["pitch"]))
    st = _pitch_stats(pairs)
    st["ref_pitched_covered"] = round(len(pairs) / max(1, sum(1 for n in ref_notes if n["pitch"] is not None)), 3)
    res["pitch_overlap_matched"] = st
    # phrases
    rs, es = [a for a, _ in ref_phr], [a for a, _ in est_phr]
    re_, ee = [b for _, b in ref_phr], [b for _, b in est_phr]
    res["phrase_start_500ms"] = _prf(len(rs), len(es), len(_match(rs, es, 0.5)))
    res["phrase_end_500ms"] = _prf(len(re_), len(ee), len(_match(re_, ee, 0.5)))
    rb = sorted(rs + re_)
    eb = sorted(es + ee)
    res["phrase_boundary_500ms"] = _prf(len(rb), len(eb), len(_match(rb, eb, 0.5)))
    # syllables per reference phrase (count our non-continuation notes whose onset falls inside it)
    eq = w1 = 0
    diffs = []
    e_syl = np.array([n["t0"] for n in est_notes if not n["cont"]])
    for (a, b) in ref_phr:
        rc = sum(1 for n in ref_notes if a - 0.05 <= n["t0"] < b and not n["cont"])
        if rc == 0:
            continue
        ec = int(np.sum((e_syl >= a - 0.1) & (e_syl < b + 0.05)))
        diffs.append(ec - rc)
        eq += ec == rc
        w1 += abs(ec - rc) <= 1
    n = max(1, len(diffs))
    res["syllables_per_phrase"] = {"exact": round(eq / n, 3), "within1": round(w1 / n, 3),
                                   "mean_diff": round(float(np.mean(diffs)) if diffs else 0.0, 2),
                                   "mean_abs_diff": round(float(np.mean(np.abs(diffs))) if diffs else 0.0, 2),
                                   "phrases": len(diffs)}
    # talkies
    ref_t = [i for i, nn in enumerate(ref_notes) if nn["talky"]]
    mi = {i: j for i, j in m}
    hit = sum(1 for i in ref_t if i in mi and est_notes[mi[i]]["talky"])
    # looser: nearest estimated note within 250 ms
    loose = 0
    e_arr = np.array(e_on) if e_on else np.zeros(0)
    for i in ref_t:
        if len(e_arr):
            j = int(np.argmin(np.abs(e_arr - ref_notes[i]["t0"])))
            if abs(e_arr[j] - ref_notes[i]["t0"]) < 0.25 and est_notes[j]["talky"]:
                loose += 1
    est_t = [j for j, nn in enumerate(est_notes) if nn["talky"]]
    inv = {j: i for i, j in m}
    false_t = sum(1 for j in est_t if j in inv and not ref_notes[inv[j]]["talky"])
    res["talky"] = {"ref_talky_notes": len(ref_t), "ref_share": round(len(ref_t) / max(1, len(ref_notes)), 3),
                    "est_share": round(len(est_t) / max(1, len(est_notes)), 3),
                    "ref_talky_also_unpitched_matched": round(hit / max(1, len(ref_t)), 3),
                    "ref_talky_also_unpitched_250ms": round(loose / max(1, len(ref_t)), 3),
                    "est_talky_on_ref_pitched": false_t}
    # lyric tokens (compared in memory, never printed)
    same = sum(1 for i, j in m if strip_for_compare(ref_notes[i]["lyric"]) == strip_for_compare(est_notes[j]["lyric"]))
    res["lyric_token_match_on_matched"] = round(same / max(1, len(m)), 3)
    # sequence-level word match (order-aware, timing-agnostic)
    from rapidfuzz.distance import Levenshtein

    def word_seq(notes):
        ws, cur = [], ""
        for nn in notes:
            if nn["cont"]:
                continue
            t = nn["lyric"]
            cur += strip_for_compare(t)
            if not t.rstrip("#^$%").endswith(("-", "=")):
                if cur:
                    ws.append(cur)
                cur = ""
        if cur:
            ws.append(cur)
        return ws
    rw, ew = word_seq(ref_notes), word_seq(est_notes)
    vocab = {w: k for k, w in enumerate(sorted(set(rw) | set(ew)))}
    dist = Levenshtein.distance([vocab[w] for w in rw], [vocab[w] for w in ew])
    res["word_error_rate"] = round(dist / max(1, len(rw)), 3)
    res["words"] = {"ref": len(rw), "est": len(ew)}
    # harmonies
    if ref_h is not None or est_h is not None:
        def cover(lead, h):
            if not h:
                return 0.0
            ht = np.array(sorted(x["t0"] for x in h))
            c = sum(1 for x in lead if len(ht) and np.min(np.abs(ht - x["t0"])) < 0.06)
            return round(c / max(1, len(lead)), 3)
        res["harmony"] = {
            "ref_harm2_cover": cover(ref_notes, (ref_h or {}).get("harm2")),
            "ref_harm3_cover": cover(ref_notes, (ref_h or {}).get("harm3")),
            "est_harm2_cover": cover(est_notes, (est_h or {}).get("harm2")),
            "est_harm3_cover": cover(est_notes, (est_h or {}).get("harm3")),
        }
        rall = sorted(x["t0"] for k in ("harm2", "harm3") for x in ((ref_h or {}).get(k) or []))
        eall = sorted(x["t0"] for k in ("harm2", "harm3") for x in ((est_h or {}).get(k) or []))
        res["harmony"]["onset_100ms"] = _prf(len(rall), len(eall), len(_match(rall, eall, 0.1)))
        rn_all = sorted([x for k in ("harm2", "harm3") for x in ((ref_h or {}).get(k) or [])], key=lambda x: x["t0"])
        en_all = sorted([x for k in ("harm2", "harm3") for x in ((est_h or {}).get(k) or [])], key=lambda x: x["t0"])
        hm = _match([x["t0"] for x in rn_all], [x["t0"] for x in en_all], 0.1)
        res["harmony"]["pitch_on_matched"] = _pitch_stats([(en_all[j]["pitch"], rn_all[i]["pitch"]) for i, j in hm])
        # harmony notes we placed where the reference has none within 300 ms (spurious parts)
        rt = np.array([x["t0"] for x in rn_all]) if rn_all else np.zeros(0)
        res["harmony"]["est_notes_without_ref_harmony"] = int(sum(
            1 for x in en_all if not len(rt) or np.min(np.abs(rt - x["t0"])) > 0.3))
    return res


def compare_charts(reference, original, candidate):
    """Compare two saved charts to one local reference, sharing a single clock offset."""
    def extract(ch, delta=0.):
        tm = ch.tempo()
        pv = ch.parts.get("vocals")
        if not pv or not pv.notes:
            raise ValueError("No PART VOCALS notes to compare.")
        harmonies = {k: _notes_sec(ch.parts[k], tm, delta) for k in ("harm2", "harm3") if k in ch.parts}
        return _notes_sec(pv, tm, delta), _phrases_sec(pv, tm, delta), harmonies

    rn, rp, rh = extract(reference)
    onsets = lambda ns: np.array([n["t0"] for n in ns])
    offset = estimate_offset(onsets(rn), onsets(extract(original)[0]))
    result = {"offset_s": round(offset, 3)}
    for key, ch in (("original", original), ("playtest", candidate)):
        ns, phr, harms = extract(ch, -offset)
        result[key] = score(rn, rp, ns, phr, rh, harms)
    return result


def reference_lyric_lines(ref_part) -> list[dict]:
    """Words of the reference PART VOCALS grouped by its phrases (in memory, for --align-test)."""
    notes = sorted(ref_part.notes, key=lambda n: n.tick)
    phr = sorted(ref_part.phrases, key=lambda s: s.tick)
    lines = []
    for s in phr:
        ws, cur = [], ""
        for n in notes:
            if not (s.tick <= n.tick < s.tick + s.dur) or "+" in (n.flags or "") or n.lyric == "+":
                continue
            t = (n.lyric or "").rstrip("$%")
            joined = t.endswith(("-", "="))
            core = t[:-1] if joined else t
            cur += core + ("-" if t.endswith("=") else "")
            if not joined:
                ws.append(cur)
                cur = ""
        if cur:
            ws.append(cur)
        spoken = any(("#" in (n.flags or "") or "^" in (n.flags or "")) for n in notes
                     if s.tick <= n.tick < s.tick + s.dur)
        from rb3f.vocals.lyrics import split_words

        words = split_words(" ".join(ws))
        if words:
            lines.append({"words": words, "stanza_start": False, "spoken": False and spoken})
    return lines


def evaluate_song(slug: str, reference: str, align_test: bool = False, out: str | None = None,
                  candidate: str | None = None, baseline: str | None = None) -> dict:
    from rb3f.vocals.tochart import parts_from_vocals

    p = config.song_dir(slug)
    bg = config.load_json(p / "analysis" / "beatgrid.json")
    tm = TempoMap.from_beatgrid(bg)
    t_add = float(bg["beats"][0]["t"])
    ref = read_midi(reference)
    rtm = TempoMap(ref.tempo_map, ref.time_signatures)
    rv = ref.parts["vocals"]
    ref_notes = _notes_sec(rv, rtm)
    ref_phr = _phrases_sec(rv, rtm)
    ref_h = {k: _notes_sec(ref.parts[k], rtm) for k in ("harm2", "harm3") if k in ref.parts and ref.parts[k].notes}

    def run(vj, off=None):
        parts, info = parts_from_vocals(vj, tm)
        en = _notes_sec(parts["vocals"], tm, t_add)
        ep = _phrases_sec(parts["vocals"], tm, t_add)
        eh = {k: _notes_sec(parts[k], tm, t_add) for k in ("harm2", "harm3") if parts[k]}
        if off is None:
            off = estimate_offset(np.array([n["t0"] for n in ref_notes]), np.array([n["t0"] for n in en]))
        for n in en:
            n["t0"] -= off
            n["t1"] -= off
        ep = [(a - off, b - off) for a, b in ep]
        for k in eh:
            for n in eh[k]:
                n["t0"] -= off
                n["t1"] -= off
        r = score(ref_notes, ref_phr, en, ep, ref_h, eh)
        r["analysis_settings"] = {k: (vj.get("summary") or {}).get(k)
                                  for k in ("pitch_tracker", "octaves", "talkies", "note_model", "harmony_routing")}
        r["offset_s"] = round(off, 3)
        r["counts"] = {"ref_notes": len(ref_notes), "est_notes": len(en), "ref_phrases": len(ref_phr),
                       "est_phrases": len(ep), "est_octave_shifted_phrases": len(info["octave_shifts"])}
        return r, off

    vj = config.load_json(baseline or p / "analysis" / "vocals.json")
    main, offset = run(vj)
    result = {"slug": slug, "reference": str(reference).split("\\")[-1], "lyrics_source": vj.get("lyrics_source"),
              "main": main}
    if candidate:
        result["candidate"], _ = run(config.load_json(candidate), offset)
    if align_test:
        from rb3f.vocals.pipeline import analyse

        lines = reference_lyric_lines(rv)
        vj2 = analyse(slug, lyrics_lines=lines, write=False)
        result["align_test"], _ = run(vj2)
    txt = json.dumps(result, indent=1)
    print(txt)
    if out:
        config.save_json(out, result)
    return result
