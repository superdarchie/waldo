"""Word acquisition and syllable timing.

Words come from (a) forced alignment of the user's lyrics.txt or (b) ASR on the lead stem,
refined with character-level CTC alignment. Every word is then checked against the stem
(voiced frames / energy) and words with no voiced audio are dropped. Finally each word is
split into syllables (rb3f.vocals.syllables) and the syllable boundaries are placed from
the aligned character times, refined to the nearest pitch change / energy dip.

Word dicts (internal): {"text", "t0", "t1", "conf", "sent_start", "line", "stanza", "spoken_hint",
"chars": [(ctc_index, t0, t1)], "syllables": [...]} - text never leaves vocals.json.
"""
from __future__ import annotations

import re

import numpy as np

from rb3f.vocals import lyrics as L
from rb3f.vocals.align import FPS, CTCAligner, chars_to_ctc_index, silent_mask
from rb3f.vocals.common import HOP, log
from rb3f.vocals.syllables import word_pieces


# ============================================================================ ASR words
def words_from_asr(asr: dict, language: str | None = None) -> list[dict]:
    """Words of the first ASR pass (configured language) plus, where that pass left sung passages
    without words, the language-search pass (`asr["retry"]`, other detected languages; words that
    overlap first-pass words are not used). Each word carries `lang` and `route`."""
    out = []
    dropped_segs = 0
    rd = asr.get("redecode") or {}
    replaced = {sg.get("replaces") for sg in rd.get("segments", [])}
    segs = [(s, 1) for k, s in enumerate(asr.get("segments", [])) if k not in replaced] + \
        [(s, 1) for s in rd.get("segments", [])] + [(s, 2) for s in (asr.get("retry") or {}).get("segments", [])]
    pass1: list[tuple[float, float]] = []
    for si, (s, pas) in enumerate(segs):
        ws = s.get("words") or []
        if pas == 2:
            ws = [w for w in ws if not any(a - 0.2 < float(w["t1"]) and float(w["t0"]) < b + 0.2 for a, b in pass1)]
            if not ws:
                continue
        # Sung refrains ("la la la") are legitimately repetitive and Whisper gives them a high
        # no-speech probability, so repetition alone is not a reason to drop a segment: only
        # repetition / no-speech *with* low decoder confidence is. Hallucinations over
        # instrumentals are removed later by the voiced-audio check on every word.
        lp = s.get("avg_logprob", 0)
        lp = lp if lp is not None else 0.0
        bad = not s.get("filter_pass") and (((s.get("compression_ratio") or 0) > 2.4 and lp < -0.5) or
                                            ((s.get("no_speech_prob") or 0) > 0.6 and lp < -1.0) or lp < -1.4)
        if bad:
            dropped_segs += 1
            continue
        if pas == 1:
            pass1.extend((float(w["t0"]), float(w["t1"])) for w in ws)
        lang = s.get("lang") or language
        toks = [t for t in (L.clean_word(w["w"]).lower().strip("?!") for w in ws) if t]
        # refrain ("la la la ..."): Whisper's word count over a repeated syllable is unreliable;
        # the pipeline re-derives one word per sung note from the pitch track
        refrain = len(toks) >= 8 and len(set(toks)) <= 3
        first = True
        for w in ws:
            raw = w["w"]
            cw = L.split_words(raw)
            if not cw:
                continue
            t0, t1 = float(w["t0"]), float(w["t1"])
            n = len(cw)
            for k, c in enumerate(cw):
                a = t0 + (t1 - t0) * k / n
                b = t0 + (t1 - t0) * (k + 1) / n
                out.append({"text": c, "t0": a, "t1": max(b, a + 0.05), "conf": float(w.get("p", 0.5)),
                            "sent_start": first or bool(out and re.search(r"[.?!]$", out[-1].get("_raw", ""))),
                            "seg": si, "line": None, "stanza": False, "spoken_hint": False, "_raw": raw.strip(),
                            "refrain": refrain, "seg_t": (float(s["t0"]), float(s["t1"])), "lang": lang,
                            "route": "asr" if pas == 1 else "asr_lang",
                            # two recognisers (rb3f.vocals.asrmerge): did they read the same word here
                            **({"agree": w["agree"]} if w.get("agree") is not None else {}),
                            **({"t_est": True} if w.get("t_est") else {})})
                first = False
    if dropped_segs:
        log(f"ASR: dropped {dropped_segs} segments as likely hallucinations")
    for w in out:
        w.pop("_raw", None)
    out.sort(key=lambda w: w["t0"])
    texts = L.decapitalize_sentence_starts([w["text"] for w in out], [w["sent_start"] for w in out])
    for w, t in zip(out, texts):
        w["text"] = t
    return out


def words_from_lyrics(lines: list[dict], language: str | None = None) -> list[dict]:
    out = []
    for li, ln in enumerate(lines):
        for k, w in enumerate(ln["words"]):
            out.append({"text": w, "t0": None, "t1": None, "conf": 1.0, "sent_start": k == 0, "seg": li,
                        "line": li, "stanza": bool(ln.get("stanza_start")) and k == 0,
                        "spoken_hint": bool(ln.get("spoken")), "route": "lyrics", "lang": language,
                        "lyr_singer": ln.get("singer"), "section": ln.get("section"),
                        "sec_singers": ln.get("section_singers") or []})
    return out


def sung_notes(trk: dict, t0: float, t1: float, min_len: float = 0.1) -> list[tuple[float, float]]:
    """Note spans inside [t0, t1) from the pitch track alone: boundaries at voicing onsets,
    energy dips (consonants between repeated syllables) and pitch steps."""
    a, b = int(t0 / HOP), int(t1 / HOP)
    f0 = trk["f0"][a:b]
    if len(f0) < 5:
        return []
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    db = uniform_filter1d(trk["db"][a:b], 3)
    sm = trk["midi_s"][a:b]
    v = f0 > 0
    n = len(v)
    cuts = set()
    run = 0
    for i in range(n):
        if not v[i]:
            run += 1
        else:
            if run >= 3 or i == 0:
                cuts.add(i)
            run = 0
    c = maximum_filter1d(db, 13, mode="nearest")
    pad = np.concatenate([np.full(6, c[0]), c, np.full(6, c[-1])])
    left = pad[:n]                                   # max over the preceding ~120 ms
    right = pad[12:12 + n]                           # max over the following ~120 ms
    depth = np.minimum(left, right) - db
    for i in range(2, n - 2):
        if depth[i] >= 4.0 and depth[i] >= depth[i - 1] and depth[i] >= depth[i + 1] and v[max(0, i - 3):i + 4].any():
            cuts.add(i)
    jump = np.zeros(n)
    jump[4:-4] = np.abs(np.nan_to_num(sm[8:] - sm[:-8]))
    for i in range(4, n - 4):
        if jump[i] >= 1.2 and jump[i] == jump[max(0, i - 4):i + 5].max():
            cuts.add(i)
    cs = sorted(cuts) + [n]
    out = []
    for c0, c1 in zip(cs, cs[1:]):
        seg = v[c0:c1]
        if len(seg) == 0:
            continue
        idx = np.where(seg)[0]
        if len(idx) == 0:
            continue
        s0, s1 = c0 + idx[0], c0 + idx[-1] + 1
        if (s1 - s0) * HOP >= min_len and seg.mean() >= 0.5:
            out.append(((a + s0) * HOP, (a + s1) * HOP))
    return out


def rebuild_refrains(words: list[dict], trk: dict) -> list[dict]:
    """Replace the words of refrain segments by one word per sung note (token = the refrain's
    most common word; a cyclic pattern is used when the segment alternates a few words)."""
    out, i, n_seg, n_new = [], 0, 0, 0
    while i < len(words):
        w = words[i]
        if not w.get("refrain"):
            out.append(w)
            i += 1
            continue
        j = i
        while j < len(words) and words[j].get("refrain") and words[j]["seg"] == w["seg"]:
            j += 1
        seg = words[i:j]
        t0 = min(seg[0]["seg_t"][0], seg[0]["t0"])
        t1 = max(seg[0]["seg_t"][1], seg[-1]["t1"])
        toks = [x["text"] for x in seg]
        # smallest repeating unit that explains most of the sequence
        unit = [max(set(toks), key=toks.count)]
        for L_ in (2, 3, 4):
            cand = toks[:L_]
            hits = sum(1 for k, t in enumerate(toks) if t == cand[k % L_])
            if hits >= 0.85 * len(toks) and len(set(cand)) == L_:
                unit = cand
                break
        spans = sung_notes(trk, t0, t1)
        for k, (a, b) in enumerate(spans):
            out.append({"text": unit[k % len(unit)], "t0": a, "t1": b, "conf": 0.5, "sent_start": k == 0,
                        "seg": w["seg"], "line": None, "stanza": False, "spoken_hint": False, "refrain": True,
                        "no_ctc": True, "lang": w.get("lang"), "route": w.get("route", "asr")})
        n_seg += 1
        n_new += len(spans) - len(seg)
        i = j
    if n_seg:
        log(f"refrains: {n_seg} repetitive ASR segments re-timed from sung notes (word count change {n_new:+d})")
    return out


# ============================================================================ alignment
def refine_with_ctc(words: list[dict], aligner: CTCAligner, logp: np.ndarray, silent: np.ndarray,
                    mode: str) -> None:
    """mode 'asr': align each ASR segment's words inside a window around the segment.
    mode 'lyrics': align all words over the whole song (silence-prior anchored)."""
    n_ok = 0
    if mode == "lyrics":
        res = aligner.align_words(logp, [w["text"] for w in words], 0, len(logp), silent)
        if res is None:
            raise RuntimeError("forced alignment of lyrics.txt failed (more text than audio?)")
        for w, r in zip(words, res):
            if r:
                w["t0"], w["t1"], w["chars"], w["conf"] = r["t0"], r["t1"], r["chars"], r["score"]
                n_ok += 1
        log(f"lyrics alignment: {n_ok}/{len(words)} words placed")
        return
    segs: dict[int, list[int]] = {}
    for i, w in enumerate(words):
        if not w.get("no_ctc"):
            segs.setdefault(w["seg"], []).append(i)
    for _s, idx in segs.items():
        ws = [words[i] for i in idx]
        lo = min(w["t0"] for w in ws) - 0.6
        hi = max(w["t1"] for w in ws) + 0.9
        if idx[0] > 0:
            lo = max(lo, words[idx[0] - 1]["t1"] - 0.1)
        if idx[-1] + 1 < len(words):
            hi = min(hi, words[idx[-1] + 1]["t0"] + 0.1)
        res = aligner.align_words(logp, [w["text"] for w in ws], int(lo * FPS), int(np.ceil(hi * FPS)), silent)
        if res is None:
            continue
        for w, r in zip(ws, res):
            if not r:
                continue
            # trust CTC unless it moved the word implausibly far from Whisper's estimate
            # (a word whose time is only an estimate - the second recogniser has no timestamps -
            # takes the aligner's time)
            if abs(r["t0"] - w["t0"]) > 1.2 and not w.get("t_est"):
                continue
            w["t0"], w["t1"], w["chars"] = r["t0"], r["t1"], r["chars"]
            w["ctc_score"] = r["score"]
            n_ok += 1
    log(f"CTC refinement: {n_ok}/{len(words)} ASR words re-timed")


def voice_check(words: list[dict], trk: dict, min_voiced: float = 0.12, rel_db: float = -30.0) -> list[dict]:
    """Drop words with no voiced audio in the lead stem (hallucinations over instrumentals)."""
    f0, db, ref = trk["f0"], trk["db"], trk["ref_db"]
    keep, drop = [], 0
    for w in words:
        if w["t0"] is None:
            drop += 1
            continue
        a, b = int(max(0, w["t0"] - 0.08) / HOP), int((w["t1"] + 0.08) / HOP) + 1
        seg_f0, seg_db = f0[a:b], db[a:b]
        if len(seg_f0) == 0:
            drop += 1
            continue
        voiced = float(np.mean(seg_f0 > 0))
        loud = float(np.max(seg_db)) if len(seg_db) else -120.0
        w["voiced_frac"] = voiced
        if voiced < min_voiced and loud < ref + rel_db:
            drop += 1
            continue
        if voiced == 0.0 and loud < ref - 18:
            drop += 1
            continue
        keep.append(w)
    if drop:
        log(f"voice check: dropped {drop} words with no voiced audio")
    return keep


def fix_order(words: list[dict], min_dur: float = 0.06) -> None:
    """Make word spans monotonic and non-overlapping."""
    words.sort(key=lambda w: w["t0"])
    for a, b in zip(words, words[1:]):
        if b["t0"] < a["t0"] + min_dur:
            b["t0"] = a["t0"] + min_dur
        if a["t1"] > b["t0"] - 0.01:
            a["t1"] = max(a["t0"] + min_dur * 0.5, b["t0"] - 0.01)
        b["t1"] = max(b["t1"], b["t0"] + min_dur)


def extend_through_voicing(words: list[dict], trk: dict, max_ext: float = 2.5) -> None:
    """CTC ends a word at its last character; a sung word lasts while the vowel is held.
    Extend each word's end through continuous voicing (up to the next word)."""
    f0 = trk["f0"]
    n = len(f0)
    for i, w in enumerate(words):
        nxt = words[i + 1]["t0"] if i + 1 < len(words) else w["t1"] + max_ext
        lim = min(nxt - 0.03, w["t1"] + max_ext)
        k = int(w["t1"] / HOP)
        gap = 0
        while k < n and k * HOP < lim:
            if f0[k] > 0:
                gap = 0
            else:
                gap += 1
                if gap >= 4:          # 40 ms unvoiced ends the note
                    k -= gap - 1
                    break
            k += 1
        w["t1"] = max(w["t1"], min(lim, k * HOP))
        # start: move to voicing onset if the stem starts voicing slightly earlier
        k0 = int(w["t0"] / HOP)
        prev_end = words[i - 1]["t1"] if i > 0 else 0.0
        j = k0
        while j > 0 and f0[j - 1] > 0 and (k0 - j) * HOP < 0.08 and (j - 1) * HOP > prev_end + 0.02:
            j -= 1
        if j < k0 and (j == 0 or f0[j - 1] == 0):
            w["t0"] = j * HOP


# ============================================================================ syllables
def _boundary_events(trk: dict, t0: float, t1: float) -> np.ndarray:
    """Per 10 ms frame in [t0, t1): strength of a syllable boundary (pitch jump, energy dip, unvoiced)."""
    from rb3f.vocals.pitch import smooth_midi

    a, b = int(t0 / HOP), max(int(t0 / HOP) + 1, int(t1 / HOP))
    midi = trk["midi_s"][a:b] if "midi_s" in trk else smooth_midi(trk["midi"][a:b], 5)
    db = trk["db"][a:b]
    n = len(db)
    ev = np.zeros(n)
    if n < 3:
        return ev
    d = np.zeros(n)
    d[2:-2] = np.abs(midi[4:] - midi[:-4]) if n > 4 else 0
    d = np.nan_to_num(d)
    ev += np.clip(d / 2.0, 0, 1.0)                           # >= 2 st jump -> 1
    unv = np.isnan(midi)
    ev += unv * 0.8
    # energy dip relative to local max
    from scipy.ndimage import maximum_filter1d

    loc = maximum_filter1d(db, size=15, mode="nearest")
    ev += np.clip((loc - db) / 12.0, 0, 1.0) * 0.8
    return ev


def _single_peak(seg: np.ndarray, min_sep: int = 4, rel: float = 0.8) -> bool:
    """True when the boundary-event curve has one clear peak in the search window: snap only to an
    unambiguous onset (a second local peak >= rel x the highest, min_sep frames away, means keep
    the aligner's time)."""
    top = float(seg.max())
    k = int(np.argmax(seg))
    for i in range(1, len(seg) - 1):
        if abs(i - k) >= min_sep and seg[i] >= rel * top and seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]:
            return False
    return True


def place_syllables(words: list[dict], trk: dict, search: float = 0.12, min_syl: float = 0.06) -> None:
    for w in words:
        pieces = word_pieces(w["text"], w.get("lang"))
        if not pieces:
            pieces = [(w["text"], "")]
        t0, t1 = w["t0"], w["t1"]
        n = len(pieces)
        if n == 1 or t1 - t0 < min_syl * n:
            if n > 1:                                   # too short to split: equal slices
                cuts = [t0 + (t1 - t0) * k / n for k in range(1, n)]
            else:
                cuts = []
        else:
            # character offsets of each piece inside the word text
            offs, pos = [], 0
            for ptxt, j in pieces:
                k = w["text"].find(ptxt, pos)
                k = pos if k < 0 else k
                offs.append(k)
                pos = k + len(ptxt)
            cmap = chars_to_ctc_index(w["text"])
            ctime = {ci: (a, b) for ci, a, b in w.get("chars", [])}
            cuts = []
            letters_total = max(1, len(re.sub(r"[^A-Za-z]", "", w["text"])))
            for pi in range(1, n):
                cand = None
                for ch in range(offs[pi], len(w["text"])):
                    ci = cmap[ch]
                    if ci >= 0 and ci in ctime:
                        cand = ctime[ci][0]
                        break
                if cand is None or not (t0 < cand < t1):
                    frac = len(re.sub(r"[^A-Za-z]", "", w["text"][:offs[pi]])) / letters_total
                    cand = t0 + (t1 - t0) * frac
                cuts.append(cand)
            # refine each cut to the strongest boundary event nearby
            ev = _boundary_events(trk, t0, t1)
            refined = []
            for c in cuts:
                lo = max(t0 + min_syl, c - search)
                hi = min(t1 - min_syl, c + search)
                if hi <= lo:
                    refined.append(c)
                    continue
                a, b = int((lo - t0) / HOP), int((hi - t0) / HOP) + 1
                seg = ev[a:b]
                if len(seg) and seg.max() > 0.5 and _single_peak(seg):
                    dist = np.abs((np.arange(a, a + len(seg)) * HOP + t0) - c) / search
                    k = int(np.argmax(seg - 0.4 * dist))
                    refined.append(t0 + (a + k) * HOP)
                else:
                    refined.append(c)               # no event, or several similar ones: keep the CTC time
            cuts = refined
        # enforce order / min length
        bounds = [t0] + sorted(cuts) + [t1]
        for k in range(1, len(bounds)):
            bounds[k] = max(bounds[k], bounds[k - 1] + min(min_syl, (t1 - t0) / (n + 1)))
        bounds[-1] = max(t1, bounds[-1])
        w["t1"] = bounds[-1]
        w["syllables"] = [{"text": p, "join": j, "t0": bounds[k], "t1": bounds[k + 1]}
                          for k, (p, j) in enumerate(pieces)]


# ============================================================================ lyrics file vs recognition
def _tok(t: str) -> str:
    return re.sub(r"[^a-z0-9']", "", L.to_latin1(t or "").lower())


def lyrics_vs_asr(lyr_words: list[dict], asr_words: list[dict]) -> dict:
    """Share of the supplied words that the recogniser also heard, in order (a low figure means a
    different version of the text, missing repeats, or a weak transcript). Counts only."""
    import difflib

    a = [_tok(w["text"]) for w in lyr_words]
    b = [_tok(w["text"]) for w in asr_words]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matched = sum(bl.size for bl in sm.get_matching_blocks())
    return {"lyrics_words": len(a), "recognised_words": len(b), "matched": matched,
            "matched_share": round(matched / max(1, len(a)), 3)}


def lyrics_onto_asr(lyr_words: list[dict], asr_words: list[dict]) -> int:
    """Fallback when whole-song alignment fails: give each supplied word the time slot of the
    recognised word it matches (in-order sequence match), interpolate the unmatched ones between
    their matched neighbours, and inherit the recogniser's segment ids so refine_with_ctc can
    re-align segment by segment. Returns the number of words placed by a match."""
    import difflib

    a = [_tok(w["text"]) for w in lyr_words]
    b = [_tok(w["text"]) for w in asr_words]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    slot: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace"):
            for k in range(i2 - i1):
                j = j1 + min(k, j2 - j1 - 1) if j2 > j1 else None
                if j is not None:
                    slot[i1 + k] = j
    n_match = len(slot)
    known = sorted(slot)
    for i, w in enumerate(lyr_words):
        if i in slot:
            aw = asr_words[slot[i]]
            w["t0"], w["t1"], w["seg"] = aw["t0"], aw["t1"], aw.get("seg", 0)
            continue
        lo = max((k for k in known if k < i), default=None)
        hi = min((k for k in known if k > i), default=None)
        if lo is None and hi is None:
            continue
        if lo is None:
            ref = asr_words[slot[hi]]
            w["t0"], w["t1"], w["seg"] = ref["t0"] - 0.3 * (hi - i), ref["t0"] - 0.3 * (hi - i) + 0.25, ref.get("seg", 0)
        elif hi is None:
            ref = asr_words[slot[lo]]
            w["t0"], w["t1"], w["seg"] = ref["t1"] + 0.3 * (i - lo - 1), ref["t1"] + 0.3 * (i - lo - 1) + 0.25, ref.get("seg", 0)
        else:
            a0, b0 = asr_words[slot[lo]]["t1"], asr_words[slot[hi]]["t0"]
            f0, f1 = (i - lo) / (hi - lo + 1), (i - lo + 1) / (hi - lo + 1)
            w["t0"], w["t1"] = a0 + (b0 - a0) * f0, max(a0 + (b0 - a0) * f1, a0 + (b0 - a0) * f0 + 0.05)
            w["seg"] = asr_words[slot[lo]].get("seg", 0)
    return n_match


def rest_evidence(words: list[dict], trk: dict, zone: float = 0.3, drop_db: float = 15.0,
                  trk_of: dict | None = None) -> None:
    """For each word, `rest_after` = the longest run of frames around its boundary with the next
    word (from `zone` s before its end to just after the next word's start) that are unvoiced or
    `drop_db` below the louder of the two words' median levels: the breath a singer takes even when
    reverb or a held vowel joins the word spans."""
    def med(w, db):
        a, b = int(w["t0"] / HOP), max(int(w["t0"] / HOP) + 1, int(w["t1"] / HOP))
        seg = db[a:min(b, len(db))]
        return float(np.median(seg)) if len(seg) else -120.0
    for a_, b_ in zip(words, words[1:]):
        t = trk_of.get(a_.get("singer"), trk) if trk_of else trk
        f0, db = t["f0"], t["db"]
        n = len(f0)
        lo = max(a_["t0"], a_["t1"] - zone)
        hi = min(b_["t1"], b_["t0"] + 0.05)
        i0, i1 = int(lo / HOP), min(n, int(hi / HOP) + 1)
        if i1 <= i0:
            a_["rest_after"] = max(0.0, b_["t0"] - a_["t1"])
            continue
        ref = max(med(a_, db), med(b_, db))
        quiet = (f0[i0:i1] <= 0) | (db[i0:i1] < ref - drop_db)
        best = cur = 0
        for q in quiet:
            cur = cur + 1 if q else 0
            best = max(best, cur)
        a_["rest_after"] = round(max(best * HOP, b_["t0"] - a_["t1"]), 3)
    if words:
        words[-1]["rest_after"] = 10.0

