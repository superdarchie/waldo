"""`rb3f vocals <slug>`: lead/backing vocal stems -> analysis/vocals.json (DESIGN §3).

Steps (all times are seconds of the padded audio):
 1. F0 + energy of the lead stem (FCPE or SwiftF0) and voice timbre features (MFCC).
 2. Words: forced alignment of songs/<slug>/lyrics.txt if present, otherwise faster-whisper ASR
    on the lead stem (song language, then a per-passage language search where that left sung
    passages wordless); both refined / placed with wav2vec2 character CTC alignment under a
    stem-silence prior; words without voiced audio are dropped. Confident singing that no word
    covers gets placeholder syllables from the pitch contour (rb3f.vocals.pitchonly).
 3. Syllables (CMUdict counts + pyphen spelling breaks), boundaries from aligned characters
    refined to pitch changes / energy dips.
 4. Notes per syllable (stable pitch, melisma, octave fixes), spoken/talky decision.
 5. Phrases (breath-length DP), singer hints.
 6. Backing-vocal notes (basic-pitch on the backing stem).
 7. Coverage figures (rb3f.vocals.coverage): seconds per word route, uncovered confident singing,
    notes over stem silence; the runs are stored for `rb3f validate`.
"""
from __future__ import annotations

import re
import time

import numpy as np

from rb3f import config
from rb3f.vocals import coverage as COV
from rb3f.vocals import duet as D
from rb3f.vocals import harmony, note_models, notes, phrases as PH, pitch, pitchonly as PO, words as W
from rb3f.vocals import lyrics as L
from rb3f.vocals import playtest as trial
from rb3f.vocals.common import HOP, SongPaths, cached_mono16, log, release_gpu

RETRY_MIN_S = 2.0        # uncovered confident singing in a passage that triggers the language search
RETRY_MERGE = 2.5
SEARCH = {"max_candidates": 3, "top": 6, "min_prob": 0.01, "prefer_ratio": 0.9, "min_words": 3}
EN_SHARE = 0.85          # share of CMUdict words above which a transcript is English text
FIRM_LANG_P = 0.9        # detection this sure of the song's language rejects a non-English-looking retry
FOREIGN_SONG_SHARE = 0.25  # other-language text only in songs whose first pass left this share of singing wordless


def _beat_times(p: SongPaths, dur: float) -> tuple[np.ndarray, bool]:
    if p.beatgrid.exists():
        bg = config.load_json(p.beatgrid)
        return np.array([b["t"] for b in bg["beats"]], float), True
    log("beatgrid.json missing - using a provisional 120 BPM grid for phrase lengths")
    return np.arange(0.0, dur + 10.0, 0.5), False


def lead_signal(p: SongPaths, lead_name: str, quiet_rel: float = -38.0, back_rel: float = -14.0,
                min_span: float = 1.5) -> tuple[np.ndarray, list[list[float]]]:
    """The line a singer would sing along to. The karaoke separator sends gang / choir passages
    (several voices on the melody) to the backing stem, leaving the lead stem silent there.
    Where the lead stem is silent for a while and the backing stem is loud, the backing is
    mixed into the analysis signal ("promoted"). Returns (signal, promoted spans)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    x = cached_mono16(p, lead_name)
    if lead_name != "vocals_lead" or not p.stem("vocals_backing").exists():
        return x, []
    b = cached_mono16(p, "vocals_backing")
    n = min(len(x), len(b))
    x, b = x[:n], b[:n]
    from rb3f.vocals.common import frame_db

    ldb, bdb = frame_db(x), frame_db(b)
    lref = float(np.percentile(ldb[ldb > -70], 95)) if np.any(ldb > -70) else -20.0
    lead_on = maximum_filter1d(ldb, 61) > lref + quiet_rel             # lead active within +-0.3 s
    back_loud = uniform_filter1d(bdb, 51) > lref + back_rel            # backing about as loud as a lead
    m = (~lead_on) & back_loud
    spans, on = [], None
    for i, v in enumerate(m):
        if v and on is None:
            on = i
        elif not v and on is not None:
            spans.append([on * HOP, i * HOP])
            on = None
    if on is not None:
        spans.append([on * HOP, len(m) * HOP])
    spans = [s for s in spans if s[1] - s[0] >= min_span]
    if not spans:
        return x, []
    g = np.zeros(n, np.float32)
    for a, c in spans:
        g[int(a * 16000):int(c * 16000)] = 1.0
    g = uniform_filter1d(g, 1601)                                       # 100 ms cross-fades
    log(f"backing promoted to the lead line in {len(spans)} spans, {sum(c - a for a, c in spans):.1f} s "
        f"(lead stem silent, backing loud): " + ", ".join(f"{a:.1f}-{c:.1f}" for a, c in spans[:12]))
    return (x + g * b).astype(np.float32), [[round(a, 2), round(c, 2)] for a, c in spans]


def _duet_lead(trk: dict, raw: np.ndarray, promoted: list) -> dict:
    """Remove backing copied into silent stretches of the lead for solo play.

    Counting that copy as A singing hides long B solos from duet detection and
    can put B's notes on A's part. Include the 50 ms crossfade on each side.
    """
    from rb3f.vocals.common import frame_db

    clean = D.without(trk, COV._interval_mask(len(trk["f0"]), promoted, 0.05))
    clean["db"] = frame_db(raw)[:len(trk["f0"])]
    active = clean["db"][clean["db"] > -70]
    clean["ref_db"] = float(np.percentile(active, 95)) if len(active) else -20.0
    return clean


def _mfcc(x16: np.ndarray) -> np.ndarray | None:
    try:
        import librosa

        return librosa.feature.mfcc(y=x16, sr=16000, n_mfcc=13, hop_length=160, n_fft=512, center=True)
    except Exception:
        return None


def _r3(v):
    return None if v is None else round(float(v), 3)


def _syllables_and_notes(words: list[dict], trk: dict, *, responses=None, other=None) -> None:
    W.extend_through_voicing(words, trk)
    if responses is not None:
        trial.pickups(words, trk, responses, other)
    W.place_syllables(words, trk)
    for w in words:
        for s in w["syllables"]:
            notes.analyse_syllable(s, trk)
            if "boundaries" in trk and not w.get("spoken_hint"):
                note_models.refine(s, trk)


def _serialise(phr: list[dict], cnt: dict) -> list[dict]:
    out_ph = []
    for ph in phr:
        ow = []
        for w in ph["words"]:
            sy = []
            for s in w["syllables"]:
                unp = bool(w.get("unpitched"))
                d = {"text": s["text"] + s["join"], "t0": _r3(s["t0"]), "t1": _r3(s["t1"]),
                     "pitch": None if unp else (None if s.get("pitch") is None else round(float(s["pitch"]), 2)),
                     "voiced": bool(s.get("voiced"))}
                if not unp and len(s.get("notes", [])) > 1:
                    d["notes"] = s["notes"]
                    cnt["mel"] += 1
                if unp and s.get("pitch") is not None:
                    d["pitch_est"] = round(float(s["pitch"]), 2)
                d["stable"] = round(float(s.get("stable_frac", 0.0)), 2)
                sy.append(d)
                cnt["syl"] += 1
            od = {"text": w["text"], "t0": _r3(w["t0"]), "t1": _r3(w["t1"]), "conf": _r3(w.get("conf")),
                  "syllables": sy, "route": w.get("route", "asr")}
            if w.get("placeholder"):
                od["placeholder"] = True
            for flag in ("cue", "shared", "answer"):
                if w.get(flag):
                    od[flag] = True
            if w.get("lang"):
                od["lang"] = w["lang"]
            if w.get("agree") is not None:
                od["agree"] = bool(w["agree"])     # both recognisers read this word (False = doubtful)
            if w.get("singer"):
                od["singer"] = w["singer"]
            if w.get("route") == "lyrics" and w.get("line") is not None:
                od["line"] = int(w["line"])          # lyrics.txt line (phrase = line checks, evaluation)
            if w.get("seg") is not None and w.get("route") in ("asr", "asr_lang"):
                od["seg"] = int(w["seg"])          # recogniser segment / sentence start (phrase cues)
                od["sent"] = bool(w.get("sent_start"))
            ow.append(od)
        rts = [w["route"] for w in ow]
        d = {"t0": _r3(ph["t0"]), "t1": _r3(ph["t1"]), "words": ow, "spoken": bool(ph.get("spoken")),
             "route": max(sorted(set(rts)), key=rts.count) if rts else None,      # deterministic on ties
             "singer_hint": ph.get("singer_hint"), "median_pitch": _r3(ph.get("median_pitch")),
             "speech_features": ph.get("speech_features"), "singer_mix": ph.get("singer_mix")}
        for k in ("voice_role", "follow_stream", "overlap_share", "blanked_s", "words_moved", "words_dropped", "singer"):
            if k in ph:
                d[k] = ph[k]
        out_ph.append(d)
    return out_ph


def _reset_words(ws: list[dict]) -> list[dict]:
    out = []
    for w in ws:
        w2 = {k: v for k, v in w.items() if k not in ("syllables", "unpitched")}
        w2["t0"], w2["t1"] = w["ctc_t0"], w["ctc_t1"]
        out.append(w2)
    return out


def _ensemble(p: SongPaths, phr: list[dict], trk: dict, dur: float, promoted: list,
              talkies: str, octaves: str) -> tuple[dict, list, list]:
    """Solo-line selection for songs with several lead voices (see rb3f/vocals/voices.py)."""
    from rb3f.vocals import voices as V

    trks = V.stream_tracks(V.split_voices(p), len(trk["f0"]), trk["tracker"])
    quiet = V.quiet_passage(p, dur)
    ov_spans = V.spans(trks["overlap"], V.MIN_OVERLAP, merge=0.3)
    log(f"ensemble: {len(ov_spans)} overlap spans ({sum(b - a for a, b in ov_spans):.1f} s); quiet passage {quiet}")
    st = {"words_kept": 0, "words_moved_to_harmony_line": 0, "words_dropped_unattributable": 0,
          "overlap_frames_followed": 0, "frames_blanked": 0, "phrases_split": 0}
    new_phr, lines, extra = [], [], []
    trim_tot: dict = {}
    for ph in phr:
        info = V.phrase_role(ph, trks, quiet, promoted, dur / 2)
        adj, c = V.adjusted_track(trk, trks, info["follow"], info["other"], ph["t0"] - 0.3, ph["t1"] + 0.3)
        st["overlap_frames_followed"] += c["overlap_frames"]
        st["frames_blanked"] += c["blanked_frames"]
        keep, moved = [], []
        f_med = info["streams"][info["follow"]]["med"]
        n_moved0, n_drop0 = st["words_moved_to_harmony_line"], st["words_dropped_unattributable"]
        for w in _reset_words(ph["words"]):
            m = V.word_matches(w, trks, info["follow"], info["other"], f_med)
            if m == "keep":
                keep.append(w)
            elif m == "other":
                moved.append(w)
            else:
                st["words_dropped_unattributable"] += 1
        # split where removing words left a long hole (never one phrase across a silence)
        parts, cur = [], []
        for w in keep:
            if cur and w["t0"] - cur[-1]["t1"] > 1.6:
                parts.append(cur)
                cur = []
            cur.append(w)
        if cur:
            parts.append(cur)
        st["phrases_split"] += max(0, len(parts) - 1)
        for ws in parts:
            _syllables_and_notes(ws, adj)
            q = {"t0": ws[0]["t0"], "t1": ws[-1]["t1"], "words": ws, "singer_hint": ph.get("singer_hint"),
                 "voice_role": info["role"], "follow_stream": info["follow"], "overlap_share": info["overlap_share"],
                 "singer_mix": ph.get("singer_mix"), "streams": info["streams"], "_src": ph,
                 "blanked_s": round(c["blanked_frames"] * 0.01, 2)}
            notes.decide_spoken([q], adj, talkies)
            if octaves != "range":
                notes.fix_octaves([q])
            one = [q]
            t = notes.trim_to_voicing(one, adj)
            for k, v in t.items():
                trim_tot[k] = round(trim_tot.get(k, 0) + v, 2)
            if one:
                ps = [s["pitch"] for w in q["words"] for s in w["syllables"] if s.get("pitch") is not None]
                q["median_pitch"] = float(np.median(ps)) if ps else None
                q.pop("streams", None)
                new_phr.append(q)
                st["words_kept"] += len(q["words"])
        # the other voice: its own words as a harmony line (if clean), else its notes as candidates
        if moved:
            oadj, _ = V.adjusted_track(trk, trks, info["other"], info["follow"], ph["t0"] - 0.3, ph["t1"] + 0.3)
            _syllables_and_notes(moved, oadj)
            hl = {"t0": moved[0]["t0"], "t1": moved[-1]["t1"], "words": moved, "role": "other_voice",
                  "stream": info["other"], "spoken": False}
            one = [hl]
            notes.trim_to_voicing(one, oadj)
            nsy = sum(len(w["syllables"]) for w in hl["words"]) if one else 0
            vf = np.mean([s.get("voiced_frac", 0) for w in hl["words"] for s in w["syllables"]]) if nsy else 0
            if one and nsy >= 3 and vf >= 0.6:
                lines.append(hl)
                st["words_moved_to_harmony_line"] += len(hl["words"])
            else:
                st["words_dropped_unattributable"] += len(moved)
        if info["overlap_share"] > 0:
            extra.extend(V.other_stream_notes(trks, info["other"], ph["t0"], ph["t1"]))
        first = True
        for q in new_phr:
            if q.get("_src") is ph:
                q["words_moved"] = st["words_moved_to_harmony_line"] - n_moved0 if first else 0
                q["words_dropped"] = st["words_dropped_unattributable"] - n_drop0 if first else 0
                q.pop("_src", None)
                first = False
    new_phr.sort(key=lambda q: q["t0"])
    for a, b in zip(new_phr, new_phr[1:]):           # words were re-extended per phrase: no overlaps
        lim = b["t0"] - 0.03
        if a["t1"] > lim:
            w = a["words"][-1]
            s = w["syllables"][-1]
            s["t1"] = max(s["t0"] + 0.05, lim)
            for x in s.get("notes", []):
                x["t1"] = min(x["t1"], s["t1"])
            s["notes"] = [x for x in s.get("notes", []) if x["t1"] - x["t0"] >= 0.03]
            w["t1"] = a["t1"] = s["t1"]
    phr[:] = new_phr
    roles = {}
    for q in new_phr:
        roles[q["voice_role"]] = roles.get(q["voice_role"], 0) + 1
    log(f"ensemble: roles {roles}; " + ", ".join(f"{k} {v}" for k, v in st.items()))
    ens = {"model": V.MODEL, "overlap_spans": ov_spans, "quiet_passage": quiet, "roles": roles, **st,
           "harmony_lines": len(lines), "other_stream_candidates": len(extra), "_trim": trim_tot}
    return ens, lines, extra


def _retry_clips(asr_raw: dict, conf: np.ndarray, dur: float) -> list[list[float]]:
    """Passages of confident singing that the first ASR pass left without words."""
    ws = W.words_from_asr({"segments": asr_raw.get("segments", [])})
    unc = conf & ~COV._interval_mask(len(conf), [(w["t0"], w["t1"]) for w in ws], 0.5)
    out: list[list[float]] = []
    for a, b in COV.runs(unc):
        a, b = a * HOP, b * HOP
        if out and a - out[-1][1] <= RETRY_MERGE:
            out[-1][1] = b
            out[-1][2] += b - a
        else:
            out.append([a, b, b - a])
    clips = []
    for a, b, n in out:
        if n < RETRY_MIN_S:
            continue
        a, b = max(0.0, a - 0.5), min(dur, b + 0.5)
        k = int(np.ceil((b - a) / 28.0))
        for i in range(k):
            clips.append([round(a + (b - a) * i / k, 2), round(a + (b - a) * (i + 1) / k, 2)])
    return clips


def _english_share(segs: list[dict]) -> float:
    from rb3f.vocals.syllables import cmudict

    d = cmudict()
    toks = [t for sg in segs for w in sg.get("words", []) for t in L.split_words(w["w"])]
    keys = ["".join(c for c in t.upper() if c.isalpha() or c == "'") for t in toks]
    return sum(k in d for k in keys) / len(keys) if keys else 0.0


def _uncovered_share(asr_raw: dict, conf) -> float:
    """Share of the confident singing that the first ASR pass (song language) left without words."""
    ws = W.words_from_asr({"segments": asr_raw.get("segments", [])})
    unc = conf & ~COV._interval_mask(len(conf), [(w["t0"], w["t1"]) for w in ws], 0.5)
    return float(unc.sum()) / max(1.0, float(conf.sum()))


def _accepted_retry(asr_raw: dict, conf, language: str) -> dict:
    """Which language-search transcripts are used (decided at use time from the stored search, so it
    can change without re-running ASR):
    * the song's own language, or text that is >= EN_SHARE English words (Whisper often writes
      English whatever it is told) -> used;
    * text in another language -> used only when the song-language pass left >= FOREIGN_SONG_SHARE
      of the confident singing without words (the song is substantially in another language) and
      the detector was not >= FIRM_LANG_P sure of the song language for that passage. In a song in
      its own language, the uncovered bits are ad-libs / vocables, and a forced foreign decode of
      them is invented text: they go to the pitch-only route instead."""
    rt = asr_raw["retry"]
    share = _uncovered_share(asr_raw, conf)
    out = {**rt, "segments": [], "decisions": [], "uncovered_share": round(share, 3)}
    for ci, info in enumerate(rt.get("clip_info") or []):
        segs = [dict(sg) for sg in rt.get("segments", []) if sg.get("clip") == ci]
        if not info or not segs:
            out["decisions"].append(None)
            continue
        en = (info.get("english_share") if info.get("english_share") is not None else _english_share(segs)) >= EN_SHARE
        chosen = info.get("chosen")
        if chosen == language or (en and language == "en"):
            dec = "song_language"
            for sg in segs:
                sg["lang"] = language
        elif share < FOREIGN_SONG_SHARE:
            dec = "rejected: song is in its own language (uncovered bits are ad-libs / vocables)"
            segs = []
        elif info.get("detected") == language and info.get("detected_p", 0) >= FIRM_LANG_P:
            dec = "rejected: detection sure of the song language"
            segs = []
        else:
            dec = "other_language"
        out["decisions"].append(dec)
        out["segments"].extend(segs)
    return out


REDECODE_P = 0.8         # a recognised segment with mean word probability below this (or with >= 2 words
                         # below 0.5) is re-decoded
REDECODE_GAIN = 0.08     # ... and replaced only by a reading this much more confident
VOCAB_P = 0.9            # words this confident form the vocabulary prompt


def _seg_mean_p(sg: dict) -> float:
    ps = [float(w.get("p", 0)) for w in sg.get("words", [])]
    return float(np.mean(ps)) if ps else 0.0


def _redecode(p: SongPaths, x, asr_raw: dict, language: str, asr_model: str) -> dict:
    """Low-confidence segments are decoded again, twice: on the lead signal and on the full vocal
    stem (lead + backing: words the backing sings with the lead are clearer there), both with a
    vocabulary prompt of the song's own confidently recognised words (passed over the pipe, never
    written to a file). Per segment the most confident reading wins if it beats the original by
    REDECODE_GAIN with a plausible word count (0.6-1.6x). Stored as asr_raw["redecode"].
    Opt-in (`--redecode`): on Starman 6 segments were re-decoded and every alternative reading was
    LESS confident (mean p 0.63-0.83 against 0.84-0.93), so nothing was replaced - see VOCALS_NOTES §12."""
    from rb3f.vocals import asr

    segs = asr_raw.get("segments", [])
    low = [k for k, sg in enumerate(segs) if len(sg.get("words", [])) >= 2 and
           (_seg_mean_p(sg) < REDECODE_P or sum(1 for w in sg["words"] if float(w.get("p", 0)) < 0.5) >= 2)]
    out = {"version": 1, "low": low, "clips": [], "chosen": [], "segments": []}
    if not low:
        return out
    from collections import Counter

    vocab = Counter()
    for sg in segs:
        for w in sg.get("words", []):
            if float(w.get("p", 0)) >= VOCAB_P:
                t = L.clean_word(w["w"]).lower().strip("?!")
                if t:
                    vocab[t] += 1
    prompt = " ".join(t for t, _c in vocab.most_common(80)) or None
    clips = [[round(max(0.0, segs[k]["t0"] - 0.4), 2), round(segs[k]["t1"] + 0.4, 2)] for k in low]
    out["clips"] = clips
    log(f"re-decode: {len(low)} low-confidence segments ({sum(b - a for a, b in clips):.0f} s), lead + full vocal stem, "
        f"vocabulary prompt of {len(vocab)} words")
    alts = {"lead": asr.transcribe(p, x, language=language, model=asr_model, clips=clips, initial_prompt=prompt)}
    if p.stem("vocals").exists():
        alts["vocals"] = asr.transcribe(p, cached_mono16(p, "vocals"), language=language, model=asr_model, clips=clips,
                                        initial_prompt=prompt)
    for ci, k in enumerate(low):
        orig = segs[k]
        n0, p0 = len(orig["words"]), _seg_mean_p(orig)
        best = None
        st = {"orig": [n0, round(p0, 3)]}
        for src, r in alts.items():
            cand = [sg for sg in r["segments"] if sg.get("clip") == ci]
            ws = [w for sg in cand for w in sg["words"]]
            st[src] = [len(ws), round(float(np.mean([w["p"] for w in ws])), 3) if ws else None]
            if not ws or not (0.6 * n0 <= len(ws) <= 1.6 * n0):
                continue
            mp = float(np.mean([w["p"] for w in ws]))
            if mp >= p0 + REDECODE_GAIN and (best is None or mp > best[1]):
                best = (src, mp, cand)
        out.setdefault("stats", []).append(st)            # word counts and mean probabilities only
        out["chosen"].append(None if best is None else best[0])
        if best:
            for sg in best[2]:
                out["segments"].append({**sg, "replaces": k, "source": best[0]})
    log(f"re-decode: {sum(1 for c in out['chosen'] if c)} of {len(low)} segments replaced "
        f"({sum(1 for c in out['chosen'] if c == 'lead')} lead, {sum(1 for c in out['chosen'] if c == 'vocals')} full vocals)")
    return out


def _asr_words(p: SongPaths, x, trk: dict, conf, old: dict, promoted: list, language: str, asr_model: str,
               reuse_asr: bool, language_search: bool, redecode: bool = False,
               asr2: bool = True, asr2_on_lead: bool = False) -> tuple[dict, list[dict]]:
    from rb3f.vocals import asr
    from rb3f.vocals import asrmerge as AM

    asr_raw = None
    if (reuse_asr and old.get("asr_raw") and old["asr_raw"].get("model") == asr_model
            and old["asr_raw"].get("promoted") == promoted and old["asr_raw"].get("language", "en") == language):
        asr_raw = old["asr_raw"]
        log("reusing the ASR transcript stored in vocals.json (--fresh-asr to redo)")
    else:
        asr_raw = asr.transcribe(p, x, language=language, model=asr_model)
        asr_raw["promoted"] = promoted
        asr_raw["language"] = language
    if redecode and not asr_raw.get("redecode"):
        asr_raw["redecode"] = _redecode(p, x, asr_raw, language, asr_model)
    if not redecode:
        asr_raw = {k: v for k, v in asr_raw.items() if k != "redecode"}
    if language_search and not asr_raw.get("retry"):
        clips = _retry_clips(asr_raw, conf, len(x) / 16000.0)
        retry = {"version": 1, "clips": clips, "clip_info": [], "segments": [], "exclude": language}
        if clips:
            log(f"language search: {len(clips)} sung passages without words ({sum(b - a for a, b in clips):.1f} s)")
            r = asr.transcribe(p, x, language=None, model=asr_model, clips=clips,
                               language_search={**SEARCH, "exclude": language, "prefer": language})
            for ci, info in enumerate(r.get("clip_info") or []):
                segs = [sg for sg in r["segments"] if sg.get("clip") == ci]
                if info and segs:
                    info["english_share"] = round(_english_share(segs), 2)
                retry["segments"].extend(segs)
                retry["clip_info"].append(info)
        asr_raw["retry"] = retry
    if not asr2:
        asr_raw.pop("qwen", None)
    elif not (asr_raw.get("qwen") and asr_raw["qwen"].get("clips") == asr_raw.get("clips")
              and asr_raw["qwen"].get("input") == ("lead" if asr2_on_lead else "vocals")):
        # second recogniser (docs/ASR2_NOTES.md): Qwen3-ASR on the FULL vocal stem, same clips,
        # after Whisper's process has exited (never both on the GPU)
        release_gpu()
        # a two-stem duet: the second singer has its own recognition pass on the backing stem, so
        # Qwen reads the lead input there (the full stem would put B's words on A's line)
        xv = cached_mono16(p, "vocals") if (p.stem("vocals").exists() and not asr2_on_lead) else x
        q = asr.transcribe_qwen(p, xv[:len(x)] if len(xv) >= len(x) else xv, asr_raw.get("clips") or [], language)
        if q is not None:
            q["input"] = "lead" if xv is x else "vocals"
            asr_raw["qwen"] = q
        else:
            asr_raw.pop("qwen", None)
    use = {k: v for k, v in asr_raw.items() if k not in ("retry", "qwen")}
    if asr_raw.get("qwen"):
        if use.get("redecode"):
            log("re-decode is ignored when the second recogniser's words are used")
            use.pop("redecode", None)
        use, mst = AM.merge(use, asr_raw["qwen"], lambda t0, t1: len(W.sung_notes(trk, t0, t1)))
        asr_raw["merge_stats"] = mst
        log(f"two recognisers: {mst['agree']} words agreed, {mst['flagged']} flagged ({mst['flagged_share']:.0%}); "
            f"{mst['from_whisper']} words from Whisper ({mst['deletion_runs']} collapsed refrains, "
            f"{mst['repetition_fixed_clips']} repetition-collapse clips), {mst['loop_words']} Whisper loop words ignored")
    else:
        asr_raw.pop("merge_stats", None)
    if language_search and asr_raw.get("retry"):
        use["retry"] = _accepted_retry(asr_raw, conf, language)
    words = W.words_from_asr(use, language)
    log(f"ASR words after segment filtering: {len(words)} ("
        + ", ".join(f"{k} {sum(1 for w in words if w['route'] == k)}" for k in ("asr", "asr_lang")) + ")")
    return asr_raw, W.rebuild_refrains(words, trk)


def _clips_from_mask(m: np.ndarray, dur: float, merge: float = 2.5, pad: float = 0.6, min_s: float = 0.5,
                     max_len: float = 28.0) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in COV.runs(m):
        a, b = a * HOP, b * HOP
        if out and a - out[-1][1] <= merge:
            out[-1][1] = b
            out[-1][2] += b - a
        else:
            out.append([a, b, b - a])
    clips = []
    for a, b, n in out:
        if n < min_s:
            continue
        a, b = max(0.0, a - pad), min(dur, b + pad)
        k = int(np.ceil((b - a) / max_len))
        for i in range(k):
            clips.append([round(a + (b - a) * i / k, 2), round(a + (b - a) * (i + 1) / k, 2)])
    return clips


def _duet_asr(p: SongPaths, xb, trk_b: dict, sing_b: np.ndarray, old: dict, language: str, asr_model: str,
              reuse_asr: bool) -> tuple[dict, list[dict]]:
    """Second word pass: ASR on the backing stem where the second singer sings."""
    from rb3f.vocals import asr

    clips = _clips_from_mask(D._dilate(sing_b, 0.3), len(xb) / 16000.0)
    od = (old.get("duet") or {}).get("asr_raw")
    if (reuse_asr and od and od.get("model") == asr_model and od.get("language") == language
            and od.get("clips") == clips):
        asr_b = od
        log("duet: reusing the second singer's ASR transcript stored in vocals.json")
    else:
        log(f"duet: ASR on the backing stem, {len(clips)} clips ({sum(b - a for a, b in clips):.0f} s)")
        asr_b = asr.transcribe(p, xb, language=language, model=asr_model, clips=clips)
        asr_b["language"] = language
    words = W.words_from_asr({"segments": asr_b.get("segments", [])}, language)
    return asr_b, W.rebuild_refrains(words, trk_b)


def _backing_words(p: SongPaths, xb, trk: dict, trk_b: dict, old: dict, language: str, asr_model: str,
                   reuse_asr: bool) -> tuple[dict, list[dict]]:
    """Recognised words where the backing sings alone (lead silent): the words of echo / answer
    lines on HARM2/HARM3. Syllable times split the word spans; nothing here reaches PART VOCALS."""
    from rb3f.vocals import asr

    m = D.masks(trk, trk_b)
    clips = _clips_from_mask(D._dilate(m["b_solo"], 0.3), len(xb) / 16000.0, merge=1.5, min_s=0.4)
    od = (old.get("backing") or {}).get("asr_raw")
    if not clips:
        return {"clips": [], "segments": [], "model": asr_model, "language": language}, []
    if (reuse_asr and od and od.get("model") == asr_model and od.get("language") == language
            and od.get("clips") == clips):
        raw = od
    else:
        log(f"backing words: recognition on {len(clips)} backing-only clips ({sum(b - a for a, b in clips):.0f} s)")
        raw = asr.transcribe(p, xb, language=language, model=asr_model, clips=clips)
        raw["language"] = language
    ws = W.words_from_asr({"segments": raw.get("segments", [])}, language)
    ws = W.voice_check(ws, trk_b)
    W.fix_order(ws)
    W.place_syllables(ws, trk_b)
    out = [{"t0": _r3(w["t0"]), "t1": _r3(w["t1"]), "conf": _r3(w.get("conf")),
            "syllables": [{"text": sy["text"] + sy["join"], "t0": _r3(sy["t0"]), "t1": _r3(sy["t1"])}
                          for sy in w["syllables"]]} for w in ws]
    log(f"backing words: {len(out)} words for harmony lines sung without the lead")
    return raw, out


def _frac(w: dict, m: np.ndarray) -> float:
    a, b = int(w["t0"] / HOP), max(int(w["t0"] / HOP) + 1, int(w["t1"] / HOP))
    seg = m[a:min(b, len(m))]
    return float(seg.mean()) if len(seg) else 0.0


def _clamp_word_overlaps(phr: list[dict]) -> None:
    """Consecutive words of different singers must not overlap (words were extended per singer)."""
    ws = sorted((w for ph in phr for w in ph["words"]), key=lambda w: w["t0"])
    for a, b in zip(ws, ws[1:]):
        lim = b["t0"] - 0.03
        if a["t1"] > lim:
            s = a["syllables"][-1]
            s["t1"] = max(s["t0"] + 0.05, lim)
            for x in s.get("notes", []):
                x["t1"] = min(x["t1"], s["t1"])
            s["notes"] = [x for x in s.get("notes", []) if x["t1"] - x["t0"] >= 0.03]
            a["t1"] = s["t1"]
    for ph in phr:
        if ph["words"]:
            ph["t0"], ph["t1"] = ph["words"][0]["t0"], ph["words"][-1]["t1"]



# ----------------------------------------------------------------------------- lyrics: singers, parts
def _names(ln: dict) -> list[str]:
    return [n for n in (ln.get("section_singers") or []) if n not in L.BOTH_TOKENS]


def _line_spans(words: list[dict]) -> dict[int, tuple[float, float]]:
    out: dict[int, list[float]] = {}
    for w in words:
        if w.get("t0") is None:
            continue
        a = out.setdefault(w["line"], [w["t0"], w["t1"]])
        a[0], a[1] = min(a[0], w["t0"]), max(a[1], w["t1"])
    return {k: (v[0], v[1]) for k, v in out.items()}


def _assign_line_singers(p: SongPaths, lines: list[dict], words: list[dict], trk: dict, trk_b: dict | None,
                         x, stems_duet: bool = False) -> dict | None:
    """Who sings each lyric line when section headers name several singers and the lines are not
    tagged. A preliminary whole-song alignment on the full vocal stem (every singer is in it) gives
    line spans; then per line:
    * **two stems** (the separator put one singer in the backing stem): the stem that sings the line
      (dominance-aware activity, rb3f.vocals.duet.masks); both stems singing in a "Both" block -> AB;
    * **one stem**: register - the lines of multi-name blocks split into a lower and a higher group
      (1-D two-means on the line's median sung pitch); lines in a block that lists "Both" and where
      the two voice streams of the lead stem (rb3f.vocals.voices) sing together -> AB.
    Returns {"mode", "singer": {line: A|B|AB}, ...} or None when the file names fewer than 2 singers."""
    all_names = {n for ln in lines for n in _names(ln)}
    if len(all_names) != 2:
        # one singer, or an ensemble number with many named singers (ensemble mode / one solo line);
        # the per-line two-singer assignment is for duets
        return None
    if not any(len(_names(ln)) >= 2 or (set(ln.get("section_singers") or []) & L.BOTH_TOKENS)
                                     for ln in lines):
        return None
    from rb3f.vocals.align import CTCAligner, silent_mask

    xv = cached_mono16(p, "vocals") if p.stem("vocals").exists() else x
    from rb3f.vocals.common import frame_db

    tv = {"db": frame_db(xv)}
    act = tv["db"][tv["db"] > -70]
    ref = float(np.percentile(act, 95)) if len(act) else -20.0
    ws = [dict(w, t0=None, t1=None) for w in words]
    al = CTCAligner()
    try:
        lp = al.emissions(xv)
        W.refine_with_ctc(ws, al, lp, silent_mask(tv["db"], ref, len(lp)), "lyrics")
    except RuntimeError:
        al.close()
        return None
    al.close()
    release_gpu()
    spans = _line_spans(ws)
    n = len(trk["f0"])
    fr = lambda t: max(0, min(n, int(round(t / HOP))))
    m = D.masks(trk, trk_b) if trk_b is not None else None
    feats = {}
    for li, (a, b) in spans.items():
        i0, i1 = fr(a), max(fr(a) + 1, fr(b))
        la = float(m["lead_active"][i0:min(i1, m["n"])].mean()) if m is not None and i1 <= m["n"] + 1 else 1.0
        ba = float(m["back_active"][i0:min(i1, m["n"])].mean()) if m is not None and i1 <= m["n"] + 1 else 0.0
        mp = trk["midi"][i0:i1]
        mp = mp[~np.isnan(mp)]
        feats[li] = {"la": la, "ba": ba, "pitch": float(np.median(mp)) if len(mp) else None}
    multi = [li for li in feats if li < len(lines) and len(_names(lines[li])) >= 2]
    back_lines = [li for li in multi if feats[li]["ba"] >= 0.4 and feats[li]["la"] < 0.25]
    mode = "two_stem" if stems_duet or (multi and len(back_lines) >= max(2, 0.2 * len(multi))) else "same_stem"
    singer: dict[int, str] = {}
    second_src: dict[int, str] = {}
    both_ok = lambda li: bool(set(lines[li].get("section_singers") or []) & L.BOTH_TOKENS)
    if mode == "two_stem":
        for li, f in feats.items():
            if len(_names(lines[li])) < 2 and not both_ok(li):
                singer[li] = "A" if f["la"] >= f["ba"] else "B"
            elif f["la"] >= 0.35 and f["ba"] >= 0.35 and both_ok(li):
                singer[li] = "AB"
            else:
                singer[li] = "A" if f["la"] >= f["ba"] else "B"
    else:
        ps = [feats[li]["pitch"] for li in multi if feats[li]["pitch"] is not None]
        if len(ps) < 4:
            return None
        lo_c, hi_c = float(np.percentile(ps, 25)), float(np.percentile(ps, 75))
        for _ in range(20):                       # 1-D two-means
            g = [q for q in ps if abs(q - lo_c) <= abs(q - hi_c)]
            h = [q for q in ps if abs(q - lo_c) > abs(q - hi_c)]
            if not g or not h:
                break
            lo_c, hi_c = float(np.mean(g)), float(np.mean(h))
        if hi_c - lo_c < 3.0:
            return None                            # one register: cannot tell the singers apart
        cut = 0.5 * (lo_c + hi_c)
        ov = None
        if any(both_ok(li) for li in feats):
            try:
                from rb3f.vocals import voices as V

                trks = V.stream_tracks(V.split_voices(p), n, trk["tracker"])
                # both voices active at once, whatever the interval (unison / octave co-singing too)
                ov = trks[V.STREAMS[0]]["active"] & trks[V.STREAMS[1]]["active"]
            except Exception as e:
                log(f"lyrics singers: voice split unavailable ({type(e).__name__}); 'Both' lines charted as one voice")
        # A = the register with more lines (the main voice), B = the other
        n_hi = sum(1 for li in multi if (feats[li]["pitch"] or cut) > cut)
        a_high = n_hi > len(multi) - n_hi
        for li, f in feats.items():
            if f["pitch"] is None:
                singer[li] = "A"
                continue
            hi = f["pitch"] > cut
            singer[li] = "A" if hi == a_high else "B"
            if both_ok(li) and f["la"] >= 0.35 and f["ba"] >= 0.35:
                singer[li] = "AB"                  # the other singer joins from the backing stem
                second_src[li] = "backing"
            elif ov is not None and both_ok(li):
                a, b = spans[li]
                if float(ov[fr(a):max(fr(a) + 1, fr(b))].mean()) >= 0.25:
                    singer[li] = "AB"              # both voices in the lead stem
                    second_src[li] = "split"
    cnt = {k: sum(1 for v in singer.values() if v == k) for k in ("A", "B", "AB")}
    log(f"lyrics singers: {mode}, lines A {cnt['A']}, B {cnt['B']}, both {cnt['AB']} (from the audio, per line)")
    return {"mode": mode, "singer": singer, "counts": cnt, "spans": spans, "second_src": second_src}


def _co_singer_lines(p: SongPaths, phr: list[dict], ab_lines: list[int], trk: dict, lyr_info: dict,
                     trk_b: dict | None = None, src: dict | None = None) -> list[dict]:
    """Lines both singers sing, both in the lead stem: the voice PART VOCALS does not follow, from
    the lead stem's two voice streams (rb3f.vocals.voices), with the line's own words, as a HARM2
    line. Its pitch is whatever that voice sings - a different melody, the same melody an octave
    away, or unison: Harmonix charts all three (corpus: 1 630 octave and 3 099 unison harmony notes
    against the HARM1 note at the same tick, in 42 and 59 of 78 songs), so none is dropped by rule."""
    from rb3f.vocals import voices as V

    src = src or {}
    trks = None
    if any(src.get(li, "split") == "split" for li in ab_lines):
        try:
            trks = V.stream_tracks(V.split_voices(p), len(trk["f0"]), trk["tracker"])
        except Exception as e:
            log(f"co-singer lines (one stem) skipped: {type(e).__name__}")
    out, st = [], {"lines": 0, "octave": 0, "unison": 0, "other": 0, "from_backing_stem": 0}
    for li in ab_lines:
        ws = [w for ph in phr for w in ph["words"] if w.get("line") == li]
        if not ws:
            continue
        t0, t1 = ws[0]["t0"], ws[-1]["t1"]
        a, b = int(t0 / HOP), max(int(t0 / HOP) + 1, int(t1 / HOP))
        pv = np.nanmedian([s_["pitch"] for w in ws for s_ in w["syllables"] if s_.get("pitch") is not None] or [np.nan])
        if np.isnan(pv):
            continue
        if src.get(li) == "backing" and trk_b is not None:
            adj, other = trk_b, "backing"
            mb = trk_b["midi"][a:b]
            mb = mb[~np.isnan(mb)]
            if not len(mb):
                continue
            meds = {"lead": pv, "other": float(np.median(mb))}
            st["from_backing_stem"] += 1
        else:
            if trks is None:
                continue
            mm = {v: V._stat(trks[v], a, b)["med"] for v in V.STREAMS}
            if any(m_ is None for m_ in mm.values()):
                continue
            follow = min(V.STREAMS, key=lambda v: abs(mm[v] - pv))
            other = [v for v in V.STREAMS if v != follow][0]
            meds = {"lead": mm[follow], "other": mm[other]}
            adj, _c = V.adjusted_track(trk, trks, other, follow, t0 - 0.3, t1 + 0.3)
        copy = [{k: v for k, v in w.items() if k not in ("syllables", "unpitched")} for w in ws]
        for w in copy:
            w["t0"], w["t1"] = w.get("ctc_t0", w["t0"]), w.get("ctc_t1", w["t1"])
        _syllables_and_notes(copy, adj)
        hl = {"t0": copy[0]["t0"], "t1": copy[-1]["t1"], "words": copy, "role": "co_singer", "stream": other,
              "spoken": False, "singer": "B"}
        one = [hl]
        notes.trim_to_voicing(one, adj)
        if not one:
            continue
        d = abs(meds["other"] - meds["lead"])
        st["lines"] += 1
        st["octave" if abs(d - 12) <= 1.5 else ("unison" if d <= 1.0 else "other")] += 1
        out.append(hl)
    lyr_info["co_singer_lines"] = st
    log(f"co-singer lines (both singers, one stem): {st}")
    return out


def _align_backing_parts(aligner, lines: list[dict], words: list[dict], xb, trk_b: dict, promoted: list,
                         *, playtest=False, fallback=None) -> tuple[list[dict], list[dict], dict]:
    """Parenthesised parts of the lyrics (backing / echo / response words) aligned on the backing
    stem, each in a window from its line's start to the next line's start (+0.5 s). Response-only
    lines that fall in a promoted span (the backing carries the song there and PART VOCALS sings
    it) become PART VOCALS words; the rest are the words of harmony lines (backing.words)."""
    from rb3f.vocals.align import FPS, silent_mask

    spans = _line_spans(words)
    keys = sorted(spans)
    logp_b = aligner.emissions(xb)
    sil_b = silent_mask(trk_b["db"], trk_b["ref_db"], len(logp_b))
    pv_words, back_words = [], []
    st = {"parts": 0, "aligned": 0, "to_part_vocals": 0}
    for li, ln in enumerate(lines):
        if not ln.get("backing"):
            continue
        prev = max((k for k in keys if k <= li), default=None)
        nxt = min((k for k in keys if k > li), default=None)
        t0 = spans[prev][0] if prev is not None else 0.0
        t1 = (spans[nxt][0] + 0.5) if nxt is not None else t0 + 12.0
        after = ln.get("backing_after") or [False] * len(ln["backing"])
        for pi_, part in enumerate(ln["backing"]):
            st["parts"] += 1
            # a response written after its line is sung after it (call and response): search from just
            # before the line's end, so it cannot land on the lead singing the same words
            w0 = max(t0, spans[li][1] - 0.5) if (after[pi_] and li in spans) else t0
            if playtest and ln.get("response_only") and prev is not None:
                w0 = max(w0, spans[prev][1] - .12)
            if w0 >= t1:
                continue
            res = aligner.align_words(logp_b, part, int(w0 * FPS), int(np.ceil(t1 * FPS)), sil_b)
            lead_rest = False
            if playtest and after[pi_] and prev is not None:
                start = max(w0, spans[prev][1])
                stop = min(spans[nxt][0] if nxt is not None else t1, start + 3.)
                res, lead_rest = trial.reply_in_rest(aligner, part, res, trk_b, fallback, start, stop, FPS)
            if not res:
                continue
            ws = [{"text": t, "t0": r["t0"], "t1": r["t1"], "chars": r["chars"], "conf": r["score"], "line": li,
                   "route": "lyrics", "sent_start": k == 0, "seg": li, "stanza": False, "spoken_hint": False,
                   "part": st["parts"] - 1, **({"lead_rest": True} if lead_rest else {})}
                  for k, (t, r) in enumerate(zip(part, res)) if r]
            if not ws:
                continue
            # a response is sung in one go: words strung out across a long rest (an instrumental
            # break inside the search window) are alignment drift - keep the first contiguous run
            for k in range(1, len(ws)):
                if ws[k]["t0"] - ws[k - 1]["t1"] > 2.5:
                    st["truncated"] = st.get("truncated", 0) + 1
                    ws = ws[:k]
                    break
            st["aligned"] += 1
            # PART VOCALS rests on responses: in the 14 Harmonix harmony charts with call-and-response
            # structure (>= 10 harmony passages while HARM1 rests), PART VOCALS rests in 12 (170 of 259
            # passages); the response voices go to HARM2 / HARM3 (rb3f.vocals.tochart)
            back_words.extend(ws)
            t0 = max(t0, ws[-1]["t1"])           # the next part of the same line comes after this one
    return pv_words, back_words, st


def _option(song: dict, name: str, override: str | None, choices: tuple[str, ...]) -> str:
    value = override if override is not None else song.get(name, choices[0])
    if value not in choices:
        raise ValueError(f"Invalid {name} in song.json or command line. Choose from {', '.join(choices)}")
    return value


def analyse(slug: str, lyrics_lines: list[dict] | None = None, reuse_asr: bool = True,
            write: bool = True, language: str | None = None, harmonies: bool = True,
            asr_model: str = "large-v3", ensemble: bool | None = None, update_song: bool = True,
            pitch_fill: bool = True, language_search: bool = True, out_path=None, duet: bool | None = None,
            lyrics_check: bool = False, redecode: bool = False, asr2: bool = True,
            ignore_lyrics: bool = False, pitch_tracker: str | None = None, octaves: str | None = None,
            talkies: str | None = None, note_model: str | None = None, harmony_routing: str | None = None,
            playtest: bool = False, playtest_cues=None) -> dict:
    """Run the vocal analysis. `lyrics_lines` (in-memory, same shape as lyrics.read_lyrics_txt)
    overrides lyrics.txt / ASR - used by the evaluation's alignment test; nothing is written then
    unless write=True."""
    t_start = time.time()
    p = SongPaths(slug)
    lead_name = "vocals_lead" if p.stem("vocals_lead").exists() else "vocals"
    if not p.stem(lead_name).exists():
        raise SystemExit(f"missing {p.stem(lead_name)} - run `rb3f separate {slug}` / `rb3f beats {slug}` first")
    song = config.load_json(p.song_json, default={}) if p.song_json.exists() else {}
    pitch_tracker = _option(song, "pitch_tracker", pitch_tracker, tuple(pitch.TRACKERS))
    note_model = _option(song, "note_model", note_model, note_models.CHOICES)
    harmony_routing = _option(song, "harmony_routing", harmony_routing, ("auto", "joint"))
    octaves = _option(song, "octaves", octaves, ("auto", "range"))
    talkies = _option(song, "talkies", talkies, ("auto", "conservative", "off"))
    language = language or song.get("language") or "en"
    x, promoted = lead_signal(p, lead_name)
    dur = len(x) / 16000.0
    beat_times, have_grid = _beat_times(p, dur)

    # 1. pitch
    trk = pitch.track(x, tracker=pitch_tracker)
    trk["midi_s"] = pitch.smooth_midi(trk["midi"], 5)
    x_a = cached_mono16(p, lead_name)[:len(x)] if promoted else x
    trk_a = _duet_lead(trk, x_a, promoted) if promoted else trk

    # 1b. duet detection: a second singer in the backing stem, trading lines with the lead
    trk_b, dm, duet_info, xb_d = None, None, None, None
    if p.stem("vocals_backing").exists():
        xb_d = cached_mono16(p, "vocals_backing")
        trk_b = pitch.track(xb_d, tracker=pitch_tracker)
        trk_b["midi_s"] = pitch.smooth_midi(trk_b["midi"], 5)
        dst = D.stats(trk_a, trk_b)
        override = duet if duet is not None else (song.get("duet") if isinstance(song.get("duet"), bool) else None)
        is_duet, why = D.detect(dst, override)
        duet_info = {"detected": is_duet, "why": why, "stats": dst}
        log(f"duet: {why} (solo A {dst['a_solo_s']} s, solo B {dst['b_solo_s']} s, overlap {dst['overlap_s']} s, "
            f"{dst['turns']} turns)")
        if is_duet:
            dm = D.masks(trk_a, trk_b)

    # 2. words: lyrics.txt (route "lyrics") > ASR in the song's language ("asr") > ASR in a detected
    #    language where the first pass left sung passages without words ("asr_lang") > pitch only
    old = config.load_json(p.vocals_json, default={}) if p.vocals_json.exists() else {}
    asr_raw = None
    lyr_info: dict = {}
    lines = lyrics_lines or []
    if lyrics_lines is not None:
        source, mode = "eval-text", "lyrics"
        words = W.words_from_lyrics(lyrics_lines, language)
    elif p.lyrics_txt.exists() and not ignore_lyrics:
        source, mode = "file", "lyrics"
        lrep: dict = {}
        lines = L.read_lyrics_txt(p.lyrics_txt, song.get("artist"), song.get("title"), lrep)
        lyr_info.update(lrep)
        if any(lrep.values()):
            log(f"lyrics.txt: skipped {lrep['section_labels']} section labels, {lrep['name_lines']} artist/title lines; "
                f"{lrep['repeat_marks']} repeat marks (x2 ...) removed but NOT expanded - write repeats out in full")
        words = W.words_from_lyrics(lines, language)
        n_drop = sum(ln.get("dropped_tokens", 0) for ln in lines)
        log(f"lyrics.txt: {len(words)} words" + (f", {n_drop} words without a Latin form dropped (pitch-only covers "
                                                   "their audio; a romanised lyrics.txt fixes this)" if n_drop else ""))
        lyr_info["no_latin_form_words"] = n_drop
        # QA: how much of the supplied text the recogniser also heard (needs a transcript: the one
        # stored by an earlier recognition run, or --lyrics-check runs recognition now)
        if lyrics_check and not old.get("asr_raw"):
            from rb3f.vocals import asr

            old = dict(old, asr_raw=asr.transcribe(p, x, language=language, model=asr_model))
        if old.get("asr_raw"):
            asr_cmp = W.words_from_asr({"segments": old["asr_raw"].get("segments", [])}, language)
            lyr_info["recognition_match"] = W.lyrics_vs_asr(words, asr_cmp)
            m_ = lyr_info["recognition_match"]
            log(f"lyrics.txt vs recognition: {m_['matched']}/{m_['lyrics_words']} supplied words heard in order "
                f"({m_['matched_share']:.0%})" + ("  <- low: another version of the text, or repeats missing?"
                                                  if m_["matched_share"] < 0.5 else ""))
    else:
        source, mode = "asr", "asr"
    asr_b, words_b = None, []
    lyr_duet = False
    lyr_assign = None
    if mode == "lyrics" and lyrics_lines is None and not any(w.get("lyr_singer") for w in words):
        lyr_assign = _assign_line_singers(p, lines, words, trk_a, trk_b, x, stems_duet=dm is not None)
        if lyr_assign:
            for w in words:
                w["lyr_singer"] = lyr_assign["singer"].get(w["line"], "A")
            lyr_info["singers"] = {"mode": lyr_assign["mode"], **lyr_assign["counts"]}
            if lyr_assign["mode"] == "two_stem" and dm is None and trk_b is not None:
                dm = D.masks(trk_a, trk_b)        # the lyrics name two singers and the stems carry them
                duet_info["detected"] = True
                duet_info["why"] = "lyrics headers name two singers; their lines sit on different stems"
    if dm is not None and mode == "lyrics":
        if any(w.get("lyr_singer") in ("B", "AB") for w in words):
            # singer-tagged lyrics.txt: A lines are aligned on the lead stem, B lines on the backing stem
            words_b = [dict(w) for w in words if w.get("lyr_singer") in ("B", "AB")]
            words = [w for w in words if w.get("lyr_singer") in (None, "A", "AB")]
            lyr_duet = True
            duet_info["lyrics_singer_tags"] = {"A": len(words), "B": len(words_b)}
            log(f"duet: lyrics.txt with singer tags - {len(words)} words for A, {len(words_b)} for B")
        else:
            log("duet: lyrics.txt has no singer tags (A: / B:) - charted as one line; tag the lines to get the duet")
            duet_info["why"] += "; second pass skipped (lyrics.txt without singer tags)"
            dm = None
    if dm is not None and promoted:
        # The second pass supplies B. Keep the promoted signal for single-line songs only.
        x, trk, promoted = x_a, trk_a, []
    conf = COV.confident_mask(trk)
    mf = _mfcc(x) if dm is None else None
    if mode == "asr":
        asr_raw, words = _asr_words(p, x, trk, conf, old, promoted, language, asr_model, reuse_asr, language_search,
                                    redecode, asr2=asr2, asr2_on_lead=dm is not None)
    if dm is not None and not lyr_duet:
        asr_b, words_b = _duet_asr(p, xb_d, trk_b, dm["back_active"], old, language, asr_model, reuse_asr)

    if playtest and playtest_cues:
        matched = trial.apply_cues(words, lines, playtest_cues)
        log(f"playtest: {matched} passage matches for {len(playtest_cues)} cues")

    from rb3f.vocals.align import CTCAligner, silent_mask

    aligner = CTCAligner()
    logp = aligner.emissions(x)
    sil = silent_mask(trk["db"], trk["ref_db"], len(logp))
    if mode == "lyrics":
        unal = sum(1 for w in words if not L.ctc_text(w["text"]))
        if unal:
            log(f"lyrics.txt: {unal}/{len(words)} words have no letters the aligner knows (non-Latin script?); "
                "their audio is charted by the pitch-only route - a romanised lyrics.txt fixes this")
        lyr_info.update({"words": len(words), "unalignable_words": unal})
        try:
            W.refine_with_ctc(words, aligner, logp, sil, mode)
        except RuntimeError as e:
            # degrade: never lose the chart because the supplied text does not fit the audio
            lyr_info["alignment_failed"] = True
            if old.get("asr_raw"):
                # keep the supplied words: put them on the recognised words' time slots, then align
                # segment by segment
                asr_cmp = W.words_from_asr({"segments": old["asr_raw"].get("segments", [])}, language)
                n_m = W.lyrics_onto_asr(words, asr_cmp)
                words = [w for w in words if w.get("t0") is not None]
                lyr_info["placed_by_recognised_slots"] = n_m
                log(f"{e}; supplied words mapped onto {n_m} recognised word slots and re-aligned per segment")
                mode = "asr"
            else:
                log(f"{e}; falling back to speech recognition for this run")
                source, mode = "asr", "asr"
                asr_raw, words = _asr_words(p, x, trk, conf, old, promoted, language, asr_model, reuse_asr,
                                            language_search, asr2=asr2, asr2_on_lead=dm is not None)
    if mode == "asr":
        W.refine_with_ctc(words, aligner, logp, sil, mode)
    back_lyr_words, back_lyr_stats = [], None
    reply_trk = trk_b if trk_b is not None else (trk if playtest else None)
    if mode == "lyrics" and lyrics_lines is None and reply_trk is not None and any(ln.get("backing") for ln in lines):
        pv_resp, back_lyr_words, back_lyr_stats = _align_backing_parts(
            aligner, lines, words, xb_d if xb_d is not None else x, reply_trk, promoted, playtest=playtest,
            fallback=(logp, sil, trk) if playtest and trk_b is not None else None)
        if pv_resp:
            words = sorted(words + pv_resp, key=lambda w: w["t0"] if w.get("t0") is not None else 1e9)
        lyr_info["backing_parts"] = back_lyr_stats
        log(f"lyrics backing parts: {back_lyr_stats['aligned']}/{back_lyr_stats['parts']} aligned on the backing stem, "
            f"{back_lyr_stats['to_part_vocals']} carried by PART VOCALS (lead resting)")
    if dm is not None and words_b:
        logp_b = aligner.emissions(xb_d)
        try:
            W.refine_with_ctc(words_b, aligner, logp_b, silent_mask(trk_b["db"], trk_b["ref_db"], len(logp_b)),
                              "lyrics" if lyr_duet else "asr")
        except RuntimeError as e:
            log(f"duet: second singer's lyrics do not fit the backing stem ({e}); no second line this run")
            words_b = []
    aligner.close()
    del aligner
    release_gpu()

    if mode == "lyrics":
        lyr_info["placed"] = sum(1 for w in words if w.get("t0") is not None)
        lyr_info["lines"] = len({w["line"] for w in words if w.get("line") is not None})
    recoverable = [(w, w.copy()) for w in words if playtest and dm is None and w.get("line") is not None
                   and w.get("t0") is not None and (w.get("anchored") or w.get("answer"))]
    words = W.voice_check(words, trk)
    if playtest:
        words = [w for w in words if not trial.unreliable_insert(w, trk)]
        if back_lyr_words:
            back_lyr_words = (W.voice_check([w for w in back_lyr_words if not w.get("lead_rest")], reply_trk)
                              + [w for w in back_lyr_words if w.get("lead_rest")])
    W.fix_order(words)
    for w in words:
        w["ctc_t0"], w["ctc_t1"] = w["t0"], w["t1"]
    same_stem_ab: list[int] = []
    if lyr_assign and lyr_assign["mode"] == "same_stem":
        # both singers are in the lead stem: PART VOCALS takes every line, tagged by singer (a phrase
        # never spans a change of singer); lines both sing get the second voice on HARM2 below
        for w in words:
            w["singer"] = "B" if w.get("lyr_singer") == "B" else "A"
        same_stem_ab = sorted({w["line"] for w in words if w.get("lyr_singer") == "AB"})
    # 2b. pitch only: confident singing that no word covers
    pf_stats = None
    resp_spans = []
    if back_lyr_words:
        by_part: dict = {}
        for w in back_lyr_words:
            a_ = by_part.setdefault(w["part"], [w["t0"], w["t1"], 0, w["line"]])
            a_[0], a_[1], a_[2] = min(a_[0], w["t0"]), max(a_[1], w["t1"]), a_[2] + 1
        vowel = re.compile(r"^[aeiouhw]+$")

        def is_build(li):                       # a sung vowel line with a stacked (...) of the same kind
            if li >= len(lines):
                return False
            toks = [w.lower().strip("?!") for w in lines[li]["words"]]
            back = [w.lower().strip("?!") for b_ in lines[li].get("backing") or [] for w in b_]
            return bool(toks) and bool(back) and all(vowel.match(t) for t in toks + back)
        resp_spans = [[round(a_ - 0.05, 3), round(b_ + 0.1, 3), n_, bool(is_build(li))]
                      for a_, b_, n_, li in sorted(by_part.values())]
    if playtest and source == "file" and dm is None and old.get("asr_raw") and words:
        candidates = [w for w in asr_cmp if words[0]["t0"] < w["t0"] and w["t1"] < words[-1]["t1"]]
        extra = trial.recover(words, candidates, trk_a, resp_spans)
        for w in extra:
            w["ctc_t0"], w["ctc_t1"] = w["t0"], w["t1"]
        words = sorted(words + extra, key=lambda w: w["t0"])
        lyr_info["recovered"] = len(extra)
    if pitch_fill:
        conf_fill = conf
        if resp_spans:                          # response time is the harmony parts', not PART VOCALS'
            conf_fill = conf & ~COV._interval_mask(len(conf), [(r_[0], r_[1]) for r_ in resp_spans], 0.0)
        extra, pf_stats = PO.fill(words, trk, conf_fill)
        for w in extra:
            w["ctc_t0"], w["ctc_t1"] = w["t0"], w["t1"]
        words = sorted(words + extra, key=lambda w: w["t0"])
    trk_of = {"A": trk, "B": trk_b}
    if note_model != "contour":
        trk["boundaries"] = note_models.boundaries(x, words, note_model, language)
    other_phr: list[dict] = []
    if dm is not None:
        # second singer's words: voice check / placeholders on her own track
        words_b = W.voice_check(words_b, trk_b)
        W.fix_order(words_b)
        for w in words_b:
            w["ctc_t0"], w["ctc_t1"] = w["t0"], w["t1"]
        if pitch_fill:
            extra_b, _st = PO.fill(words_b, trk_b, dm["back_active"])
            for w in extra_b:
                w["ctc_t0"], w["ctc_t1"] = w["t0"], w["t1"]
            words_b = sorted(words_b + extra_b, key=lambda w: w["t0"])
        # a word recognised on one stem over the other singer's solo line is that singer's bleed
        n_a, n_b = len(words), len(words_b)
        words = [w for w in words if not (_frac(w, dm["b_solo"]) >= 0.5 and _frac(w, dm["lead_active"]) < 0.2)]
        words_b = [w for w in words_b if not (_frac(w, dm["a_solo"]) >= 0.5 and _frac(w, dm["back_active"]) < 0.2)]
        duet_info["bleed_words_dropped"] = {"A": n_a - len(words), "B": n_b - len(words_b)}
        for w in words:
            w["singer"] = "A"
        for w in words_b:
            w["singer"] = "B"
        if note_model != "contour":
            trk_b["boundaries"] = note_models.boundaries(xb_d, words_b, note_model, language)
        # each singer's notes stop where the other sings alone (no tube carried on by bleed)
        trk_of = {"A": D.without(trk, dm["b_solo"]), "B": D.without(trk_b, dm["a_solo"])}
        _syllables_and_notes(words, trk_of["A"], responses=resp_spans if playtest else None)
        _syllables_and_notes(words_b, trk_of["B"], responses=[] if playtest else None)
        duet_info["handoffs_trimmed"] = D.trim_handoffs(words, words_b, trk_of, dm)
        per = [q for sg, ws in (("A", words), ("B", words_b)) for q in D.segments(ws, sg)]
        words, other_phr = D.solo_line([q for q in per if q["singer"] == "A"], [q for q in per if q["singer"] == "B"])
        log(f"duet: solo line {len(words)} words ({sum(1 for w in words if w['singer'] == 'B')} of the second singer), "
            f"{len(other_phr)} simultaneous lines ({sum(len(q['words']) for q in other_phr)} words)")
    else:
        _syllables_and_notes(words, trk, responses=resp_spans if playtest else None, other=trk_b)

    # 5. phrases (needed before the spoken decision, which is phrase-level)
    feats = PH.word_features(words, mf, trk["midi"]) if dm is None else None
    bpb = 4
    if have_grid:
        ts = (config.load_json(p.beatgrid).get("time_signatures") or [{"num": 4, "den": 4}])[0]
        bpb = int(ts["num"]) if int(ts["den"]) <= 4 else max(2, int(ts["num"]) // 3)
    if dm is None:
        W.rest_evidence(words, trk)
    else:                                   # duet: each boundary measured on its singer's own track
        W.rest_evidence(words, trk, trk_of=trk_of)
    groups, rep_info = PH.consistent_group(words, beat_times, feats, beats_per_bar=bpb)
    log(f"phrases: {len(groups)} ({rep_info['repeats']} repeated runs, {rep_info['biased_breaks']} breaks aligned)")
    phr = []
    for g in groups:
        ws = [words[i] for i in g]
        phr.append({"t0": ws[0]["t0"], "t1": ws[-1]["t1"], "words": ws, "_g": g})
    if dm is None:
        notes.decide_spoken(phr, trk, talkies)
        for ph in phr:                       # same-stem duet (lyrics singers): the phrase's singer
            if ph["words"] and ph["words"][0].get("singer"):
                ph["singer"] = ph["words"][0]["singer"]
    else:
        for ph in phr:
            ph["singer"] = ph["words"][0]["singer"]
            notes.decide_spoken([ph], trk_of[ph["singer"]], talkies)
    for ph in phr:                       # a placeholder is never a talky: keep it out of spoken phrases
        if ph.get("spoken") and any(w.get("placeholder") for w in ph["words"]):
            keep = [i for i, w in zip(ph["_g"], ph["words"]) if not w.get("placeholder")]
            ph["words"] = [words[i] for i in keep]
            ph["_g"] = keep
            ph["t0"], ph["t1"] = ph["words"][0]["t0"], ph["words"][-1]["t1"]
    n_oct = notes.fix_octaves(phr) if octaves != "range" else 0
    pfeats, wfeats = [], []
    for ph in phr:
        g = ph.pop("_g")
        ps = [s["pitch"] for w in ph["words"] for s in w["syllables"] if s.get("pitch") is not None]
        ph["median_pitch"] = float(np.median(ps)) if ps else None
        if feats is None:
            continue
        fs = [feats[i] for i in g if feats[i] is not None]
        wfeats.append([feats[i] for i in g])
        pfeats.append(np.mean(fs, axis=0) if fs else None)
    if dm is None:
        voices = PH.singer_hints(phr, pfeats, wfeats)
    else:
        for ph in phr:
            ph["singer_hint"] = f"{ph['singer']}-{PH.register(ph.get('median_pitch'))}"
        voices = {"k": 2, "silhouette": None}
    log(f"voices: {voices.get('k')} clusters (silhouette {voices.get('silhouette')})")

    # 5b. ensemble numbers: one coherent solo line, other simultaneous voices to harmony
    ens = None
    harmony_lines: list[dict] = []
    extra_back: list[dict] = []
    if dm is None and (ensemble is True or (ensemble is None and song.get("ensemble"))):
        ens, harmony_lines, extra_back = _ensemble(p, phr, trk, dur, promoted, talkies, octaves)
    elif dm is not None and ensemble:
        log("duet detected: ensemble mode not used (the second singer is in the backing stem)")

    # 5c. no tube without a voice
    if dm is not None:
        trim = {}
        for sg in ("A", "B"):
            part = [ph for ph in phr if ph["singer"] == sg]
            for k, v in notes.trim_to_voicing(part, trk_of[sg]).items():
                trim[k] = round(trim.get(k, 0) + v, 2)
            phr = [ph for ph in phr if ph["singer"] != sg] + part
        phr.sort(key=lambda q: q["t0"])
        _clamp_word_overlaps(phr)
        # the other singer at the same time: her / his own words on HARM2 (rb3f.vocals.tochart);
        # unison (bleed of the solo voice) and same-word octave doubling are not a second part
        solo_ws = [w for ph in phr for w in ph["words"]]
        n_dbl = 0
        for q in other_phr:
            kept = []
            for w in q["words"]:
                if D.doubling(w, solo_ws) and not (playtest and w.get("lyr_singer") == "AB"):
                    n_dbl += 1
                else:
                    kept.append(w)
            q["words"] = kept
            if kept:
                q["t0"], q["t1"] = kept[0]["t0"], kept[-1]["t1"]
        other_phr = [q for q in other_phr if q["words"]]
        duet_info["doubling_words_dropped"] = n_dbl
        for q in other_phr:
            hl = {"t0": q["t0"], "t1": q["t1"], "words": q["words"], "role": "second_singer", "stream": q["singer"],
                  "spoken": False, "singer": q["singer"]}
            one = [hl]
            notes.trim_to_voicing(one, trk_of[q["singer"]])
            if one and (sum(len(w["syllables"]) for w in hl["words"]) >= 2 or
                        (playtest and any(w.get("route") == "lyrics" for w in hl["words"]))):
                harmony_lines.append(hl)
        duet_info["harmony_lines"] = len(harmony_lines)
    else:
        trim = notes.trim_to_voicing(phr, trk) if ens is None else ens.pop("_trim")
    if same_stem_ab and ens is None:
        harmony_lines.extend(_co_singer_lines(p, phr, same_stem_ab, trk, lyr_info, trk_b,
                                              (lyr_assign or {}).get("second_src") or {}))
    log("tail trim: " + ", ".join(f"{k} {v}" for k, v in trim.items()))

    # 6. backing
    back = []
    if harmonies and p.stem("vocals_backing").exists():
        xb = cached_mono16(p, "vocals_backing")
        back = harmony.backing_notes(p.stem("vocals_backing"), xb, trk["db"], trk["ref_db"], tracker=pitch_tracker)
    back = sorted(back + extra_back, key=lambda b: (b["t"], b["pitch"]))
    # 6a. lyrics: the parenthesised parts are the words of the backing's lines
    if recoverable:
        rescued = trial.rescue_answers(recoverable, phr, back_lyr_words, trk_b)
        back_lyr_words.extend(rescued)
        lyr_info["rescued_answers"] = len(rescued)
    if back_lyr_words:
        W.fix_order(back_lyr_words)
        W.place_syllables([w for w in back_lyr_words if not w.get("lead_rest")], reply_trk)
        W.place_syllables([w for w in back_lyr_words if w.get("lead_rest")], trk)
    # 6b. words for harmony lines the backing sings on its own (echoes, answers, stacked builds):
    #     recognition on the backing stem where it sings and the lead does not
    back_words, back_asr = [], None
    if back_lyr_words:
        back_words = [{"t0": _r3(w["t0"]), "t1": _r3(w["t1"]), "conf": _r3(w.get("conf")),
                       "syllables": [{"text": sy["text"] + sy["join"], "t0": _r3(sy["t0"]), "t1": _r3(sy["t1"])}
                                     for sy in w["syllables"]]} for w in back_lyr_words]
        back_asr = {"source": "lyrics.txt parentheses", "parts": back_lyr_stats}
        for w, sw in zip(back_words, back_lyr_words):
            w["part"] = sw.get("part")
            if sw.get("lead_rest"):
                w["lead_rest"] = True
    if harmonies and dm is None and trk_b is not None and (playtest or (back and mode == "asr" and not back_words)):
        try:
            raw, found = _backing_words(p, xb_d, trk_a if playtest else trk, trk_b, old, language, asr_model, reuse_asr)
            if playtest:
                found = trial.recover(back_words, found, trk_b, resp_spans + [
                    (w["t0"], w["t1"]) for ph in phr for w in ph["words"] if not w.get("placeholder")])
            back_words.extend(found)
            back_asr = raw
        except Exception as e:                      # optional: harmony lines fall back to placeholders
            log(f"backing words skipped: {type(e).__name__}")
    if dm is not None and back:
        # the backing stem IS the second singer: her notes are her own line, not parallel harmony
        spans_b = [(s_["t0"], s_["t1"]) for ph in phr + harmony_lines for w in ph["words"] if w.get("singer") == "B"
                   for s_ in w["syllables"]]
        def _hers(b_):
            ov = sum(max(0.0, min(b_["t"] + b_["dur"], t1) - max(b_["t"], t0)) for t0, t1 in spans_b)
            return ov >= 0.5 * b_["dur"]
        n0 = len(back)
        back = [b_ for b_ in back if not _hers(b_)]
        duet_info["backing_notes_on_second_singer_removed"] = n0 - len(back)

    # ---------------------------------------------------------------- assemble vocals.json
    if mode == "lyrics":
        nline = {}
        for w in words:
            if w.get("line") is not None:
                nline[w["line"]] = nline.get(w["line"], 0) + 1
        eq = 0
        for ph in phr:
            ids = {w.get("line") for w in ph["words"]}
            if len(ids) == 1 and None not in ids and len(ph["words"]) == nline.get(next(iter(ids)), -1):
                eq += 1
        lyr_info["phrases_equal_line"] = eq
    cnt = {"syl": 0, "mel": 0}
    out_ph = _serialise(phr, cnt)
    n_syl, n_mel = cnt["syl"], cnt["mel"]

    pitched = [s["pitch"] for ph in out_ph for w in ph["words"] for s in w["syllables"] if s["pitch"] is not None]
    med = float(np.median(pitched)) if pitched else None
    res = {
        "lead": {"phrases": out_ph, "stem": f"stems/{lead_name}.wav"},
        "backing": {"notes": back, "stem": "stems/vocals_backing.wav" if back else None,
                    **({"words": back_words, "asr_raw": back_asr} if back_asr is not None else {}),
                    **({"response_spans": resp_spans} if resp_spans else {})},
        "lyrics_source": source,
        "summary": {"phrases": len(out_ph), "words": sum(len(ph["words"]) for ph in out_ph), "syllables": n_syl,
                    "melisma_syllables": n_mel, "spoken_phrases": sum(1 for ph in out_ph if ph["spoken"]),
                    "pitch_tracker": pitch_tracker, "octaves": octaves, "talkies": talkies,
                    "note_model": note_model, "harmony_routing": harmony_routing,
                    "model_splits": sum(s.get("extra_boundaries", 0) for ph in phr if not ph.get("spoken")
                                        for w in ph["words"] for s in w["syllables"] if len(s.get("notes", [])) > 1),
                    "pitch_vote": trk.get("vote"),
                    "octave_fixes": n_oct, "median_pitch": med,
                    "gender_guess": None,             # filled below (rb3f.vocals.gender)
                    "singer_hints": sorted({ph["singer_hint"] for ph in out_ph if ph["singer_hint"]}),
                    "backing_promoted_spans": promoted,
                    "key": (config.load_json(p.analysis / "chords.json", default={}) or {}).get("key")
                    if (p.analysis / "chords.json").exists() else None,
                    "beatgrid": have_grid, "wall_s": round(time.time() - t_start, 1)},
        "method": {"f0": pitch.TRACKERS[pitch_tracker], "note_boundaries": note_model,
                   "align": "torchaudio WAV2VEC2_ASR_LARGE_LV60K_960H CTC",
                   "asr": None if asr_raw is None else f"faster-whisper 1.2.1 {asr_raw.get('model')} ({asr_raw.get('compute_type')})",
                   "syllables": "CMUdict 0.7b counts + pyphen 0.19 en_US", "backing": "basic-pitch 0.4.0 ONNX"},
    }
    res["summary"]["tail_trim"] = trim
    if asr_raw is not None and asr_raw.get("merge_stats"):
        # two recognisers: share of charted words they read differently, and where it is high
        from rb3f.vocals.asrmerge import flagged_windows

        aw = [w for ph in out_ph for w in ph["words"] if "agree" in w]
        res["summary"]["asr_agreement"] = {
            **asr_raw["merge_stats"], "charted_words_compared": len(aw),
            "charted_flagged": sum(1 for w in aw if not w["agree"]),
            "charted_flagged_share": round(sum(1 for w in aw if not w["agree"]) / max(1, len(aw)), 3),
            "doubtful_windows": flagged_windows(aw)}
        res["method"]["asr2"] = "Qwen3-ASR-1.7B fp16 on the full vocal stem (primary text; Whisper for collapsed refrains)"
    # lead singer gender: pitch + vocal-tract length, with a confidence; "unsure" in the overlap
    from rb3f.vocals import gender as G

    pa = [s_["pitch"] for ph in out_ph if ph.get("singer", "A") == "A" for w in ph["words"] for s_ in w["syllables"]
          if s_["pitch"] is not None]
    gg = G.guess(x, trk_of["A"], float(np.median(pa)) if pa else med)
    log(f"gender guess: {gg['gender']} (confidence {gg['confidence']}{', unsure' if gg['unsure'] else ''}; "
        f"median pitch {gg['cues']['median_pitch']}, tract {(gg['cues']['formants'] or {}).get('vtl_cm')} cm)")
    res["summary"]["gender_guess"] = None if gg["unsure"] else gg["gender"]
    res["summary"]["gender"] = gg
    # how much of the chart came from which word source, and what is still uncovered
    routes: dict = {}
    for ph in out_ph:
        for w in ph["words"]:
            r = routes.setdefault(w["route"], {"seconds": 0.0, "words": 0, "phrases": 0})
            r["words"] += 1
            for sy in w["syllables"]:
                for nn in (sy.get("notes") or [sy]):
                    r["seconds"] += float(nn["t1"]) - float(nn["t0"])
        if ph.get("route"):
            routes.setdefault(ph["route"], {"seconds": 0.0, "words": 0, "phrases": 0})["phrases"] += 1
    for r in routes.values():
        r["seconds"] = round(r["seconds"], 1)
    if dm is not None:
        n_ = len(trk["f0"])
        pad = lambda m_: np.concatenate([m_, np.zeros(max(0, n_ - len(m_)), bool)])[:n_]
        conf_d = COV.confident_mask(trk) | pad(dm["b_solo"])          # her solo lines are lead singing too
        bsil = trk_b["db"] < trk["ref_db"] + COV.SILENT_DB
        sil_d = COV.silent_frames(trk) & pad(bsil)                      # silence = both stems silent
        cov = COV.analyse(trk, out_ph, conf=conf_d, sil=sil_d)
    else:
        cov = COV.analyse(trk, out_ph)
    if trk_b is not None:
        # backing singing that is not just doubling the lead (harmony coverage: rb3f.vocals.coverage)
        mm = D.masks(trk, trk_b)
        n_ = mm["n"]
        d_ = np.abs(trk["midi"][:n_] - trk_b["midi"][:n_])
        dbl = np.nan_to_num(np.abs(((d_ + 6) % 12) - 6), nan=99.0) < 1.0
        own = mm["back_active"] & ~dbl
        cov["backing_runs"] = [[round(a_ * HOP, 2), round(b_ * HOP, 2)] for a_, b_ in COV.runs(own)
                               if (b_ - a_) * HOP >= 0.1]
        cov["backing_sung_s"] = round(float(own.sum() * HOP), 2)
    res["coverage"] = cov
    res["summary"]["routes"] = routes
    res["summary"]["coverage"] = {k: cov[k] for k in ("confident_sung_s", "uncovered_sung_s", "notes_over_silence_s",
                                                      "worst_note_over_silence_s")}
    res["summary"]["coverage"]["uncovered_passages"] = [p_ for p_ in cov["uncovered_passages"] if p_[2] >= 1.0]
    res["summary"]["pitch_fill"] = pf_stats
    if lyr_info:
        res["summary"]["lyrics_file"] = lyr_info
        res["summary"]["phrases_equal_line"] = lyr_info.get("phrases_equal_line")
    if asr_raw is not None and asr_raw.get("retry"):
        rt = asr_raw["retry"]
        acc = _accepted_retry(asr_raw, conf, language) if language_search else {"decisions": [], "uncovered_share": None}
        res["summary"]["language_search"] = {
            "first_pass_uncovered_share": acc["uncovered_share"],
            "clips": [{"clip": c, "detected": (i or {}).get("detected"), "chosen": (i or {}).get("chosen"),
                       "english_share": (i or {}).get("english_share"), "decision": d}
                      for c, i, d in zip(rt.get("clips", []), rt.get("clip_info", []),
                                         acc["decisions"] + [None] * len(rt.get("clips", [])))]}
    res["method"]["syllables"] = "CMUdict 0.7b counts + pyphen 0.19 en_US (other languages: vowel groups + pyphen <lang>)"
    log("routes (charted note seconds): " + ", ".join(f"{k} {v['seconds']} s / {v['phrases']} phrases"
                                                       for k, v in routes.items())
        + f"; confident sung {cov['confident_sung_s']} s, uncovered {cov['uncovered_sung_s']} s, "
          f"notes over silence {cov['notes_over_silence_s']} s")
    if ens is not None or harmony_lines:
        res["harmony_lines"] = [{"role": hl["role"], "stream": hl["stream"], "singer": hl.get("singer"),
                                 "phrases": _serialise([hl], {"syl": 0, "mel": 0})}
                                for hl in harmony_lines]
        if ens is not None:
            res["ensemble"] = ens
    if duet_info is not None:
        res["summary"]["duet"] = {k: v for k, v in duet_info.items()}
    if dm is not None:
        hl_spans = [sp for hl in res.get("harmony_lines", []) for sp in COV.note_spans_from_vocals(hl["phrases"])]
        lead_spans = [(q["t0"], q["t1"]) for q in out_ph]
        res["duet"] = {**duet_info, "asr_raw": asr_b,
                       "coverage": D.coverage_report(dm, lead_spans, COV.note_spans_from_vocals(out_ph), hl_spans)}
        res["summary"]["duet"]["coverage"] = res["duet"]["coverage"]
        log("duet coverage: " + ", ".join(f"{k} {v}" for k, v in res["duet"]["coverage"].items()))
    if asr_raw is not None:
        res["asr_raw"] = asr_raw            # raw transcript kept only here (reused by --reuse-asr)
    elif mode == "lyrics" and old.get("asr_raw"):
        res["asr_raw"] = old["asr_raw"]     # keep the recognition transcript: the lyrics QA match uses it
    s = res["summary"]
    if playtest:
        intro = config.slugify(song.get("title", "")) == "whereyouare"
        counts = trial.annotate(res, lines, trk_b, intro=intro, inferred=bool(lyr_assign), lead_track=trk)
        log(f"playtest: {counts}")
    log(f"{s['phrases']} phrases, {s['words']} words, {s['syllables']} syllables, {s['melisma_syllables']} melismas, "
        f"{s['spoken_phrases']} spoken phrases, {len(back)} backing notes, median pitch {med}, "
        f"{s['wall_s']} s")
    if out_path is not None:                 # explicit output (audits / scratch runs): nothing else is written
        config.save_json(out_path, res, indent=None)
    elif write:
        config.save_json(p.vocals_json, res, indent=None)
        song = config.load_json(p.song_json, default={}) if p.song_json.exists() else {}
        if song and update_song:
            song["lyrics_source"] = "file" if source == "file" else ("asr" if source == "asr" else song.get("lyrics_source"))
            config.save_song(slug, song)
            config.mark_stage(slug, "vocals", f"{s['phrases']} phrases, {s['syllables']} syllables, source {source}"
                              + ("" if have_grid else " (no beatgrid yet)"))
    return res
