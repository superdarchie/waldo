"""`rb3f vocals <slug>`: lead/backing vocal stems -> analysis/vocals.json (DESIGN §3).

Steps (all times are seconds of the padded audio):
 1. F0 + energy of the lead stem (FCPE) and voice timbre features (MFCC).
 2. Words: forced alignment of songs/<slug>/lyrics.txt if present, otherwise faster-whisper ASR
    on the lead stem; both refined / placed with wav2vec2 character CTC alignment under a
    stem-silence prior; words without voiced audio are dropped.
 3. Syllables (CMUdict counts + pyphen spelling breaks), boundaries from aligned characters
    refined to pitch changes / energy dips.
 4. Notes per syllable (stable pitch, melisma, octave fixes), spoken/talky decision.
 5. Phrases (breath-length DP), singer hints.
 6. Backing-vocal notes (basic-pitch on the backing stem).
"""
from __future__ import annotations

import time

import numpy as np

from rb3f import config
from rb3f.vocals import harmony, notes, phrases as PH, pitch, words as W
from rb3f.vocals import lyrics as L
from rb3f.vocals.common import HOP, SongPaths, cached_mono16, log, release_gpu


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


def _mfcc(x16: np.ndarray) -> np.ndarray | None:
    try:
        import librosa

        return librosa.feature.mfcc(y=x16, sr=16000, n_mfcc=13, hop_length=160, n_fft=512, center=True)
    except Exception:
        return None


def _r3(v):
    return None if v is None else round(float(v), 3)


def _syllables_and_notes(words: list[dict], trk: dict) -> None:
    W.extend_through_voicing(words, trk)
    W.place_syllables(words, trk)
    for w in words:
        for s in w["syllables"]:
            notes.analyse_syllable(s, trk)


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
            ow.append({"text": w["text"], "t0": _r3(w["t0"]), "t1": _r3(w["t1"]), "conf": _r3(w.get("conf")),
                       "syllables": sy})
        d = {"t0": _r3(ph["t0"]), "t1": _r3(ph["t1"]), "words": ow, "spoken": bool(ph.get("spoken")),
             "singer_hint": ph.get("singer_hint"), "median_pitch": _r3(ph.get("median_pitch")),
             "speech_features": ph.get("speech_features"), "singer_mix": ph.get("singer_mix")}
        for k in ("voice_role", "follow_stream", "overlap_share", "blanked_s", "words_moved", "words_dropped"):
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


def _ensemble(p: SongPaths, phr: list[dict], trk: dict, dur: float, promoted: list) -> tuple[dict, list, list]:
    """Solo-line selection for songs with several lead voices (see rb3f/vocals/voices.py)."""
    from rb3f.vocals import voices as V

    trks = V.stream_tracks(V.split_voices(p), len(trk["f0"]))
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
            notes.decide_spoken([q], adj)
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


def analyse(slug: str, lyrics_lines: list[dict] | None = None, reuse_asr: bool = True,
            write: bool = True, language: str | None = None, harmonies: bool = True,
            asr_model: str = "large-v3", ensemble: bool | None = None, update_song: bool = True) -> dict:
    """Run the vocal analysis. `lyrics_lines` (in-memory, same shape as lyrics.read_lyrics_txt)
    overrides lyrics.txt / ASR - used by the evaluation's alignment test; nothing is written then
    unless write=True."""
    t_start = time.time()
    p = SongPaths(slug)
    lead_name = "vocals_lead" if p.stem("vocals_lead").exists() else "vocals"
    if not p.stem(lead_name).exists():
        raise SystemExit(f"missing {p.stem(lead_name)} - run `rb3f separate {slug}` / `rb3f beats {slug}` first")
    song = config.load_json(p.song_json, default={}) if p.song_json.exists() else {}
    language = language or song.get("language") or "en"
    x, promoted = lead_signal(p, lead_name)
    dur = len(x) / 16000.0
    beat_times, have_grid = _beat_times(p, dur)

    # 1. pitch
    trk = pitch.track(x)
    trk["midi_s"] = pitch.smooth_midi(trk["midi"], 5)
    mf = _mfcc(x)

    # 2. words
    old = config.load_json(p.vocals_json, default={}) if p.vocals_json.exists() else {}
    asr_raw = None
    if lyrics_lines is not None:
        source, mode = "eval-text", "lyrics"
        words = W.words_from_lyrics(lyrics_lines)
    elif p.lyrics_txt.exists():
        source, mode = "file", "lyrics"
        words = W.words_from_lyrics(L.read_lyrics_txt(p.lyrics_txt))
        log(f"lyrics.txt: {len(words)} words")
    else:
        source, mode = "asr", "asr"
        if (reuse_asr and old.get("asr_raw") and old["asr_raw"].get("model") == asr_model
                and old["asr_raw"].get("promoted") == promoted):
            asr_raw = old["asr_raw"]
            log("reusing the ASR transcript stored in vocals.json (--fresh-asr to redo)")
        else:
            from rb3f.vocals import asr

            asr_raw = asr.transcribe(p, x, language=language, model=asr_model)
            asr_raw["promoted"] = promoted
        words = W.words_from_asr(asr_raw)
        log(f"ASR words after segment filtering: {len(words)}")
        words = W.rebuild_refrains(words, trk)

    from rb3f.vocals.align import CTCAligner, silent_mask

    aligner = CTCAligner()
    logp = aligner.emissions(x)
    sil = silent_mask(trk["db"], trk["ref_db"], len(logp))
    W.refine_with_ctc(words, aligner, logp, sil, mode)
    aligner.close()
    del aligner
    release_gpu()

    words = W.voice_check(words, trk)
    W.fix_order(words)
    for w in words:
        w["ctc_t0"], w["ctc_t1"] = w["t0"], w["t1"]
    _syllables_and_notes(words, trk)

    # 5. phrases (needed before the spoken decision, which is phrase-level)
    feats = PH.word_features(words, mf, trk["midi"])
    bpb = 4
    if have_grid:
        ts = (config.load_json(p.beatgrid).get("time_signatures") or [{"num": 4, "den": 4}])[0]
        bpb = int(ts["num"]) if int(ts["den"]) <= 4 else max(2, int(ts["num"]) // 3)
    groups = PH.group(words, beat_times, feats, beats_per_bar=bpb)
    phr = []
    for g in groups:
        ws = [words[i] for i in g]
        phr.append({"t0": ws[0]["t0"], "t1": ws[-1]["t1"], "words": ws, "_g": g})
    notes.decide_spoken(phr, trk)
    n_oct = notes.fix_octaves(phr)
    pfeats, wfeats = [], []
    for ph in phr:
        g = ph.pop("_g")
        ps = [s["pitch"] for w in ph["words"] for s in w["syllables"] if s.get("pitch") is not None]
        ph["median_pitch"] = float(np.median(ps)) if ps else None
        fs = [feats[i] for i in g if feats[i] is not None]
        wfeats.append([feats[i] for i in g])
        pfeats.append(np.mean(fs, axis=0) if fs else None)
    voices = PH.singer_hints(phr, pfeats, wfeats)
    log(f"voices: {voices.get('k')} clusters (silhouette {voices.get('silhouette')})")

    # 5b. ensemble numbers: one coherent solo line, other simultaneous voices to harmony
    ens = None
    harmony_lines: list[dict] = []
    extra_back: list[dict] = []
    if ensemble is True or (ensemble is None and song.get("ensemble")):
        ens, harmony_lines, extra_back = _ensemble(p, phr, trk, dur, promoted)

    # 5c. no tube without a voice
    trim = notes.trim_to_voicing(phr, trk) if ens is None else ens.pop("_trim")
    log("tail trim: " + ", ".join(f"{k} {v}" for k, v in trim.items()))

    # 6. backing
    back = []
    if harmonies and p.stem("vocals_backing").exists():
        xb = cached_mono16(p, "vocals_backing")
        back = harmony.backing_notes(p.stem("vocals_backing"), xb, trk["db"], trk["ref_db"])
    back = sorted(back + extra_back, key=lambda b: (b["t"], b["pitch"]))

    # ---------------------------------------------------------------- assemble vocals.json
    cnt = {"syl": 0, "mel": 0}
    out_ph = _serialise(phr, cnt)
    n_syl, n_mel = cnt["syl"], cnt["mel"]

    pitched = [s["pitch"] for ph in out_ph for w in ph["words"] for s in w["syllables"] if s["pitch"] is not None]
    med = float(np.median(pitched)) if pitched else None
    res = {
        "lead": {"phrases": out_ph, "stem": f"stems/{lead_name}.wav"},
        "backing": {"notes": back, "stem": "stems/vocals_backing.wav" if back else None},
        "lyrics_source": source,
        "summary": {"phrases": len(out_ph), "words": sum(len(ph["words"]) for ph in out_ph), "syllables": n_syl,
                    "melisma_syllables": n_mel, "spoken_phrases": sum(1 for ph in out_ph if ph["spoken"]),
                    "octave_fixes": n_oct, "median_pitch": med,
                    "gender_guess": None if med is None else ("male" if med < 61.5 else "female"),
                    "singer_hints": sorted({ph["singer_hint"] for ph in out_ph if ph["singer_hint"]}),
                    "backing_promoted_spans": promoted,
                    "key": (config.load_json(p.analysis / "chords.json", default={}) or {}).get("key")
                    if (p.analysis / "chords.json").exists() else None,
                    "beatgrid": have_grid, "wall_s": round(time.time() - t_start, 1)},
        "method": {"f0": "torchfcpe 0.0.4 (bundled FCPE weights)", "align": "torchaudio WAV2VEC2_ASR_LARGE_LV60K_960H CTC",
                   "asr": None if asr_raw is None else f"faster-whisper 1.2.1 {asr_raw.get('model')} ({asr_raw.get('compute_type')})",
                   "syllables": "CMUdict 0.7b counts + pyphen 0.19 en_US", "backing": "basic-pitch 0.4.0 ONNX"},
    }
    res["summary"]["tail_trim"] = trim
    if ens is not None:
        res["harmony_lines"] = [{"role": hl["role"], "stream": hl["stream"], "phrases": _serialise([hl], {"syl": 0, "mel": 0})}
                                for hl in harmony_lines]
        res["ensemble"] = ens
    if asr_raw is not None:
        res["asr_raw"] = asr_raw            # raw transcript kept only here (reused by --reuse-asr)
    s = res["summary"]
    log(f"{s['phrases']} phrases, {s['words']} words, {s['syllables']} syllables, {s['melisma_syllables']} melismas, "
        f"{s['spoken_phrases']} spoken phrases, {len(back)} backing notes, median pitch {med}, "
        f"{s['wall_s']} s")
    if write:
        config.save_json(p.vocals_json, res, indent=None)
        song = config.load_json(p.song_json, default={}) if p.song_json.exists() else {}
        if song and update_song:
            song["lyrics_source"] = "file" if source == "file" else ("asr" if source == "asr" else song.get("lyrics_source"))
            config.save_song(slug, song)
            config.mark_stage(slug, "vocals", f"{s['phrases']} phrases, {s['syllables']} syllables, source {source}"
                              + ("" if have_grid else " (no beatgrid yet)"))
    return res
