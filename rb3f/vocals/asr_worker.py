"""faster-whisper worker, run with the isolated ASR env (R:\\envs\\asr) by rb3f.vocals.asr.

Usage: python asr_worker.py <request.json>
The request names the audio file and decoding options. The transcript (lyric text) is
written as one JSON document to **stdout only** (the parent captures it in memory and
stores it only in the song's analysis/vocals.json); progress and diagnostics go to stderr
and never contain transcript text.

This file must not import rb3f (it runs in a different interpreter).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time


def _add_cuda_dlls(dirs):
    for d in dirs:
        if d and os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


# Whisper languages written in the Latin alphabet (Rock Band lyrics are Latin-1; a transcript in
# another script would be dropped anyway)
LATIN = set("af az br bs ca cs cy da de en es et eu fi fo fr gl ha haw hr ht hu id is it jw la lb ln lt lv mg "
            "mi ms mt nl nn no oc pl pt ro sk sl sn so sq sv sw tk tl tr uz vi yo".split())


def _seg_ok(s) -> bool:
    """Same segment filter as rb3f.vocals.words.words_from_asr."""
    lp = s.avg_logprob
    return not ((s.compression_ratio > 2.4 and lp < -0.5) or (s.no_speech_prob > 0.6 and lp < -1.0) or lp < -1.4)


def _reseed(seed: int) -> None:
    """Temperature-fallback decoding samples: the sampler is re-seeded before every clip so a
    clip's transcript depends only on its audio and options, not on what was decoded before it
    (one global seed still let a re-run differ once a clip upstream changed)."""
    try:
        import ctranslate2

        ctranslate2.set_random_seed(int(seed))
    except Exception:
        pass


def _decode(model, a, c0, o):
    _reseed(o.pop("_seed", 1234))
    segs, info = model.transcribe(a, **o)
    out, score, nw, lps = [], 0.0, 0, []
    for s in segs:
        words = [{"w": w.word, "t0": round(w.start + c0, 3), "t1": round(w.end + c0, 3),
                  "p": round(float(w.probability), 3)} for w in (s.words or [])]
        out.append({"t0": round(s.start + c0, 3), "t1": round(s.end + c0, 3),
                    "avg_logprob": round(float(s.avg_logprob), 3), "no_speech_prob": round(float(s.no_speech_prob), 3),
                    "compression_ratio": round(float(s.compression_ratio), 3), "temperature": s.temperature,
                    "words": words, "lang": info.language})
        if _seg_ok(s):
            good = [w["p"] for w in words if w["p"] >= 0.3 and any(ch.isalpha() for ch in w["w"])]
            score += sum(good)
            nw += len(good)
            lps.append(float(s.avg_logprob))
    mlp = sum(lps) / len(lps) if lps else None
    # quality: confidence-weighted word count, discounted by the decoder's mean log-probability
    q = score * math.exp(mlp) if mlp is not None else 0.0
    return out, info, {"score": round(score, 2), "words": nw, "mean_lp": None if mlp is None else round(mlp, 3),
                       "quality": round(q, 2)}


def language_search(model, audio, clips, opts, search) -> tuple[list, list]:
    """Per clip: Whisper's language detection, then decode with up to `max_candidates` Latin-script
    languages from the detected top list (the excluded language - the one the first pass already
    tried - is skipped). The candidate whose transcript has the highest confidence-weighted count
    of words is kept. Returns (segments, clip_info)."""
    out, info_all = [], []
    excl = search.get("exclude")
    for ci, (c0, c1) in enumerate(clips):
        a = audio[int(c0 * 16000): int(c1 * 16000)]
        if len(a) < 1600:
            info_all.append(None)
            continue
        lang, lp, probs = model.detect_language(a)
        probs = sorted(probs, key=lambda x: -x[1])
        cands = [k for k, v in probs[:search.get("top", 6)] if k in LATIN and k != excl
                 and v >= search.get("min_prob", 0.01)][:search.get("max_candidates", 3)]
        pref = search.get("prefer")
        if pref:
            cands = [pref] + [k for k in cands if k != pref]
        tried, best, pref_res = [], None, None
        for k in cands:
            segs, _inf, st = _decode(model, a, c0, dict(opts, language=k, _seed=1234 + ci))
            tried.append({"lang": k, **st})
            if k == pref:
                pref_res = (k, segs, st)
            if st["words"] >= search.get("min_words", 3) and (best is None or st["quality"] > best[2]["quality"]):
                best = (k, segs, st)
        # the song's own language wins near-ties (a forced decode in a wrong language readily
        # *translates* intelligible singing); another language must explain the audio clearly better
        if (pref_res and best and pref_res[2]["words"] >= search.get("min_words", 3)
                and pref_res[2]["quality"] >= search.get("prefer_ratio", 0.9) * best[2]["quality"]):
            best = pref_res
        info_all.append({"detected": lang, "detected_p": round(float(lp), 3),
                         "top": [[k, round(float(v), 3)] for k, v in probs[:6]], "tried": tried,
                         "chosen": best[0] if best else None})
        if best:
            for s in best[1]:
                s["clip"] = ci
                s["pass"] = 2
            out.extend(best[1])
        print(f"[asr] language search clip {ci + 1}/{len(clips)} {c0:.1f}-{c1:.1f} s: detected {lang}, tried "
              f"{[t['lang'] for t in tried]}, chosen {best[0] if best else None}", file=sys.stderr, flush=True)
    return out, info_all


def main() -> int:
    req = json.load(open(sys.argv[1], encoding="utf-8"))
    if req.get("prompt_stdin"):              # vocabulary prompt (lyric words) comes over the pipe, never a file
        req["initial_prompt"] = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}").get("initial_prompt")
    _add_cuda_dlls(req.get("dll_dirs", []))
    if req.get("hf_home"):
        os.environ.setdefault("HF_HOME", req["hf_home"])
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import numpy as np
    from faster_whisper import WhisperModel

    seed = int(req.get("seed", 1234))
    _reseed(seed)

    t0 = time.time()
    audio = np.load(req["audio_npy"]).astype(np.float32)        # 16 kHz mono
    model = WhisperModel(req.get("model", "large-v3"), device=req.get("device", "cuda"),
                         compute_type=req.get("compute_type", "int8_float16"),
                         download_root=req.get("download_root"))
    print(f"[asr] model loaded in {time.time() - t0:.1f} s", file=sys.stderr, flush=True)
    out_clips = []
    clips = req.get("clips") or [[0.0, len(audio) / 16000.0]]
    opts = dict(language=req.get("language") or None, task="transcribe", beam_size=int(req.get("beam_size", 5)),
                word_timestamps=True, condition_on_previous_text=False,
                temperature=req.get("temperature", [0.0, 0.2, 0.4, 0.6]),
                compression_ratio_threshold=req.get("compression_ratio_threshold", 2.2),
                log_prob_threshold=req.get("log_prob_threshold", -1.0),
                no_speech_threshold=req.get("no_speech_threshold", 0.6),
                vad_filter=bool(req.get("vad_filter", False)),
                initial_prompt=req.get("initial_prompt") or None,
                suppress_blank=True)
    if req.get("vad_filter"):
        opts["vad_parameters"] = req.get("vad_parameters") or {}
    if req.get("hallucination_silence_threshold"):
        opts["hallucination_silence_threshold"] = float(req["hallucination_silence_threshold"])
    if req.get("language_search"):
        segs, info = language_search(model, audio, clips, opts, req["language_search"])
        res = {"segments": segs, "clip_info": info, "model": req.get("model", "large-v3"),
               "compute_type": req.get("compute_type"), "wall_s": round(time.time() - t0, 1)}
        sys.stdout.buffer.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
        sys.stdout.flush()
        del model
        return 0
    n_words = 0
    # optional per-clip language (None = Whisper's own detection on that clip)
    clip_langs = req.get("clip_languages") or [opts["language"]] * len(clips)
    clip_info = []
    for ci, (c0, c1) in enumerate(clips):
        a = audio[int(c0 * 16000): int(c1 * 16000)]
        if len(a) < 1600:
            clip_info.append(None)
            continue
        o = dict(opts, language=clip_langs[ci] if ci < len(clip_langs) else opts["language"])
        _reseed(seed + ci)
        segs, info = model.transcribe(a, **o)
        top = sorted((info.all_language_probs or []), key=lambda x: -x[1])[:5] if o["language"] is None else []
        lang = info.language
        for s in segs:
            words = [{"w": w.word, "t0": round(w.start + c0, 3), "t1": round(w.end + c0, 3),
                      "p": round(float(w.probability), 3)} for w in (s.words or [])]
            n_words += len(words)
            out_clips.append({"t0": round(s.start + c0, 3), "t1": round(s.end + c0, 3),
                              "avg_logprob": round(float(s.avg_logprob), 3),
                              "no_speech_prob": round(float(s.no_speech_prob), 3),
                              "compression_ratio": round(float(s.compression_ratio), 3),
                              "temperature": s.temperature, "words": words, "lang": lang, "clip": ci})
        clip_info.append({"lang": lang, "lang_p": round(float(info.language_probability or 0), 3),
                          "forced": o["language"] is not None,
                          "top": [[k, round(float(v), 3)] for k, v in top]})
        print(f"[asr] clip {ci + 1}/{len(clips)} {c0:.1f}-{c1:.1f} s done ({lang}), {n_words} words so far",
              file=sys.stderr, flush=True)
    res = {"segments": out_clips, "model": req.get("model", "large-v3"), "clip_info": clip_info,
           "compute_type": req.get("compute_type"), "wall_s": round(time.time() - t0, 1), "seed": seed}
    # bytes, UTF-8: `-I` ignores PYTHONIOENCODING, and the console code page cannot encode most
    # non-English letters (a transcript with e.g. a macron vowel used to crash the worker here)
    sys.stdout.buffer.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
    sys.stdout.flush()
    del model
    return 0


if __name__ == "__main__":
    sys.exit(main())
