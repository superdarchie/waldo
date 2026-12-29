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


def main() -> int:
    req = json.load(open(sys.argv[1], encoding="utf-8"))
    _add_cuda_dlls(req.get("dll_dirs", []))
    if req.get("hf_home"):
        os.environ.setdefault("HF_HOME", req["hf_home"])
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import numpy as np
    from faster_whisper import WhisperModel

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
    n_words = 0
    for ci, (c0, c1) in enumerate(clips):
        a = audio[int(c0 * 16000): int(c1 * 16000)]
        if len(a) < 1600:
            continue
        segs, info = model.transcribe(a, **opts)
        for s in segs:
            words = [{"w": w.word, "t0": round(w.start + c0, 3), "t1": round(w.end + c0, 3),
                      "p": round(float(w.probability), 3)} for w in (s.words or [])]
            n_words += len(words)
            out_clips.append({"t0": round(s.start + c0, 3), "t1": round(s.end + c0, 3),
                              "avg_logprob": round(float(s.avg_logprob), 3),
                              "no_speech_prob": round(float(s.no_speech_prob), 3),
                              "compression_ratio": round(float(s.compression_ratio), 3),
                              "temperature": s.temperature, "words": words})
        print(f"[asr] clip {ci + 1}/{len(clips)} {c0:.1f}-{c1:.1f} s done, {n_words} words so far",
              file=sys.stderr, flush=True)
    res = {"segments": out_clips, "model": req.get("model", "large-v3"),
           "compute_type": req.get("compute_type"), "wall_s": round(time.time() - t0, 1)}
    sys.stdout.write(json.dumps(res, ensure_ascii=False))
    sys.stdout.flush()
    del model
    return 0


if __name__ == "__main__":
    sys.exit(main())
