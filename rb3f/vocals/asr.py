"""Speech recognition on the lead-vocal stem: faster-whisper (large-v3) in the isolated env
R:\\envs\\asr, called as a subprocess. The transcript travels over the subprocess's stdout
pipe straight into memory; it is never printed or written outside the song's vocals.json.

Sung-vocal tuning:
* decode only inside vocal-activity clips taken from the lead stem's energy (no decoding
  of instrumental passages, which is where Whisper hallucinates);
* condition_on_previous_text=False (no runaway repetition), temperature fallback,
  compression-ratio / log-prob / no-speech thresholds, hallucination_silence_threshold;
* every word is later cross-checked against voiced audio (rb3f.vocals.words).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from rb3f.vocals.common import (ASR_PY, HOP, MODELS, SR16, TORCH_LIB, SongPaths, frame_db, log, wait_for_gpu)

WORKER = Path(__file__).with_name("asr_worker.py")
DEFAULT_MODEL = "large-v3"


def activity_clips(x16: np.ndarray, rel_db: float = -32.0, merge_gap: float = 2.5, pad: float = 0.6,
                   min_len: float = 0.25, max_len: float = 28.0) -> list[list[float]]:
    db = frame_db(x16)
    act = db[db > -70]
    ref = float(np.percentile(act, 95)) if len(act) else -20.0
    m = db > ref + rel_db
    spans = []
    on = None
    for i, v in enumerate(m):
        if v and on is None:
            on = i
        elif not v and on is not None:
            spans.append([on * HOP, i * HOP])
            on = None
    if on is not None:
        spans.append([on * HOP, len(m) * HOP])
    spans = [s for s in spans if s[1] - s[0] >= 0.05]
    merged: list[list[float]] = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    dur = len(x16) / SR16
    out = []
    for a, b in merged:
        if b - a < min_len:
            continue
        a, b = max(0.0, a - pad), min(dur, b + pad)
        # split very long clips at their quietest point so each fits one Whisper window
        while b - a > max_len:
            lo, hi = int((a + max_len * 0.6) / HOP), int((a + max_len) / HOP)
            cut = (lo + int(np.argmin(db[lo:hi]))) * HOP if hi > lo else a + max_len
            out.append([round(a, 2), round(cut, 2)])
            a = cut
        out.append([round(a, 2), round(b, 2)])
    return out


def transcribe(p: SongPaths, x16: np.ndarray, language: str | None = "en", model: str = DEFAULT_MODEL,
               compute_type: str = "int8_float16", clips=None, clip_languages: list | None = None,
               language_search: dict | None = None, initial_prompt: str | None = None) -> dict:
    """`language` None = Whisper's language detection per clip; `clip_languages` overrides it per
    clip. Each returned segment carries the clip index and the language it was decoded in."""
    if not ASR_PY.exists():
        raise RuntimeError(f"ASR env missing: {ASR_PY} (see docs/VOCALS_NOTES.md for the install command)")
    p.work.mkdir(parents=True, exist_ok=True)
    npy = p.work / "lead_16k_asr.npy"
    np.save(npy, x16.astype(np.float32))
    clips = clips if clips is not None else activity_clips(x16)
    device = "cuda" if wait_for_gpu(3000 if "int8" in compute_type else 4500, timeout_s=1800) else "cpu"
    if device == "cpu":
        compute_type = "int8"
        log("ASR falls back to CPU (GPU memory short)")
    local = MODELS / "whisper" / model           # pre-downloaded snapshot (HF cache paths resolve the
    model_ref = str(local) if (local / "model.bin").exists() else model   # subst drive and hit MAX_PATH)
    req = {"audio_npy": str(npy), "model": model_ref, "device": device, "compute_type": compute_type,
           "download_root": str(MODELS / "whisper"), "hf_home": str(MODELS / "hf"),
           "dll_dirs": [str(TORCH_LIB)], "language": language, "clips": clips, "beam_size": 5,
           "temperature": [0.0, 0.2, 0.4, 0.6], "compression_ratio_threshold": 2.2,
           "log_prob_threshold": -1.0, "no_speech_threshold": 0.6,
           "hallucination_silence_threshold": 2.0, "vad_filter": False,
           "clip_languages": clip_languages, "language_search": language_search,
           "prompt_stdin": bool(initial_prompt)}
    rq = p.work / "asr_request.json"
    rq.write_text(json.dumps(req), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    log(f"ASR: faster-whisper {model} ({compute_type}, {device}) on {len(clips)} vocal clips "
        f"covering {sum(b - a for a, b in clips):.0f} s")
    r = subprocess.run([str(ASR_PY), "-I", str(WORKER), str(rq)], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, env=env,
                       input=json.dumps({"initial_prompt": initial_prompt}, ensure_ascii=False).encode("utf-8")
                       if initial_prompt else None)
    for line in r.stderr.decode("utf-8", "replace").splitlines():
        if line.startswith("[asr]"):
            log(line[6:])
    if r.returncode != 0:
        tail = [l for l in r.stderr.decode("utf-8", "replace").splitlines() if "Error" in l or "error" in l][-5:]
        raise RuntimeError("ASR worker failed: " + " | ".join(tail))
    res = json.loads(r.stdout.decode("utf-8"))
    res["clips"] = clips
    res["device"] = device
    res["model"] = model
    try:
        npy.unlink()
    except OSError:
        pass
    nw = sum(len(s["words"]) for s in res["segments"])
    log(f"ASR: {len(res['segments'])} segments, {nw} words in {res.get('wall_s')} s")
    return res


# ----------------------------------------------------------------------------- second recogniser
WORKER2 = Path(__file__).with_name("asr2_worker.py")
QWEN_MODEL = "qwen3-asr-1.7b"


def asr2_paths():
    from rb3f.vocals.common import ENVS

    return ENVS / "asr2" / "Scripts" / "python.exe", MODELS / QWEN_MODEL


def transcribe_qwen(p: SongPaths, x16: np.ndarray, clips: list, language: str | None = "en") -> dict | None:
    """Qwen3-ASR-1.7B (docs/ASR2_NOTES.md) on `x16` (the FULL vocal stem) over Whisper's clips.
    Returns the worker's result (one segment per clip, estimated word times, `repetition_fixed`)
    or None - with a log line - when the env / model is missing or the worker fails: the pipeline
    then runs on Whisper alone. Runs after Whisper has exited (never both on the GPU)."""
    py, model = asr2_paths()
    if not py.exists() or not (model / "config.json").exists():
        log(f"second recogniser not available ({'env ' + str(py) if not py.exists() else 'model ' + str(model)} "
            "missing): words from Whisper alone")
        return None
    if not clips:
        return None
    p.work.mkdir(parents=True, exist_ok=True)
    npy = p.work / "vocals_16k_asr2.npy"
    np.save(npy, x16.astype(np.float32))
    device = "cuda" if wait_for_gpu(5800, timeout_s=1800) else "cpu"
    req = {"audio_npy": str(npy), "model": str(model), "device": device, "language": language,
           "clips": clips, "batch_size": 1, "max_new_tokens": 256, "cpu_fallback": True}
    rq = p.work / "asr2_request.json"
    rq.write_text(json.dumps(req), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    log(f"ASR2: Qwen3-ASR ({device}) on the full vocal stem, {len(clips)} clips")
    try:
        r = subprocess.run([str(py), "-I", str(WORKER2), str(rq)], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, env=env, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"ASR2 worker could not run ({type(e).__name__}): words from Whisper alone")
        return None
    finally:
        try:
            npy.unlink()
        except OSError:
            pass
    for line in r.stderr.decode("utf-8", "replace").splitlines():
        if line.startswith("[asr2]") and ("loaded" in line or "done" in line or "OOM" in line or "fallback" in line):
            log(line[7:])
    if r.returncode != 0:
        tail = [l for l in r.stderr.decode("utf-8", "replace").splitlines() if "Error" in l or "error" in l][-3:]
        log("ASR2 worker failed (" + " | ".join(tail)[:300] + "): words from Whisper alone")
        return None
    try:
        res = json.loads(r.stdout.decode("utf-8"))
    except ValueError:
        log("ASR2 worker returned no readable result: words from Whisper alone")
        return None
    res["clips"] = clips
    res["model"] = QWEN_MODEL
    res["input"] = "vocals"
    nw = sum(len(s.get("words") or []) for s in res.get("segments", []))
    log(f"ASR2: {len(res.get('segments', []))} clips, {nw} words, "
        f"{sum(1 for s in res.get('segments', []) if s.get('repetition_fixed'))} repetition collapses")
    return res
