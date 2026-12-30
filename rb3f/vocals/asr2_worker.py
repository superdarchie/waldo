"""Qwen3-ASR worker (second recogniser), run with the isolated env R:\\envs\\asr2.

Usage: python -I asr2_worker.py <request.json>

Same contract as asr_worker.py: the request names a 16 kHz mono float32 .npy and the decoding
options; the transcript (lyric text) is written as ONE JSON document to **stdout only** (UTF-8
bytes); progress and diagnostics go to stderr and never contain transcript text. An optional
context / vocabulary string (Qwen's equivalent of Whisper's initial_prompt) comes over stdin when
`prompt_stdin` is true, never through a file.

Request keys (all optional except audio_npy):
  audio_npy      path to the 16 kHz mono float32 array
  model          local model directory (default R:\\models\\qwen3-asr-1.7b)
  device         "cuda" | "cpu"                       (default cuda if available)
  dtype          "float16" | "bfloat16" | "float32"   (default float16 on cuda, float32 on cpu;
                 the RTX 2070 (Turing) has no native bf16)
  language       ISO code ("en") or Qwen name ("English"); None = the model's own detection
  clips          [[t0, t1], ...] seconds; default the whole file (each clip <= ~30 s is best)
  clip_languages per-clip override of `language`
  batch_size     clips per generate call (default 1: smallest memory)
  max_new_tokens default 256 per clip
  oom_retries    default 4; oom_pause_s default 30 (shared GPU: wait, retry, then fail)
  cpu_fallback   default true: after the retries, finish on CPU in float32
  prompt_stdin   read {"initial_prompt": "..."} from stdin and use it as Qwen's context
  loader         "plain" (default: plain file reads, no memory map - see _load_plain) | "hf"
                 (transformers' own from_pretrained)

Result (mirrors asr_worker.py so rb3f.vocals.words.words_from_asr can read it):
  {"segments": [{"t0", "t1", "clip", "lang", "avg_logprob", "no_speech_prob": null,
                 "compression_ratio": null, "temperature": 0.0, "repetition_fixed": bool,
                 "words": [{"w", "t0", "t1", "p", "t_est": true}]}],
   "clip_info": [{"lang", "forced", "tokens", "s"} | null], "model", "dtype", "device",
   "wall_s", "audio_s", "peak_mem_mib", "peak_reserved_mib", "timestamps": "estimated"}
  * one segment per clip (Qwen returns one text per input);
  * word "p" = mean token probability of the word's tokens (as faster-whisper does);
  * word times are NOT recognised times: Qwen3-ASR has no timestamps without its separate
    ForcedAligner model. t0/t1 are spread over the clip's voiced frames in proportion to the
    word's length (flag t_est) - re-align them with the CTC aligner before use.

This file must not import rb3f (it runs in a different interpreter).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time

DEFAULT_MODEL = r"R:\models\qwen3-asr-1.7b"
ISO = {"en": "English", "zh": "Chinese", "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
       "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
       "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
       "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
       "tl": "Filipino", "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian",
       "mk": "Macedonian"}
TO_ISO = {v: k for k, v in ISO.items() if k != "fil"}
TAG = "<asr_text>"


def log(msg: str) -> None:
    print(f"[asr2] {msg}", file=sys.stderr, flush=True)


def _lang_name(code):
    if code is None or str(code).strip() == "":
        return None
    c = str(code).strip()
    return ISO.get(c.lower(), c[:1].upper() + c[1:].lower())


def _active_spans(a, sr=16000, hop=0.01, rel_db=-32.0):
    """Voiced-ish frames of a clip (energy > p95 - 32 dB), for spreading estimated word times."""
    import numpy as np

    h = int(sr * hop)
    n = max(1, len(a) // h)
    e = np.array([float(np.mean(a[i * h:(i + 1) * h] ** 2)) + 1e-12 for i in range(n)])
    db = 10 * np.log10(e)
    ref = float(np.percentile(db, 95))
    return db > ref + rel_db, hop


def _spread_times(words, a, c0):
    """Estimated word times: words laid end to end over the active frames, by character count."""
    import numpy as np

    if not words:
        return
    m, hop = _active_spans(a)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        idx = np.arange(len(m))
    weights = [max(1, sum(ch.isalnum() for ch in w["w"])) for w in words]
    tot = float(sum(weights))
    acc = 0.0
    for w, k in zip(words, weights):
        i0 = idx[min(len(idx) - 1, int(acc / tot * len(idx)))]
        acc += k
        i1 = idx[min(len(idx) - 1, max(0, int(acc / tot * len(idx)) - 1))]
        w["t0"] = round(c0 + i0 * hop, 3)
        w["t1"] = round(c0 + (i1 + 1) * hop, 3)
        w["t_est"] = True


def _words_from_tokens(tok, ids, lps, forced: bool):
    """Split the generated tokens into whitespace words with a mean token probability each.
    Returns (language or None, words, text_has_repetition_fix)."""
    texts, prev = [], ""
    owner = []                         # owner[char index] = token index
    for k in range(len(ids)):
        cur = tok.decode(ids[:k + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not cur.startswith(prev):   # incomplete UTF-8 earlier: recompute ownership from scratch
            owner = [k] * len(cur)
        else:
            owner.extend([k] * (len(cur) - len(prev)))
        prev = cur
    text = prev
    start, lang = 0, None
    if not forced:
        j = text.find(TAG)
        if j >= 0:
            meta = text[:j]
            for line in meta.splitlines():
                line = line.strip()
                if line.lower().startswith("language "):
                    v = line[9:].strip()
                    lang = None if v.lower() == "none" else (v[:1].upper() + v[1:].lower())
                    break
            start = j + len(TAG)
    words, cur, cur_tok = [], "", set()
    for i in range(start, len(text)):
        ch = text[i]
        if ch.isspace():
            if cur:
                words.append((cur, cur_tok))
            cur, cur_tok = "", set()
        else:
            cur += ch
            cur_tok.add(owner[i] if i < len(owner) else len(ids) - 1)
    if cur:
        words.append((cur, cur_tok))
    out = []
    for w, ts in words:
        ps = [math.exp(lps[t]) for t in sorted(ts) if t < len(lps)]
        out.append({"w": " " + w, "p": round(sum(ps) / len(ps), 3) if ps else 0.0})
    # the official post-processing collapses runaway repetition; apply the same check
    rep = False
    try:
        from qwen_asr.inference.utils import detect_and_fix_repetitions

        body = text[start:].strip()
        fixed = detect_and_fix_repetitions(body)
        if fixed != body:
            rep = True
            n_keep = len(fixed.split())
            out = out[:n_keep]
    except Exception:
        pass
    return lang, out, rep


_ST_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I64": "int64",
              "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def _load_plain(model_dir, device, dtype, max_new_tokens):
    """Build the model on the meta device and fill it tensor by tensor with ordinary file reads.
    transformers' loader memory-maps the 4.2 GB shard; on this machine (Windows, RAM nearly
    exhausted by other jobs) reading the mapping intermittently died with an access violation.
    Plain reads also keep peak host RAM at about one tensor (<= 0.6 GB)."""
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
    from transformers import AutoConfig, AutoModel, GenerationConfig

    cfg = AutoConfig.from_pretrained(model_dir)
    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(cfg, dtype=dtype)
    names = set(model.state_dict().keys())
    dev = "cuda:0" if device == "cuda" else "cpu"
    shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    seen = set()
    for sh in shards:
        with open(os.path.join(model_dir, sh), "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            header = json.loads(fh.read(n))
            base = 8 + n
            for key, meta in sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                                    key=lambda kv: kv[1]["data_offsets"][0]):
                a, b = meta["data_offsets"]
                fh.seek(base + a)
                buf = bytearray(fh.read(b - a))
                t = torch.frombuffer(buf, dtype=getattr(torch, _ST_DTYPES[meta["dtype"]])).reshape(meta["shape"])
                if key in names:
                    set_module_tensor_to_device(model, key, dev, value=t, dtype=dtype if t.is_floating_point() else None)
                    seen.add(key)
                del t, buf
    missing = names - seen
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing from the checkpoint")
    model.to(dev)                                 # buffers (rotary / positional tables)
    model.eval()
    try:
        model.generation_config = GenerationConfig.from_pretrained(model_dir)
    except Exception:
        pass
    proc = Qwen3ASRProcessor.from_pretrained(model_dir, fix_mistral_regex=True)
    return Qwen3ASRModel(backend="transformers", model=model, processor=proc, max_inference_batch_size=1,
                         max_new_tokens=max_new_tokens)


def main() -> int:
    req = json.load(open(sys.argv[1], encoding="utf-8"))
    context = ""
    if req.get("prompt_stdin"):
        context = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}").get("initial_prompt") or ""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import numpy as np
    import torch
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    from qwen_asr import Qwen3ASRModel

    t_start = time.time()
    audio = np.load(req["audio_npy"]).astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1).astype(np.float32)
    device = req.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dname = req.get("dtype") or ("float16" if device == "cuda" else "float32")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dname]
    model_dir = req.get("model") or DEFAULT_MODEL
    retries, pause = int(req.get("oom_retries", 4)), float(req.get("oom_pause_s", 30))

    def load(dev, dt):
        for attempt in range(retries + 1):
            try:
                if req.get("loader", "plain") == "plain":
                    return _load_plain(model_dir, dev, dt, int(req.get("max_new_tokens", 256)))
                return Qwen3ASRModel.from_pretrained(model_dir, dtype=dt, device_map=dev if dev == "cpu" else "cuda:0",
                                                     max_inference_batch_size=1,
                                                     max_new_tokens=int(req.get("max_new_tokens", 256)))
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if attempt == retries:
                    raise
                log(f"out of GPU memory while loading; retry {attempt + 1}/{retries} in {pause:.0f} s")
                time.sleep(pause)

    try:
        m = load(device, dtype)
    except torch.cuda.OutOfMemoryError:
        if not req.get("cpu_fallback", True):
            raise
        log("GPU memory short after retries: loading on CPU (float32)")
        device, dname, dtype = "cpu", "float32", torch.float32
        m = load("cpu", torch.float32)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log(f"model loaded in {time.time() - t_start:.1f} s ({device}, {dname})")
    proc, model, tok = m.processor, m.model, m.processor.tokenizer
    eos = set(getattr(model.generation_config, "eos_token_id", None) or [151643, 151645])

    clips = req.get("clips") or [[0.0, len(audio) / 16000.0]]
    lang0 = _lang_name(req.get("language", "en"))
    clip_langs = req.get("clip_languages") or [None] * len(clips)
    jobs = []
    for ci, (c0, c1) in enumerate(clips):
        a = audio[int(c0 * 16000): int(c1 * 16000)]
        if len(a) < 1600:
            continue
        if len(a) < 8000:                              # the model wants >= 0.5 s
            a = np.pad(a, (0, 8000 - len(a)))
        peak = float(np.max(np.abs(a))) if len(a) else 0.0
        if peak > 1.0:
            a = a / peak
        ln = _lang_name(clip_langs[ci]) if ci < len(clip_langs) and clip_langs[ci] else lang0
        jobs.append((ci, float(c0), float(c1), a.astype(np.float32), ln))

    segments, clip_info = [], [None] * len(clips)
    bs = max(1, int(req.get("batch_size", 1)))
    k = 0
    done_words = 0
    while k < len(jobs):
        batch = jobs[k:k + bs]
        texts = [m._build_text_prompt(context=context, force_language=ln) for _ci, _a0, _a1, _a, ln in batch]
        t0 = time.time()
        try:
            inputs = proc(text=texts, audio=[b[3] for b in batch], return_tensors="pt", padding=True)
            inputs = inputs.to(model.device).to(model.dtype)
            out = model.generate(**inputs, max_new_tokens=int(req.get("max_new_tokens", 256)),
                                 output_scores=True)    # the wrapper sets return_dict_in_generate
        except torch.cuda.OutOfMemoryError:
            del texts
            gc.collect()
            torch.cuda.empty_cache()
            if bs > 1:
                bs = 1
                log("out of GPU memory: batch size 1")
                continue
            retries -= 1
            if retries < 0:
                raise
            log(f"out of GPU memory on clip {batch[0][0] + 1}; waiting {pause:.0f} s")
            time.sleep(pause)
            continue
        n_in = inputs["input_ids"].shape[1]
        seqs = out.sequences[:, n_in:].tolist()
        lps_all = [torch.log_softmax(s.float(), dim=-1) for s in out.scores]
        for r, (ci, c0, c1, a, ln) in enumerate(batch):
            ids, lps = [], []
            for step, t in enumerate(seqs[r]):
                if t in eos:
                    break
                ids.append(t)
                lps.append(float(lps_all[step][r, t]) if step < len(lps_all) else 0.0)
            lang, words, rep = _words_from_tokens(tok, ids, lps, forced=ln is not None)
            lang = ln or lang
            _spread_times(words, a[: int((c1 - c0) * 16000)], c0)
            done_words += len(words)
            segments.append({"t0": round(c0, 3), "t1": round(c1, 3), "clip": ci,
                             "lang": TO_ISO.get(lang, lang) if lang else None,
                             "avg_logprob": round(sum(lps) / len(lps), 3) if lps else None,
                             "no_speech_prob": None, "compression_ratio": None, "temperature": 0.0,
                             "repetition_fixed": rep, "words": words})
            clip_info[ci] = {"lang": TO_ISO.get(lang, lang) if lang else None, "forced": ln is not None,
                             "tokens": len(ids), "s": round(time.time() - t0, 2)}
        log(f"clips {k + 1}-{k + len(batch)}/{len(jobs)} done in {time.time() - t0:.1f} s, {done_words} words so far")
        del out, inputs, lps_all
        k += len(batch)

    peak = round(torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None
    peak_r = round(torch.cuda.max_memory_reserved() / 2 ** 20) if device == "cuda" else None
    res = {"segments": segments, "clip_info": clip_info, "model": "Qwen3-ASR-1.7B", "model_dir": model_dir,
           "dtype": dname, "device": device, "wall_s": round(time.time() - t_start, 1),
           "audio_s": round(sum(c1 - c0 for _ci, c0, c1, _a, _l in jobs), 1),
           "peak_mem_mib": peak, "peak_reserved_mib": peak_r, "timestamps": "estimated"}
    sys.stdout.buffer.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
    sys.stdout.flush()
    del model, m
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
