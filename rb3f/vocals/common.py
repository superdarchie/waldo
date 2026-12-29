"""Shared helpers of the vocals area: paths, audio loading, GPU etiquette, logging.

Nothing in this package prints lyric text: log lines carry counts, times and bar numbers only.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from rb3f import config

SR16 = 16000
HOP = 0.01                        # analysis frame hop (s) for f0 / energy
MODELS = config.ROOT / "models"
ENVS = config.ROOT / "envs"
ASR_PY = ENVS / "asr" / "Scripts" / "python.exe"
TORCH_LIB = config.ROOT / ".venv" / "Lib" / "site-packages" / "torch" / "lib"
CMUDICT = config.ROOT / "tools" / "onyx" / "onyx-resources" / "cmudict-0.7b"

os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))


def log(msg: str) -> None:
    print(f"[vocals] {msg}", flush=True)


class SongPaths:
    def __init__(self, slug: str):
        self.slug = slug
        self.root = config.song_dir(slug)
        self.stems = self.root / "stems"
        self.analysis = self.root / "analysis"
        self.work = self.analysis / "_vocals_work"      # audio caches only (never text)
        self.beatgrid = self.analysis / "beatgrid.json"
        self.vocals_json = self.analysis / "vocals.json"
        self.lyrics_txt = self.root / "lyrics.txt"
        self.song_json = self.root / "song.json"

    def stem(self, name: str) -> Path:
        return self.stems / f"{name}.wav"


def read_mono(path, sr: int = SR16) -> np.ndarray:
    import soundfile as sf
    import soxr

    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        x = soxr.resample(x, fs, sr).astype(np.float32)
    return x


def cached_mono16(p: SongPaths, name: str) -> np.ndarray:
    """16 kHz mono copy of a stem, cached as .npy next to the analysis (audio only)."""
    src = p.stem(name)
    p.work.mkdir(parents=True, exist_ok=True)
    cache = p.work / f"{name}_16k.npy"
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return np.load(cache)
    x = read_mono(src)
    np.save(cache, x)
    return x


def frame_db(x: np.ndarray, sr: int = SR16, hop: float = HOP, win: float = 0.04) -> np.ndarray:
    """RMS in dBFS per hop-spaced frame centred at k*hop."""
    h = int(round(sr * hop))
    w = int(round(sr * win))
    n = int(np.ceil(len(x) / h))
    pad = np.concatenate([np.zeros(w // 2, np.float32), x, np.zeros(w, np.float32)])
    c = np.concatenate([[0.0], np.cumsum(pad.astype(np.float64) ** 2)])
    st = np.arange(n) * h
    e = (c[st + w] - c[st]) / w
    return (10 * np.log10(np.maximum(e, 1e-12))).astype(np.float32)


# ----------------------------------------------------------------------------- GPU
def gpu_free_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def wait_for_gpu(need_mib: int, timeout_s: float = 1800, poll_s: float = 20) -> bool:
    """Block until `need_mib` MiB are free on the (shared) GPU; False on timeout (caller falls back)."""
    t0 = time.time()
    warned = False
    while True:
        free = gpu_free_mib()
        if free is None:
            return False
        if free >= need_mib:
            return True
        if time.time() - t0 > timeout_s:
            log(f"GPU still short after {timeout_s:.0f} s ({free} MiB free, need {need_mib})")
            return False
        if not warned:
            log(f"waiting for GPU memory: {free} MiB free, need {need_mib}")
            warned = True
        time.sleep(poll_s)


def release_gpu() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def torch_device(need_mib: int = 1500) -> str:
    try:
        import torch

        if torch.cuda.is_available() and wait_for_gpu(need_mib, timeout_s=900):
            return "cuda"
    except Exception:
        pass
    return "cpu"


def bar_of_sec(tm, t: float) -> int:
    return tm.bar_of(tm.sec_to_tick(t))


def python_exe() -> str:
    return sys.executable
