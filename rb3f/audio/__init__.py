"""Audio area: ingest, separation, beat grid, transcription, drums, sections, chords.

Every stage reads and writes files under `songs/<slug>/` (see docs/DESIGN.md §3).
All times written by this package are seconds in the *padded* audio (after `beats`).
Heavy dependencies (torch, beat_this, basic-pitch, ...) are imported lazily inside
functions so `python -m rb3f --help` stays fast and never fails on a missing model.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from rb3f import config

SR = 44100
PLAYABLE = ("drums", "bass", "guitar", "keys", "vocals", "backing")
MODELS_DIR = config.ROOT / "models"
ENVS_DIR = config.ROOT / "envs"

os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))


class Paths:
    """All file locations of one song folder."""

    def __init__(self, slug: str):
        self.slug = slug
        self.root = config.song_dir(slug)
        self.audio = self.root / "audio"
        self.stems = self.root / "stems"
        self.extra = self.stems / "extra"
        self.raw = self.stems / "raw"            # unpadded separator output (work files)
        self.analysis = self.root / "analysis"
        self.decoded = self.audio / "decoded.wav"  # unpadded 44.1 kHz stereo decode of the source
        self.mix = self.audio / "mix.wav"          # padded
        self.beatgrid = self.analysis / "beatgrid.json"
        self.log = self.analysis / "audio_log.json"

    def stem(self, name: str) -> Path:
        if name in PLAYABLE or name in ("vocals_lead", "vocals_backing"):
            return self.stems / f"{name}.wav"
        return self.extra / f"{name}.wav"


# ----------------------------------------------------------------------------- audio io
def read_audio(path, mono: bool = False, sr: int | None = None):
    """Read a WAV/FLAC/OGG as float32 (frames, channels) or (frames,) when mono."""
    import soundfile as sf

    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    if sr is not None and fs != sr:
        import soxr

        x = soxr.resample(x, fs, sr).astype(np.float32)
        fs = sr
    if mono:
        x = x.mean(axis=1)
    return x, fs


def write_wav(path, x: np.ndarray, sr: int = SR, subtype: str = "PCM_16") -> None:
    import soundfile as sf

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32)
    if subtype.startswith("PCM"):
        x = np.clip(x, -1.0, 32767 / 32768)
    tmp = p.with_name(p.stem + ".tmp" + p.suffix)
    sf.write(str(tmp), x, sr, subtype=subtype)
    tmp.replace(p)


def frame_rms_db(x: np.ndarray, sr: int, hop_s: float = 0.05, win_s: float = 0.1):
    """Frame RMS in dBFS of a mono or stereo signal; returns (times, db)."""
    if x.ndim == 2:
        x = x.mean(axis=1)
    hop = max(1, int(sr * hop_s))
    win = max(hop, int(sr * win_s))
    n = 1 + max(0, (len(x) - win) // hop)
    if len(x) < win:
        return np.array([0.0]), np.array([-120.0])
    # cumulative sum of squares for O(n) windowed energy
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(n) * hop
    e = (c[starts + win] - c[starts]) / win
    db = 10 * np.log10(np.maximum(e, 1e-12))
    t = (starts + win / 2) / sr
    return t, db


def spans_from_mask(t: np.ndarray, mask: np.ndarray, min_len: float = 1.0, max_gap: float = 1.5):
    """Boolean frame mask -> merged [[t0, t1]] spans (gaps < max_gap closed, spans < min_len dropped)."""
    spans = []
    if len(t) == 0:
        return spans
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.05
    on = None
    for i, m in enumerate(mask):
        if m and on is None:
            on = t[i] - dt / 2
        elif not m and on is not None:
            spans.append([on, t[i] - dt / 2])
            on = None
    if on is not None:
        spans.append([on, t[-1] + dt / 2])
    merged = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < max_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    return [[round(a, 3), round(b, 3)] for a, b in merged if b - a >= min_len]


# ----------------------------------------------------------------------------- logging
class GpuPeak:
    """Polls nvidia-smi for whole-GPU memory use (covers subprocesses too)."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak = 0
        self.base = None
        self._stop = threading.Event()
        self._t = None

    @staticmethod
    def used_mib() -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def _run(self):
        while not self._stop.is_set():
            u = self.used_mib()
            if u is not None:
                self.peak = max(self.peak, u)
            self._stop.wait(self.interval)

    def __enter__(self):
        self.base = self.used_mib()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=5)

    @property
    def delta_mib(self):
        if self.base is None:
            return None
        return max(0, self.peak - self.base)


@contextmanager
def stage(paths: Paths, name: str):
    """Time a (sub)stage and record wall clock + peak VRAM in analysis/audio_log.json."""
    rec: dict = {}
    t0 = time.time()
    torch_peak = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None
    with GpuPeak() as g:
        yield rec
    try:
        if torch is not None and torch.cuda.is_available():
            torch_peak = round(torch.cuda.max_memory_allocated() / 2**20)
    except Exception:
        pass
    rec.update({"wall_s": round(time.time() - t0, 2), "gpu_peak_used_mib": g.peak or None,
                "gpu_delta_mib": g.delta_mib, "torch_peak_alloc_mib_inproc": torch_peak,
                "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    log = config.load_json(paths.log, default={}) if paths.log.exists() else {}
    log[name] = rec
    config.save_json(paths.log, log)
    print(f"[{name}] {rec['wall_s']} s, GPU peak {g.peak} MiB (delta {g.delta_mib})", flush=True)


def free_gpu():
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def require(path: Path, hint: str):
    if not Path(path).exists():
        raise SystemExit(f"missing {path} - run `rb3f {hint}` first")
