"""Optional note-boundary proposals. No model owns the lyrics, routing or pitch targets."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from rb3f.vocals import model_files
from rb3f.vocals.common import ENVS, HOP, SR16

CHOICES = ("contour", "game", "some", "rosvot")
RATE = 44100


def _word_lengths(words, start, end):
    """Constrain a model with alignment times only, including the spaces between words."""
    cuts = sorted(t for w in words for t in (w["t0"], w["t1"]) if start < t < end)
    edges = [start]
    for t in cuts:
        if min(t - edges[-1], end - t) >= 0.04:
            edges.append(t)
    return np.diff(edges + [end]).tolist()


def _game(wave, words, language):
    root = model_files.require("game")
    models = {k: model_files.session(root / f"{k}.onnx")
              for k in ("encoder", "segmenter", "estimator", "bd2dur", "dur2bd")}
    lang = {"en": 1, "ja": 2, "yue": 3, "zh": 4}.get(language, 0)
    threshold = np.float32(0.2)
    spans = []
    for i in range(0, len(wave), RATE * 18):
        a, b = max(0, i - RATE), min(len(wave), i + 19 * RATE)
        y = wave[a:b]
        if len(y) < RATE // 2:
            y = np.pad(y, (0, RATE // 2 - len(y)))
        seg, est, mask = models["encoder"].run(None, {
            "waveform": y[None], "duration": np.array([len(y) / RATE], np.float32)})
        durations = _word_lengths(words, a / RATE, (a + len(y)) / RATE)
        known, = models["dur2bd"].run(None, {"durations": np.array([durations], np.float32), "maskT": mask})
        bd = known
        for step in range(8):
            bd, = models["segmenter"].run(None, {
                "x_seg": seg, "maskT": mask, "language": np.array([lang], np.int64),
                "known_boundaries": known, "prev_boundaries": bd, "t": np.array([step / 8], np.float32),
                "threshold": np.asarray(threshold), "radius": np.array(2, np.int64)})
        lengths, valid = models["bd2dur"].run(None, {"boundaries": bd, "maskT": mask})
        voiced, scores = models["estimator"].run(None, {
            "x_est": est, "boundaries": bd, "maskT": mask, "maskN": valid, "threshold": np.asarray(threshold)})
        pos = a / RATE
        for duration, keep, value in zip(lengths[0], (voiced & valid)[0], scores[0]):
            end = pos + float(duration)
            left, right = max(pos, i / RATE), min(end, i / RATE + 18, len(wave) / RATE)
            if keep and right > left and np.isfinite(value):
                spans.append((left, right, float(value)))
            pos = end
    return spans


def some_python():
    # The documented Windows factory pins torch 2.5.1. Keep the checkpoint
    # reader isolated so the experiment never changes its GPU dependencies.
    path = ENVS / "some" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if path.is_file():
        return str(path)
    import torch

    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise RuntimeError("Create the separate envs/some environment in docs/VOCAL_LAB.md or omit some.")
    return sys.executable


def _some(wave, tmp):
    root = model_files.require("some")
    source, result = tmp / "input.npy", tmp / "output.json"
    np.save(source, wave, allow_pickle=False)
    # Separate process so upstream names such as modules never shadow project packages.
    exe = some_python()
    if exe == sys.executable:
        args = (["-I"] if sys.flags.isolated else []) + ["-m", "rb3f.vocals.some_worker"]
    else:
        # Isolated mode also prevents vocals/coverage.py from shadowing the
        # coverage package used by numba when the file is run as a script.
        args = ["-I", str(Path(__file__).with_name("some_worker.py"))]
    subprocess.run([exe, *args,
                    str(root), str(source), str(result)], check=True, timeout=1800)
    return json.loads(result.read_text(encoding="ascii"))


def _midi_spans(path, offset):
    import mido

    out, active = [], {}
    t = offset
    for msg in mido.MidiFile(path):
        t += msg.time     # merged MIDI iterator uses seconds and honors tempo changes
        if msg.type == "note_on" and msg.velocity:
            active[(msg.channel, msg.note)] = t
        elif msg.type in ("note_on", "note_off"):
            start = active.pop((msg.channel, msg.note), None)
            if start is not None and t > start:
                out.append((start, t, msg.note))
    return sorted(out)


def _rosvot(wave, words, tmp):
    """Use the author's own CUDA environment. Exchange alignment times and MIDI only."""
    import soundfile as sf

    home = os.getenv("RB3F_ROSVOT_HOME")
    if not home or not (Path(home) / "inference/rosvot.py").is_file():
        raise RuntimeError("Set RB3F_ROSVOT_HOME to a local ROSVOT checkout with its checkpoints")
    exe = os.getenv("RB3F_ROSVOT_PYTHON") or sys.executable
    manifest = []
    for i in range(0, len(wave), RATE * 20):
        a, b = max(0, i - RATE), min(len(wave), i + 21 * RATE)
        path = tmp / f"chunk{i}.wav"
        sf.write(path, wave[a:b], RATE, subtype="FLOAT")
        manifest.append({"item_name": path.stem, "wav_fn": str(path),
                         "word_durs": _word_lengths(words, a / RATE, b / RATE)})
    meta = tmp / "manifest.json"
    meta.write_text(json.dumps(manifest), encoding="utf8")
    output = tmp / "result"
    env = dict(os.environ, PYTHONPATH=str(Path(home).resolve()))
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    subprocess.run([exe, "inference/rosvot.py", "--metadata", str(meta), "--save_dir", str(output),
                    "--bsz", "1", "--ds_workers", "0", "--no_save_every_npy", "--no_save_final_npy",
                    "--sync_saving"], check=True, cwd=home, env=env, timeout=3600)
    spans = []
    for k, item in enumerate(manifest):
        path = output / "midi" / (item["item_name"] + ".mid")
        for a, b, p in _midi_spans(path, max(0, k * 20 - 1)):
            left, right = max(a, k * 20), min(b, k * 20 + 20, len(wave) / RATE)
            if right > left:
                spans.append((left, right, p))
    return spans


def boundaries(x16, words, model, language):
    """Interior changes between adjacent voiced notes, excluding breaths and re-attacks."""
    import soxr

    wave = soxr.resample(x16, SR16, RATE).astype(np.float32, copy=False)
    with tempfile.TemporaryDirectory(prefix="rb3f_notes_") as folder:
        if model == "game":
            spans = _game(wave, words, language)
        elif model == "some":
            spans = _some(wave, Path(folder))
        elif model == "rosvot":
            spans = _rosvot(wave, words, Path(folder))
        else:
            raise ValueError(f"Unknown note model {model}")
    return np.array([(b + c) / 2 for (a, b, p), (c, d, q) in zip(spans, spans[1:])
                     if min(b - a, d - c) >= 0.07 and 0 <= c - b <= 0.05 and abs(p - q) >= 0.8])


def refine(syl, trk):
    """Add a continuation only if both sides are voiced, stable and better fit the measured F0."""
    from rb3f.vocals.notes import MAX_NOTES_PER_SYL

    hints = trk["boundaries"]
    if not syl.get("voiced") or not syl.get("notes") or len(hints) == 0:
        return
    ns = syl["notes"]
    lo, hi = np.searchsorted(hints, [syl["t0"], syl["t1"]])
    for cut in hints[lo:hi]:
        if len(ns) >= MAX_NOTES_PER_SYL:
            break
        for j, n in enumerate(ns):
            if min(cut - n["t0"], n["t1"] - cut) < 0.09:
                continue
            a, m, b = [round(t / HOP) for t in (n["t0"], cut, n["t1"])]
            left, right = trk["midi"][a:m], trk["midi"][m:b]
            # A long syllable may have good overall coverage but a breath at this cut.
            if any(np.isfinite(side).sum() < 4 for side in (left[-5:], right[:5])):
                continue
            valid = [x[np.isfinite(x)] for x in (left, right)]
            if any(len(v) < max(7, len(x) * 0.65) for x, v in zip((left, right), valid)):
                continue
            p, q = [float(np.median(v)) for v in valid]
            if abs(p - q) < 0.9 or abs(p - q) > 9:
                continue
            if any(np.median(np.abs(v - target)) > 0.45 for v, target in zip(valid, (p, q))):
                continue
            old = sum(np.minimum(2., abs(v - n["pitch"])).sum() for v in valid)
            new = sum(np.minimum(2., abs(v - target)).sum() for v, target in zip(valid, (p, q)))
            if old - new < 5 or new > 0.7 * old:
                continue
            t = round(float(cut), 3)
            ns[j:j + 1] = [dict(n, t1=t, pitch=round(p, 2)), dict(n, t0=t, pitch=round(q, 2))]
            syl["pitch"] = ns[0]["pitch"]
            syl["extra_boundaries"] = syl.get("extra_boundaries", 0) + 1
            break
