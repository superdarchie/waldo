"""Separation worker, executed with the isolated `envs/sep` interpreter (audio-separator 0.49.2).

Self-contained on purpose (stdlib + audio_separator only; `-I` mode means rb3f is not importable).
Usage: python -I sep_worker.py jobs.json result.json
jobs.json = {"model_dir": "...", "jobs": [{"model": "BS-Roformer-SW.ckpt", "input": "x.wav",
             "out_dir": "...", "autocast": false, "params": {...mdxc_params overrides}}]}
Each job writes `<out_dir>/<Stem>.wav` (float32) and the result lists them plus timing/VRAM.
"""
import glob
import json
import logging
import os
import re
import sys
import time


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    results = []
    import torch
    from audio_separator.separator import Separator

    for job in spec["jobs"]:
        t0 = time.time()
        out_dir = job["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        for f in glob.glob(os.path.join(out_dir, "*.wav")):
            os.remove(f)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        kw = {}
        if job.get("mdxc_params"):
            kw["mdxc_params"] = {"segment_size": 256, "override_model_segment_size": False, "batch_size": None,
                                 "overlap": None, "pitch_shift": 0, **job["mdxc_params"]}
        if job.get("demucs_params"):
            kw["demucs_params"] = {"segment_size": "Default", "shifts": 2, "overlap": 0.25, "segments_enabled": True,
                                   **job["demucs_params"]}
        sep = Separator(log_level=logging.WARNING, model_file_dir=spec["model_dir"], output_dir=out_dir,
                        output_format="WAV", use_soundfile=True, normalization_threshold=1.0,
                        amplification_threshold=0.0, sample_rate=44100, use_autocast=bool(job.get("autocast")),
                        **kw)
        sep.load_model(model_filename=job["model"])
        files = sep.separate(job["input"])
        outs = {}
        for f in files:
            p = f if os.path.isabs(f) else os.path.join(out_dir, f)
            m = re.search(r"_\(([^)]+)\)", os.path.basename(p))
            stem = (m.group(1) if m else os.path.splitext(os.path.basename(p))[0]).lower().replace(" ", "_")
            dst = os.path.join(out_dir, f"{stem}.wav")
            if os.path.abspath(p) != os.path.abspath(dst):
                os.replace(p, dst)
            outs[stem] = dst
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
        results.append({"model": job["model"], "outputs": outs, "wall_s": round(time.time() - t0, 2),
                        "torch_peak_alloc_mib": round(peak) if peak else None})
        del sep
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    json.dump({"results": results}, open(sys.argv[2], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
