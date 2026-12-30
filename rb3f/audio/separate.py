"""`rb3f separate`: stems via audio-separator (isolated env `envs/sep`).

Primary cascade (see docs/AUDIO_NOTES.md):
  1. BS-Roformer-SW (6 stems: vocals bass drums guitar piano other) on the mix
  2. bs_roformer_karaoke_frazer_becruily on the vocals stem -> lead / backing vocals
  3. MDX23C-DrumSep-aufr33-jarredou on the drums stem -> kick snare toms hh ride crash
Fallback: htdemucs_6s (MIT) for step 1 (`--model demucs`).

Unpadded separator output lives in stems/raw/; the contract stems (padded, same length as
audio/mix.wav) are written by `materialize()` once beatgrid.json exists (either at the end of
this command, or by `rb3f beats`).
"""
from __future__ import annotations

import shutil

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from rb3f import config
from rb3f.audio import ENVS_DIR, MODELS_DIR, PLAYABLE, SR, Paths, read_audio, require, stage, write_wav

SEP_PY = ENVS_DIR / "sep" / "Scripts" / "python.exe"
SEP_FFBIN = ENVS_DIR / "sep" / "ffbin"
SEP_MODEL_DIR = MODELS_DIR / "audio-separator"
WORKER = Path(__file__).with_name("sep_worker.py")

MODELS = {
    "roformer": "BS-Roformer-SW.ckpt",
    "demucs": "htdemucs_6s.yaml",
    "karaoke": "bs_roformer_karaoke_frazer_becruily.ckpt",
    "drumsep": "MDX23C-DrumSep-aufr33-jarredou.ckpt",
}
HEADROOM = 0.5
SIX = ("vocals", "bass", "drums", "guitar", "piano", "other")
DRUMSEP = ("kick", "snare", "toms", "hh", "ride", "crash")
# raw stem file name -> canonical analysis name
RAW_NAMES = {**{s: s for s in SIX}, "vocals_lead": "vocals_lead", "vocals_backing": "vocals_backing",
             **{f"drum_{s}": f"drum_{s}" for s in DRUMSEP}}


def _run_worker(jobs: list[dict], work: Path) -> list[dict]:
    if not SEP_PY.exists():
        raise SystemExit(f"separation env missing: {SEP_PY} (see docs/AUDIO_NOTES.md for the install commands)")
    spec = work / "jobs.json"
    res = work / "result.json"
    if res.exists():
        res.unlink()
    spec.write_text(json.dumps({"model_dir": str(SEP_MODEL_DIR), "jobs": jobs}, indent=1), encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = str(SEP_FFBIN) + os.pathsep + env.get("PATH", "")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([str(SEP_PY), "-I", str(WORKER), str(spec), str(res)], env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    (work / "worker.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode != 0 or not res.exists():
        tail = "\n".join((r.stderr or "").splitlines()[-25:])
        raise RuntimeError(f"separation worker failed (rc={r.returncode}); see {work / 'worker.log'}\n{tail}")
    return json.loads(res.read_text(encoding="utf-8"))["results"]


def _pick(outs: dict, *names) -> str | None:
    for n in names:
        for k, v in outs.items():
            if k == n or k.startswith(n):
                return v
    return None


def separate(slug: str, model: str = "roformer", karaoke: bool = True, drumsep: bool = True,
             autocast: bool = False) -> dict:
    p = Paths(slug)
    require(p.decoded, "new")
    p.raw.mkdir(parents=True, exist_ok=True)
    work = p.raw / "_work"
    work.mkdir(exist_ok=True)
    mix, sr = read_audio(p.decoded)
    n = len(mix)
    # float input -> the separator writes float output (no 16-bit clipping); 6 dB headroom so the
    # separator's peak normalisation (outputs > 1.0 get rescaled) never changes a stem's gain
    inp = work / "mix_f32.wav"
    write_wav(inp, mix * HEADROOM, sr, subtype="FLOAT")

    summary = {"model": model, "jobs": []}
    six_model = MODELS["demucs" if model == "demucs" else "roformer"]
    with stage(p, "separate.six") as rec:
        try:
            r = _run_worker([{"model": six_model, "input": str(inp), "out_dir": str(work / "six"),
                              "autocast": autocast}], work)[0]
        except RuntimeError as e:
            if model == "demucs":
                raise
            print(f"WARNING: {six_model} failed, falling back to htdemucs_6s:\n{e}")
            six_model = MODELS["demucs"]
            r = _run_worker([{"model": six_model, "input": str(inp), "out_dir": str(work / "six")}], work)[0]
            summary["fallback"] = str(e)[:500]
        rec.update({"model": six_model, "worker": r})
    summary["jobs"].append(r)
    outs = r["outputs"]
    six = {}
    for s in SIX:
        f = _pick(outs, s)
        if f is None:
            raise RuntimeError(f"{six_model} produced no {s} stem: {sorted(outs)}")
        six[s] = f
    for s, f in six.items():
        x, _ = read_audio(f)
        write_wav(p.raw / f"{s}.wav", _fit(x, n) / HEADROOM, SR, subtype="FLOAT")

    if karaoke:
        with stage(p, "separate.karaoke") as rec:
            voc, _ = read_audio(p.raw / "vocals.wav")
            write_wav(work / "voc_in.wav", voc * HEADROOM, SR, subtype="FLOAT")
            r = _run_worker([{"model": MODELS["karaoke"], "input": str(work / "voc_in.wav"),
                              "out_dir": str(work / "karaoke"), "autocast": autocast}], work)[0]
            rec.update({"model": MODELS["karaoke"], "worker": r})
        summary["jobs"].append(r)
        lead_f = _pick(r["outputs"], "vocals", "lead")
        lead = _fit(read_audio(lead_f)[0], n) / HEADROOM
        # backing = vocals - lead keeps lead + backing == vocals exactly
        write_wav(p.raw / "vocals_lead.wav", lead, SR, subtype="FLOAT")
        write_wav(p.raw / "vocals_backing.wav", voc - lead, SR, subtype="FLOAT")
    if drumsep:
        with stage(p, "separate.drumsep") as rec:
            dr, _ = read_audio(p.raw / "drums.wav")
            write_wav(work / "drums_in.wav", dr * HEADROOM, SR, subtype="FLOAT")
            r = _run_worker([{"model": MODELS["drumsep"], "input": str(work / "drums_in.wav"),
                              "out_dir": str(work / "drumsep"), "autocast": autocast}], work)[0]
            rec.update({"model": MODELS["drumsep"], "worker": r})
        summary["jobs"].append(r)
        for s in DRUMSEP:
            f = _pick(r["outputs"], s, {"hh": "hihat"}.get(s, s))
            if f:
                write_wav(p.raw / f"drum_{s}.wav", _fit(read_audio(f)[0], n) / HEADROOM, SR, subtype="FLOAT")
    for f in list((work / "six").glob("*.wav")) + [work / "voc_in.wav", work / "drums_in.wav"]:
        f.unlink(missing_ok=True)
    inp.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)      # separator scratch: about 1 GB per song, never read again
    config.save_json(p.raw / "separation.json", {"six_model": six_model, **summary})
    if p.beatgrid.exists():
        materialize(slug)
    config.mark_stage(slug, "separate", f"{six_model}; karaoke={karaoke}; drumsep={drumsep}")
    return summary


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, 1)
    x = x[:, :2]
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), 2), np.float32)])


def pad_signal(x: np.ndarray, pad_samples: int, total: int) -> np.ndarray:
    out = np.zeros((total, x.shape[1] if x.ndim == 2 else 1), np.float32)
    if x.ndim == 1:
        x = x[:, None]
    m = min(len(x), total - pad_samples)
    out[pad_samples:pad_samples + m] = x[:m]
    return out


def audio_assignment(routing: dict | None) -> dict:
    """Which raw stem feeds each playable track (each raw stem used at most once)."""
    default = {"drums": "drums", "bass": "bass", "guitar": "guitar", "vocals": "vocals", "keys": "piano"}
    used, out = set(), {}
    for part in ("drums", "bass", "vocals", "guitar", "keys"):
        src = (routing or {}).get(part, {}).get("stem")
        cand = [c for c in (src, default[part]) if c in SIX]
        pick = next((c for c in cand if c not in used), None)
        out[part] = pick
        if pick:
            used.add(pick)
    return out


def materialize(slug: str, routing: dict | None = None) -> dict:
    """Write padded contract stems (same length as audio/mix.wav) from stems/raw/."""
    p = Paths(slug)
    require(p.beatgrid, "beats")
    if not (p.raw / "drums.wav").exists():
        return {}
    bg = config.load_json(p.beatgrid)
    mix, _ = read_audio(p.mix)
    total = len(mix)
    pad = int(round(bg["pad_seconds"] * SR))
    if routing is None and (p.analysis / "stems.json").exists():
        routing = config.load_json(p.analysis / "stems.json").get("routing")
    assign = audio_assignment(routing)
    raw = {}
    from rb3f.audio.trim import apply as trim_apply

    tr = bg.get("trim") or {"head_seconds": 0.0, "tail_seconds": 0.0, "head_fade": 0.0, "tail_fade": 0.0}
    for f in p.raw.glob("*.wav"):
        raw[f.stem] = pad_signal(trim_apply(read_audio(f)[0], SR, tr), pad, total)
    acc = np.zeros_like(mix)
    for part in ("drums", "bass", "guitar", "keys", "vocals"):
        src = assign.get(part)
        x = raw[src] if src in raw else np.zeros_like(mix)
        acc += x
        write_wav(p.stem(part), x)
    write_wav(p.stem("backing"), mix - acc)     # everything else + separation residual
    for name in ("vocals_lead", "vocals_backing"):
        if name in raw:
            write_wav(p.stem(name), raw[name])
    p.extra.mkdir(parents=True, exist_ok=True)
    own = {v: k for k, v in assign.items() if v and k == v}
    for name, x in raw.items():
        if name in ("piano", "other") or name.startswith("drum_"):
            write_wav(p.extra / f"{name}.wav", x)
        elif name in SIX and name not in own:
            # model stem not playing under its own name (re-routed): keep it for analysis
            write_wav(p.extra / f"{name}.wav", x)
        elif name in SIX:
            (p.extra / f"{name}.wav").unlink(missing_ok=True)
    info = {"assignment": assign, "backing": "mix - (drums+bass+guitar+keys+vocals)",
            "length_samples": total, "pad_samples": pad}
    config.save_json(p.stems / "stems_audio.json", info)
    return info


def model_stem_file(p: Paths, name: str) -> Path:
    """Padded file holding separator stem `name` (vocals bass drums guitar piano other, drum_*, vocals_*)."""
    if name in ("vocals_lead", "vocals_backing"):
        return p.stem(name)
    own = p.stems / f"{name}.wav"
    info = config.load_json(p.stems / "stems_audio.json", default={}) if (p.stems / "stems_audio.json").exists() else {}
    if name in PLAYABLE and info.get("assignment", {}).get(name) == name and own.exists():
        return own
    return p.extra / f"{name}.wav"


# ----------------------------------------------------------------------------- activity + routing
def stem_activity(p: Paths, bg: dict) -> dict:
    from rb3f.audio import frame_rms_db, spans_from_mask

    mix, sr = read_audio(p.mix, mono=True)
    mt, mdb = frame_rms_db(mix, sr, hop_s=0.1, win_s=0.2)
    ms, me = bg["music_start"], bg["music_end"]
    inside = (mt >= ms) & (mt <= me)
    span = max(1.0, me - ms)
    names = list(SIX) + ["vocals_lead", "vocals_backing"] + [f"drum_{s}" for s in DRUMSEP]
    out = {}
    for name in names:
        f = model_stem_file(p, name)
        if not f.exists():
            continue
        x, _ = read_audio(f, mono=True)
        t, db = frame_rms_db(x, sr, hop_s=0.1, win_s=0.2)
        n = min(len(db), len(mdb))
        act = (db[:n] > -50) & (db[:n] > mdb[:n] - 22) & inside[:n]
        spans = spans_from_mask(t[:n], act, min_len=1.0, max_gap=1.5)
        sel = x[int(ms * sr):int(me * sr)]
        rms = 20 * np.log10(max(1e-9, float(np.sqrt(np.mean(sel.astype(np.float64) ** 2))))) if len(sel) else -120
        act_ratio = sum(b - a for a, b in spans) / span
        a_rms = None
        if spans:
            sel2 = np.concatenate([x[int(a * sr):int(b * sr)] for a, b in spans])
            a_rms = round(20 * np.log10(max(1e-9, float(np.sqrt(np.mean(sel2.astype(np.float64) ** 2))))), 2)
        out[name] = {"rms_db": round(rms, 2), "active_rms_db": a_rms, "active_ratio": round(act_ratio, 3),
                     "active_spans": spans, "file": str(f.relative_to(p.root)).replace("\\", "/")}
    return out


def route(act: dict) -> dict:
    """Instrument routing with the DESIGN §3 fallback rules."""
    def ratio(n):
        return act.get(n, {}).get("active_ratio", 0.0)

    def present(n, thr=0.12):
        return ratio(n) >= thr

    r = {}
    # guitar <- guitar (incl. ukulele/acoustic), else other/piano
    if present("guitar"):
        r["guitar"] = {"stem": "guitar", "fallback": False, "why": f"guitar stem active {ratio('guitar'):.0%}"}
    else:
        # prefer `other` (leaves piano for keys) unless only the piano carries harmony
        alt = "other" if (present("other") or ratio("other") >= ratio("piano")) else "piano"
        r["guitar"] = {"stem": alt, "fallback": True,
                       "why": f"guitar stem only {ratio('guitar'):.0%} active; using {alt} ({ratio(alt):.0%})"}
    # keys <- piano, else other, else upper guitar voicings
    if present("piano"):
        r["keys"] = {"stem": "piano", "fallback": False, "why": f"piano stem active {ratio('piano'):.0%}"}
    elif present("other"):
        r["keys"] = {"stem": "other", "fallback": True,
                     "why": f"piano only {ratio('piano'):.0%} active; other (strings/brass/synth) {ratio('other'):.0%}"}
    else:
        r["keys"] = {"stem": "guitar", "fallback": True, "mode": "upper",
                     "why": "no piano/other: upper guitar voicings"}
    # bass <- bass, else low roots of guitar/keys
    if present("bass"):
        r["bass"] = {"stem": "bass", "fallback": False, "why": f"bass stem active {ratio('bass'):.0%}"}
    else:
        src = r["guitar"]["stem"] if present(r["guitar"]["stem"]) else r["keys"]["stem"]
        r["bass"] = {"stem": src, "fallback": True, "mode": "low_roots",
                     "why": f"bass only {ratio('bass'):.0%} active: low roots of {src}"}
    # drums <- drums stem (hand percussion counts), else synthesised groove
    if present("drums", 0.08):
        r["drums"] = {"stem": "drums", "fallback": False, "why": f"drums stem active {ratio('drums'):.0%}"}
    else:
        r["drums"] = {"stem": "synth", "fallback": True,
                      "why": f"drums only {ratio('drums'):.0%} active: groove from rhythmic onsets of other stems"}
    r["vocals"] = {"stem": "vocals", "fallback": False,
                   "why": f"vocals stem active {ratio('vocals'):.0%}" + ("" if present("vocals") else " (instrumental?)")}
    return r
