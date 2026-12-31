"""Optional, pinned inference assets. Only the explicit setup command uses the network."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
from zipfile import ZipFile

from rb3f.vocals.common import MODELS, log

ROOT = MODELS / "vocal_lab"
SOME_REV = "e523eef70777c1370199363de03eb37d66dce76e"
# url, sha256, exact member -> local filename. The SOME worker only needs
# four inference modules and the decoder. No training framework is imported.
ASSETS = {
    "rmvpe": [("https://github.com/thewh1teagle/rmvpe-lite/releases/download/model-files-v1.0/rmvpe.onnx",
               "daa6386ddf559394659caaf3e9c6cedea1225fb0a139d39ee89ae29cfc2e08b4",
               {"": "rmvpe.onnx"})],
    "game": [("https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
              "00ba0c64115b6b874d9ea4afd3e6cf822abda2a04e52569233b0a044fd40e4e8",
              {f"GAME-1.0.3-small-onnx/{n}.onnx": f"{n}.onnx"
               for n in ("encoder", "segmenter", "estimator", "bd2dur", "dur2bd")})],
    "some": [("https://github.com/openvpi/SOME/releases/download/v1.0.0-baseline/0119_continuous128_5spk.zip",
              "bc91b1afc3ae350bd70d36ec418c471baa65c94fbeeaa09d6e178cbcfca886ec",
              {"0119_continuous256_5spk/model_ckpt_steps_100000_simplified.ckpt": "model.ckpt",
               "0119_continuous256_5spk/config.yaml": "config.yaml"}),
             (f"https://codeload.github.com/openvpi/SOME/zip/{SOME_REV}",
              "0c2a4720f04d802dab0d7b2ba7ed291ee191d74fcde1f8eee07f48e6d0f8b51f",
              {f"SOME-{SOME_REV}/{path}": path for path in (
                  "modules/__init__.py", "modules/model/Gmidi_conform.py", "modules/conform/Gconform.py",
                  "modules/attention/base_attention.py", "modules/conv/base_conv.py",
                  "utils/infer_utils.py", "LICENSE")})],
}


def installed(name: str) -> bool:
    return all((ROOT / name / filename).is_file() for _, _, files in ASSETS[name] for filename in files.values())


def require(name: str) -> Path:
    if not installed(name):
        raise RuntimeError(f"Missing {name} assets. Run rb3f vocals-models {name} first.")
    return ROOT / name


def install(name: str) -> None:
    if installed(name):
        log(f"{name} already installed")
        return
    if name in ("some", "game"):
        log(f"OpenVPI {name.upper()} weights are CC BY-NC-SA 4.0 (noncommercial use)")
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        archive = Path(tmp) / "download"
        for url, expected, files in ASSETS[name]:
            log(f"Fetching {url}")
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as dest:
                while chunk := response.read(1024 * 1024):
                    h.update(chunk)
                    dest.write(chunk)
            if h.hexdigest() != expected:
                raise ValueError(f"Unexpected download digest for {name}. Nothing installed.")
            if "" in files:
                archive.replace(staging / files[""])
                continue
            with ZipFile(archive) as z:
                for member, filename in files.items():
                    out = staging / filename
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, out.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        if (ROOT / name).exists():
            raise RuntimeError(f"Incomplete model folder {ROOT / name}. Move it aside and retry.")
        staging.rename(ROOT / name)
    log(f"Installed {name} in {ROOT / name}")


def session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
