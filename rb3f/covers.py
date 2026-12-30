"""AI album covers with SDXL-Turbo (`rb3f cover`).

    rb3f cover <slug> [--prompt TEXT] [--seed N] [--candidates K] [--steps S]
    rb3f cover <slug> --pick N          re-pick an existing candidate (no GPU)
    rb3f cover --all [--force]          every queued song without a cover yet
    rb3f cover <slug> --dry-run         show the prompt only
    rb3f cover --sheet [--out PNG]      contact sheet of the chosen covers
    rb3f cover --download-model         fetch stabilityai/sdxl-turbo fp16 (anonymous) + MANIFEST

Files per song (`songs/<slug>/cover/`): candidate_<n>.png (numbering continues across runs, so
nothing is overwritten), prompt.txt, meta.json (seed/steps/model per candidate, which one is
picked) and cover.png (the pick). song.json gets `"cover": "cover/cover.png"`, which
`rb3f build` crops/resizes into onyx/cover.png at the next build.

GPU: the card is shared with the stem-separation batch, so the work is split into phases that
never hold much VRAM: (1) both CLIP text encoders with sequential CPU offload encode every prompt,
then are freed; (2) the UNet runs with model offload when the GPU is nearly idle, otherwise
sequential offload (layer by layer, ~1 GB of VRAM); (3) the VAE decodes in fp32 (the SDXL VAE
overflows in fp16) with tiling, on the GPU if there is room else on the CPU. Every GPU call waits
for free VRAM, retries after a pause on out-of-memory (dropping to sequential offload), and the
cache is emptied after each image. Weights load from safetensors only.

Torch/diffusers are imported lazily so `rb3f --help` stays fast.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from . import config
from .cover_concepts import CONCEPTS, GENRE_MOTIFS

MODEL_REPO = "stabilityai/sdxl-turbo"
MODEL_DIR = config.ROOT / "models" / "sdxl-turbo"
MODEL_LICENSE = "Stability AI Non-Commercial Research Community License (sai-nc-community); personal, non-commercial use"
ALLOW_PATTERNS = [
    "model_index.json", "LICENSE.md", "scheduler/scheduler_config.json",
    "tokenizer/*", "tokenizer_2/*",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
]
SIZE = 512
DEFAULT_STEPS = 4
DEFAULT_CANDIDATES = 3
GUIDANCE = 0.0          # SDXL-Turbo is distilled for guidance 0 (no CFG)
COVER_REL = "cover/cover.png"

STYLE = ("surreal maximalist digital art, dramatic cinematic lighting, hyper detailed, "
         "vivid saturated colors, bold centered composition, single clear subject")
# NB: with guidance 0 the pipeline does no classifier-free guidance, so this negative prompt
# only takes effect if --guidance > 1 is used. The deny-list below and a look at every picked
# image are the real guard; the negative prompt is recorded for completeness.
NEGATIVE_PROMPT = ("text, letters, words, numbers, typography, caption, watermark, signature, logo, "
                   "people, person, human face, portrait, celebrity, nsfw, nudity, gore, blood, weapon, "
                   "violence, blurry, low quality, deformed")

# --------------------------------------------------------------------------- content rules
DENY_TERMS = [
    # real people / likeness
    "in the likeness of", "likeness", "lookalike", "look-alike", "celebrity", "famous person",
    "real person", "portrait of", "photo of", "in the style of", "deepfake",
    # text in the picture
    "text", "lettering", "letters", "typography", "caption", "words", "word", "font", "logo",
    "watermark", "signature", "signed", "title", "album cover", "album art", "poster", "label",
    "sign", "signs", "signage", "numbers", "number",
    # existing characters / franchises / brands
    "moana", "maui", "heihei", "pua", "te fiti", "te ka", "tamatoa", "simba", "nala", "mufasa",
    "scar", "zazu", "timon", "pumbaa", "rafiki", "lion king", "lion cub", "warthog", "meerkat",
    "demigod", "fish hook", "disney", "pixar", "marvel", "dreamworks", "mickey", "pokemon",
    "pikachu", "mario", "sonic", "batman", "superman", "spider-man", "spiderman", "toretto",
    "fast and furious", "fast & furious", "top gun", "nevermind", "dark side of the moon",
    "nike", "coca-cola", "pepsi", "ferrari", "nissan", "toyota", "mazda", "mitsubishi", "subaru",
    "lamborghini", "porsche", "mennen", "smiley face",
    # sexual / violent / hateful
    "nude", "naked", "nsfw", "sexy", "sexual", "erotic", "lingerie", "topless", "gore", "blood",
    "bloody", "gun", "guns", "rifle", "weapon", "knife", "sword", "kill", "killing", "murder",
    "corpse", "dead body", "war", "bomb", "crosshair", "nazi", "swastika", "racist", "hate",
]
REAL_PEOPLE = [   # performers connected to the queued songs (the song's own artist is added per song)
    "Kurt Cobain", "Freddie Mercury", "Matt Bellamy", "Jeff Lynne", "Steve Perry", "Alex Kapranos",
    "Gregg Alexander", "Ronald Isley", "Rudolph Isley", "O'Kelly Isley", "Jerry Lee Lewis",
    "Miles Teller", "Dwayne Johnson", "Auli'i Cravalho", "Lin-Manuel Miranda", "Kanye West",
    "Gloria Gaynor", "Idina Menzel", "Michael Buble", "Michael Bublé", "Rupert Holmes", "Sam Barber",
    "Elton John", "Jeremy Irons", "Nathan Lane", "Ernie Sabella", "Jason Weaver",
]


class CoverError(RuntimeError):
    pass


def _norm(s: str) -> str:
    import unicodedata

    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.lower().replace("’", "'")).strip()


def artist_names(artist: str) -> list[str]:
    """The artist field split into names ('A & B', 'A, B', 'A feat. B'); 'X Cast' -> 'X'."""
    parts = re.split(r"\s*(?:&|,|\band\b|\bfeat\.?|\bft\.?|\bwith\b|\bx\b)\s*", artist or "", flags=re.I)
    out = []
    for p in parts:
        p = re.sub(r"\(.*?\)", "", p).strip()
        p = re.sub(r"\s+(original\s+)?(broadway\s+)?cast$", "", p, flags=re.I).strip()
        p = re.sub(r"^the\s+", "", p, flags=re.I).strip()
        if len(p) >= 2:
            out.append(p)
    return out


def check_prompt(prompt: str, names: Iterable[str] = ()) -> None:
    """Raise CoverError if the prompt names a real person or breaks the content rules."""
    text = _norm(prompt)
    hits = []
    for term in list(DENY_TERMS) + list(REAL_PEOPLE) + list(names):
        t = _norm(term)
        if t and re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", text):
            hits.append(term)
    if hits:
        raise CoverError("prompt breaks the cover content rules (" + ", ".join(sorted(set(hits))) + ")")


def _names_for(slug: str, song: dict) -> list[str]:
    names = [song.get("artist", "")] + artist_names(song.get("artist", ""))
    names += CONCEPTS.get(slug, {}).get("avoid", [])
    return names


def _fallback(song: dict) -> tuple[str, str]:
    title = re.sub(r"\(.*?\)|\[.*?\]", "", song.get("title", "")).strip()
    words = [w for w in re.findall(r"[A-Za-z']+", title) if len(w) > 2]
    theme = " ".join(words).lower() or "music"
    motif = GENRE_MOTIFS.get((song.get("genre") or "other").lower(), GENRE_MOTIFS["other"])
    prompt = f"{motif}, a wildly exaggerated dreamlike scene about {theme}"
    return f"(generic) {motif}, themed on the title", prompt


def build_prompt(slug: str, song: dict, override: str | None = None) -> dict:
    """{'concept', 'subject', 'prompt', 'negative_prompt', 'source'}; checked against the rules."""
    if override:
        concept, subject, source = "custom prompt from --prompt", override.strip(), "override"
    elif slug in CONCEPTS:
        concept, subject, source = CONCEPTS[slug]["concept"], CONCEPTS[slug]["prompt"], "concepts"
    else:
        concept, subject = _fallback(song)
        source = "fallback"
    prompt = f"{subject}, {STYLE}"
    names = _names_for(slug, song)
    try:
        check_prompt(prompt, names)
    except CoverError:
        if source != "fallback":
            raise
        # the title itself tripped the rules: drop it and keep the genre scene only
        motif = GENRE_MOTIFS.get((song.get("genre") or "other").lower(), GENRE_MOTIFS["other"])
        subject, prompt = motif, f"{motif}, {STYLE}"
        check_prompt(prompt, names)
    return {"concept": concept, "subject": subject, "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT, "source": source}


# --------------------------------------------------------------------------- files
def cover_dir(slug: str) -> Path:
    return config.song_dir(slug) / "cover"


def default_seed(slug: str) -> int:
    return int(hashlib.sha1(slug.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000_000


def load_meta(slug: str) -> dict:
    p = cover_dir(slug) / "meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"slug": slug, "candidates": [], "picked": None}


def _existing_numbers(d: Path) -> list[int]:
    out = []
    for f in d.glob("candidate_*.png"):
        m = re.fullmatch(r"candidate_(\d+)\.png", f.name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def _save_png(img, path: Path) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    img.save(tmp, "PNG")
    os.replace(tmp, path)


def set_song_cover(slug: str, rel: str = COVER_REL, force: bool = False, tries: int = 8) -> bool:
    """Set only song.json["cover"], re-reading the file right before an atomic replace.

    Other jobs update song.json (stage records), so the file is read, changed in memory and
    replaced only if it did not change in between; a newer write makes us start over.
    Returns True if the file was changed. Refuses to replace a different, user-set cover
    unless force=True.
    """
    p = config.song_dir(slug) / "song.json"
    for _ in range(tries):
        raw = p.read_text(encoding="utf-8")
        song = json.loads(raw)
        cur = song.get("cover")
        if cur == rel:
            return False
        if cur and not force:
            raise CoverError(f"{slug}: song.json already has cover {cur!r}; use --force to replace it")
        song["cover"] = rel
        tmp = p.with_name(f"song.json.cover-{os.getpid()}.tmp")
        tmp.write_text(json.dumps(song, indent=1, ensure_ascii=False), encoding="utf-8")
        try:
            if p.read_text(encoding="utf-8") != raw:
                continue
            os.replace(tmp, p)
            return True
        except PermissionError:          # another process has it open for a moment (Windows)
            time.sleep(0.5)
        finally:
            if tmp.exists():
                tmp.unlink()
    raise CoverError(f"{slug}: could not update song.json (kept changing / locked)")


def pick(slug: str, n: int, force: bool = False) -> Path:
    """Copy candidate_<n>.png to cover.png, record it in meta.json and set song.json cover."""
    d = cover_dir(slug)
    src = d / f"candidate_{n}.png"
    if not src.exists():
        have = _existing_numbers(d)
        raise CoverError(f"{slug}: no candidate_{n}.png (have {have or 'none'})")
    cur = json.loads((config.song_dir(slug) / "song.json").read_text(encoding="utf-8")).get("cover")
    if cur and cur != COVER_REL and not force:
        raise CoverError(f"{slug}: song.json already has cover {cur!r}; use --force to replace it")
    from PIL import Image

    with Image.open(src) as im:
        im.load()
        if im.size[0] != im.size[1]:
            raise CoverError(f"{src} is not square")
        img = im.convert("RGB")
    out = d / "cover.png"
    _save_png(img, out)
    meta = load_meta(slug)
    meta["picked"] = n
    meta["picked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    config.save_json(d / "meta.json", meta)
    set_song_cover(slug, COVER_REL, force=force)
    return out


def write_candidates(slug: str, images: list, seeds: list[int], spec: dict, steps: int,
                     extra: dict | None = None) -> list[int]:
    """Save images as the next candidate numbers, append them to meta.json, write prompt.txt."""
    d = cover_dir(slug)
    d.mkdir(parents=True, exist_ok=True)
    start = (max(_existing_numbers(d)) if _existing_numbers(d) else 0) + 1
    meta = load_meta(slug)
    meta.update({"slug": slug, "model": MODEL_REPO, "variant": "fp16", "license": MODEL_LICENSE,
                 "size": SIZE, "concept": spec["concept"]})
    nums = []
    for i, (img, seed) in enumerate(zip(images, seeds)):
        n = start + i
        _save_png(img, d / f"candidate_{n}.png")
        rec = {"n": n, "file": f"candidate_{n}.png", "seed": seed, "steps": steps,
               "guidance_scale": GUIDANCE, "prompt": spec["prompt"], "source": spec["source"],
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        rec.update(extra or {})
        meta["candidates"] = [c for c in meta.get("candidates", []) if c.get("n") != n] + [rec]
        nums.append(n)
    config.save_json(d / "meta.json", meta)
    (d / "prompt.txt").write_text(
        f"concept: {spec['concept']}\n\nprompt:\n{spec['prompt']}\n\nnegative prompt (inactive at guidance 0):\n"
        f"{spec['negative_prompt']}\n", encoding="utf-8")
    return nums


# --------------------------------------------------------------------------- model
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(model_dir: Path = MODEL_DIR) -> dict:
    files = []
    for p in sorted(model_dir.rglob("*")):
        if p.is_file() and ".cache" not in p.relative_to(model_dir).parts and p.name != "MANIFEST.json":
            files.append({"path": p.relative_to(model_dir).as_posix(), "bytes": p.stat().st_size,
                          "sha256": _sha256(p)})
    revision = None
    for m in (model_dir / ".cache" / "huggingface" / "download").rglob("*.metadata"):
        first = m.read_text(encoding="utf-8").splitlines()[:1]
        if first:
            revision = first[0].strip()
            break
    man = {"repo": MODEL_REPO, "revision": revision, "license": MODEL_LICENSE,
           "license_url": f"https://huggingface.co/{MODEL_REPO}/blob/main/LICENSE.md",
           "downloaded": time.strftime("%Y-%m-%d %H:%M:%S"), "anonymous": True,
           "total_bytes": sum(f["bytes"] for f in files), "files": files}
    config.save_json(model_dir / "MANIFEST.json", man)
    return man


def download_model(model_dir: Path = MODEL_DIR) -> dict:
    """Anonymous download of the fp16 safetensors + configs only (no token, no telemetry)."""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_REPO, local_dir=str(model_dir), allow_patterns=ALLOW_PATTERNS, token=False)
    return write_manifest(model_dir)


def check_model(model_dir: Path = MODEL_DIR) -> None:
    man = model_dir / "MANIFEST.json"
    if not man.exists():
        raise CoverError(f"model not found at {model_dir}; run `rb3f cover --download-model`")
    for f in json.loads(man.read_text(encoding="utf-8"))["files"]:
        p = model_dir / f["path"]
        if not p.exists() or p.stat().st_size != f["bytes"]:
            raise CoverError(f"model file {p} missing or wrong size (see MANIFEST.json)")
    bad = [p for p in model_dir.rglob("*") if p.suffix in (".bin", ".ckpt", ".pt", ".pth", ".pkl")]
    if bad:
        raise CoverError(f"refusing to run with pickle weights present: {bad}")


# --------------------------------------------------------------------------- GPU renderer
_ST_DTYPES = {"F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64", "I64": "int64",
              "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def iter_safetensors(path: Path):
    """Yield (name, tensor) from a .safetensors file using ordinary reads (no mmap, no pickle).

    Format: u64 little-endian header size, JSON header {name: {dtype, shape, data_offsets}},
    then the raw little-endian tensor bytes.
    """
    import struct

    import torch

    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 100_000_000:
            raise CoverError(f"{path}: implausible safetensors header")
        header = json.loads(f.read(n).decode("utf-8"))
        base = 8 + n
        items = sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                       key=lambda kv: kv[1]["data_offsets"][0])
        for name, info in items:
            start, end = info["data_offsets"]
            dtype = getattr(torch, _ST_DTYPES[info["dtype"]])
            f.seek(base + start)
            buf = bytearray(end - start)
            if f.readinto(buf) != len(buf):
                raise CoverError(f"{path}: truncated at {name}")
            t = torch.frombuffer(buf, dtype=dtype) if buf else torch.empty(0, dtype=dtype)
            yield name, t.reshape(info["shape"])


def _load_module(make: Callable, weights: Path, dtype: str = "float16"):
    """Build a model with empty (meta) weights and fill it from a .safetensors file.

    diffusers'/transformers' loaders and safetensors' safe_open memory-map the file; on this PC,
    with the batch holding most of the RAM, touching the 5 GB UNet mapping crashed the process
    (Windows access violation). Plain reads (iter_safetensors) need only the model's own memory.
    """
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device

    with init_empty_weights():
        model = make()
    dt = getattr(torch, dtype)
    known = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    for k, t in iter_safetensors(weights):
        if k not in known:
            if k.endswith("position_ids"):      # old checkpoints store this non-persistent buffer
                continue
            raise CoverError(f"{weights.name}: unexpected weight {k}")
        set_module_tensor_to_device(model, k, "cpu", value=t, dtype=dt if t.is_floating_point() else None)
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if left:
        raise CoverError(f"{weights.name}: weights missing for {left[:5]}")
    return model.eval()


def available_commit_gb() -> float | None:
    """Memory the system can still commit (RAM + page file), in GB; None if unknown."""
    if os.name == "nt":
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = _MS()
        m.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullAvailPageFile / 1e9
        return None
    try:
        import psutil

        return psutil.virtual_memory().available / 1e9
    except ImportError:
        return None


def _is_oom(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


class TurboRenderer:
    """SDXL-Turbo in three low-VRAM phases (text encoders -> UNet -> VAE); see module doc."""

    def __init__(self, model_dir: Path = MODEL_DIR, offload: str = "sequential", log: Callable = print,
                 min_free_mb: int = 1200, model_offload_free_mb: int = 7000, retries: int = 6,
                 pause_s: float = 45.0, wait_max_s: float = 1800.0):
        check_model(model_dir)
        self.model_dir, self.offload, self.log = model_dir, offload, log
        self.min_free_mb, self.model_offload_free_mb = min_free_mb, model_offload_free_mb
        self.retries, self.pause_s, self.wait_max_s = retries, pause_s, wait_max_s
        self.unet_pipe = None
        self.unet_mode = None
        self.vae = None

    # -- helpers
    @staticmethod
    def _free_mb() -> int:
        import torch

        free, _total = torch.cuda.mem_get_info()
        return int(free // (1 << 20))

    def _release(self) -> None:
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _wait_for_vram(self, need_mb: int) -> None:
        t0 = time.time()
        while True:
            free = self._free_mb()
            if free >= need_mb:
                return
            if time.time() - t0 > self.wait_max_s:
                raise CoverError(f"GPU never had {need_mb} MB free (now {free} MB)")
            self.log(f"waiting for GPU memory: {free} MB free, want {need_mb} MB")
            time.sleep(min(30.0, self.pause_s))

    def _retry(self, what: str, fn: Callable, on_oom: Callable | None = None):
        for attempt in range(self.retries + 1):
            self._wait_for_vram(self.min_free_mb)
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 - only OOM is retried
                if not _is_oom(e) or attempt == self.retries:
                    raise
                self.log(f"{what}: out of GPU memory (attempt {attempt + 1}); pausing {self.pause_s:.0f}s")
                self._release()
                if on_oom:
                    on_oom()
                time.sleep(self.pause_s * (1 + attempt))
            finally:
                self._release()

    def _wait_for_ram(self, need_gb: float) -> None:
        """Wait until the system can commit `need_gb` more (the batch's RAM use swings a lot)."""
        t0 = time.time()
        while True:
            avail = available_commit_gb()
            if avail is None or avail >= need_gb:
                return
            if time.time() - t0 > self.wait_max_s:
                raise CoverError(f"system memory never had {need_gb} GB to spare (now {avail:.1f} GB)")
            self.log(f"waiting for system memory: {avail:.1f} GB can be committed, want {need_gb} GB")
            time.sleep(min(30.0, self.pause_s))

    # -- phase 1: prompts -> embeddings (CPU, fp16; no hooks, so freeing is clean)
    def encode(self, prompts: list[str]) -> list[tuple[Any, Any]]:
        import torch
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

        from transformers import CLIPTextConfig

        d = self.model_dir
        hidden: list[list] = [[] for _ in prompts]
        pooled: list = [None] * len(prompts)
        # one encoder at a time; on the GPU (fp16) when there is room, else on the CPU in fp32
        # (fp16 matmuls on this CPU are painfully slow)
        for sub, cls, need_mb in (("text_encoder", CLIPTextModel, 1200), ("text_encoder_2", CLIPTextModelWithProjection, 2800)):
            tok = CLIPTokenizer.from_pretrained(str(d / sub.replace("text_encoder", "tokenizer")))
            self._wait_for_ram(3.5)
            enc = _load_module(lambda: cls(CLIPTextConfig.from_pretrained(str(d / sub))), d / sub / "model.fp16.safetensors")
            dev = "cuda" if torch.cuda.is_available() and self._free_mb() >= need_mb + self.min_free_mb else "cpu"
            enc = enc.to(dev) if dev == "cuda" else enc.float()
            t0 = time.time()
            try:
                with torch.inference_mode():
                    for i, pr in enumerate(prompts):  # same as StableDiffusionXLPipeline.encode_prompt
                        ids = tok(pr, padding="max_length", max_length=tok.model_max_length, truncation=True,
                                  return_tensors="pt").input_ids.to(dev)
                        res = enc(ids, output_hidden_states=True)
                        if res[0].ndim == 2:
                            pooled[i] = res[0].float().cpu().clone()   # text_embeds of the projection encoder
                        hidden[i].append(res.hidden_states[-2].float().cpu().clone())
            except Exception as e:  # noqa: BLE001
                if dev != "cuda" or not _is_oom(e):
                    raise
                self.log(f"{sub}: out of GPU memory; encoding on the CPU")
                enc = enc.to("cpu").float()
                self._release()
                with torch.inference_mode():
                    for i, pr in enumerate(prompts):
                        ids = tok(pr, padding="max_length", max_length=tok.model_max_length, truncation=True,
                                  return_tensors="pt").input_ids
                        res = enc(ids, output_hidden_states=True)
                        if res[0].ndim == 2:
                            pooled[i] = res[0].float().clone()
                        hidden[i] = hidden[i][:1] if sub == "text_encoder_2" else []
                        hidden[i].append(res.hidden_states[-2].float().clone())
            finally:
                del enc
                self._release()
            self.log(f"{sub}: {len(prompts)} prompt(s) on {dev} in {time.time() - t0:.1f}s")
        return [(torch.cat(h, dim=-1), p) for h, p in zip(hidden, pooled)]

    # -- phase 2: UNet
    def _read_unet(self):
        from diffusers import UNet2DConditionModel

        udir = self.model_dir / "unet"
        return _load_module(lambda: UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(str(udir))),
                            udir / "diffusion_pytorch_model.fp16.safetensors")

    def _load_unet(self, mode: str) -> None:
        import torch
        from diffusers import StableDiffusionXLPipeline

        if self.unet_pipe is None:
            self._wait_for_ram(6.5)
            unet = self._read_unet()
            self.unet_pipe = StableDiffusionXLPipeline.from_pretrained(
                str(self.model_dir), unet=unet, vae=None, text_encoder=None, text_encoder_2=None, tokenizer=None,
                tokenizer_2=None, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
            self.unet_pipe.set_progress_bar_config(disable=True)
        elif self.unet_mode == mode:
            return
        else:
            self.unet_pipe.remove_all_hooks()
            self.unet_pipe.unet.to("cpu")
        if mode == "model":
            self.unet_pipe.enable_model_cpu_offload()
        else:
            self.unet_pipe.enable_sequential_cpu_offload()
        self.unet_mode = mode
        self.log(f"UNet offload mode: {mode}")

    def _choose_mode(self) -> str:
        if self.offload in ("model", "sequential"):
            return self.offload
        return "model" if self._free_mb() >= self.model_offload_free_mb else "sequential"

    def latents(self, embeds, seed: int, steps: int):
        import torch

        # Re-decided before every image (the UNet is back on the CPU between calls, so free VRAM is
        # what other jobs leave): whole-UNet offload only while the GPU is nearly idle. Once on
        # sequential offload we stay there for the rest of the run.
        if self.unet_mode != "sequential":
            mode = self._choose_mode()
            if mode != self.unet_mode:
                self._load_unet(mode)

        def run():
            pe, pooled = embeds
            g = torch.Generator("cpu").manual_seed(int(seed))
            with torch.inference_mode():
                res = self.unet_pipe(prompt_embeds=pe.to(torch.float16), pooled_prompt_embeds=pooled.to(torch.float16),
                                     num_inference_steps=steps, guidance_scale=GUIDANCE, height=SIZE, width=SIZE,
                                     generator=g, output_type="latent")
            return res.images.detach().to("cpu")

        def downgrade():
            if self.unet_mode != "sequential":
                self._load_unet("sequential")
        return self._retry("unet", run, on_oom=downgrade)

    # -- phase 3: VAE (fp32, tiled)
    def decode(self, latents):
        import numpy as np
        import torch
        from diffusers import AutoencoderKL
        from PIL import Image

        if self.vae is None:
            vdir = self.model_dir / "vae"
            self.vae = _load_module(lambda: AutoencoderKL.from_config(AutoencoderKL.load_config(str(vdir))),
                                    vdir / "diffusion_pytorch_model.fp16.safetensors").to(torch.float32)
            self.vae.enable_tiling()
            self.vae.enable_slicing()
            # SDXL's VAE only tiles above 1024 px; use 256 px tiles so a 512 px decode stays small
            self.vae.tile_sample_min_size = 256
            self.vae.tile_latent_min_size = 32

        def run(device: str):
            self.vae.to(device)
            try:
                with torch.inference_mode():
                    lat = latents.to(device, torch.float32) / self.vae.config.scaling_factor
                    img = self.vae.decode(lat).sample
            finally:
                self.vae.to("cpu")
            arr = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            return Image.fromarray(np.ascontiguousarray(arr))

        if torch.cuda.is_available() and self._free_mb() >= 2500:
            try:
                return run("cuda")
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                self.log("VAE: out of GPU memory, decoding on CPU")
            finally:
                self._release()
        return run("cpu")

    def render(self, embeds, seed: int, steps: int):
        img = self.decode(self.latents(embeds, seed, steps))
        self._release()
        return img

    def close(self) -> None:
        if self.unet_pipe is not None:
            try:
                self.unet_pipe.remove_all_hooks()
            except Exception:  # noqa: BLE001
                pass
        self.unet_pipe = self.vae = None
        self.unet_mode = None
        self._release()


# --------------------------------------------------------------------------- orchestration
def queued_slugs() -> list[str]:
    p = config.INPUT / "queue_meta.json"
    if not p.exists():
        return []
    return [e["slug"] for e in json.loads(p.read_text(encoding="utf-8")) if e.get("slug")]


def generate(slugs: list[str], prompt: str | None = None, seed: int | None = None,
             candidates: int = DEFAULT_CANDIDATES, steps: int = DEFAULT_STEPS, force: bool = False,
             renderer_factory: Callable[[], Any] | None = None, log: Callable = print) -> dict:
    """Generate `candidates` images per song, pick the first new one. Returns a summary dict.

    `renderer_factory` returns an object with encode(prompts) and render(embeds, seed, steps)
    (and optionally close()); tests pass a fake, the default is TurboRenderer.
    """
    if not 1 <= steps <= 4:
        raise CoverError("SDXL-Turbo uses 1-4 steps")
    if candidates < 1:
        raise CoverError("--candidates must be >= 1")
    jobs, skipped = [], []
    for slug in slugs:
        sj = config.song_dir(slug) / "song.json"
        if not sj.exists():
            skipped.append(slug)
            log(f"{slug}: no song folder/song.json yet; skipped")
            continue
        song = json.loads(sj.read_text(encoding="utf-8"))
        spec = build_prompt(slug, song, prompt)
        d = cover_dir(slug)
        nums = _existing_numbers(d) if d.exists() else []
        base = seed if seed is not None else default_seed(slug) + (max(nums) if nums else 0)
        jobs.append((slug, spec, [base + k for k in range(candidates)]))
    summary: dict[str, Any] = {"done": {}, "skipped": skipped, "failed": {}}
    if not jobs:
        return summary
    renderer = (renderer_factory or TurboRenderer)()
    try:
        t0 = time.time()
        embeds = renderer.encode([spec["prompt"] for _s, spec, _seeds in jobs])
        log(f"encoded {len(jobs)} prompt(s) in {time.time() - t0:.1f}s")
        for (slug, spec, seeds), emb in zip(jobs, embeds):
            try:
                imgs, secs = [], []
                for sd in seeds:
                    t1 = time.time()
                    imgs.append(renderer.render(emb, sd, steps))
                    secs.append(round(time.time() - t1, 1))
                nums = write_candidates(slug, imgs, seeds, spec, steps,
                                        extra={"offload": getattr(renderer, "unet_mode", None)})
                pick(slug, nums[0], force=force)
                summary["done"][slug] = {"candidates": nums, "picked": nums[0], "seeds": seeds, "seconds": secs}
                log(f"{slug}: candidates {nums} (seeds {seeds}, {secs} s) -> picked {nums[0]}")
            except Exception as e:  # noqa: BLE001 - one bad song must not stop --all
                summary["failed"][slug] = f"{type(e).__name__}: {e}"
                log(f"{slug}: FAILED {type(e).__name__}: {e}")
    finally:
        if hasattr(renderer, "close"):
            renderer.close()
    return summary


def contact_sheet(slugs: list[str], out: Path, cols: int = 5, tile: int = 256) -> Path:
    """Grid of every chosen cover.png with its slug underneath (Pillow only)."""
    from PIL import Image, ImageDraw

    from .build import _font

    items = [(s, cover_dir(s) / "cover.png") for s in slugs if (cover_dir(s) / "cover.png").exists()]
    if not items:
        raise CoverError("no chosen covers to put on a sheet")
    pad, label = 12, 30
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (pad + cols * (tile + pad), pad + rows * (tile + label + pad)), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    font = _font(15, bold=True)
    for i, (slug, p) in enumerate(items):
        x = pad + (i % cols) * (tile + pad)
        y = pad + (i // cols) * (tile + label + pad)
        with Image.open(p) as im:
            sheet.paste(im.convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
        text = slug
        while d.textlength(text, font=font) > tile and len(text) > 4:
            text = text[:-2] + "…"
        d.text((x + (tile - d.textlength(text, font=font)) / 2, y + tile + 7), text, font=font, fill=(230, 230, 235))
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_png(sheet, out)
    return out


# --------------------------------------------------------------------------- CLI
def _cmd(args) -> int:
    args.slug = args.slugs[0] if args.slugs else None
    if args.download_model:
        man = download_model()
        print(f"downloaded {len(man['files'])} files, {man['total_bytes'] / 1e9:.2f} GB -> {MODEL_DIR}")
        return 0
    if args.sheet:
        slugs = list(args.slugs) or queued_slugs()
        out = Path(args.out) if args.out else config.DIST / "covers_contact_sheet.png"
        print(contact_sheet(slugs, out))
        return 0
    if args.all:
        slugs = [s for s in queued_slugs() if args.force or not (cover_dir(s) / "cover.png").exists()]
    elif args.slugs:
        slugs = list(args.slugs)          # several slugs share one model load
    else:
        print("give a slug or --all")
        return 2
    if args.pick is not None:
        if len(args.slugs) != 1:
            print("--pick needs exactly one slug")
            return 2
        print(pick(args.slug, args.pick, force=args.force))
        return 0
    if args.dry_run:
        for s in slugs:
            sj = config.song_dir(s) / "song.json"
            if not sj.exists():
                print(f"{s}: (no song.json; would skip)")
                continue
            try:
                spec = build_prompt(s, json.loads(sj.read_text(encoding="utf-8")), args.prompt)
            except CoverError as e:
                print(f"{s}: REJECTED {e}")
                continue
            print(f"{s} [{spec['source']}]: {spec['concept']}\n  {spec['prompt']}")
        return 0
    def log(msg):
        print(msg, flush=True)

    res = generate(slugs, prompt=args.prompt, seed=args.seed, candidates=args.candidates, steps=args.steps,
                   force=args.force, log=log,
                   renderer_factory=lambda: TurboRenderer(offload=args.offload, log=log))
    if res["skipped"]:
        print("skipped (no song folder): " + ", ".join(res["skipped"]))
    if res["failed"]:
        print("failed: " + "; ".join(f"{k}: {v}" for k, v in res["failed"].items()))
        return 1
    return 0


def register(sub) -> None:
    p = sub.add_parser("cover", help="AI album cover with SDXL-Turbo (songs/<slug>/cover/)")
    p.add_argument("slugs", nargs="*", metavar="slug")
    p.add_argument("--all", action="store_true", help="every queued song that has no cover.png yet")
    p.add_argument("--prompt", help="custom subject text (still checked against the content rules)")
    p.add_argument("--seed", type=int, help="first seed (candidate k uses seed+k)")
    p.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="1-4 (default %(default)s)")
    p.add_argument("--pick", type=int, help="re-pick existing candidate N (no generation)")
    p.add_argument("--force", action="store_true", help="with --all: redo songs that have a cover; replace a "
                   "song.json cover that is not ours")
    p.add_argument("--offload", choices=["sequential", "auto", "model"], default="sequential",
                   help="sequential (default; ~1 GB VRAM, slow), auto (whole-UNet offload while >= 7 GB is free), model")
    p.add_argument("--dry-run", action="store_true", help="print the prompts only")
    p.add_argument("--sheet", action="store_true", help="write the contact sheet (dist/covers_contact_sheet.png)")
    p.add_argument("--out", help="contact sheet path")
    p.add_argument("--download-model", action="store_true", help="fetch the SDXL-Turbo fp16 weights + MANIFEST")
    p.set_defaults(func=_cmd)
