# AI covers (`rb3f cover`)

Each song can carry an over-the-top AI cover made locally with **SDXL-Turbo**
(`stabilityai/sdxl-turbo`, fp16 safetensors in `models/sdxl-turbo`, hashes in its `MANIFEST.json`).
Licence: Stability AI Non-Commercial Research Community License. Fine for this private,
personal project; not for anything sold or published commercially.

## Commands

    rb3f cover <slug> [<slug> ...]       3 new candidates each (4 steps, guidance 0, 512x512), picks the first
    rb3f cover <slug> --seed 123 --candidates 4 --steps 2
    rb3f cover <slug> --prompt "a walrus conducting a thunderstorm"   # custom subject; rules still apply
    rb3f cover <slug> --pick 2           use candidate_2.png instead (no GPU)
    rb3f cover <slug> --dry-run          show the prompt
    rb3f cover --all [--force]           every song in input/queue_meta.json without cover/cover.png
    rb3f cover --sheet                   dist/covers_contact_sheet.png (every chosen cover + slug)
    rb3f cover --download-model          anonymous fetch of the fp16 weights + MANIFEST.json

Output: `songs/<slug>/cover/candidate_<n>.png` (numbers keep counting up across runs, nothing is
overwritten), `prompt.txt`, `meta.json` (seed/steps/model per candidate, `picked`), `cover.png`.
song.json gets `"cover": "cover/cover.png"` (only that key; the file is re-read right before an
atomic replace). A different cover already set in song.json is left alone unless `--force`.
`rb3f build` centre-crops and resizes it to onyx/cover.png at the next build; without a cover key
the build still draws the typographic `make_cover`.

## Concepts and content rules

Concepts live in `rb3f/cover_concepts.py` (slug -> one-line concept + prompt subject + extra names
to avoid). Songs without an entry get a fallback built from the title words and a genre scene.
The style suffix (`STYLE` in covers.py) adds the maximalist/cinematic look; keep the whole prompt
under ~75 CLIP tokens (subjects are ~25-40).

`check_prompt` rejects a prompt that names the song's artist (whole name and each listed name),
known performers, existing characters/franchises/brands, text-in-image words (text, logo, sign,
poster, album cover...), likeness phrases, and sexual/violent/hateful terms. Matching is whole-word
and accent/case-insensitive, so band names that are ordinary words (Queen, Journey, Muse) cannot
be used in that song's prompt at all. Write concepts with animals/objects, never people.

The negative prompt is recorded but SDXL-Turbo runs without classifier-free guidance (guidance 0),
so it has no effect; the deny-list and looking at the picks are the guard. Turbo still sometimes
paints letter-like squiggles on "neon" scenes: look at every pick and re-pick or re-roll.

Lessons from the first batch (Dec 2026): clothing words on animals ("flamingos in tuxedos",
"seagulls in suits") summon a human in a suit, so use bow ties or no clothes; "neon street" fills
the frame with fake shop lettering, so use a void or a racetrack; the subject named first wins and
secondary props are often dropped (clocks, ostrich legs, the sea creature), so lead with the thing
that must appear.

## GPU / memory

The RTX 2070 (8 GB) is shared with the stem-separation batch and the PC has 16 GB RAM, so the
renderer works in phases: the two text encoders, one at a time (GPU fp16 if there is room, else
CPU fp32 — CPU fp16 is very slow), encode all prompts and are freed; the UNet runs with sequential offload by default (layer by
layer, ~1 GB VRAM). `--offload auto` uses whole-UNet offload (5+ GB VRAM, ~30 s/image) while
>= 7 GB is free: only when the batch is NOT running. Windows lets CUDA spill into shared system
memory instead of raising out-of-memory, so a whole-UNet run that collides with a separation job
just crawls for both (seen once: killed after 6 min on one image). The VAE decodes in fp32 with 256 px tiles (fp16 SDXL VAE overflows to black), on GPU if
>= 2.5 GB is free else on CPU. Each call waits for 1.2 GB free VRAM, retries on OOM after a growing
pause (dropping to sequential offload), and empties the CUDA cache after every image.

Weights are read with `iter_safetensors` (plain file reads of the safetensors format) into empty
models, not with diffusers'/safetensors' memory-mapped loaders: with the batch holding most of the
RAM, touching the 5 GB UNet mapping crashed the process (Windows access violation, exit 139) every
time. Before the UNet load the renderer waits until the system can commit 6.5 GB. Expect ~8 GB of
process memory while rendering; with the batch running, sequential offload is ~1-2 min per image.

## Install notes

diffusers/transformers newer than 0.35 / 4.57 refuse torch < 2.6 at import time, and the main venv
pins torch 2.5.1+cu124, so these are pinned: diffusers 0.35.2, transformers 4.57.6,
huggingface-hub 0.36.2, tokenizers 0.22.2, accelerate 1.15.0, safetensors 0.8.0 (installed with
`uv pip install -c constraints` pinning torch/torchaudio/numpy).
