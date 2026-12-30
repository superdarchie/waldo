# Second recogniser: Qwen3-ASR-1.7B (evaluation notes)

Status: evaluated 2026-12-30, **not wired** into the pipeline. Worker: `rb3f/vocals/asr2_worker.py`
(new file, same request-file-in / JSON-on-stdout contract as `asr_worker.py`). No lyric or
transcript text appears in this file; numbers only.

## 1. Setup (Windows 10, RTX 2070 8 GB, works)

| item | value |
|---|---|
| model | `Qwen/Qwen3-ASR-1.7B`, revision `7278e1e70fe206f11671096ffdd38061171dd6e5`, Apache-2.0, not gated, downloaded anonymously |
| weights | `R:\models\qwen3-asr-1.7b` (2 safetensors shards + config/tokenizer/processor/chat-template JSON), 4.70 GB; sizes and SHA-256 in `MANIFEST.json` (both shards match the Hub's LFS SHA-256) |
| not downloaded | README, `.gitattributes`, `Qwen3-ForcedAligner-0.6B` (only needed for timestamps) |
| env | `R:\envs\asr2`, CPython 3.11.17, torch 2.5.1+cu124 (hard-linked from the uv cache), qwen-asr 0.0.6, transformers 4.57.6, accelerate 1.12.0, safetensors 0.8.0, huggingface-hub 0.36.2; 96 packages, 5.05 GB logical of which 4.97 GB are hard links into the uv cache (0.08 GB own) |
| precision | float16 on the GPU (Turing has no native bf16; fp16 output was sane, no NaNs/garbage) |

```
uv venv R:\envs\asr2 --python 3.11
uv pip install --python R:\envs\asr2\Scripts\python.exe "torch==2.5.1+cu124" --index-url https://download.pytorch.org/whl/cu124 --link-mode hardlink
uv pip install --python R:\envs\asr2\Scripts\python.exe qwen-asr "torch==2.5.1+cu124" --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match --link-mode hardlink
R:\envs\asr2\Scripts\python.exe -I -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B', revision='7278e1e70fe206f11671096ffdd38061171dd6e5', local_dir=r'R:\models\qwen3-asr-1.7b', token=False, allow_patterns=['*.safetensors','model.safetensors.index.json','config.json','generation_config.json','chat_template.json','preprocessor_config.json','tokenizer_config.json','vocab.json','merges.txt'])"
```

Windows caveats found:
* both `uv pip install` runs stopped once with "failed to remove directory `...\<pkg>.data`: used by
  another process" (sympy, numba); re-running the same command finished the install (`uv pip check`
  clean). Harmless leftovers: `site-packages\sympy-1.13.1.data` (man page), `numba-0.68.1.data\scripts`.
* **transformers' loader memory-maps the 4.2 GB shard, and reading the mapping intermittently died
  with an access violation** (2 of 3 early loads; host RAM had < 1 GB available, other jobs running).
  The worker therefore builds the model on the meta device and fills it with ordinary file reads,
  one tensor at a time (`loader: "plain"`, default; ~15 s, never failed in 40+ loads since).
* qwen-asr pulls in gradio/flask/fastapi (its demo CLI); unused but installed.

## 2. Worker interface (`rb3f/vocals/asr2_worker.py`, run as `R:\envs\asr2\Scripts\python.exe -I asr2_worker.py <request.json>`)

Request (JSON file): `audio_npy` (16 kHz mono float32 .npy, required), `model` (default
`R:\models\qwen3-asr-1.7b`), `device` (`cuda`/`cpu`), `dtype` (default float16 on cuda, float32 on
cpu), `language` (ISO code such as `en`, or a Qwen name; `null` = the model's own detection),
`clips` ([[t0, t1], ...] s, default whole file), `clip_languages`, `batch_size` (default 1),
`max_new_tokens` (256), `oom_retries` (4) / `oom_pause_s` (30), `cpu_fallback` (true),
`prompt_stdin` (read `{"initial_prompt": ...}` from stdin and pass it as Qwen's *context*; never
through a file), `loader` (`plain` default, `hf`).

Result (UTF-8 JSON on stdout only; stderr lines start `[asr2]` and carry counts/timings only):
`segments` — one per clip — with `t0`, `t1` (= clip bounds), `clip`, `lang` (ISO), `avg_logprob`
(mean token log-prob), `no_speech_prob`/`compression_ratio` = null, `temperature` 0,
`repetition_fixed` (the official runaway-repetition collapse fired; words truncated to the
collapsed length), `words` [{`w` (leading space, punctuation attached, as Whisper), `p` (mean token
probability), `t0`, `t1`, `t_est`: true}]; plus `clip_info`, `model`, `dtype`, `device`, `wall_s`,
`audio_s`, `peak_mem_mib`, `peak_reserved_mib`, `timestamps: "estimated"`.

Wiring notes for whoever plugs it in:
* **word times are estimates** (laid end to end over the clip's frames above p95 − 32 dB, by
  letter count). Re-align with the wav2vec2 CTC aligner over the whole clip; the current
  "keep unless the word moves > 1.2 s" guard in the Whisper path will reject many of them.
* one segment per clip: no recogniser segment/sentence cues for phrasing (punctuation is in the
  words, so sentence ends can be read from `.` `?` `!`).
* `words.words_from_asr`'s segment filter reads `compression_ratio` / `no_speech_prob`; they are
  null here — treat null as "pass".
* GPU: needs ~5.2–5.5 GB free (peak allocated 4.7–4.8 GB, reserved 5.0–5.5 GB); the existing
  `common.wait_for_gpu(5600)` before launching it is about right. Model load ~10–20 s.
