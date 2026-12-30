# Second recogniser: Qwen3-ASR-1.7B (evaluation notes)

Status: evaluated 2026-12-30; **wired** into the recognition path (VOCALS_NOTES §17). Worker: `rb3f/vocals/asr2_worker.py`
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
  one tensor at a time (`loader: "plain"`, default; ~15 s, never failed in the ~28 loads since).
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
* GPU: needs ~5.7 GiB free (peak allocated 4,688–4,864 MiB, reserved 5,172–5,684 MiB over 24
  runs, batch 1); `common.wait_for_gpu(5800)` before launching it is about right. Model load 10–25 s.
* `batch_size: 4` gave word-for-word the same output as batch 1 on 4 clips (peak 5.1 GB allocated),
  so batching is safe when the GPU is free.
* tested paths: forced language (`en`), auto-detect (`null`, language parsed from the model's
  `language X<asr_text>` header), stdin context, batch 1 and 4. **Not tested:** CPU fallback
  (needs ~9.5 GB host RAM in float32; the machine had < 1 GB free), the `hf` loader beyond the 2
  failed loads, non-English songs.

## 3. Evaluation

**Method.** Same clips Whisper saw (`asr_raw.clips` of each song's stored `vocals.json`); three
inputs: *lead* = lead stem with the stored promoted backing spans mixed in exactly as
`pipeline.lead_signal` does (reconstruction check: a fresh Whisper run on it reproduced the stored
transcript's word count on 6 of 8 songs), *vocals* = full vocal stem (lead + backing), *mix* =
`audio/mix.wav`. Qwen: forced English, greedy, float16. Whisper "stored" = the transcript in
`vocals.json` (`asr_raw`, first pass only — language-search segments not included); Whisper
"rerun" = the production `asr_worker.py` with the production options on the same clips and inputs.
Ground truth: the owner's six lyric files (section headers dropped; parenthesised text optional —
matching it costs nothing, missing it costs nothing, a different word there counts as an
insertion) and the reference charts' PART VOCALS words for Starman and You're Welcome. One
normaliser for every system: lower case, punctuation off, contractions expanded (n't → not, 're →
are, ...), g-dropping restored, numbers spelled out, hyphens split, interjection spellings
collapsed (oh/ooh, whoa/woah, yeah/yea, ...). "noVoc" = the same WER with vocables (oh, ah, la, na,
mm, yeah, whoa, ...) removed from both sides — the pipeline re-times refrains from the pitch track,
so vocable runs matter less than content words. N = required reference words.

**Caveats.** baby_its_cold_outside is a duet whose second singer is mostly in the backing stem
(lead-stem deletions ~160 for both systems). great_balls_of_fire_live is a live recording scored
against text that may be the studio words — treat its numbers with suspicion. twist_and_shout's
file has 113 parenthesised (optional) words, so its WER rests on 189 required words. The
optional-word rule slightly favours the *vocals* and *mix* inputs (backing words that match
optional text are free). Total: 8 songs, 2,573 required words — small; differences of ~0.01 are
noise.

### 3.1 WER (S / D / I)

| song | N | Whisper stored, lead | Qwen lead | Qwen vocals | Qwen mix | Whisper rerun vocals | Whisper rerun mix |
|---|---|---|---|---|---|---|---|
| baby_its_cold_outside (duet) | 394 | 0.470 (24/161/0) | 0.454 (10/169/0) | 0.325 (65/59/4) | 0.297 (51/57/9) | 0.256 (53/44/4) | 0.282 (62/44/5) |
| little_talks | 331 | 0.066 (16/4/2) | 0.079 (21/3/2) | 0.045 (11/3/1) | 0.124 (32/5/4) | 0.051 (12/4/1) | 0.066 (18/0/4) |
| where_you_are | 424 | 0.104 (20/21/3) | 0.087 (13/24/0) | 0.078 (21/11/1) | 0.106 (22/19/4) | 0.094 (23/14/3) | 0.083 (15/16/4) |
| great_balls_of_fire_live (live!) | 201 | 0.144 (16/4/9) | 0.095 (9/5/5) | 0.100 (12/6/2) | 0.134 (14/5/8) | 0.159 (13/4/15) | 0.104 (9/3/9) |
| dont_stop_believin | 191 | 0.136 (15/0/11) | 0.052 (8/0/2) | 0.099 (12/0/7) | 0.110 (15/3/3) | 0.136 (13/0/13) | 0.136 (18/2/6) |
| twist_and_shout | 189 | 0.132 (14/3/8) | 0.106 (9/5/6) | 0.106 (10/4/6) | 0.127 (10/5/9) | 0.714 (35/1/99) | 0.190 (15/5/16) |
| test_starman (reference chart) | 435 | 0.970 (32/27/363) | 0.329 (28/115/0) | 0.306 (24/109/0) | 0.313 (23/110/3) | 0.970 (29/26/367) | 0.678 (20/23/252) |
| test_yourewelcome (reference chart) | 408 | 0.100 (29/9/3) | 0.108 (32/9/3) | 0.105 (30/10/3) | 0.120 (33/12/4) | 0.135 (30/9/16) | 0.125 (31/11/9) |

Pooled (WER / noVoc):

| set | Whisper stored lead | Qwen lead | Qwen vocals | Qwen mix | Whisper rerun vocals | Whisper rerun mix |
|---|---|---|---|---|---|---|
| owner files, 6 songs (N 1730) | 0.191 / 0.187 | 0.168 / 0.166 | **0.136 / 0.134** | 0.159 / 0.157 | 0.203 / 0.142 | 0.145 / 0.138 |
| owner without the live song (N 1529) | 0.198 / 0.194 | 0.178 / 0.177 | **0.141 / 0.139** | 0.162 / 0.162 | 0.209 / 0.145 | 0.150 / 0.144 |
| owner without live and duet (N 1135) | 0.103 / 0.097 | 0.082 / 0.081 | **0.077 / 0.074** | 0.115 / 0.115 | 0.192 / 0.106 | 0.105 / 0.097 |
| reference charts, 2 songs (N 843) | 0.549 / 0.129 | 0.222 / 0.127 | 0.209 / **0.111** | 0.219 / 0.124 | 0.566 / 0.144 | 0.410 / 0.125 |
| all 8 (N 2573) | 0.309 / 0.170 | 0.186 / 0.154 | **0.160 / 0.127** | 0.179 / 0.147 | 0.322 / 0.143 | 0.232 / 0.134 |

Reading it:
* same input (lead), Qwen is better on 6 of 8 songs, worse on little_talks and You're Welcome by
  ~0.01; content-word WER (noVoc) 0.166 vs 0.187 on the owner files, a tie on the reference songs;
* Whisper's big numbers are **runaway insertions** (vocable loops on Starman, 99 inserted words on
  twist_and_shout's full vocal stem). Qwen never ran away: its own repetition collapse fired on 8
  of 195 clips, which shows up instead as deletions in long refrains (Starman D 115);
* the full vocal stem is the best input for Qwen (owner 0.136); Whisper on the same stem
  hallucinates (0.203), Whisper on the mix is close to Qwen on vocals in content words
  (0.138 vs 0.134);
* **Whisper is not reproducible run to run**: the rerun on the identical lead audio and options
  matched the stored transcript on 6 songs, differed slightly on great_balls (I 9→8) and added a
  93-word loop on dont_stop_believin (WER 0.136 → 0.654).

### 3.2 Disagreement as a detector of Whisper errors

Whisper (stored, lead) and Qwen are aligned word by word; each alignment column is "agree" (same
word) or "disagree" (different word or a word on one side only). Whisper errors = its S + D + I
against the reference; a Whisper deletion counts as detected when Qwen has that word right in a
disagreement column. "After review" = WER left if every flagged column were fixed by a person
(agreed-but-wrong words plus words both missed).

| pairing (owner files, 6 songs) | flagged columns | agreed but wrong | precision | recall | combo WER | after review |
|---|---|---|---|---|---|---|
| Whisper lead vs Qwen lead | 9.8 % | 2.9 % | 0.63 | 0.32 | 0.173 | 0.149 |
| **Whisper lead vs Qwen vocals** | 17.1 % | 3.2 % | 0.58 | 0.57 | 0.138 | **0.078** |
| Whisper lead vs Qwen mix | 20.9 % | 2.8 % | 0.53 | 0.60 | 0.152 | 0.071 |
| Whisper vocals vs Qwen vocals | 20.3 % | 4.0 % | 0.62 | 0.71 | 0.174 | 0.077 |
| *control:* Whisper lead vs Whisper rerun vocals | 19.4 % | 5.4 % | 0.50 | 0.46 | 0.198 | 0.117 |
| *control:* Whisper lead vs Whisper rerun mix | 16.5 % | 4.0 % | 0.61 | 0.54 | 0.138 | 0.086 |

Per song, Whisper lead vs Qwen vocals: baby P 0.56 / R 0.50 (43 % flagged — the duet), little_talks
0.68 / 0.86, where_you_are 0.65 / 0.52, great_balls 0.81 / 0.59, dont_stop 0.73 / 0.92,
twist_and_shout 0.35 / 0.60, Starman 0.81 / 0.91 (61 % flagged: the vocable loops),
You're Welcome 0.50 / 0.17 (3 % flagged; 26 words both wrong — the two agree on the same errors).
In disagreement columns over all 8 songs: Whisper wrong only 535, Qwen wrong only 206, both 36,
neither 18; in agreement columns 3.9 % are both wrong (84 of 2,180).

Points:
* where the two agree, they are right ~97 % of the time; with a second *Whisper* pass the
  agreed-but-wrong share is higher (4.0–5.4 %, 18 % including vocable loops) — Qwen's errors are
  more independent of Whisper's;
* much of the detection power comes from the **second input** (full stem / mix), not only from the
  second model: Whisper-on-mix as the second opinion reaches P 0.61 / R 0.54 / after-review 0.086,
  close to Qwen-on-vocals (0.58 / 0.57 / 0.078). Qwen's advantages are fewer shared errors, no
  runaway loops, and better text on its own;
* the simple combination (agree → take it; disagree → higher word probability; a lone word kept if
  p ≥ 0.5) gives 0.138 — the same as Qwen-on-vocals alone (0.136). Voting adds nothing over taking
  Qwen's text; the value of running both is the flag list (~17 % of words, about 58 % of them real
  Whisper errors, catching ~57 % of Whisper's errors).

### 3.3 Confidence

| system | words | wrong | AUC (wrong word has lower p) | error rate when p < 0.5 | error rate when p ≥ 0.9 |
|---|---|---|---|---|---|
| Whisper stored, lead | 2841 | 565 | 0.82 | 0.51 (n 92) | 0.16 (n 2395) |
| Qwen lead | 2345 | 148 | 0.83 | 0.77 (n 13) | 0.03 (n 2091) |
| Qwen vocals | 2475 | 209 | 0.82 | 0.64 (n 36) | 0.05 (n 2179) |

Whisper's AUC is helped by its low-probability vocable loops; on words it is sure of it is still
wrong 16 % of the time. Qwen's high-confidence words are wrong 3–5 % of the time, but it is
rarely unsure (0.5–1.5 % of words below 0.5), so its probability does not find many errors either.

### 3.4 Word timing

Qwen3-ASR gives **no timestamps** without the separate Qwen3-ForcedAligner-0.6B (not downloaded;
the README calls it a speech aligner, 11 languages). The worker's spread-out estimates, compared
with the stored aligned words on words both got right (lead input): median |Δt| 0.31–1.08 s per
song, 16–50 % within 0.3 s — unusable as timing; Whisper's own word times against the same stored
words: 0.18–0.35 s, 46–79 % within 0.3 s. Qwen words must go through the CTC aligner.

### 3.5 Speed and memory (RTX 2070 shared with other jobs throughout; numbers vary 5×)

| | Qwen3-ASR-1.7B fp16 | Whisper large-v3 int8_float16 (production worker) |
|---|---|---|
| decode per minute of clipped audio, median (min–max over 24 runs) | 14.1 s (5.2–98) | 9.1 s (4.4–26) |
| model load | 14 s median (9–25), plain-read loader | 38 s median (21–118) |
| peak GPU memory | 4,688–4,864 MiB allocated, 5,172–5,684 MiB reserved (torch counters) | not measured by its worker (~3 GB per VOCALS_NOTES) |
| per song (2–3.3 min of clips) | 30–60 s typical | 45–170 s typical (load-dominated) |

## 4. Recommendation

**Run both and flag, with Qwen on the full vocal stem as the preferred word source.** On the
owner's files Qwen on the full vocal stem cuts WER from 0.191 to 0.136 (content words 0.187 →
0.134; 0.103 → 0.077 without the duet and the live song), never produces Whisper's runaway
insertions, and is deterministic; on the two reference songs it is a tie on content words (0.127
vs 0.129 lead, 0.111 on vocals). It should not *replace* Whisper outright: it has no timestamps
or segment structure (the CTC aligner must place every word), its repetition collapse deletes
long refrains, the language-search machinery is Whisper's, and the gain over simply re-running
Whisper on the mix is modest (content words 0.134 vs 0.138). Running both and flagging the
disagreements marks ~17 % of words, of which ~58 % are real Whisper errors, and catches ~57 % of
them; where both agree the text is right ~97 % of the time. Cost: one more model (4.7 GB disk,
~5.5 GB VRAM), ~1 minute per song. Small sample: 8 songs, ~2,600 words.
