# Audio area: notes (models, installs, timings, evaluation)

Code: `rb3f/audio/` = `ingest.py` (`new`), `separate.py` + `sep_worker.py` (`separate`, stem
routing/materialisation), `beats.py` + `trim.py` (`beats`, lead-in handling), `transcribe.py`,
`drums.py`, `sections.py`, `chords.py` (`analyze`), `cli.py` (registration), `evaluate.py` and
`testprep.py` (test tooling, not part of the pipeline). All outputs follow DESIGN §3. Every time
value is in seconds of the padded audio (`audio/mix.wav`).

## 1. Models and exact versions

| Stage | Model / tool | Where it runs |
|---|---|---|
| 6 stems | **BS-Roformer-SW** (`BS-Roformer-SW.ckpt` + `BS-Roformer-SW.yaml`, 699 MB) via **audio-separator 0.49.2** | `R:\envs\sep` (py 3.11.17, torch 2.5.1+cu124, numpy 2.4.6, onnxruntime-gpu 1.32.0) |
| lead / backing vocals | `bs_roformer_karaoke_frazer_becruily.ckpt` (204 MB) on the vocals stem; backing = vocals - lead (so they always sum to the vocals stem) | same |
| drum pieces | `MDX23C-DrumSep-aufr33-jarredou.ckpt` (438 MB) on the drums stem: kick, snare, toms, hh, ride, crash | same |
| fallback 6 stems | `htdemucs_6s.yaml` (Demucs v4, MIT) through the same tool: `rb3f separate <slug> --model demucs`; also used automatically if the Roformer worker fails | same |
| beats / downbeats | **beat_this 1.1.0**, checkpoint `final0` (`beat_this-final0.ckpt`, 77 MB), fp32, minimal post-processing (no DBN, so no madmom) | main venv `R:\.venv` |
| drum transcription | **ADTOF-pytorch** git commit `85c192e78f716ea0b111cc8a5ee4a8f6a3a4f8a9` (Frame_RNN, bundled weights, 5 classes) | main venv |
| polyphonic notes | **basic-pitch 0.4.0**, ONNX model `nmp.onnx`, CPU onnxruntime 1.32.0 (installed `--no-deps` so no TensorFlow) | main venv |
| bass f0 | librosa 0.11 pYIN (11.025 kHz, hop 128, 30-360 Hz) | main venv |
| sections, chords, key, onsets, percussion clustering, lead-in classifier | own code (librosa 0.11, scikit-learn 1.9.1 KMeans) | main venv |

Weights live in `R:\models\audio-separator\` and `R:\models\torch\hub\checkpoints\` (TORCH_HOME is
set to `R:\models\torch` by `rb3f.audio`). Everything was fetched with each tool's own downloader.
Licences (personal use): BS-Roformer-SW and the karaoke model have no stated licence, DrumSep and
ADTOF are non-commercial (CC BY-NC-SA). beat_this (MIT), basic-pitch (Apache-2.0) and Demucs (MIT)
are clean.

Not used (from the survey), and why: MuScriptor (gated weights, needs a separate env; basic-pitch
was good enough for a first pass), SongFormer/allin1 (Linux/NATTEN builds), ChordMini/lv-chordia
(time box; the chroma HMM is adequate for lane hints), S-KEY (NC weights). Nothing had to fall back
on this machine: the primary separation cascade worked on the first try.

## 2. Install commands (what was actually run)

```powershell
# main venv: no torch change; constraints pin torch 2.5.1+cu124 / numpy<2
# constraints.txt = torch==2.5.1+cu124, torchaudio==2.5.1+cu124, numpy<2
uv pip install --python R:\.venv\Scripts\python.exe -c constraints.txt beat-this einops rotary-embedding-torch
uv pip install --python R:\.venv\Scripts\python.exe -c constraints.txt "git+https://github.com/xavriley/ADTOF-pytorch@85c192e78f716ea0b111cc8a5ee4a8f6a3a4f8a9" onnxruntime pretty_midi mir_eval resampy
uv pip install --python R:\.venv\Scripts\python.exe -c constraints.txt --no-deps "basic-pitch==0.4.0"

# separation env (audio-separator 0.49.2 needs numpy>=2, which conflicts with the main venv)
uv venv --python 3.11 R:\envs\sep
uv pip install --python R:\envs\sep\Scripts\python.exe "torch==2.5.1+cu124" "torchaudio==2.5.1+cu124" "audio-separator[gpu]==0.49.2" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
mkdir R:\envs\sep\ffbin; copy <imageio-ffmpeg binary> R:\envs\sep\ffbin\ffmpeg.exe     # audio-separator calls `ffmpeg` on PATH
# weights (official downloader):
R:\envs\sep\Scripts\python.exe -I -c "import sys; from audio_separator.utils.cli import main; sys.argv=['x','-m','BS-Roformer-SW.ckpt','--model_file_dir','R:/models/audio-separator','--download_model_only']; main()"
#   ... same for bs_roformer_karaoke_frazer_becruily.ckpt and MDX23C-DrumSep-aufr33-jarredou.ckpt
```
Gotchas:
- Do not call `R:\envs\sep\Scripts\audio-separator.exe`. The launcher resolves the 180-character
  real path, and torch then fails with WinError 206 ("filename too long"). Always use
  `R:\envs\sep\Scripts\python.exe -I ...`, as `separate.py` does.
- audio-separator rescales any output whose peak is above 1.0 (`normalization_threshold` must be
  ≤ 1). To stop that from silently changing stem gains, inputs go in at -6 dB and float32, and the
  outputs are scaled back.

## 3. What each stage does (short)

- **new**: copies the file to `audio/source.<ext>`, decodes the first audio stream with ffmpeg to
  `audio/decoded.wav` (44.1 kHz/16-bit/stereo, unpadded), writes `song.json`. It picks up a
  `lyrics.txt` next to the media file. It never downloads anything.
- **separate**: runs the 3-model cascade above into `stems/raw/` (unpadded, float). If a beat grid
  already exists, it also writes the padded contract stems.
- **beats**: beat_this, then the grid repairs:
  - drop doubled beats and fill dropouts (flagged `inferred`);
  - felt-pulse choice (halve above 180 BPM, double below 70 BPM; the alternatives are recorded under
    `tempo.alternatives`);
  - **metrical-level repair**: a span whose local beat rate is 4x/3x/2x/(3/2)/(2/3)/(1/2)/(1/3) of
    the song pulse is re-gridded from the nearest stable stretch. Half/third-rate spans subdivide
    the tracker's own beats, 3/2 ones lock onto them, faster ones are extrapolated and snapped to
    onsets; then junction beats are de-duplicated, gaps re-filled and half-beat phase slips
    repaired (§7b);
  - **bars**: a Viterbi over bar positions, using as evidence the downbeat logit, chord-change
    novelty and the low-band onset. Regular meter is free, an irregular bar (2/4 to 5/4 only) costs
    a large penalty. Inside re-gridded spans the phase is frozen. Weak stretches are reported as
    "meter uncertain" and the grid stays regular;
  - then lead-in/out handling (§4), padding, synthetic count-in and tail beats, padded `mix.wav` and
    stems.
- **analyze**:
  - `stems.json`: activity per stem (frame RMS > -50 dBFS and > mix - 22 dB, 1 s min span,
    1.5 s gap fill) plus DESIGN fallback routing. Playable stems are then re-materialised so each
    playable track holds the audio of what is charted on it. Example: keys charted from `other`
    means `keys.wav` = the `other` stem and `backing.wav` = mix - the other five, so the six always
    sum to the mix (residual included). `stems/stems_audio.json` records the assignment.
    Re-routed model stems stay available in `stems/extra/`.
  - `notes_*.json`: see §1. Onsets come from the spectral-flux envelope, gated by stem loudness.
  - `drums.json`: kit vs percussion is decided by groove statistics, and `--drum-mode` overrides it.
  - `sections.json`, `chords.json`: chroma templates + Viterbi. The key comes from diatonic
    coverage of the chord histogram, with Krumhansl as tie-breaker.

## 4. Lead-in / lead-out policy (user requirement, final version)

1. Dead air (frames below -50 dBFS and 40 dB under the song's loud level) is **always** trimmed
   at head and tail. 0.25 s of pre-roll and 0.5 s of post-roll are kept, with 5 ms anti-click fades.
2. Any other lead-in/out is **kept by default**, but it is detected, classified
   (`crowd|speech|effects|ambience|music|unknown|none`) and reported in `beatgrid.json` under
   `lead_in` and `lead_out`, as `{seconds, kind, features, kept, first_music_t|last_music_t}`, and in
   the `beats` stage notes in `song.json`. A kept non-musical lead-in sits before the first real
   downbeat: tracked beats inside it are discarded, and the grid is extrapolated back through it
   at the opening tempo.
3. Cutting is on request only:
   - `rb3f beats <slug> --trim-head auto` cuts to 1 s before the first musical event (0.5 s fade-in);
   - `--trim-head SECONDS` forces an exact source time (a warning is recorded if it cuts music);
   - `--trim-tail auto|SECONDS` works the same way (1.5 s after the last music, 1 s fade-out);
   - `--keep-intro` / `--keep-outro` are the explicit defaults.
4. "First musical event" is the earliest *corroborated* one of these: a confident beat run (≥ 8
   beats, p > 0.6, steady); sustained (≥ 1.5 s) **tonal** activity (spectral flatness < 0.2) in
   bass, guitar, piano or other; **sung** vocals (pYIN pitch held within ±0.5 semitone for
   ≥ 0.25 s, so speech does not count); drums only when a beat run confirms them. A single source
   counts only if another source starts within 6 s, or if it is the beat run itself. This
   stops tonal sound effects (clock chimes) from counting as music.
5. Recorded as `beatgrid.trim = {head_seconds, tail_seconds, head_fade, tail_fade, reason,
   source_offset_seconds}`, with **padded_t = source_t + source_offset_seconds**
   (= source_t - head_seconds + pad_seconds).

Detector results on the user's files (scratch decode in `R:\tmp\edges\`, 6-stem separation on the
first 120 s and last 90 s only, nothing written to songs/):

| file | dead air trimmed head / tail | lead-in (kept) | lead-out | `--trim-head auto` would cut |
|---|---|---|---|---|
| time.mp3 | 0.00 / 2.50 s | **34.1 s `effects`** (clocks; first music = beat run at 34.1 s; chimes in `other` from 0.05 s and a stray "sung" pitch at 8 s were not corroborated) | 1.7 s ambience | head to 33.1 s |
| great_balls_of_fire_live.mp3 | 0.00 / 1.04 s | **6.0 s `speech`** (vocal stem active 76 %, 69 % unsteady voicing; piano + singing start at 6.0-6.2 s) | 0 s (no crowd outro detected; the file ends 1 s after the last sung note) | head to 5.0 s |
| shout_pts_1_2.mp3 | 2.63 / 1.54 s | 0.4 s none | 0.2 s none | nothing more |
| uprising.mp3 | 1.23 / 0.49 s | 0.3 s none | 0.5 s none | nothing more |
| dont_stop_believin.mp3 | 0.85 / 3.02 s | 0.3 s none | 0 s | nothing more |
| where_you_are (songs/) | 0.41 / 4.36 s | 0.3 s none | 0.8 s none | nothing more |

(The "~2.9 s / 1.5 s / 1.1 s" silences quoted for the files are measured to the first audible
sample; the trim keeps 0.25 s of pre-roll, hence 2.63 / 1.23 / 0.85 s.)

## 5. Timings and VRAM (RTX 2070 8 GB, per song of 2.8-4.4 min)

Measured in `analysis/audio_log.json`. `gpu_peak` is whole-GPU memory from nvidia-smi, so it
includes other processes. Torch peak is the separation worker's own `max_memory_allocated`.

| stage | Starman 264 s | You're Welcome 168 s | Mess 216 s | where_you_are 209 s | torch peak |
|---|---|---|---|---|---|
| separate.six (BS-Roformer-SW) | 98-105 s | 65 s | 73 s | 90 s | 1.48 GB (whole-GPU delta 2.6-4.5 GB) |
| separate.karaoke | 168-194 s | 111 s | 145 s | 137 s | 2.20 GB (delta 3.4 GB) |
| separate.drumsep | 38-79 s | 34 s | 43 s | 81 s | 0.69 GB |
| beats (beat_this) | 6 s (+ about 60 s CPU for lead-in pYIN and grid) | 6-9 s | 8 s | 5 s | ~0.5 GB |
| analyze total | ~140 s | ~85 s | ~115 s | ~95 s | ADTOF < 0.9 GB |
|  - of which bass pYIN (CPU) | 90 s | 48 s | 71 s | 64 s | - |

The whole chain is about 7-9 min per song. Karaoke is the slowest step. `--fp16` (autocast) is
available but was not used for the numbers here.

## 6. Evaluation (`python -I -m rb3f.audio.evaluate <slug>`, results in `songs/<slug>/analysis/eval.json`)

Test inputs: stereo mixdowns of the three moggs (pans/vols from `songs.dta`, crowd channels
excluded) built by `python -I -m rb3f.audio.testprep` into `corpus/audio_tests/<slug>/mix.wav`.
They were ingested as slugs `test_mess`, `test_starman`, `test_yourewelcome`.

Caveats on the references:
- *Mess* is the old **STRUM auto-chart**: its tempo map and drums are machine-made, not human.
- The Starman and You're Welcome moggs have **all audio in the two backing channels**. The
  instrument channels are digital silence (they are "fake multitracks"), so separation SDR against
  real stems is **impossible for Starman**.
- Mess is the only mogg with populated stems. Those were very likely machine-separated by the
  previous STRUM pipeline (htdemucs), so its "SDR" measures agreement with another separator, not
  true quality.

**(a) Beat grid** (chart BEAT track vs our non-synthetic beats, constant offset = padding/trim
removed):

| song | ref BPM | ours | median abs err | p95 abs err | beat F1 @70 ms | downbeats matched | notes |
|---|---|---|---|---|---|---|---|
| Starman (human) | 101 (rubato map, 162 tempo events) | 100.0 | 11.4 ms | 30.2 ms | 1.000 | 100 % | 4/4, no irregular bars |
| You're Welcome (human) | 135 | 136.4 | 12.9 ms | 32.8 ms | 1.000 | 100 % | the ~25 s intro was tracked at 3/2 of the pulse and has been re-gridded (flagged) |
| Mess (STRUM auto map) | 164 | 83.3 | (half-time) | | 0.66 | 0 % (our bar = 2 of theirs, our downbeat on their beat 3) | as double time: median 16 ms, p95 33 ms, F1 0.993. The drums stem hits on our 83-BPM beats (mid/beat onset ratio 0.19), so 83 is the felt pulse; x2 is recorded as the alternative. One 3/4 bar at ~179 s |

**(b) Drums vs Expert drum gems (96-100), 50 ms window** (gems at the same tick collapsed for
"overall"):

| song | mode | overall P/R/F1 | kick P/R/F1 | snare P/R/F1 |
|---|---|---|---|---|
| Starman | kit | 0.99 / 0.97 / **0.98** | 1.00 / 0.99 / **0.996** | 0.94 / 0.995 / **0.965** |
| You're Welcome | kit (auto) | 0.87 / 0.89 / **0.88** | 0.85 / 0.80 / **0.82** | 0.76 / 0.91 / **0.83** |
| You're Welcome | percussion (forced) | 0.77 / 0.98 / 0.86 | perc_low 0.52 / 0.76 / 0.62 | perc_mid 0.19 / 0.67 / 0.29 |
| Mess (auto chart) | kit | 0.99 / 0.61 / 0.76 | 1.00 / 0.89 / 0.94 | 0.96 / 0.90 / 0.93 |

You're Welcome specifics. The human charter treated the log drums as **toms**: 177 yellow + 226
blue tom markers, kick 337, snare 96, green 18. Our auto decision picks the kit path, with
kick+backbeat coverage 0.48 and snare backbeat ratio 0.74, and splits toms high/mid/low by
song-wide pitch clustering: 103/196/123 tom hits, 132+33 hats, 15 crashes. That matches the
human's lane usage well. The forced percussion clustering is consistent (low ≈ 100 Hz,
mid ≈ 700 Hz, high ≈ 3 kHz clusters) but scores worse against the chart.

On *where_you_are* the detector chose **percussion**: snare backbeat ratio 0.19, kick+backbeat
coverage 0.04. Clusters are perc_low 623 (≈ 99 Hz), perc_mid 264 (≈ 690 Hz), perc_high 45
(≈ 3.2 kHz).

**(c) Separation**: see the caveat above. Mess, against the (machine-made) mogg stems:
| stem | drums | bass | guitar | vocals | backing |
|---|---|---|---|---|---|
| global SDR dB | 13.4 | 13.0 | 5.0 | 11.2 | 1.1 (different definition: theirs is "other", ours is mix - five) |
| correlation | 0.98 | 0.98 | 0.85 | 0.97 | 0.47 |

**(d) Timings / VRAM**: see §5. Peak whole-GPU use was 6.4 GB, during karaoke while another
process held ~1 GB.

**Sections** (boundary hit rate vs the chart's `[prc_*]` events, ±3 s): Starman F1 0.52, Mess 0.53,
You're Welcome 0.36. The ±0.5 s F1 is 0.1-0.3. Labels are heuristic. **Routing**: Starman keys come
from `other` (strings; the piano stem is silent), You're Welcome keys from `piano`, where_you_are
keys from `other` (orchestra; piano 8 %). Guitar was routed to the guitar stem everywhere
(ukulele/acoustic land there: 60 % active on You're Welcome, 84 % on where_you_are).

## 7. where_you_are (first production song) beat grid after the bar-logic fix

- 115.4 BPM felt pulse (no half/double ambiguity: off-beat activation 0.01). Meter 4/4. 107 bars
  in total, of which 99 contain real beats. Time signatures: 4/4 at bar 1, **one 2/4 at bar 60
  (120.3 s)**, 4/4 from bar 61. The old 65/4 bar is gone. Confidence 0.43.
- Uncertain spans:
  - 118.2-152.2 s: "meter uncertain"; phase kept regular through it;
  - 122.3-152.2 s: the tracker switched to half the pulse there and was re-gridded at 117.6 BPM,
    locking onto its own beats;
  - 121.8-128.2 s and 136.1-149.7 s: rubato;
  - 122.8-131.8 s: tempo differs by more than 8 %;
  - 204.7-208.0 s: music after the last tracked beat.
- The bar phase does not flip after the loose passage. The only irregular bar is the 2/4 just
  before it.
- After the 16:06 grid the arranger started; this agent no longer touches songs/where_you_are.
  Spots I would check by ear: bar 60 (2/4 at 120.3 s) and bars 59-75 (118.2-152.2 s; re-gridded 122.3-152.2 s = bars 61-75).
- Time base is **unchanged** vs the first production run: head trim 0.41 s, pad 3.710 s,
  source_offset 3.30 s, duration 212.44 s.

## 7b. Odd-bar artefacts: what they were and what the builder does now (2026-12-30)

Twelve production grids were checked with evidence that does not depend on the grid's bar labels:
drum hits (`drums.json`), chord labels (`chords.json`), onsets of the raw stems at grid beats vs
at their midpoints, inter-beat intervals and the raw beat_this output. Mechanisms found:

| mechanism | songs | fix in `beats.py` |
|---|---|---|
| beat_this downbeat flips to the half bar in quiet verses and back (two 2/4 bars that cancel); chords keep the prevailing 2-bar cycle, drums are 2-beat symmetric | smells_like_teen_spirit (bars 54/61, 105/116) | `verify_irregular_bars` + `repetition_votes`: odd bars must be backed by repeated material (two-bar half-beat chroma contexts matched elsewhere in the song vote for a bar phase). Cancelling pairs revert unless repetition votes for the shift; single odd bars at a song edge revert only if repetition votes for regular meter |
| extra beat where a re-gridded (2x) span meets the kept beats (interval 0.26-0.42 of a beat) | dont_stop_believin (bar 11), great_balls_of_fire_live (bar 31) | `fix_metric_level` runs `drop_close` on the merged beats |
| tracker slides half a beat (1.5-beat interval) in 8th-note passages; `clean_beats` also dropped the *regular* one of 8th pairs | time (bars 23/27/30), test_mess (bar 62) | `drop_close` keeps the beat that leaves the grid regular; `repair_phase_slips` re-phases stretches < 48 beats onto their neighbours (blocked if the pitched stems' onsets favour the current phase, ratio >= 1.25); a slip between two long stretches gets an optional middle beat that the bar Viterbi keeps or drops |
| global "every other beat" halving: one gained/lost beat flips the whole rest of the song onto the off-beats | shout_pts_1_2 (old grid: bass on midpoints 6-78 s, on beats after 108 s) | `halve_local`: DP over the tracked beats, parity follows the tracked downbeats, stretches already at the pulse are kept |
| half-rate spans re-gridded by extrapolating a 120 BPM grid over 285 s | time (122-407 s) | ratio 2/3 spans are subdivided from the tracker's own beats (window +-20 %), not frozen for the bar logic; gaps re-filled after the repair |

Kept: runaway's 3/4 at bar 8 (intervals regular, no inferred beats; the intro material recurs at
bars 70-71 and 109-111 aligned with the current labels: votes 0.61 vs 0.12 for regular meter).

Other changes: `confidence.overall` now uses a severity-weighted union of the flagged spans
(`flagged_fraction`, `SPAN_SEVERITY`) instead of the plain sum of span lengths, which overlapping
long flags drove to 0.0 (time, shout). `confidence.components` lists the parts. Re-running `beats`
keeps the previous padding when the count-in can absorb it (synthetic beats within 15 % of the
opening tempo), so the other padded-time files stay valid; `time_base` records the outcome.

Reference songs: Starman and You're Welcome grids are bit-identical (11.4 / 12.9 ms median beat
error, F1 1.000, 100 % downbeats). The twelve production songs: only the five suspects with
artefacts changed beats (runaway: confidence only); the other six are bit-identical in beats and
time signatures.

Still uncertain after the fix (listen before arranging):
- shout_pts_1_2 126-162 s source (stops / slow-down): bass on midpoints, many inferred beats, a
  5/4 at bar 78. Song-wide the snare/kick sit on the 8th between bass notes (except 78-108 s); if
  by ear the snare is the beat, shift the whole grid by half a beat (no bar changes needed).
- time 34-60 s source (intro): no backbeat; the grid follows the pitched stems, the ticking sits
  between beats. The band section (144-341 s) is half-time: kick on 1, snare on 3 in every bar.
- dont_stop_believin 3-16 and 35-60 s source (piano intro, verse 1): piano accents favour the
  midpoints (0.4-0.5) while the bass agrees with the grid; from 60 s the snare is on the beats.

Beat-time jitter: beat_this runs at 50 fps, so a steady song alternates between two frame-quantised
intervals (e.g. 0.46 / 0.48 s = 130.4 / 125.0 BPM). `smooth_beat_times` (default on in
`build_grid`, recorded under `beatgrid.smoothing`) replaces each beat by a local linear fit over +-4
beats when the whole window is steady (fit RMS < 12 ms), stays inside one tempo segment (local
tempo step > 6 % ends a segment) and touches no gap-filled / rubato / free-time / phase-repair /
re-gridded span, and the beat moves < 30 ms. Only times change, never the beat count, bars or
time signatures. take_me_out's ritardando at ~52-60 s and shout's stop passage (8 of 103 beats
moved in 120-165 s) are left as tracked. Reference error with smoothing: Starman median 11.4 ->
10.2 ms, p95 30.2 -> 27.9; You're Welcome 12.9 -> 12.7, p95 32.8 -> 31.6 (F1 and downbeats
unchanged). Parabolic sub-frame interpolation alone helps less (activations are often saturated).

Hand-arranged songs: `rb3f beats` refuses to run when `chart/notes_*.md` or `chart/review.md`
exists in the song folder (`arranged_markers`); `--force-arranged` overrides.

## 8. Known weaknesses / next steps

- Sections are over-segmented and the labels are heuristic. Next: SongFormer in WSL2, fused with
  lyric-line repetition, which is strong for musical theatre.
- Chords are maj/min only. Next: ChordMini/lv-chordia vote.
- basic-pitch on mixed acoustic guitar/ukulele is dense (≈ 10 notes/s on Starman). The charter
  should lean on `onsets` + `chords`. Next: MuScriptor on the stems.
- Lead/backing split is weak when lines are doubled, e.g. Starman: lead and backing come out
  roughly equal. There is no per-singer split.
- The percussion/kit decision is global, and a song can switch between them.
- The metrical-level repair assumes the stable tempo continues through a mis-tracked span. It is
  flagged, but a human should glance at the flagged spans (where_you_are 118-152 s, You're Welcome
  intro, Mess intro).
- Lead-in classes are rule-based and only checked on 6 files.
- Bass pYIN is the slowest analysis step (CPU). torchcrepe or FCPE would make it about 10x faster.

## 9. Contract notes for other areas

- Additive keys:
  - `beatgrid.json` adds `pad_samples`, `first_downbeat`, `first_tracked_downbeat`, `tempo{...}`,
    `trim{...}`, `lead_in`, `lead_out`, `edge_evidence`; per-beat `p` (activation) and `inferred`.
  - `stems.json` adds `audio_assignment`; per-stem `active_rms_db` and `file`.
  - `notes_*.json` adds `stem_file`, `mode`, `method`.
  - `drums.json` adds `source_stem`, `groove_stats`, `adtof_counts`, `percussion_clusters`.
  - `sections.json` adds per-section `bar0`, `bars`, `vocal_ratio`.
- `keys.wav` (and, if re-routed, `guitar.wav`) holds the routed model stem, not always "piano".
  `backing.wav` = mix - the other five.
- `stems/raw/` holds unpadded float work files (~85 MB per stem). It is needed to re-materialise
  after a routing or trim change.
