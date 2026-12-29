# Vocals area — notes (rb3f/vocals)

`rb3f vocals <slug>` turns the lead/backing vocal stems into `analysis/vocals.json` (DESIGN §3);
`rb3f.vocals.tochart.vocals_to_chart(slug, tempo_map)` turns that into the `vocals` / `harm2` /
`harm3` parts of `chart.json` (called by `rb3f chart`). No lyric text is ever printed, logged or
written outside `vocals.json` / `chart.json` / the MIDI; everything below is counts, times and bars.

## 1. Models, versions, environments

| Purpose | Tool / model | Where | Licence |
|---|---|---|---|
| ASR (no lyrics.txt) | faster-whisper 1.2.1 + CTranslate2 4.9.5, **Whisper large-v3** (`Systran/faster-whisper-large-v3`), int8_float16 on GPU (int8 on CPU fallback) | separate env `R:\envs\asr` (numpy 2, no torch), called as a subprocess by `rb3f/vocals/asr.py` → `asr_worker.py`; weights in `R:\models\whisper\large-v3` | MIT (code + weights) |
| Character alignment / lyrics.txt forced alignment | torchaudio 2.5.1 `WAV2VEC2_ASR_LARGE_LV60K_960H` (fairseq wav2vec 2.0 large, CTC, 20 ms frames), fp16 on GPU | main venv; weights auto-downloaded to `R:\models\torch\hub` | MIT (fairseq) |
| F0 | torchfcpe 0.0.4 (bundled FCPE weights), 10 ms hop, 65–1100 Hz | main venv | MIT |
| Syllable counts | CMUdict 0.7b (copy shipped with Onyx: `R:\tools\onyx\onyx-resources\cmudict-0.7b`) + vowel-group heuristic for OOV | — | BSD-like |
| Syllable spelling breaks | pyphen 0.19.0 (`en_US`, left=1, right=1) | main venv | GPL/LGPL/MPL |
| Backing multi-pitch | basic-pitch 0.4.0 (ONNX, already installed by the audio stage) + a second FCPE pass on the backing stem | main venv | Apache-2.0 |
| Voice clustering | scikit-learn (Ward agglomerative + silhouette), librosa MFCC | main venv | BSD |

Install commands used (torch untouched):
```
uv pip install --python R:\.venv\Scripts\python.exe pyphen torchfcpe torchcrepe
uv venv R:\envs\asr --python 3.11
uv pip install --python R:\envs\asr\Scripts\python.exe faster-whisper
R:\envs\asr\Scripts\python.exe -I -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-large-v3', local_dir=r'R:\models\whisper\large-v3')"
```
(torchcrepe is installed but unused — kept as an alternative F0 tracker.)

Windows caveats found:
* **HF hub cache paths resolve the `subst` drive** back to the 180-character real path and fail on
  MAX_PATH (same problem as Onyx). Fix: download with `local_dir=` (plain files, no symlinks) and
  pass the directory to `WhisperModel`; `asr.py` does this automatically when
  `R:\models\whisper\<model>\model.bin` exists.
* CTranslate2 needs cuBLAS 12 / cuDNN 9 DLLs; the worker adds `R:\.venv\Lib\site-packages\torch\lib`
  (torch 2.5.1+cu124 ships `cublas64_12.dll`, `cudnn64_9.dll`) with `os.add_dll_directory`.
* GPU etiquette: before each GPU job `common.wait_for_gpu()` polls `nvidia-smi` (ASR needs ~3 GB
  free, wav2vec2 ~1.5 GB, FCPE ~0.8 GB) and waits up to 30 min, then falls back to CPU. Models are
  deleted and `torch.cuda.empty_cache()` is called after each step (peak VRAM was not measured
  separately; the thresholds above are what each step was given).

Run time per song (RTX 2070, shared): 50–170 s with ASR (Whisper 30–120 s depending on GPU
contention), 15–25 s when the transcript is reused (`vocals.json` keeps it, see below).

## 2. Algorithm

1. **Analysis signal.** `stems/vocals_lead.wav` (karaoke RoFormer output) at 16 kHz mono. The karaoke
   separator puts gang / choir passages (several voices on the melody) into the *backing* stem and
   leaves the lead silent there, so where the lead is silent (±0.3 s) and the backing is within
   14 dB of the lead's p95 level for ≥ 1.5 s, the backing is mixed in ("promoted", 100 ms
   cross-fades; spans listed in `summary.backing_promoted_spans`). On Starman this recovered the
   whole sung outro (≈ 40 s, 112 reference notes) that the lead stem lacked.
2. **F0 + energy**: FCPE, 10 ms; frames 38 dB below the stem's p95 level are unvoiced.
3. **Words.**
   * `songs/<slug>/lyrics.txt` present → every word is force-aligned over the whole song with
     wav2vec2 CTC (`|` word separators) under a **silence prior** (frames where the stem is 42 dB
     below its p95 get non-blank tokens −6 nats), which keeps text out of instrumental gaps.
     Lines become phrase hints, blank lines/`[...]` lines stanza breaks, a leading `>` marks a
     spoken line.
   * otherwise → faster-whisper large-v3 on vocal-activity clips of the stem (energy > p95−32 dB,
     gaps < 2.5 s merged, ≤ 28 s per clip; nothing is decoded over instrumentals), beam 5,
     `condition_on_previous_text=False`, temperature fallback 0–0.6, `hallucination_silence_threshold=2`.
     Segments are dropped only when repetition / no-speech coincide with low decoder confidence
     (sung refrains are repetitive and get high no-speech scores). Refrain segments (≥ 8 words,
     ≤ 3 distinct) are re-timed from the pitch track, one word per sung note (Whisper's word count
     over "la la la" was 2× too high). Each ASR segment is then re-aligned with wav2vec2 CTC in a
     window around it (character times; kept unless the word moves > 1.2 s).
   * **voice check**: words with < 12 % voiced frames and no energy within 30 dB of the stem level
     are dropped (hallucination guard).
   * word ends are extended through continuous voicing (held vowels), starts moved to the voicing
     onset when it begins up to 80 ms earlier.
4. **Syllables**: CMUdict count, pyphen breaks reconciled with it (merge vowel-less / extra pieces,
   split by V.CV / VC.CV when pyphen gives too few). Boundaries start at the CTC time of the first
   character of each piece and are moved (±120 ms) to the strongest nearby pitch step / energy
   dip / unvoiced frame. Literal hyphens become `=` joins.
5. **Notes per syllable**: F0 smoothed over 150 ms (≈ one vibrato cycle) and cut into stable
   regions (±0.75 st, ≥ 70 ms); scoops/falls between regions ignored. One region → one note at the
   median raw pitch; ≥ 2 regions ≥ 110 ms at different semitones → melisma (`+` notes, boundaries
   at transition midpoints, ≤ 6 per syllable). Octave errors: a note > 8 st from its phrase median
   that lands within 5 st after ±12 is shifted.
6. **Phrases**: DP over word breaks (never mid-word). Cost = period term (first word to next
   phrase's first word; 2 bars free, 1 / 3 bars +1.5, 4 bars +3, σ 1.25 beats — Harmonix phrases
   are metrically regular, p50 7.8 beats) − rest reward (0.35 s of rest = 1 unit, capped at
   1.2 s) − lyric-line reward (+4, stanza +3, −3 for breaking inside a line) − voice-change reward;
   a rest > 1.6 s always breaks; > 17 beats / > 9 s penalised.
7. **Spoken / talky** (phrase level, whole words, no mixing): measured on the reference charts —
   rap/talky phrases hold the pitch in ~43 % of voiced 10 ms steps at ~5.3 syllables/s, sung
   phrases ~60 % at 2.4–2.8 syl/s. Score = (0.56 − held)/0.06 + (rate − 4.3)/0.6; spoken if
   score > 1, held < 0.42, or (unstable syllables > 0.75 and held < 0.5), or `>` in lyrics.txt.
8. **Singer hints**: per-phrase median pitch (×2 weight) + mean MFCC 1–12, standardised, Ward
   clustering, k = 2..6 by silhouette (≥ 0.25, else one voice); voices numbered from the lowest:
   `v<k>-<low|mid|high>`. `singer_mix` = share of a phrase's words closer to another voice.
9. **Backing notes** (`backing.notes`): basic-pitch (onset 0.5, frame 0.35, ≥ 120 ms, MIDI 40–86)
   + stable regions of an FCPE pass on the backing stem; `conf` = amplitude × audibility (backing
   level vs the lead's p95: −30 dB → 0, −12 dB → 1).

### tochart (`vocals_to_chart`)
* notes at syllable / melisma-note times, snapped to 1/64 (1/128 below 90 BPM); gap ≥ 1/64
  between notes, a 16th between a pitched phrase end and a talky phrase start;
* pitch: a Viterbi plan of whole-phrase octave moves (cost 6 per octave vs register jumps > 5 st
  between consecutive phrases, discounted after rests > 1 s down to ×0.25 at 7 s, plus range and
  drift terms) — this is the "mixed male/female lead" transposition; then single notes > 10 st from
  their phrase median fold an octave toward it; key-aware rounding (from `chords.json`) when the
  sung pitch is 0.2–0.5 st from a semitone; final range 36–83 (84 avoided);
* tokens: `syl-`, `=`, `+`, talky `#` (`^` for spoken phrases of ≤ 3 syllables all < 0.35 s),
  first sung syllable of each phrase capitalised, Latin-1, no `, . "`; model stores the talky mark
  in `flags` (writer emits `hel-#`);
* phrase markers: 1/16 before the first and after the last note where the rest allows (Harmonix
  p50 0.25 beat each side), end rounded up to an 8th if free, ≥ a quarter note, no overlaps;
* harmonies: per pitched lead note, backing pitches 2–12 st away (no unison / octave doubling),
  overlapping ≥ 50 % with conf ≥ 0.3; kept only in runs of ≥ 3 such notes inside one phrase; a
  part needs ≥ max(12, 3 % of lead notes) notes, otherwise it is left out. HARM2 = upper line,
  HARM3 = lower, both on the lead's ticks and lyric (HARM3 lyric hidden with `$`); the sung
  interval to the lead is kept after the lead's octave moves; no phrase markers (writer copies
  HARM1's). Vocal overdrive is left to `chart/overdrive.py`.
* `song.json`: `vocal_parts` (min of detected parts and `target_vocals` if set), `vocal_gender`
  (only if empty; median chart pitch < 61.5 → male) and `vocal_gender_suggested`.

### vocals.json additions beyond DESIGN §3 (all additive)
syllable `text` is the RB token without talky mark (`hel-`, `lo`, `la=`); syllable `notes`
(melisma), `stable`, `pitch_est` (unpitched words keep `pitch: null`); word `conf`; phrase
`median_pitch`, `speech_features`, `singer_mix`; `lead.stem`, `backing.stem`, backing note
`rel_db`, `src`; `summary` (counts, gender guess, key, promoted spans), `method`, and `asr_raw`
(the raw transcript, kept here so `rb3f vocals` can re-run without ASR — the only place it lives;
`--fresh-asr` redoes it). `lyrics_source`: `file` / `asr` (`eval-text` only in memory).

## 3. CLI
```
rb3f vocals <slug> [--fresh-asr] [--asr-model large-v3] [--language en] [--no-harmony] [--chart]
rb3f vocals-eval <slug> <reference.mid> [--align-test] [--out file.json]
```
`vocals` also previews the chart conversion (counts) and writes the song.json hints; `--chart`
puts the parts into an existing `chart/chart.json` (snapshot to `chart/history/` first).
`vocals-eval --align-test` additionally runs the lyrics.txt code path with the reference's own
words held in memory (nothing written) — an upper bound for user-supplied lyrics.

## 4. Evaluation (user's own audio vs the human charts in corpus/mid)

Reference ticks → seconds through the reference tempo map; ours through the beat-grid TempoMap;
constant offset estimated from note onsets (Starman +5.085 s, You're Welcome −0.576 s). "ASR" =
production path; "align" = forced alignment of the reference's words (lines = reference phrases,
so its phrase scores are optimistic).

| metric | Starman ASR | Starman align | You're Welcome ASR | You're Welcome align |
|---|---|---|---|---|
| notes ref / ours | 547 / 553 | 547 / 539 | 462 / 477 | 462 / 483 |
| onset P / R / F1 @100 ms | 0.765 / 0.773 / **0.769** | 0.820 / 0.808 / 0.814 | 0.860 / 0.887 / **0.873** | 0.859 / 0.898 / 0.878 |
| onset F1 @50 ms | 0.593 | 0.659 | 0.679 | 0.677 |
| pitch ±1 st, exact octave (onset-matched) | **0.886** | 0.891 | **0.819** | 0.820 |
| pitch ±1 st, octave-folded | 0.898 | 0.903 | 0.843 | 0.840 |
| pitch exact semitone | 0.777 | 0.798 | 0.709 | 0.713 |
| pitch ±1 (overlap-matched, all ref pitched notes) | 0.835 | 0.824 | 0.813 | 0.812 |
| phrase boundary F1 @500 ms (starts+ends) | **0.465** | 0.736 | **0.828** | 0.943 |
| phrase start / end F1 | 0.512 / 0.419 | 0.782 / 0.690 | 0.828 / 0.828 | 0.909 / 0.977 |
| syllables per ref phrase exact / ±1 / mean diff | 0.302 / 0.535 / +0.28 | 0.721 / 0.930 / −0.12 | 0.744 / 0.930 / −0.21 | 0.721 / 0.953 / −0.05 |
| talky share ref / ours | 0.042 / 0.000 | same | 0.372 / 0.325 | 0.372 / 0.350 |
| ref talky notes we marked unpitched | 0.000 (23 notes) | 0.000 | **0.773** | 0.797 |
| our talky notes on ref-pitched notes | 0 | 0 | 6 | 16 |
| lyric-token match on matched notes | 0.745 | 0.853 | 0.788 | 0.843 |
| word error rate vs reference words | 0.238 | 0.012 | 0.094 | 0.000 |
| HARM2 coverage of lead notes ref / ours | 0.238 / 0.043 | 0.238 / 0.048 | 0.041 / 0 | 0.041 / 0 |
| HARM3 coverage ref / ours | 0 / 0 | 0 / 0 | 0.041 / 0 | 0.041 / 0 |
| harmony onset P / R; pitch ±1 on matched | 0.79 / 0.14; 0.90 | 0.81 / 0.15; 0.91 | – / 0 | – / 0 |

Notes: pitch errors concentrate on short notes (< 150 ms: ±1 accuracy 0.75–0.84; ≥ 300 ms:
0.95–0.97). Key-aware rounding raised exact-semitone accuracy from 0.66 → 0.78 (Starman) and 0.69 →
0.71 (You're Welcome) at a cost of ~0.5–1.5 points on ±1. Harmonies are deliberately conservative:
what we emit is right (precision 0.8, pitch 0.9) but covers only ~15 % of the reference's harmony.
All charts pass the shared validator's vocal checks with no errors or warnings except
`od_missing` (vocal overdrive is placed later by `chart/overdrive.py`).

## 5. First production target: where_you_are (ASR; beat grid present, confidence 0.43)

* 394 words, 487 syllables (40 melismas), 44 phrases → 542 chart notes (55 `+`, 7 talky);
  vocals from 16.2 s to 205.2 s (bars 9–101).
* Spoken: 1 phrase marked talky, 118.4–119.9 s (bar 59). Borderline phrases (speech score 0–1,
  sung by the current rule): 67.3–68.8 s (bar 34), 114.1–118.1 s (bars 57–58), 120.5–122.2 s (bars
  60–61), 122.5–126.5 s (bars 61–63) — this rubato low-energy stretch (beat grid "rubato / meter
  uncertain" 118–152 s) is the first thing to listen to.
* Voices: 2 clusters (silhouette 0.35): v1 (lower) 35 phrases, v2 (higher) 9 phrases at bars
  38–41, 80–84, 89–101. Singer changes inside a phrase (≥ 40 % of words sound like the other voice):
  4 of 44 phrases — bars 41–43, 43–44, 85–86, 90–92; all other voice changes fall on phrase
  boundaries.
* Range: 2 phrases moved by an octave (bars 38–41 down, bars 90–92 up into the surrounding high
  line), 4 single notes folded; chart range MIDI 46–73 (p5–p95 51–68); remaining phrase-to-phrase
  register jumps ≥ 7 st: 3 (at bar 80 after a 12 s rest, bar 85, bar 89).
* Choir: backing promoted to the lead line for 158.1–161.7 s (bars 78–79) but no words were
  recognised there (wordless or unintelligible choir; left empty). Harmonies: HARM2 23 notes (bars
  21, 32–33, 47, 51, 53, 85), HARM3 17 notes (bars 36, 39–40, 93, 95–96) → `vocal_parts` 3;
  `vocal_gender` male (median chart pitch 59).

## 6. Known weaknesses

* ASR word errors on older/reverberant recordings (Starman WER 0.24) propagate to syllable counts
  and phrase boundaries; a user `lyrics.txt` fixes most of it (align test: WER 0.01, phrase F1
  0.74, syllable count ±1 0.93).
* Short notes (< 150 ms) get the wrong pitch 16–25 % of the time; fast melismas are under-split
  (`+` onset recall ~0.3 on Starman).
* Phrase boundaries on songs without lyric lines follow rests + 2-bar regularity; Starman's very
  regular 8-beat phrases with tiny rests are only half recovered.
* Talky detection is phrase-level and tuned on one rap verse; isolated spoken words inside sung
  phrases (Starman's 23 talky notes) are never marked; dramatic half-sung speech is borderline.
* Harmony recall is low (single salient backing line + basic-pitch); stacked choir chords and
  harmonies that sing different words than the lead are not produced (no lyric source for them).
* Singer clustering uses pitch + MFCC only (no speaker embeddings); with similar voices it will
  merge them.
* Wordless backing passages that were promoted to the lead stay empty.

## 7. What a reviewer should check first

1. Talky decisions: every phrase with `speech_features.score` between 0 and 1 (listed above for
   where_you_are) and every phrase marked `spoken`.
2. Phrases with `singer_mix` ≥ 0.4 (singer change inside a phrase) and the octave moves in the
   `tochart` info (`octave_shifts`), especially next to v1/v2 voice changes.
3. ASR text near promoted backing spans and refrains (the ASR word list is the weakest input;
   supplying `lyrics.txt` is the best single improvement).
4. HARM2/HARM3 passages: they are sparse; confirm they are audible harmony and not lead bleed.
5. Short-note pitches in fast lines (`tab show --part vocals` list form).

## 8a. Round 2 — ensemble mode, solo vs harmony, tail trimming, token caps

**Trigger.** `rb3f vocals <slug> --voices on` (or `"ensemble": true` in song.json). Single-singer
songs never take this path. `--analysis-only` writes `analysis/vocals.json` only (no song.json
hints or stage mark, no chart.json).

**Solo vs harmony.** PART VOCALS (= HARM1, what a solo player sees) is ONE line at every moment:
* the lead stem is split into two voice streams with BS-Roformer "Chorus Male-Female" by Sucial
  (`model_chorus_bs_roformer_ep_267_sdr_24.1275.ckpt`, about 170 s on the 2070, via the audio
  area's separation worker; cached in `analysis/_vocals_work/voices/`). On where_you_are the
  model's male/female labels do **not** identify singers (the older woman and parts of the man's
  verse land in either output), so the streams are used only to tell *simultaneous* lines apart;
* overlap = both streams voiced, within 9 dB of each other, pitches >= 2 st apart, not an octave;
* each phrase follows one stream, chosen by its voice role (`voices.phrase_role`): adult male
  (default) -> the lower stream; child / young woman (high register, or a high stream >= 8 dB in
  front) -> the higher stream; older woman (the quiet middle passage from sections.json) and group
  -> the louder stream;
* inside a phrase: where the followed voice sings, its pitch replaces the mixed-lead tracker
  whenever that tracker is >= 1.5 st away from it (always in overlaps). Frames where only the
  other voice sings, at a different register (>= 3 st from the followed voice's median), are
  unvoiced for the lead. So the tube cannot continue on the other singer;
* words: a word whose span and onset match the other stream (and not the followed one) is taken
  off the solo line. If it is clean (>= 3 syllables, >= 60 % voiced) it becomes a **harmony
  line with its own words** (`vocals.json: harmony_lines`, HARM2 first). Otherwise it is
  dropped. Words that cannot be attributed are dropped rather than paired with the wrong pitch.
  A phrase left with a > 1.6 s hole is split;
* HARM2 = the other voice's own lines, then lead-timed parallel harmony (backing stem +
  other-stream notes inside overlaps) where HARM2 is free. HARM3 only takes parallel notes that
  collide with HARM2 (lyric hidden with `$`). The rest is dropped.

**No tube without a voice (all songs).** `notes.trim_to_voicing` (run in both modes):
* every syllable / melisma note ends at its last voiced frame + 20 ms;
* mostly unvoiced continuation notes are removed;
* a mostly unvoiced syllable is merged into its word's neighbour, and a voiceless word is removed.

Phrase markers keep at most a 1/16 lead-in / tail. An 8th-note rounding is applied only within
that tail. The Magma minimum (a quarter note) grows both sides evenly.

**Lyric tokens.** `lyrics.collapse_repeats` runs in `clean_word` and again in `tochart.sanitize_token`.
A character repeated 3+ times becomes 3, a 2-4 character unit repeated 3+ times becomes 2 repeats,
and the core is capped at 24 characters before the trailing marks. A held shout therefore becomes
one short token plus `+` continuation notes. `tochart.fix_continuations` removes any `+` note that
does not follow (within a beat, in the same phrase) a note carrying a real token. This runs on
PART VOCALS and on HARM2/HARM3.

**Regression (single-singer songs, ASR path)**: Starman onset F1 0.768 (was 0.769), pitch ±1 0.886
(same), phrase F1 0.465 (same), syllables-per-phrase exact 0.279 (was 0.302); You're Welcome is
unchanged in every metric (onset F1 0.873, pitch ±1 0.819, phrase F1 0.828, talky hit 0.773).

### where_you_are, round 2 (`analysis/vocals.json`; round 1 kept as `vocals_v1.json`)

| | round 1 | round 2 |
|---|---|---|
| phrases / words / syllables | 44 / 394 / 487 | 46 / 362 / 450 |
| chart notes (talky, `+`) | 542 (7, 55) | 502 (7, 52) |
| HARM2 / HARM3 notes | 23 / 17 | 63 / 0 (22 of them the other voice's own words) |
| octave-moved phrases | 2 | 1 (bars 38–41) |

Round 2 moved 16 words to harmony lines and dropped 16 unattributable words. It unvoiced 13.0 s
of lead frames where only the other voice sang and trimmed 0.8 s of tails.

Solo line by stretch (heuristic voice roles, for checking against the record):

| bars | time (s) | solo line follows |
|---|---|---|
| 9–37 | 16.2–75.1 | adult man (17 phrases) |
| 38–41 | 75.6–81.6 | child; overlaps with the man at 76.5–82.3 s. The man's simultaneous notes go to HARM2 (bars 39–41) or are dropped (1 word) |
| 41–54 | 82.0–108.8 | adult man; the other voice's 2-word line at bars 41–42 goes to HARM2 |
| 57–74 | 114.2–151.2 | older woman (10 phrases); a 5-word second line at bars 63–64 goes to HARM2 |
| 78–79 | 158.1–161.7 | group alone (backing promoted), no words recognised, left empty |
| 80–84 | 163.1–171.7 | young woman; a 5-word line of the other stream at bars 83–84 goes to HARM2 |
| 85–89 | 172.3–180.3 | adult man; overlap at 178.7–179.7 s (bar 88): 2 words dropped |
| 89–101 | 180.4–205.2 | young woman; overlap at 186.5–186.8 s (bar 92): the other line goes to HARM2 |

Also an overlap at 49.3–49.6 s (bar 25): the solo phrase had ended. The other voice's 4-word line
(bars 24–25) goes to HARM2.

Talkies: still one confident spoken phrase, 118.4–119.9 s (bar 59). Bars 57–58 and 60–63 score
0.3–0.6 on the speech score and bar 34 scores 0.0 (threshold 1.0), so they stay sung. Listen first:
* bars 38–42 and 83–84 (who is in front);
* bars 63–64 (is the second line real or the older woman's own voice moving between streams);
* bars 57–63 (half-sung speech?);
* bars 78–79 (wordless group).

## 8. Contract / shared-module observations

* `chart/pipeline.py` drops harmonies per `song.json:target_vocals`; `vocals_to_chart` now caps the
  suggested `vocal_parts` by the same value so song.json and the chart agree.
* `validate.check_vocals` raises `od_missing` until `chart/overdrive.py` runs — expected, not a bug.
* HF hub / subst MAX_PATH issue (see §1) will hit any other area that downloads HF models into
  `R:\models` through the default cache layout.
