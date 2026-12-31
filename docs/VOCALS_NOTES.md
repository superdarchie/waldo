# Vocals area — notes (rb3f/vocals)

For the review of the rbchart comparison, current duet fixes and local A/B commands, see
[Vocal playability](VOCALS_PLAYABILITY.md). The numbered rounds below describe their original builds.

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
            [--voices auto|on|off] [--analysis-only] [--no-pitch-fill] [--no-language-search] [--out file.json]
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
* ~~Wordless backing passages that were promoted to the lead stay empty.~~ Fixed in round 3 (§9):
  they get recognised words where the language search finds them, `ah` placeholders otherwise.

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

## 9. Round 3 — every sung passage charted, no tube over silence

**Trigger.** we_know_the_way: the first half is sung in a language other than English. ASR forced to
English returned no words there, and only words became notes, so 35 s of confident singing had no
chart. The same gap affected every passage without recognised words: vocables, ad-libs, and
choir/gang lines promoted from the backing stem (evil_woman's last 30 s, where_you_are bars 78-79).

### 9.1 Word routes (each word carries `route`; vocals.json `summary.routes` = charted note seconds / words / phrases per route)

1. `lyrics` — `songs/<slug>/lyrics.txt` wins. Non-English text:
   * `lyrics.to_latin1` / `ctc_text` transliterate letters that NFKD cannot fold (œ ł đ ŋ ʻ …) and
     Cyrillic / Greek. The English CTC vocabulary gets ß→SS, æ→AE, ø→O, ð→D, þ→TH;
   * a word with no aligner letters (CJK and other scripts) is counted
     (`summary.lyrics_file.unalignable_words`) and logged. Its audio is covered by the pitch-only
     route. A romanised lyrics.txt is the fix;
   * if whole-song alignment fails (more text than audio), the run falls back to ASR instead of
     stopping (`summary.lyrics_file.alignment_failed`).
2. `asr` — the first pass as before, in `song.json:language` (default en).
3. `asr_lang` — the **language search**. Passages where the first pass left >= 2 s of confident
   singing without words are re-decoded on tight clips (merged across 2.5 s, padded 0.5 s,
   <= 28 s each). Per clip, the worker (`asr_worker.language_search`, one model load):
   * runs Whisper language detection on that clip;
   * decodes in the song language first, then in up to 3 Latin-script languages from the
     detected top 6 (p >= 0.01);
   * keeps the candidate with the best quality = Σ p(word ≥ 0.3) × exp(mean segment log-prob),
     with at least 3 words;
   * the song language wins near-ties (≥ 0.9 × best).

   The search is stored in `asr_raw.retry`, so later runs reuse it. **Acceptance is decided at use
   time** (`pipeline._accepted_retry`, no ASR needed to change it):
   * the song language, or text that is ≥ 85 % CMUdict words → used as song-language words. On
     tight clips, Whisper writes English even when it is told another language. evil_woman's
     outro came back this way (100 % CMUdict);
   * other-language text → used only if the first pass left ≥ 25 % of the song's confident
     singing wordless (the song is substantially in another language), and the detector was not
     ≥ 0.9 sure of the song language for that clip. Otherwise it is rejected and the passage goes
     to route 4. In an English song the wordless bits are ad-libs and vocables, and a forced
     French or Spanish decode of them is invented text (measured: dont_stop_believin,
     you_get_what_you_give, smells_like_teen_spirit picked fr/la/es on such passages).

   Words of other languages are syllabified by vowel groups (accent-folded), with pyphen `<lang>`
   breaks where pyphen has the language, and without CMUdict / English silent-e rules
   (`syllables.word_pieces(word, lang)`).
4. `pitch` — **pitch-only** (`rb3f/vocals/pitchonly.py`). Confident sung frames farther than
   0.25 s from every word, merged across 0.6 s into passages of ≥ 0.4 s. Within them:
   * one placeholder word `ah` per articulated syllable: voiced runs split at ≥ 4 dB energy
     dips. Pitch changes inside a run become `+` melisma notes through the usual
     `notes.analyse_syllable`. Runs with more than 6 stable regions are split at the pitch steps;
   * units with < 0.15 s of confident frames are skipped;
   * placeholder phrases are never talkies. Placeholders inside a spoken phrase are removed;
   * the phrase DP adds +3 to a break between placeholder and real words.

   Corpus check for the token: across 184 charts, "oh" appears in 91, "na" 78, "ah" 36, "ooh" 33.
   `ah` was chosen because it reads as a vocable and not a lyric word.

### 9.2 No tube over silence (`notes.trim_to_voicing`, all routes)
In addition to the round-2 tail trim, each syllable loses:
* leading stem silence ≥ 0.1 s (unvoiced *and* 40 dB below the stem p95). An audible unvoiced
  consonant is kept;
* everything after an inner silence ≥ 0.25 s, or before it when the later part has more voiced
  time (`summary.tail_trim.silence_cut_s`).

Cause found in the audit: syllables in a word are contiguous. When the singer stopped between two
syllables of a word (or CTC placed a start early), the next syllable started in silence, and only
ends were trimmed.

### 9.3 Coverage figures (`rb3f/vocals/coverage.py`; vocals.json `coverage` + `summary.coverage`)
* confident sung lead = 10 ms frames that meet all of:
  * voiced;
  * within 26 dB of the stem p95;
  * inside a stable pitch region ≥ 0.12 s;

  runs merged across 0.3 s, and passages with < 0.4 s of such frames dropped;
* `uncovered_sung_s` = confident frames outside every lead phrase (± 0.15 s);
* `notes_over_silence_s` = charted note time over stem-silent runs ≥ 0.15 s.

`coverage.confident_runs` / `silent_runs` are stored (times only), so `rb3f validate` checks the
**chart** (after hand edits) without re-tracking pitch.

Validator (`rb3f.validate` → `coverage.check_chart`, warnings only):
* `vocal_uncovered`: ≥ 6 s in total, or one passage with ≥ 3 s uncovered;
* `vocal_over_silence`: ≥ 1 s in total, or one note with ≥ 0.5 s of silence under it. Notes with
  ≥ 0.2 s are listed.

Thresholds come from the audit below. With the new code, every song is at ≤ 2.3 s uncovered and
≤ 0.5 s over silence. The old outputs that players complained about are at 9-35 s and 1.2-10 s.

### 9.4 Worker bug fixed
`asr_worker.py` printed the transcript through the console code page. `-I` ignores
PYTHONIOENCODING, so any letter outside cp1252 (e.g. a macron vowel) crashed the worker after
decoding. It now writes UTF-8 bytes.

### 9.5 Audit (13 songs; before = the current `analysis/vocals.json`, after = the dev code on scratch copies `zz_voc_*`, ASR transcript reused)

Seconds, numbers only. "uncovered" = confident sung lead outside every phrase; "over silence" = note
time over lead-stem silence (worst single note in brackets). The analysis signal is the lead stem
plus any promoted backing.

| song | phrases before / after | confident sung | uncovered before → after | over silence before → after | after, charted s by route: asr / asr_lang / pitch | language search |
|---|---|---|---|---|---|---|
| we_know_the_way | 15 / 23 | 83.2 | **34.7 → 0.0** | 0.06 → 0.08 | 51.5 / 29.4 / 15.9 | first pass left 46 % wordless; 2 clips other-language (mi) |
| great_balls_of_fire_live | 20 / 23 | 60.2 | 9.0 → 0.7 | **3.06 (1.26) → 0.02** | 66.5 / 0 / 9.9 | nothing usable |
| dont_stop_believin | 41 / 48 | 136.0 | 1.8 → 0.5 | 1.39 (0.43) → 0.23 | 135.1 / 5.1 / 21.0 | 1 rejected (foreign), 1 English |
| evil_woman | 41 / 46 | 102.3 | **14.9 → 0.6** | **10.06 (1.48) → 0.22** | 100.8 / 21.8 / 4.5 | outro: English (100 % CMUdict) |
| take_me_out | 38 / 39 | 81.3 | 5.5 → 2.2 | 2.75 (1.10) → 0.49 | 104.8 / 0 / 6.7 | nothing usable |
| shout_pts_1_2 | 64 / 69 | 169.3 | 13.9 → 1.2 | 1.32 (0.74) → 0.0 | 190.1 / 3.9 / 33.4 | 1 English |
| you_get_what_you_give | 52 / 56 | 176.7 | 13.0 → 0.0 | 0.81 (0.80) → 0.01 | 182.2 / 17.3 / 20.6 | 1 rejected, 1 English |
| smells_like_teen_spirit | 49 / 51 | 121.5 | 4.4 → 1.3 | 0.87 (0.53) → 0.0 | 158.5 / 2.9 / 4.1 | 1 English |
| uprising | 37 / 39 | 97.7 | 3.1 → 0.5 | 0.0 → 0.0 | 122.1 / 0 / 9.2 | nothing usable |
| time | 36 / 43 | 126.9 | 12.9 → 0.5 | **4.89 (2.05) → 0.08** | 131.3 / 2.6 / 21.7 | 2 rejected, 2 English |
| runaway | 57 / 57 | 126.3 | 0.3 → 0.3 | 1.22 (0.33) → 0.31 | 193.1 / 0 / 0 | not needed |
| baby_its_cold_outside | 34 / 36 | 76.2 | 0.2 → 0.3 | **3.52 (1.34) → 0.78** | 106.2 / 0 / 7.5 | nothing usable (see §10: the second singer is in the backing stem) |
| where_you_are | 46 / 48 | 112.5 | 8.5 → 0.04 | 0.01 → 0.01 | 138.0 / 0 / 10.7 | 1 rejected (wordless choir → pitch-only) |

What causes the uncovered seconds before the fix:
* promoted backing passages that ASR left wordless (evil_woman outro 219-249 s, time 256-281 s,
  great_balls 58-65 s, where_you_are 158-162 s, we_know_the_way 24.5-29.2 s);
* non-English singing (we_know_the_way 30-68 s);
* ad-libs and vocables.

Notes over silence come from syllables that start in silence, or that run on after the singer
stopped inside a word (§9.2). On great_balls_of_fire_live, `vocals.json` also predates the
round-2 tail trim. That is the systematic cause of "a line shown when there's nothing" there.
Timing checks for "lyrics slightly off" (no systematic offset found):
* chart notes vs vocals.json agree to ±15 ms (p90);
* syllable starts vs voicing onsets: median −0.01 s;
* stems re-written today are sample-identical to the ones analysed.

Note: the beatgrids of great_balls, dont_stop_believin, shout and time were regenerated after
their charts. Each chart is self-consistent, but a vocals `--chart` re-run on those songs uses the
chart's tempo map, so they stay consistent.

## 10. Duets (baby_its_cold_outside) — assessment and proposal (implemented in round 4, §11)

**Measured** (confident sung frames; lead = `vocals_lead`, other = `vocals_backing`):
* the lead stem holds singer A (median MIDI 50) for 76 s;
* the backing stem holds singer B (median MIDI 60) for 78 s: 35 s while A is silent (B's own
  call/response lines) and 42 s simultaneous with A;
* the karaoke separator put B in the backing stem, so the lead-only pipeline never hears her.
  Current chart: 8.5 s of B's solo singing lies outside every phrase, 6.9 s inside phrases with no
  note, and 20 s under A's notes — A's tubes and words carry on through B's lines, which is where
  its 3.5 s of notes over lead-stem silence came from. In short, the solo part reads as a
  male-only line with gaps;
* `--voices on` (ensemble mode) cannot fix this. It splits the *lead* stem, which holds one voice
  here:
  * 3 overlap spans, 2.3 s in total;
  * roles: 35 phrases adult_male, 1 young_woman;
  * 12 words moved to 3 harmony lines, 2 words dropped;
  * HARM2 22 notes, of which 12 more were removed for lying outside lead phrases;
  * B's 35 s of solo lines are still missing.

**Proposal** (not implemented: it adds a distinct HARM1 part and a second word pass, beyond the
`--voices` option):
1. *Detect a second solo singer in the backing stem*. Conditions:
   * ≥ 15 s of confident backing singing while the lead is silent;
   * monophonic (basic-pitch polyphony ≤ 1 for most frames);
   * register ≥ 4 st from the lead;
   * or `song.json: "duet": true`.
2. *Second word pass*: the same ASR + CTC + syllable + note pipeline on the backing stem's
   activity clips, with its own F0 track. Words not covered get the pitch-only route.
3. *PART VOCALS = one line that alternates singers*: A's phrases plus B's phrases where A is
   silent ("when singers trade lines you may include both", authoring reference §5.3). In
   overlaps it follows the singer whose phrase started first. Phrase DP over the merged word list.
4. *HARM1 = singer A, HARM2 = singer B, each with their own words*:
   * HARM1 phrases = PART VOCALS phrases (identical spans), so vocal overdrive stays identical on
     PART VOCALS and HARM1 (`chart/overdrive.py` already copies it);
   * every HARM1/HARM2 note lies inside those spans, because the spans were built from both
     singers' notes;
   * HARM3 keeps the parallel backing harmonies, lyrics hidden.
5. Code touched:
   * `vocals/pipeline.py` (second line, `vocals.json: duet`);
   * `vocals/tochart.py` (emit a `harm1` part distinct from `vocals`; `write_into_chart` writes
     it);
   * `chart/pipeline.py` merge of the `harm1` part (the model and the MIDI writer already support
     a distinct HARM1);
   * tests;
   * the Magma check that HARM1 phrases cover HARM2.
6. A cheaper first step that fits today's design: in duet songs, promote the backing stem into
   the lead signal for B's solo lines with a shorter minimum span (0.5 s instead of 1.5 s). The
   solo line then alternates. B's words come from ASR on the promoted signal. This gives no
   HARM2 for her simultaneous lines.

## 11. Round 4 — duet mode (`rb3f/vocals/duet.py`)

Built on §10, simpler than the proposal. **HARM1 stays a copy of PART VOCALS**; no separate
`harm1` part is needed:
* PART VOCALS alternates between the singers;
* the singer who is *not* on the solo line at a given moment sings her (or his) own words on HARM2;
* the writer derives HARM1 from PART VOCALS (same notes, same phrases), so vocal overdrive is
  identical on both.

The chart-merge code (`chart/pipeline.py`, MIDI writer) is untouched.

**Detection** (always computed; `summary.duet` in every vocals.json, chart output unchanged unless
detected; `song.json "duet": true/false` or `rb3f vocals --duet on|off` override it):
* backing F0 (FCPE) on `vocals_backing`. A stem *sings* in a frame when that frame is confident
  (coverage.py rules, loudness against the lead's p95) and not ≥ 12 dB under the other stem
  (bleed);
* solo = singing with the other stem silent within ±0.25 s;
* duet = all of:
  * ≥ 15 s of solo singing on each stem;
  * ≥ 12 alternations between A-solo and B-solo passages;
  * ≥ 12 B-solo passages, median ≥ 0.8 s;
  * median pitches of the two solo sets ≥ 4 st apart.

Measured stats:

| song | A solo s | B solo s | turns | B passages | register A / B |
|---|---|---|---|---|---|
| baby_its_cold_outside | 22.4 | 27.1 | **25** | **23** | 49.8 / 60.0 → duet |
| shout_pts_1_2 | 90.4 | 17.6 | 8 | 13 | 65.3 / 65.3 |
| you_get_what_you_give | 110.9 | 10.6 | 6 | 8 | 62.7 / 64.2 |
| evil_woman | 62.3 | 9.4 | 9 | 6 | 60.6 / 57.1 |
| we_know_the_way | 34.0 | 13.5 | 3 | 3 | 61.0 / 45.1 |
| smells_like_teen_spirit | 44.4 | 11.7 | 4 | 9 | 59.8 / 67.0 |
| the other 7 | – | ≤ 8.9 | ≤ 7 | ≤ 6 | – |

Backing "oohs" under the lead never count as B solo: they are under the lead, and usually quieter
than it.

**Pipeline when detected** (ASR route; with a lyrics.txt the words cannot be attributed, so the
song stays one line):
1. Second word pass on the backing stem:
   * Whisper on clips where B sings (song language), stored in `vocals.json: duet.asr_raw`;
   * CTC on the backing emissions;
   * voice check / pitch-only placeholders on B's own track.
2. Bleed: a word recognised on one stem over the *other* singer's solo line (≥ 50 % of its frames,
   < 20 % own singing) is dropped.
3. Syllables and notes per singer on that singer's track.
   Each singer's track is unvoiced where the other singer sings alone (`duet.without`), so a
   tube is never carried on by bleed.
4. Solo line (`duet.segments` + `duet.solo_line`):
   * each singer's words are cut into turns at rests ≥ 0.6 s;
   * turns are taken in time order;
   * a word of a turn that starts while the other singer's turn is running goes to the
     simultaneous line only if it is sung *at the same time as* one of that turn's words. In the
     running singer's rests it stays on the solo line (a single player sings whoever is singing);
   * words after the running turn's end continue the solo line.
5. Phrases: the breath DP over the solo words. **A phrase never spans a change of singer.**
   Talky decision and tail / silence trim run per singer on that singer's track.
6. The simultaneous lines become `harmony_lines` (role `second_singer`) → HARM2 through the
   existing tochart path. Dropped:
   * unison (< 1 st: the solo voice's bleed);
   * the same word an octave away (doubling, not a second part).
7. Backing-stem notes that are B's own sung notes are removed from the parallel-harmony
   candidates (her line is already charted).
8. tochart:
   * `octave_plan` makes register jumps at a change of singer free, so neither singer is moved an
     octave to match the other;
   * `extend_phrases` grows PART VOCALS phrases (≤ 1 bar, never into a neighbour) over HARM2 notes
     sung during the solo singer's rests. Anything still outside a lead phrase is dropped as
     before;
   * `_phrase_spans` (all songs) merges a phrase marker that cannot reach the Magma minimum
     length (a quarter note) with its nearer neighbour. It only fires where the old code would
     have produced a `phrase_short` error: unchanged on all 12 other songs.
9. Coverage:
   * "confident sung lead" = lead-confident frames ∪ B-solo frames;
   * "silence" = both stems silent;
   * `duet.coverage` reports per-singer solo seconds inside phrases and overlap seconds under HARM2
     notes;
   * the stored runs make `rb3f validate`'s `vocal_uncovered` count her missing lines.

**Result, baby_its_cold_outside** (scratch copy, live chart.json copied in; seconds from the
detection masks; "under notes" = covered by a note tube):

| | live chart (before) | duet mode (after) |
|---|---|---|
| PART VOCALS phrases / notes / OD | 34 / 335 / 7 | 45 / 384 / 9 |
| HARM1 | copy of PART VOCALS | copy of PART VOCALS (phrases and OD identical, checked in the written MIDI) |
| HARM2 notes | 0 | 147 (her or his own words) |
| singer A solo 22.4 s: in phrases / under notes | 22.4 / 22.4 | 22.2 / 19.4 |
| singer B solo 27.1 s: in phrases / under notes | 22.0 / 15.5 | 26.9 / 25.0 |
| both singing 31.6 s: under HARM2 notes | 0 | 20.4 (7.2 of the remaining 11.2 s is unison / octave doubling, left out on purpose) |
| B solo under no PART VOCALS note at all | 11.6 | 2.1 |
| validate | 0 errors | 0 errors, 3 warnings (fun_sparse) |

The duet-aware `uncovered_sung_s` is 5.08 s on the live chart and 0.37 s after. Under the
lead-only measure the live chart read 0.3 s.

Limitations:
* `uncovered_sung_s` counts frames outside *phrases*. A phrase whose tube belongs to the wrong
  singer counts as covered. The "under notes" figures above are the better duet check.
* With a lyrics.txt the words cannot be attributed to a singer, so duet mode is skipped (logged).
* Only two singers. Ensemble mode (lead stem split into voices) is not combined with duet mode.
* The language search's Whisper temperature fallback used to sample differently on each run.
  you_get_what_you_give came back with other words on one clip, so its round-3 numbers were not
  reproducible. The worker now seeds CTranslate2 (`set_random_seed(1234)`), and two runs gave
  identical results.

## 12. Round 5 — phrase segmentation, word QA, singer guess, vocal check

### 12.1 Phrases follow the singing (`phrases.py`)

**Cause (measured).** The old cost model had three problems.

* In the recognition path, two one-bar lines split by a breath of g seconds cost
  2 × (1.5 + 1) − min(g, 1.2)/0.35 ≥ 1.57 to split and 1.0 to merge. So any breath shorter than
  the 1.6 s hard gap never split them, and phrase length followed the bar grid. (The reviewer's
  reading; I confirmed it analytically and on the corpus benchmark below.)
* With a lyrics.txt the same case is a near tie, so repeats could flip.
* Word ends are extended through voicing. Reverb and bleed keep the stem "voiced", so a breath
  rarely shows as a gap between words: median word gap 0.03 s, and only 13.5 % of word gaps have
  an audible rest of ≥ 0.25 s.

**Changes:**
* **Rests first.** A break earns `rest_reward(g)`: −3 below 0.1 s (it cuts a sung line), rising to
  +5 at 0.6 s and +6 at 1.6 s. g is the larger of the word gap and `words.rest_evidence`: the
  longest run of unvoiced or ≥ 15 dB-quieter frames at the word boundary, measured on the audio
  rather than on the extended word spans.
* **Bar grid only as a prior.** The period term is weighted 0.5. Phrases cost 1.5 each. Sung length
  over 12 beats costs 1 per beat (Harmonix: 2 % of phrases are longer than 13.5 beats). A phrase of
  ≤ 2 syllables costs 2 unless rests ≥ 1 s isolate it.
* **Recogniser cues.** +1 at a recogniser segment change, +1 at a sentence start (`seg` / `sent` are
  now kept on words in vocals.json).
* **lyrics.txt lines are near-hard breaks.** +8 at a line change, at least enough to cancel any
  cut-line cost. −6 for a break inside a line unless the pause there is ≥ 1.5 s.
* **Repeated lines** (`repeats` + `consistent_group`):
  * runs of ≥ 6 words with the same pitch intervals (±1 st) and rhythm are found;
  * after a first pass, every offset where the occurrences disagree gets ±3 toward the majority of
    the occurrences (audible rest as tie-break);
  * a second pass applies these.
* **Phrase-final vowels end by level.** A phrase-final vowel ends where its level drops 15 dB below
  the syllable median (`notes._tail_by_energy`), so breaths show in the chart instead of tubes
  running into them.
* **Tuning.** Parameters were tuned on the 115 Harmonix charts' own word timing (boundary F1
  against the charts' phrase starts, even half; odd half held out) and checked on our 13 songs
  (see the tables).

`rb3f.vocals.phrasestats` holds the measurement code: per-chart phrase stats, corpus aggregate, and
the segmenter benchmark helpers. The corpus figures are in the table rows "corpus". `R:\corpus\profile.json`
and `corpus_profile.py` were **not** changed. The vocal-phrase norms needed here are computed by
`phrasestats.corpus_stats()`.

**Before → after, our 13 songs** (dev code on scratch copies; transcripts reused; chart conversion
of vocals.json). Columns:
* phrase length in beats (p10 / p50 / p90);
* syllables per phrase (p10 / p50 / p90);
* share of boundaries on a sung rest ≥ 250 ms;
* share of boundaries on a rest < 100 ms ("cuts line");
* share of phrases with ≤ 2 syllables;
* share of phrases longer than 13.5 beats;
* repeat consistency (number of repeated-run pairs).

| song | before: beats | after: beats | before / after: syl p50 | on rest ≥ 250 ms | cuts line | ≤ 2 syl | > 13.5 beats | repeat consistency |
|---|---|---|---|---|---|---|---|---|
| we_know_the_way | 5.36/7.91/9.43 | 3.47/8.06/12.26 | 11.00 / 9.50 | 0.46 → 0.52 | 0.46 → 0.24 | 0.17 → 0.14 | 0.00 → 0.00 | 1.00 (1) → 1.00 (1) |
| great_balls_of_fire_live | 2.38/4.06/8.17 | 2.01/3.76/7.86 | 10.00 / 8.50 | 0.82 → 0.85 | 0.09 → 0.00 | 0.09 → 0.04 | 0.00 → 0.00 | 0.33 (3) → 1.00 (4) |
| dont_stop_believin | 4.10/7.47/9.17 | 4.98/8.88/12.29 | 6.00 / 7.00 | 0.45 → 0.55 | 0.51 → 0.37 | 0.21 → 0.08 | 0.02 → 0.05 | 1.00 (1) → - (0) |
| evil_woman | 3.88/6.53/12.09 | 3.62/6.12/11.99 | 8.50 / 8.00 | 0.76 → 0.76 | 0.16 → 0.13 | 0.07 → 0.02 | 0.00 → 0.02 | 0.33 (3) → 0.50 (2) |
| take_me_out | 2.68/7.38/9.39 | 2.36/5.25/9.29 | 7.00 / 5.00 | 0.68 → 0.73 | 0.18 → 0.11 | 0.10 → 0.16 | 0.00 → 0.00 | 0.50 (36) → 0.90 (41) |
| shout_pts_1_2 | 5.38/8.22/12.10 | 6.14/10.16/12.90 | 9.00 / 10.00 | 0.25 → 0.34 | 0.59 → 0.45 | 0.06 → 0.04 | 0.01 → 0.05 | 0.20 (5) → 0.00 (7) |
| you_get_what_you_give | 5.80/8.06/9.45 | 5.61/9.42/12.39 | 9.00 / 10.00 | 0.18 → 0.26 | 0.80 → 0.72 | 0.14 → 0.10 | 0.02 → 0.02 | 0.20 (10) → 0.00 (11) |
| smells_like_teen_spirit | 3.38/7.75/9.62 | 3.32/7.19/10.96 | 8.00 / 7.00 | 0.64 → 0.76 | 0.32 → 0.17 | 0.10 → 0.07 | 0.00 → 0.02 | 1.00 (1) → 1.00 (1) |
| uprising | 5.09/7.88/11.76 | 5.25/8.06/12.36 | 5.00 / 6.00 | 0.45 → 0.56 | 0.40 → 0.27 | 0.18 → 0.03 | 0.03 → 0.06 | - (0) → - (0) |
| time | 5.01/8.22/12.11 | 5.16/8.50/12.19 | 8.00 / 8.00 | 0.50 → 0.57 | 0.48 → 0.38 | 0.12 → 0.05 | 0.00 → 0.00 | 0.00 (1) → 0.00 (1) |
| runaway | 3.34/6.34/8.25 | 2.17/3.78/6.84 | 13.00 / 9.00 | 0.80 → 0.79 | 0.02 → 0.01 | 0.00 → 0.00 | 0.00 → 0.00 | 0.31 (16) → 0.47 (15) |
| baby_its_cold_outside | 3.27/5.62/9.17 | 3.35/5.22/11.72 | 6.00 / 7.00 | 0.25 → 0.45 | 0.50 → 0.31 | 0.09 → 0.05 | 0.00 → 0.00 | - (0) → - (0) |
| where_you_are | 3.47/7.89/9.17 | 3.62/4.91/11.59 | 11.00 / 8.00 | 0.55 → 0.68 | 0.28 → 0.16 | 0.08 → 0.04 | 0.00 → 0.00 | 0.50 (2) → 1.00 (2) |
| **median over songs** | p50 7.75 | p50 7.19 | 8.5 / 8.0 | 0.50 → 0.58 | 0.40 → 0.24 | 0.10 → 0.05 | 0.00 → 0.00 | 0.33 → 0.70 |
| corpus (115 Harmonix, median of per-chart values) | 6.14/7.75/10.50 | | 9.0 | 0.91 | 0.00 | 0.00 | 0.02 | 1.00 (mean 0.85) |

**Against references** (`rb3f vocals-eval`, phrase F1 at 500 ms; "align" = forced alignment of the
reference's own lines):

| | Starman ASR | Starman align | You're Welcome ASR | You're Welcome align |
|---|---|---|---|---|
| phrase F1 before → after | 0.465 → **0.495** | 0.747 → 0.747 | 0.828 → **0.846** | 0.943 → 0.943 |
| onset F1 @100 ms | 0.770 → 0.771 | 0.816 → 0.816 | 0.873 → 0.882 | 0.876 → 0.887 |

The align figure for Starman stays at 0.747 even though 44 of 43 reference lines come back as
phrases. The line breaks are now kept; the misses are word timing (phrase edges > 500 ms off),
not segmentation.

Corpus segmenter benchmark (word timing from the charts, F1 of phrase starts against the charts'
own):
* recognition path 0.689 → 0.725;
* lines given 0.956 → 0.964;
* repeat consistency 0.70 → 0.80 (Harmonix 1.00 median, 0.85 mean).

**Still off:** you_get_what_you_give (cuts line 0.72), shout_pts_1_2 (0.45) and
baby_its_cold_outside (0.31). Their audible rests are rare: you_get_what_you_give has 12 audible
rests ≥ 0.25 s in 398 words. Boundaries there are placed by length and recogniser cues, and the
notes either side touch. Breaths may hide under reverb or backing that the 15 dB rule does not
separate. Not resolved.

### 12.2 Words

* **Confidence statistics** (recogniser word probability; 13 songs, 4049 words):
  * mean 0.898, 4.4 % below 0.5;
  * inside loud backing (≥ −6 dB vs the lead): 1412 words, mean 0.881;
  * long melismas (≥ 3 notes on a syllable): 113 words, mean 0.892;
  * fast passages (≥ 5 syllables/s): 133 words, mean 0.827;
  * everything else: 0.912.
  * Weakest songs: smells_like_teen_spirit 0.79, evil_woman 0.84, shout_pts_1_2 0.84 (evil_woman
    in loud backing 0.68).
  * The per-song table is in the round-5 report. After this round the figures are unchanged:
    0.897 / 4.4 %, the same words.
* **Re-decode experiment (`--redecode`, off by default).** Low-confidence segments are decoded again
  on the lead and on the full vocal stem, with a prompt of the song's own confident words (passed
  over the pipe, never written to disk). On Starman, 6 segments qualified, and every alternative
  was *less* confident: mean p 0.63-0.83 against the originals' 0.84-0.93. Nothing was replaced;
  WER stayed 0.246 (You're Welcome 0.094). Whisper here is confidently wrong rather than unsure, so
  confidence-driven re-decoding cannot find its errors. The supported route for exact words is
  `lyrics.txt`: the alignment test gives WER 0.02 / 0.003.
* **Repetition consensus** (a chorus recognised three ways): not implemented. Without a
  reference, picking the "best-supported" reading needs a confidence signal, and the measurements
  above show the recogniser's confidence does not track its errors.
* **Contractions** are split as Rock Band writes them: `should- n't`, `it- 'd`, `could- n't- 've`.
  Before, `shouldn't` was one syllable although CMUdict counts two.
* **Syllable boundary snapping** moves to a nearby onset only when exactly one clear onset is in the
  window (a second local peak ≥ 0.8 × the highest keeps the aligner's time).
* **lyrics.txt:**
  * `rb3f lyrics new <slug>` writes a template with a commented header (format, sections, `>`
    spoken, `A:` / `B:` / `AB:` singer tags) and never overwrites; `rb3f lyrics status <slug>`
    gives counts only;
  * `#` lines are comments;
  * pasted section labels (`Chorus:`, `(Verse 2)`, `Pre-chorus`, `Bridge`, `Hook`, `Outro` ...)
    and artist/title lines are skipped and counted;
  * repeat marks (`x2`, `(x3)`, `[repeat]`) are removed with a warning; they are not expanded;
  * numbers are spelled out (as before);
  * QA: `summary.lyrics_file.recognition_match` is the share of supplied words the recogniser
    heard, in order. It needs a stored transcript; `--lyrics-check` runs recognition for it;
  * if whole-song alignment fails, the supplied words are mapped onto the recognised word slots
    (in-order match, unmatched words interpolated), get the recogniser's segment ids, and are
    re-aligned segment by segment. Before, the supplied text was dropped for recognised words.
* **Duets with a lyrics file.** With singer-tagged lines, A lines are aligned on the lead stem and
  B lines on the backing stem, then the duet flow runs as with recognition. Untagged lyrics in a
  duet are charted as one line, logged as before.

### 12.3 Singer guess (`rb3f/vocals/gender.py`)
Two cues, with a confidence and an `unsure` flag:
* **Median pitch.** Decides alone below MIDI 58 or above 67.
* **Vocal-tract length** from LPC formants F1-F3 of loud, stable, low-F0 frames of the lead stem
  (VTL = c / 2ΔF).
  * Measured: the 13 male leads give 16.3-18.4 cm.
  * The one female voice available (baby_its_cold_outside's second singer, from the backing stem)
    gives 15.3 cm.
  * Thresholds: male ≥ 16.2, female ≤ 15.2, a blend in between. These are **provisional**: there
    is one female example, and the corpus library's `vocal_gender` does not separate charts by
    pitch at all, so it cannot calibrate.

Results:

| song | median pitch | tract cm | guess | confidence |
|---|---|---|---|---|
| take_me_out | 61.2 | 17.4 | male | 1.0 |
| you_get_what_you_give | 63.8 | 16.6 | male | 1.0 |
| shout_pts_1_2 | 65.2 | 16.4 | male | 1.0 |
| dont_stop_believin | 66.8 | 16.3 | male | 0.73 |

The other 9 songs: male, 1.0. Female test voice: female, 0.52.

Wiring:
* `vocals.json summary.gender` holds the guess and its cues;
* `summary.gender_guess` is None when unsure;
* tochart writes `vocal_gender_suggested`, `vocal_gender_confidence` and `vocal_gender_unsure` to
  song.json, and sets `vocal_gender` only when it is empty and the guess is not unsure. A stated
  value is never overwritten.

### 12.4 Reference-free vocal check (`rb3f vocals-check <slug>`, `rb3f/vocals/check.py`)
* Reads chart.json, so it also judges hand edits.
* Tracks the lead stem (plus the promoted backing spans) with **torchcrepe full**: bundled
  weights, independent of the FCPE that built the notes.
* Per note: ok, octave, wrong (> 1.5 st off) or silent. Also per-phrase sung time against marker
  length, uncovered sung time, and 20 s window flags.
* Writes `qa/vocals/check.json` and a PNG per flagged window: sung-pitch dots over note boxes
  coloured by verdict, phrases shaded, time ticks only, no text. The audio is read only.
* `rb3f validate` turns flagged windows into `vocal_check` warnings, and gives `vocal_check_stale`
  when the chart's vocals changed after the check.

Scratch results (pitched notes ok / octave / wrong / silent):
* great_balls_of_fire_live, live chart (old vocals):
  * 218 / 10 / 23 / 13 of 264;
  * the 60 s window is flagged: promoted crowd singing an octave above the notes, and 3.1 s sung
    outside phrases;
  * after: 221 / 26 / 25 / 17 of 289, uncovered 4.8 → 1.1 s.
* The octave verdicts mostly fall on phrases that `tochart.octave_plan` deliberately moved.
  Scoring is octave-free, so `octave` is informational.
* you_get_what_you_give: 493 / 21 / 81 / 13 of 608.
* we_know_the_way: 217 / 11 / 14 / 5 of 247.

### 12.5 Harmonies for stacked backing voices (Twist and Shout, before the audio exists)
What the current path does, probed with synthetic notes through `harmony.pick_harmonies`:
* **Lead holds a line while three backing voices enter one at a time** (64, then 67, then 55
  against a lead at 60): HARM2 gets only the first upper voice (64) from its entry on; HARM3 gets
  the lower voice (55). The second upper voice (67) is never charted. Per lead note, only the
  strongest candidate above and the strongest below are kept.
* **The chord built before the lead joins:** nothing on HARM2/HARM3. Harmonies are only paired
  with lead notes.
  * If the lead stem is silent ≥ 1.5 s while the backing is loud, the backing is promoted into
    PART VOCALS.
  * Its single-pitch tracker then follows whichever voice is loudest, as `ah` placeholders or
    recognised words.
* **Call and response** (backing echoes after the lead): no harmony. The echoes reach PART VOCALS
  only when promoted (≥ 1.5 s, loud). Shorter echoes are not charted, and the coverage figure does
  not count them, since it measures the lead stem plus promoted spans.
* **Duet mode** would not trigger: the backing voices share the lead's register and are not one
  monophonic singer.
* **What it needs** (not done): harmony candidates should come from a polyphonic tracker over the
  backing stem's own phrases, not only from lead-note pairing. Then:
  * more than one voice per side;
  * echo lines taken as lines with their own words (as duet mode does);
  * HARM3 from the second-highest voice when two sit above the lead.

## 13. Round 6 — harmonies from the backing stem's own voices (`streams.py`, `tochart.build_stream_harmonies`)

### 13.1 What Harmonix does (78 Harmonix charts with harmonies in corpus/mid)

* **Which part a backing line goes on.** HARM2 has 13 487 notes and HARM3 7 099. Of these, 1 082
  HARM2 and 892 HARM3 notes (8 % / 13 %) are sung while PART VOCALS has no note: backing alone.
* **Block harmony.**
  * 82 % of HARM2 notes and 71 % of HARM3 notes share their tick and lyric with the lead.
  * 7 % / 11 % share the tick but have other words; 6 % / 10 % are offset from the lead.
  * Only 8 % of HARM3 lyrics are hidden (`$`). Lyrics are hidden where the words differ, not
    always.
* **HARM1 is not a copy of PART VOCALS.** It differs in 76 of the 78 charts. Of the 1 712 PART
  VOCALS notes that HARM1 lacks, 1 551 (91 %) are a HARM2/HARM3 note.
* **When HARM1 (the lead singer) rests and the harmony parts sing** (2 928 notes), PART VOCALS:
  * **rests** for 42 % (48 songs);
  * **takes that same voice** for 43 % (31 songs);
  * sings another note for 14 %.
* **Which voice PART VOCALS takes.** Where PART VOCALS sings while HARM1 rests, the note it sings
  matches HARM2 (1 081 notes), HARM3 (82) or both (58). It is the **top** voice 91 % of the time
  (1 106 of 1 221).
* **Where the lead sits.** Against two simultaneous harmony voices, the lead is on top 2 954
  times, between them 1 989 times and below both 2 403 times. HARM2 / HARM3 are ordered only
  between themselves (HARM2 higher).
* **Staggered entries.** HARM2/HARM3 notes that start ≥ 1 beat apart and then overlap ≥ 1 beat
  occur 83 times (Total Eclipse of the Heart 24, It's My Life 12): rare, but real.

Authoring reference §5.3 says to author the part you would sing along to, and that when singers
trade lines you may include both. Nothing more specific was found for gang vocals or
call-and-response.

**Choice for PART VOCALS (= HARM1 in our model):**
* Unchanged where the lead sings.
* It carries a backing-only passage when the existing promotion fires (lead stem silent ≥ 1.5 s
  with loud backing), i.e. the prominent, sing-along case.
* There it takes the **top voice** of a stack (`tochart.top_voice_in_promoted`: a backing voice
  2-12 st above the promoted line over ≥ 60 % of the note). The voice it leaves becomes a harmony
  candidate.
* Short echoes stay off PART VOCALS (the "rests" half of Harmonix practice) and go to HARM2/HARM3,
  with the HARM1 phrase extended over them.

### 13.2 Harmony from streams

The **modules** are `rb3f/vocals/streams.py`, `tochart.build_stream_harmonies` and
`tochart.top_voice_in_promoted`, behind `tochart.HARMONY_MODE`. It is `"streams"` by default and
`"paired"` gives the old lead-note pairing. Duet songs keep the round-4 path.

* **Multi-pitch source.** basic-pitch's polyphonic notes on the backing stem plus the FCPE line
  (already in `backing.notes`). Same-pitch duplicates are merged. The lead is **not** subtracted
  from the audio: the karaoke separator already split it. Instead, the stretches of a backing note
  that double the lead (unison within 1 st, or an octave) are cut out, so a held chord note keeps
  its non-doubling part.
* **Streams.** Voice-leading in time order. A note joins the free voice whose last pitch is nearest
  (≤ 7 st, ≤ 2 s rest), with a crossing penalty, and at most 3 voices sound at once. A held note
  keeps its voice, so a voice entering below or above a chord never relabels the others.
* **Parts.** Per HARM1 phrase, streams are ranked by median pitch: highest → HARM2, next → HARM3,
  the rest are dropped (`third_stream_notes_dropped`). The ranking is fixed for the phrase, so
  parts never swap mid-phrase. HARM1 stays the writer's copy of PART VOCALS.
* **Timing and words.**
  * A stream note that starts within 0.15 s of a lead note, covers ≥ 50 % of it and is not much
    longer takes the lead note's tick, length and lyric (block harmony).
  * Other notes keep their own timing, with:
    * words recognised on the backing stem where it sings alone (`backing.words`; recognition
      runs only on those clips);
    * `+` on a held / legato continuation;
    * `ah` otherwise.
  * HARM3's lyric is hidden (`$`) only where HARM2 sings different words at the same time.
* **Phrases.** Harmony sung in the lead's rests grows the HARM1 = PART VOCALS phrase over it (≤ 1
  bar, never into a neighbour; `extend_phrases`), as Harmonix covers backing-only harmony. Notes
  still outside a phrase are dropped as before (`harm_outside_lead_phrase` cannot occur).
* **Keeping a part.** A part is kept when it has ≥ max(12 notes, 3 % of lead notes) **or** ≥ 4 s of
  held singing. A held chord is few notes.
* **Coverage.** `coverage.backing_runs` (backing singing that does not double the lead) feeds
  `coverage.harmony_coverage`: backing seconds with / without a HARM2/HARM3 note. These appear in
  the validator metrics as `vocals.coverage.harmony`.
* **`rb3f vocals-check`.** Also tracks the backing stem (torchcrepe) and gives per harmony part:
  * ok: the dominant backing voice sings the note (octave allowed);
  * other: the backing sings but another pitch, possibly a quieter voice of the chord, which this
    monophonic check cannot see;
  * silent;
  * plus backing singing with no harmony note.

**Synthetic tests (made-up words):**
* a voice entering at a time into a chord;
* echoes in the lead's rests → HARM2 inside extended phrases, with placeholders;
* a sustained 3-note chord with the lead on top → HARM2 = upper backing voice, HARM3 = middle,
  the third dropped, lead untouched;
* a promoted stack → PART VOCALS moves to the top voice as it enters, and the voices it leaves fill
  HARM2 (upper) / HARM3 (lower);
* doubling removal.

**Regression / benefit** (same vocals.json, old pairing vs streams; backing seconds = backing
singing that does not double the lead):

| song | HARM2 notes before → after | HARM3 notes before → after | backing sung s | with a harmony note before → after | PART VOCALS notes changed | phrases changed |
|---|---|---|---|---|---|---|
| where_you_are (ensemble) | 69 → 128 | 0 → 22 | 22.0 | 8.4 → 18.0 | 0 | 7 (extended) |
| time | 134 → 69 | 0 → 70 | 53.2 | 36.8 → 37.7 | 15 (top voice in the promoted outro) | 6 |
| runaway | 70 → 88 | 0 → 45 | 14.8 | 2.6 → 9.2 | 0 | 9 |
| uprising | 24 → 46 | 0 → 55 | 36.3 | 15.3 → 29.1 | 0 | 8 |
| we_know_the_way | 28 → 38 | 25 → 59 | 26.6 | 6.2 → 18.5 | 0 | 4 |
| baby_its_cold_outside (duet, old path kept) | 145 → 145 | 0 → 0 | 41.9 | 17.4 → 17.4 | 0 | 0 |

Validate on scratch copies with the live chart.json copied in: uprising, time and we_know_the_way
have 0 errors.

vocals-check of the harmony parts (ok / other / silent):

| song | HARM2 | HARM3 | backing sung s | backing with no harmony note s |
|---|---|---|---|---|
| uprising | 29 / 13 / 4 of 46 | 34 / 11 / 10 of 55 | 20.5 | 5.0 |
| we_know_the_way | 21 / 6 / 11 of 38 | 50 / 0 / 9 of 59 | 31.1 | 15.6 |

**Not solved:**
* basic-pitch misses quieter inner voices of a dense chord, and FCPE gives one voice, so a third
  voice is often not found. Where it is found, the third stream is dropped (only HARM2 + HARM3
  exist).
* Words for independent backing lines come from recognition on backing-only clips. Backing lines
  sung *over* the lead with other words get placeholders.
* Echoes more than 1 bar away from a lead phrase cannot be covered by a phrase and are dropped.
* The vocals-check harmony verdict is limited by a monophonic tracker ("other" ≠ wrong).
* Twist and Shout itself is untested until the audio arrives.

## 14. Round 7 — owner's lyrics files, singers per line, duet layout

### 14.1 The pasted lyrics form is read natively (`lyrics.read_lyrics_txt`)

* **`[...]` headers** start a section and name its singers (`parse_header`):
  * `[Verse 1: Ann and Bob]` → label + singers;
  * `[Chorus: Ann, Bob, Both]` → "Both" (also "All" / "Together") means the singers may sing together;
  * `[Ann, Villagers]` (no colon) → singers only.
* **`(...)`** inside or after a line holds backing / echo / response words (`backing`). A line that is
  only `(...)` is a response line.
* The **artist line** is skipped. A line equal to the **title** is kept: titles are usually sung (an
  earlier rule dropped five sung lines of Baby It's Cold Outside).
* **Overrides:** `A:` / `B:` / `AB:` line tags still win.
* **Counts** go to `summary.lyrics_file`: `sections`, `backing_parts`, `response_lines`, `placed`,
  `lines`, `phrases_equal_line`, `recognition_match`.

### 14.2 Which singer sings each line (`pipeline._assign_line_singers`)

This runs only when the headers name **exactly two** singers. With many named singers (Where You Are)
the song stays one solo line plus ensemble mode.

1. A preliminary whole-song alignment on the full vocal stem gives line spans.
2. Each line is then assigned:
   * **two stems** (audio duet detection, or ≥ 20 % of the multi-singer lines sit on the backing
     stem): the stem that sings the line; both stems singing in a "Both" block → AB;
   * **one stem**: register. A 1-D two-means split of the lines' median pitch, ≥ 3 st apart. A
     "Both" line where the backing stem also sings → AB with the second voice from the backing
     stem; where the lead stem's two voice streams sing together → AB with the second voice from
     the voice split.
3. Measured:
   * Baby It's Cold Outside: two stems, lines A 26 / B 30 / both 11.
   * Little Talks: one stem; its "Both" blocks mostly alternate in the lead stem, and the
     co-singing comes from the backing stem. Lines A 24 / B 9 / both 6: 4 octave, 2 unison.

### 14.3 Duet layout (`tochart.duet_layout`, all duet sources)

* **PART VOCALS** is the single-player composite.
* **HARM1** is singer A's own line only. It rests while B sings alone, and includes A's simultaneous
  lines.
* **HARM2** is singer B's own line.
* **Phrase markers.** HARM1's markers are PART VOCALS' markers, so they cover every HARM2 note and
  vocal overdrive is identical on both: `overdrive.py` copies it, and `write_into_chart` sets it.
  HARM2 takes HARM1's markers from the writer. No HARM3.
* **Corpus checks (76 Harmonix charts with a separate HARM1):**
  * phrases without HARM1 notes but with HARM2 notes are legal (72 such phrases);
  * HARM1 phrases equal PART VOCALS phrases in 11 charts;
  * PART VOCALS and HARM1 overdrive are equal in 38.

  Equal markers is the simple legal case, so we do not copy the friend tool's
  unterminated / overlapping markers.
* **Octave or unison co-singing stays on HARM2.** Harmonix charts both: 1 630 octave and 3 099
  unison harmony notes against the HARM1 note at the same tick, in 42 and 59 of 78 songs.
* **Echo responses.** Harmonix never makes a PART VOCALS phrase for echoes alone. Echo notes either
  share a phrase with lead notes (649) or sit under HARM1-only phrases (617). We keep extending the
  PART VOCALS = HARM1 phrase by ≤ 1 bar.
* **Shared change:** `chart/pipeline.py vocals_part` now also takes `harm1` (a 2-line local edit).

### 14.4 Other changes

* Parenthesised parts are aligned on the backing stem, in a window from the line start to the
  next line start + 0.5 s. They become `backing.words`, the words of the round-6 harmony streams.
  Response lines inside a promoted passage become PART VOCALS words.
* A phrase slower than 2.5 syllables/s is never judged a talky unless lyrics.txt marks it. Baby
  It's Cold Outside's crooning was being marked spoken.
* `PARAMS["SENT_REWARD"]` was raised from 1.0 to 2.5 on the recognition path. Measured against the
  owner's line breaks on five songs, line-break F1 went from 0.622 to 0.637. Reference songs:
  * Starman: ASR phrase F1 0.495 → 0.505, align 0.747 → 0.759;
  * You're Welcome: 0.846 → 0.835 and 0.943 → 0.932 (one boundary).
* `vocals-check` uses the full vocal stem for duets, and checks HARM1 when it exists.
* lyrics-mode vocals.json keeps the recognition transcript, so the QA match can be recomputed.

## 15. Round 8 — call-and-response (Twist and Shout), RBN authoring rules

### 15.1 Responses and stacked builds

* **Search window.** A parenthesised response written after its line is aligned on the backing
  stem from just before that line's end. Words strung out across a gap > 2.5 s are cut back to the
  first contiguous run (alignment drift into an instrumental).
* **Response spans.** The aligned spans go to `backing.response_spans` as [t0, t1, words, build].
  * Backing notes inside a span are never removed as "doubling the lead" (`streams.prepare_events(exempt=...)`).
  * They become HARM2 (higher) / HARM3 (lower) with the response's words.
  * The pitch-only fill leaves response time to the harmony parts.
* **PART VOCALS rests on responses.** In the 14 Harmonix harmony charts with call-and-response
  structure (≥ 10 harmony passages while HARM1 rests), PART VOCALS rests in 12 songs: 170 of 259
  passages.
* **Builds.** A vowel line with a vowel `(...)` stack is a build. Its parts follow entry order
  (`streams.assign(entry_order=...)`). Where PART VOCALS moves to the top voice of a promoted stack,
  a distinct HARM1 keeps the voice it left; HARM1 phrases and overdrive equal PART VOCALS'.
* **Twist and Shout** (scratch run):
  * responses with harmony notes: 11 → 27 of 31; with words: 7 → 23;
  * HARM2 29 → 60, HARM3 12 → 24;
  * backing singing with no harmony note: 54.7 → 4.1 s;
  * validate: 0 errors.
  * **Not solved:** the held 3-voice chord of the build. On this recording basic-pitch hears the
    voices one after another, not stacked.

### 15.2 RBN rules as validator warnings (`rb3f/vocals/rbn_rules.py`, hooked in `validate.validate_chart`)

Each rule was run over the 115 Harmonix charts. The table gives the share of charts that trip it;
all stay warnings.

| rule | what | Harmonix charts hit |
|---|---|---|
| `vocal_od_count` | vocal OD phrases outside 1 per 3-8 phrases (about 1 per 5) | 8.7 % |
| `vocal_od_late` | OD in the last 8 bars | 15.7 % |
| `vocal_od_before_gap` | > 4 OD phrases before the first deploy gap (> 600 ms between phrases) | 3.5 % |
| `vocal_od_harm1` | HARM1 OD differs from PART VOCALS OD | 33 % (Harmonix HARM1 phrases often differ; ours are equal) |
| `vocal_phrase_long` | > 24 beats or > 32 syllables (static view) | 11.3 % (at 16 beats / 24 syllables it was 39 %) |
| `vocal_talky_mix` | ≥ 2 talky words inside a pitched phrase, away from its first / last word | 16.5 % |
| `vocal_split_inconsistent` | a word split into syllables differently where it recurs | 5.2 % |
| `vocal_digits` | a digit in a lyric | 0 |
| `vocal_range_split` | pitched range > 30 st without `%` | 0 |
| `harm_hidden_alone` | `$` on a harmony part singing alone | 12.2 % |
| `harm_order` | HARM3 above HARM2 in a phrase | 13 % |
| `harm3_phrases`, `harm_percussion` | HARM3 phrase markers; percussion in harmony parts | 0 |

Not checked:
* The docs' 1/64-1/128 gap between a phrase marker and its notes: 35 % of Harmonix charts start
  markers exactly on the note.
* Capitals on proper nouns and acronyms: no list of names.

**Encoded in the conversion:**
* `chart/overdrive.place_vocal_overdrive` keeps ≤ 4 OD phrases before the first deploy gap (the
  whole song when there is none). It already did 1 per 5, none in the last 8 bars, and HARM1 = PART
  VOCALS.
* `tochart.add_range_dividers` adds `%` at the largest register move when PART VOCALS spans
  > 30 st.
* HARM2 above HARM3 (streams), `$` only where HARM2 sings other words, and no HARM3 markers were
  already there. Vocals are not part of instrument unisons.
* **Duets:** no octave plan (each singer in their own octave).
* **Talkies:** a phrase slower than 3.5 syllables/s is never a talky (sung phrases run 2.4-2.8,
  rap ~5.3). Round 9: only when its pitch settles (instability < 0.6); a slow phrase whose pitch
  never settles (slow rap) stays a talky (You're Welcome talky recall 0.721 -> 0.779 again).

## 16. Round 9 — Twist and Shout gaps, the rest of the RBN rules, vowel onsets, duets, where_you_are

### 16.1 Twist and Shout: responses and HARM3-above-HARM2

* **Harmony notes across touching phrases** (`tochart.fit_boundaries`). Nine harmony notes (most of
  them responses sung across the lead's next entry) straddled the boundary of two touching HARM1
  phrases and were removed (every harmony note must sit inside one phrase). The boundary now moves
  past the note when no lead note crosses the new boundary, else the note is trimmed to its larger
  side (when that piece is >= 1/64). Twist: 2 boundaries moved, 8 notes trimmed, 0 removed (was 9).
* **Held notes that start under the lead** (`streams._minus`). The doubling cut (a backing note in
  unison / octave with the lead is bleed) no longer cuts the part of a note that lies inside a
  response span; before, a note was exempt only when >= 50 % of it was inside.
* **Build entry order only for held chords** (`streams._held_together`). The two `harm_order`
  warnings were the two build phrases: the build spans are short (the alignment marks only a
  fragment of each build) and the voices there are heard one after another (basic-pitch), so entry
  order put the lower, earlier voice on HARM2. Entry order now applies only when two streams in the
  phrase sound together for >= 0.2 s; otherwise the higher stream is HARM2 as everywhere else.

| Twist and Shout | before | after |
|---|---|---|
| HARM2 / HARM3 notes | 60 / 24 | 70 / 28 |
| responses with harmony notes (of 31) | 27 | 29 |
| ... with recognised words | 23 | 28 |
| validate warnings | 13 (harm_order x2) | 11 (no harm_order) |

Left: one response whose only backing note is a third stream (dropped; 0.2 s), and one build
fragment whose note was trimmed to the other side of the phrase boundary.

### 16.2 The rest of the RBN authoring rules

Each rule was run over the 115 Harmonix charts (`rbn_rules.corpus_rates()`) before it was trusted.
Rules already in `validate.check_vocals` were not duplicated: punctuation (`vocal_punct`), overlaps
and the 1/64 gap (`vocal_overlap`, `vocal_gap`), harmony notes outside HARM1 phrases
(`harm_outside_lead_phrase`, an error), phrases under a quarter note (`phrase_short`), lowercase
phrase starts (`vocal_capital`), OD on a phrase marker (`vocal_od_align`). Numbers are spelled out
by `lyrics.expand_numbers` (and `vocal_digits` checks it).

| new rule | what | Harmonix charts hit |
|---|---|---|
| `harm2_markers` | HARM2 / HARM3 notes starting outside the HARM2 markers (its own, else HARM1's, which is what the MIDI writer copies) | 3.5 % |
| `harm_hidden_same` | `$` on HARM3 while HARM2 sings the same word | 9.6 % |
| `vocal_capital_mid` | >= 3 capitals inside phrases on words the song writes in lower case elsewhere (not I / I'm..., not after `?` `!`) | 1.7 % |
| `vocal_exclaim_many` | `?` / `!` in > 30 % of phrases (and >= 6) | 4.3 % |
| `vocal_talky_short` | a talky phrase of one syllable (not scoreable) | 5.2 % |

Measured, and left out as rules:
* **Phrase ends on a strong beat:** only 40.5 % of Harmonix phrase markers end on a beat and 53.5 %
  on an 8th, so it is no rule Harmonix follows.
* **`$` usage in numbers:** HARM3 with HARM2's same word is shown 97 % of the time (4499 of 4622
  notes), with a different word hidden 63 % (167 of 266), alone shown 80 % (638 of 797). HARM2 is
  shown 77 % even with a different word. So: HARM3 hidden exactly where HARM2 sings other words,
  HARM2 always shown — what the conversion does (`tochart.hide_harm3`).
* **HARM1 coverage in Harmonix charts:** 99 % of 20177 harmony notes sit fully inside a HARM1
  phrase; 22 notes in 10 charts start outside one. Ours: 0 (enforced, an error in validate).

**Encoded in the conversion (`tochart`):**
* `hide_harm3`: one final pass over every harmony path (streams, lines slot merge, old pairing),
  after the removals, so `$` follows what is left. The old slot merge hid every lead-timed HARM3
  note, and string comparison treated a case difference as "other words".
* `decap_mid_phrase`: a capital inside a written phrase is lowered when the song writes that word
  in lower case elsewhere (proper nouns keep theirs; I-forms and the word after `?` / `!` too). The
  lyrics file and ASR capitalise line / sentence starts, which land mid-phrase when a phrase holds
  two short lines or a one-note group sits inside a grown neighbour.
* `merge_single_talkies`: a one-syllable talky phrase joins the nearer phrase of the same singer
  within a bar (a talky first / last word is allowed).
* `order_harmonies`: in a final phrase where HARM3's median sits above HARM2's, the two swap that
  phrase (stream ranking happens before boundary moves and slot merges). Builds are exempt.
* `%` is re-checked after PART VOCALS moves to the top voice of a promoted stack (that widened
  one song past 30 st without a divider).

Rule hits on the 25 distinct songs in the library (stored charts, built by earlier rounds -> parts
regenerated in memory with round 9; nothing written): `vocal_capital_mid` 6 -> 0,
`harm_hidden_same` 3 -> 0, `harm_hidden_alone` 3 -> 0, `harm_order` 2 -> 0, `vocal_od_before_gap`
2 -> 0, `vocal_range_split` 2 -> 0, `vocal_talky_short` 2 -> 1 (its neighbour is more than a bar
away), `vocal_split_inconsistent` 4 -> 4, `vocal_phrase_long` 4 -> 5, `vocal_talky_mix` 1 -> 1.
The split inconsistencies are all a different syllable count (a syllable merged away by the
voicing trim in one place), which needs a note split, not a respelling — left.

### 16.3 Note starts at the vowel (`notes.trim_to_voicing`, `VOWEL_ONSET`)

The aligner starts a syllable at its first consonant. A syllable spelt with a leading consonant
now starts at the lead's first pitched frame when that is within 0.15 s (an unvoiced consonant has
no pitch; vowels and voiced consonants are pitched from the start, so nothing moves). On the two
reference songs syllable starts sat a median 20 ms (p25 50 ms) before voicing.

| | Starman before -> after | You're Welcome before -> after |
|---|---|---|
| onset F1 50 ms | 0.593 -> 0.639 | 0.675 -> 0.692 |
| onset F1 100 ms | 0.771 -> 0.779 | 0.882 -> 0.892 |
| align test onset F1 50 ms | 0.660 -> 0.693 | 0.672 -> 0.683 |
| exact semitone (onset-matched) | 0.774 -> 0.776 | 0.698 -> 0.700 |
| phrase boundary F1 | 0.505 = | 0.835 = |
| talky recall (ref talky unpitched) | - | 0.849 -> 0.843 |

### 16.4 Duets: octave verdicts and talkies (Baby It's Cold Outside)

Judged on our vocal stem with torchcrepe (friendcmp; PART VOCALS pitched notes):

| | ok | octave | wrong | talkies |
|---|---|---|---|---|
| friend (version with talkies) | 381 of 517 (74 %) | 10 | 82 | 35 |
| ours round 7 | 220 of 341 (65 %) | 51 | 52 | 57 |
| ours round 8 (no octave plan for duets) | 240 of 344 (70 %) | 32 | - | 54 |
| ours round 9 | 237 of 342 (69 %) | 32 | 52 | 55 |

What the remaining 32 are: all but 3 are the pitch as analysed (no conversion move). Judged on each
singer's own stem instead of the mixed vocal stem, 10 of the 32 octave verdicts and 20 of the 52
wrong verdicts are fine. In those notes the other singer is louder in the mix, so the judge is
wrong, not the chart. The rest are scattered single notes (1-4 per phrase), not whole phrases.

Tried and rejected: folding notes toward each singer's register median. At thresholds of 7-12 st it
turned 11-46 correct notes into octave errors for every 1-8 it fixed; the singers really do range
that widely.

Talkies: the 8 talky phrases are fast patter (4.2-6.2 syllables/s, held share 0.36-0.59) with
stable syllable pitch (instability 0-0.27). Tokyo Drift's rap phrases have the same rate, held
share, instability, tuning deviation and range, so no feature tells them apart and nothing was
changed. The friend's two versions disagree too: one has 35 talkies, the other 0. An owner switch
would settle it (for example song.json `talkies: off`, or a mark in lyrics.txt); not built.

### 16.5 where_you_are with its lyrics file, `--voices on` vs `off`

This was run on a scratch copy with the owner's lyrics.txt and round-9 code. The checks are
`vocals-check` (torchcrepe on the lead stem) and the coverage figures. Installed = the song as the
coordinator applied it (`--voices off`, round 8 code).

| | installed | voices on | voices off |
|---|---|---|---|
| PART VOCALS notes / phrases | - | 536 / 63 | 561 / 64 |
| uncovered confident singing | 0.0 s | **4.35 s** | 0.04 s |
| pitched: ok / octave / wrong / silent | 455 / 12 / 48 / 15 | 433 / 12 / 41 / 16 | 456 / 12 / 46 / 16 |
| bad share | 0.142 | 0.137 | 0.140 |
| talkies | 31 | 34 | 31 |
| HARM2 / HARM3 notes | - | 116 / 32 | 101 / 37 |
| backing singing without a harmony note | 14.0 s | 13.3 s | 13.0 s |

`--voices on` keeps one voice per overlap. It drops 16 unattributable words and blanks 1513
frames, which leaves 4.35 s of sung lead without notes; that is the "missing notes" the owner
saw. `--voices off` charts all of it with the same pitch accuracy, so off stays right for this
song. The OD kept from the old chart trips `vocal_od_before_gap` once in the off run;
`rb3f chart --only-overdrive vocals` re-places it.

## 17. Two recognisers: Qwen3-ASR as the primary reading (`asr.transcribe_qwen`, `asrmerge.py`)

This applies to the recognition path only; a lyrics.txt still wins. The trial is in
docs/ASR2_NOTES.md.

**Order of work.** Whisper runs first, on the lead stem plus promoted backing. It supplies the
clips, the segment structure, the language search and rough times. Its process exits, the GPU is
released, and only then does Qwen3-ASR run, on the **full vocal stem** over the same clips
(`wait_for_gpu(5800)`). If the `R:\envs\asr2` env or the model is missing, or the worker fails,
the pipeline logs it and goes on with Whisper alone. Qwen's result is stored as
`asr_raw.qwen` and reused while the clips are unchanged. `--no-asr2` turns it off.
`--ignore-lyrics` runs the recognition path for a song that has a lyrics.txt, for measuring.

**Merge, per clip (`asrmerge.merge`).**
* Whisper loops are untrusted: a run of one 1-4-gram repeated 4 or more times over 8 or more
  words, holding more words than 1.5 x the sung notes the pitch track finds in that span + 3.
* The two word sequences are aligned (difflib on normalised tokens):
  * a word both read the same takes **Qwen's word and Whisper's time** (`agree: true`);
  * Qwen's other words are flagged (`agree: false`, `t_est`). They get times interpolated between
    the anchors, and the CTC aligner places them without the "moved more than 1.2 s" guard;
  * a run of 4 or more Whisper-only words (a refrain Qwen collapsed), or a clip where Qwen's
    `repetition_fixed` fired, takes Whisper's words there.
* Words go into the Whisper segment that holds their time, so the phrase cues (`seg` / `sent`)
  stay. A clip Whisper left empty gets one segment from Qwen. A segment whose words came mostly
  from Qwen passes Whisper's hallucination filter; the voiced-audio check still applies to every
  word.
* Older stored transcripts without clip indices are placed by time.

**Doubt as data.** Every recognised word in vocals.json carries `agree`.
`summary.asr_agreement` holds:
* the merge counts;
* the charted flagged share;
* `doubtful_windows`: 20 s windows (10 s step) with 8 or more words, 40 % or more of them
  flagged.

`validate` warns `vocal_words_doubtful` with bar numbers for each window. `vocals-check` logs the
windows and stores them in check.json (`recognisers`).

**Whisper reproducibility.** The temperature-fallback sampler is now re-seeded before every clip
(seed + clip index), and before every language-search decode. A clip's transcript then no longer
depends on what was decoded before it.

**Measured** on the recognition path with the lyrics file ignored (`--ignore-lyrics`). Before =
Whisper alone (the stored transcript, `--no-asr2`); after = both recognisers. WER is against the
owner's lyrics files, scored only on PART VOCALS phrase words. Normalised: case, punctuation,
contractions, g-dropping, numbers, interjection spellings. Parenthesised words are optional.
Line F1 = phrase starts / ends against the lyrics-file lines within 0.5 s.

| song | N | WER before -> after | S/D/I before -> after | line start F1 | uncovered s | flagged |
|---|---|---|---|---|---|---|
| little_talks | 324 | 0.074 -> **0.046** | 17/5/2 -> 11/3/1 | 0.651 -> 0.659 | 0.23 = | 7.7 % |
| where_you_are | 419 | 0.107 -> **0.086** | 22/21/2 -> 23/12/1 | 0.719 = | 0.07 = | 7.0 % |
| great_balls_of_fire_live (live) | 197 | 0.183 -> **0.132** | 18/6/12 -> 14/7/5 | 0.714 -> 0.759 | 0.75 -> 0.18 | 7.4 % |
| dont_stop_believin | 191 | 0.178 -> **0.147** | 15/1/18 -> 12/1/15 | 0.538 -> 0.597 | 0.61 -> 0.64 | 13.9 % |
| twist_and_shout | 177 | 0.249 -> 0.266 | 29/2/13 -> 24/4/19 | 0.276 -> 0.246 | 0 = | 12.3 % |
| baby_its_cold_outside (duet) | 381 | 0.462 -> 0.457 | 42/132/2 -> 40/132/2 | 0.538 = | 2.19 = | 7.8 % |
| **pooled, 6 songs** | 1689 | **0.213 -> 0.193** | | mean 0.573 -> 0.586 | 3.85 -> 3.31 | |
| pooled without the duet | 1308 | 0.140 -> **0.116** | | | 1.66 -> 1.12 | |

Reference charts (`vocals-eval`, against Harmonix PART VOCALS):

| | Starman | You're Welcome |
|---|---|---|
| word error rate | 0.246 -> **0.211** | 0.094 -> 0.106 |
| lyric token match on matched notes | 0.748 -> 0.753 | 0.797 -> 0.792 |
| phrase boundary F1 | 0.505 -> 0.500 | 0.835 = |
| onset F1 100 ms | 0.779 -> 0.774 | 0.892 = |
| exact semitone | 0.776 -> 0.772 | 0.700 = |
| talky recall | 0.087 = | 0.843 = |

Reading it:
* Better on 4 of 6 owner songs and on Starman. You're Welcome loses 0.012: its 10 flagged words
  are Qwen's misreadings, the same ~0.01 the trial saw.
* **Twist and Shout gets worse** (I 13 -> 19). On the full vocal stem Qwen also hears the
  call-and-response echoes, and 3 Whisper "deletion runs" there were Whisper insertions. Raw text
  before the pipeline: Whisper 0.254, Qwen 0.237, merged 0.249, merged without the deletion-run
  rule 0.243. Twist has a lyrics file, so the recognition path is not what it is charted from.
* **Duets** read Qwen on the lead input, not the full stem: the second singer has its own pass on
  the backing stem. A first run on the full stem put B's words on A's line (S 42 -> 82, uncovered
  2.19 -> 3.27 s, line F1 0.538 -> 0.487).
* **Starman** (Whisper's 363-word vocable loop): 327 loop words are cut, leaving one word per sung
  note. Qwen's repetition collapse fired on 2 clips, which take the cut Whisper words. Dropping
  the loops outright instead lost the refrain (WER 0.313).
* **Whisper tokens for agreeing words.** A first version used Qwen's spelling and punctuation for
  them, which moved the sentence cues and cost You're Welcome 0.031 phrase F1 (0.835 -> 0.804).
  Now an agreeing word keeps Whisper's token, and Qwen-only words lose a trailing `.` `,` `;` `:`.
* Flagged share of charted words: 2.8-13.9 % per song. Doubtful windows: one each on
  where_you_are, dont_stop_believin and Starman.
* **Reproducibility:** two fresh Whisper decodes of dont_stop_believin's lead (the song where the
  trial's re-run added a 93-word loop) gave identical words (197 = 197). Two runs of the whole
  vocals stage on Twist and Shout gave identical merged output.

### 17.1 Fix: notes just before their phrase (`fit_boundaries`, `enclose_notes`)

`rb3f vocals --chart` on baby_its_cold_outside and evil_woman gave `note_outside_phrase` errors.
In each case a PART VOCALS / HARM1 note started 15 ticks before its phrase marker.

**Cause:** `fit_boundaries` (round 9). When it moved the boundary of two phrases 1/64 apart past
a harmony note, it put the new end at note end + 1/128 and then re-added the old 1/64 rest. The
next phrase then started 1/128 after a lead note that sat 1/64 after the harmony note. Fixed: the
end of the first phrase and the start of the second are now computed from the notes, as end = note
end and start = end + the old rest, and only when that start is at or before the next lead note
(mirrored for the move the other way).

**Invariant:** `parts_from_vocals` now ends with `enclose_notes`, whatever note-timing step ran
before. Every PART VOCALS, HARM1, HARM2 and HARM3 note must lie inside a PART VOCALS (= HARM1)
phrase marker. Otherwise:
* a note running past its phrase end extends that end, never into the next phrase;
* a note starting in a rest pulls the next phrase's start back to it, or extends the previous
  phrase, whichever moves a marker less;
* where neither fits, the note is trimmed to its phrase;
* a harmony note still outside is dropped.

HARM1's markers are re-copied from PART VOCALS afterwards. Counts are in
`info["phrase_invariant_fixed"/"_unresolved"]`. Over the 50 song folders' vocals.json files it now
has nothing left to fix (0 / 0); the boundary fix alone removes the errors. Regression tests: the
straddling-note case with phrases 1/64 apart (which fails on the old code), and the invariant on
a conversion with a response held across a rest.

### 17.2 Fix: vocal overdrive beginning as a note ends (jersey_giant, Magma)

On jersey_giant, Magma rejected PART VOCALS / HARM1 overdrive that "begins during a note". The
overdrive span was exactly a phrase marker, but the previous phrase's last note ended exactly on
it. Cause: the §17.1 boundary fix allowed the "move before" case with touching phrases, which put
the new boundary right at the last lead note's end. The older round-9 code kept a 1/64 margin.

**Changes:**
* `fit_boundaries` moves a boundary before a harmony note only when the last lead note ends at
  least 1/64 earlier.
* `enclose_notes` keeps EDGE (1/128) between a note's end and the next marker.
* A final `clear_phrase_starts` pass in the conversion shortens any note still sounding at, or
  ending exactly on, a phrase start.
* `place_vocal_overdrive` never picks a phrase whose start or end a PART VOCALS / HARM1 note
  still sounds at.

**Validator (hard errors, on the MIDI as written, so HARM1 / HARM2 built by the writer are
checked):**

| rule | what it catches | corpus mode (Harmonix MIDI) |
|---|---|---|
| `vocal_od_during_note` | a note sounds at an overdrive start, or ends exactly on it | hard error (Harmonix: 0 in 1479) |
| `vocal_od_end_in_note` | overdrive ends inside a note | warning (3 in Harmonix) |
| `vocal_od_phrase` | overdrive span is not exactly a phrase marker of its track | warning (11 % in Harmonix) |
