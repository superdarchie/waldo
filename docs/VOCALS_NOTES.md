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
