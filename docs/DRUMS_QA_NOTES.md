# Drums, song structure, QA and runner: notes (2026-12-29)

Covers `rb3f/chart/{drums,reduce_drums,overdrive,events,pipeline,cli}.py`, `rb3f/validate.py`,
`rb3f/runner.py` and `tests/test_{drums,validate,pipeline,pipeline_fixture}.py` (19 tests, all pass
in about 13 s). Nothing here talks to the PS3. All numbers below come from runs on this machine.

## 1. What was built

| Command / function | What it does |
|---|---|
| `rb3f chart <slug> [--only P \| --only-reduce P]` | Builds `chart/chart.json`: drums Expert, five-lane Expert (sibling `fivelane.build_expert`, through an adapter with a one-lane placeholder), practice sections, reductions (`reduce_drums`, sibling `reduce_five`), vocals (`rb3f.vocals.tochart.vocals_to_chart` when it can be imported), lead-in/tail clean-up, EVENTS, overdrive, unisons, drum fills and vocal overdrive. It snapshots the previous chart to `chart/history/` and writes `chart/chart_report.json`. `--only` rebuilds one part and joins the other parts' unisons. `--only-reduce` re-reduces one part from its current Expert. Other parts are left unchanged (tested). |
| `rb3f stats <slug> [--part] [--diff]` | Per-section table: notes, notes per second (NPS) vs the corpus p50, longest identical-gem run, lane entropy, sync median in ms, share of gems with no onset, lane counts. |
| `rb3f validate <slug>` | Hard rules, then fun metrics. Writes `qa/report.json` `{slug, ok, errors, warnings, metrics, summary}` and exits 1 on errors. Each issue is `{rule, part, diff, at: "bar.beat[.frac]", tick, msg}`. Messages never contain lyric text. |
| `rb3f validate --corpus [--authors ..]` / `--corpus-norms` | Runs the structure and playability rules over `corpus/mid` (raw BEAT and `[end]` checks on the original file), or prints the fun-metric percentiles. |
| `rb3f run <slug> [--from S] [--through S]` | Runs separate, beats, analyze, vocals, chart, validate, build through the registered argparse handlers. Each stage's status goes into `song.json stages.*`. The run stops at the first failure. A missing optional module (vocals) is recorded as skipped. It never deploys. |
| `runner.run_request(...)` | Sheets callback. It accepts `(title, artist, audio_path, target_vocals, progress)` or the single row dict that `sheets.default_process_request` passes. It resumes at the first unfinished stage and stops after build. It returns `{ok, slug, shortname, qa_summary, status, ...}` and sets the statuses Separating, Analyzing, Charting, QA Failed / QA Passed or Error. |

### Drums Expert (`drums.build_expert`)

1. Hits are converted to ticks. For each bar the code picks a 16th or an 8th-triplet grid: triplets when their mean snap error is below 0.6 times the 16th error and at least 2 hits are off the 8th grid. Hits are snapped and merged per slot. Detections below a per-class velocity floor (0.08-0.15) are dropped.
2. Lanes:
   - **Kit:** kick K, snare R, closed/open hat Y, ride B, crash G, toms y/b/g (high/mid/low). Pro tom markers come from the tom letters.
   - **Percussion:** `perc_low` goes to K. `perc_mid` on the backbeat, or loud (vel >= 0.8), goes to R. Other `perc_mid` hits become toms split b/g by spectral centroid of the drums stem (above the median = b). `perc_high` goes to Y; a dense shaker (>= 4 per bar in 40 % of bars) is reduced to its 8th pulse. Ensemble accents (>= 3 classes loud, or 2 very loud on a downbeat) become G+K.
3. Regularisation. Each section, or each sections.json group when one groove fits all its repeats within 0.06 F1, gets a 1-bar or 2-bar consensus groove. The 2-bar groove is used when it improves the mean bar F1 by 0.06 or more. Per bar:
   - F1 >= 0.8, or F1 >= 0.7 without extra toms, or F1 >= 0.35 mid-phrase without toms: the bar is replaced by the groove.
   - The first half matches (F1 >= 0.7): the bar keeps its own second half (a half-bar fill).
   - Otherwise the bar is kept as played. Bars with toms or added snares are reported as `fill_bars`.
4. Crash+kick on every section downbeat that has an accent in the raw hits (crash or kick there, or vel >= 0.5 in the first 1/8).
5. Playability. A gem has at most 2 pads plus the kick. Pad priority is G R g b y B Y. A cymbal and a tom on the same lane cannot sound together. A tom between two hats less than an 8th apart drops those hats, so the right hand takes the tom (no crossover). Nothing is placed before 3.0 s or before `music_start - 0.15 s`.

### Reductions (`reduce_drums.reduce_all(expert, tm, sections=None, fill_bars=None)`)

The rules come from reference §3.3 and were tuned on the corpus. Each per-position keep rate below was measured from Harmonix X→H, H→M and M→E transitions.

- **Hard:**
  - Kicks: downbeat kicks stay (97 %). A kick under the snare on beats 2/4 goes (kept 11-12 %). An 8th pickup into the next kick goes (34 %). 16th and triplet kicks stay only when isolated (61 % vs 25-28 %). 32nd and off-grid kicks go. No kicks in fill bars.
  - Snares: 16th snares next to other snares go (drags and ghosts), except rolls of 4 or more below 140 BPM. 32nd snares go.
  - Single-pad 16th rolls are halved at >= 140 BPM or when longer than 2 beats.
  - Timekeeping cymbals go on 16th and triplet positions (kept 31 % / 11 %), and on 8ths at >= 170 BPM.
  - One cymbal per hit unless a quarter note of space precedes it.
- **Medium:**
  - The floor tom folds into the blue tom. 70 % of Harmonix charts that use g have none on Medium or Easy.
  - Kicks stay only on the downbeat and the mid-bar beat (beat 3: 73 %; beats 2/4: 20-26 %; 8ths: 20 %).
  - Timekeeping is in quarters at >= 140 BPM (Harmonix keeps 8th hats 96-100 % below 120 BPM and 2 % at 140 BPM and above).
  - No kick or snare between timekeeping gems. No 3-limb hits (the kick goes). One kick per bar at >= 170 BPM.
  - A downbeat crash gets a kick; off-beat crashes lose theirs.
  - Triplet off-beats go. Same-pad runs are no faster than 8ths. Nothing within a 16th after a crash at >= 160 BPM.
- **Easy:**
  - Verse and hook sections use kick/snare: KY becomes K, RY becomes R, and hats go. Every other section is hands only and the kick goes. Corpus share of kick/snare bars: verse 60 %, hook 66 %, bridge 28 %, prechorus 26 %, chorus / intro / outro under 6 %.
  - One cymbal per hit.
  - Spacing is an 8th below 130 BPM and a quarter at or above it. Corpus Easy gaps are 8ths in 68-78 % of cases below 120 BPM and quarters in 89 % at 160 BPM and above.
  - One kick per bar at >= 170 BPM.

### Overdrive, fills, events

- **Instrument overdrive:**
  - Count is round(beats in the part's span / 40), at least 1 (corpus 0.92 per 40 beats). Each phrase is one bar long (corpus p50 4 beats) and evenly spread.
  - About 40 % are unisons across guitar, bass and drums, plus keys where keys has gems on every difficulty (corpus 40 %). Unison spans are identical. No unison in the last 12 bars and no phrase in the last 8 bars.
  - Each part's solo phrases are staggered so they do not stack into accidental unisons.
  - Every phrase has a gem on all four difficulties. Phrases are part-level, so they are identical across difficulties.
- **Drum fills:**
  - One bar long (2 bars at >= 170 BPM, half a bar at < 70 BPM). Each ends exactly on a bar line that carries a gem, the activation note (corpus: 100 % within a 16th of the bar line).
  - Fills are not in, touching or right before an overdrive phrase, and not before the first phrase ends.
  - They are not placed before a rest or in a solo.
  - Placement priority: section ends, then the drummer's fill bars, then every 4th bar of a phrase, at least 3 bars apart.
- **Vocal overdrive:** whole phrases, round(phrases / 5), evenly spread, none in the last 8 bars, copied to HARM1.
- **Practice sections:**
  - Name mapping: intro → `prc_intro` (`_a`, `_b` if repeated); verse, chorus, prechorus → `_1`, `_2`, ...; bridge, solo (`prc_gtr_solo`), interlude, break → numbered only if repeated; outro → `prc_outro` (`_a`, `_b`).
  - A verse or chorus of 16 bars or more is split into 8-bar chunks (`prc_chorus_2a`, `_2b`).
  - Every name is checked against `research/rb3_practice_sections_all.txt`.
  - If sections.json is missing, the code falls back to intro and then alternating verse/chorus blocks of 8 bars.
- **Events:**
  - `[music_start]` comes from beatgrid music_start. `[music_end]` is one 16th after the last gem end.
  - `[end]` goes on the first bar line, otherwise on a beat, that is:
    - at least 4 beats after the last gem;
    - after the audio's last music + 0.5 s;
    - and at least 2.05 s before the end of the audio.

    The corpus `[music_end]` → `[end]` p50 is 8 beats. Gems that cannot fit are dropped and reported.

## 2. Evaluation

### (a) Reducer on the corpus (115 Harmonix charts; real Expert in, scored against real H/M/E)

Onset F1 per lane (±10 ticks), median over charts (mean in brackets). `*` = any gem.

| diff | * | K | R | Y | B | G | y | b | g | gems vs truth | kicks vs truth | rule violations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hard | **0.961** (0.940) | 0.852 | 0.972 | 0.978 | 0.962 | 0.987 | 0.84 | 0.867 | 0.667 | 1.02 | 0.97 | 0 |
| Medium | **0.963** (0.935) | 0.807 | 0.969 | 0.945 | 0.774 | 0.973 | 0.50 | 0.721 | 0.0* | 1.03 | 0.83 | 0 |
| Easy | **0.910** (0.888) | 0.528 | 0.967 | 0.751 | 0.763 | 0.937 | 0.34 | 0.714 | 0.0* | 1.02 | 0.63 | 0 |

\* g on Medium/Easy is folded into b on purpose: 70 % of the charts do this, and the median is taken over charts that keep g. The first naive rule set scored H/M/E `*` 0.956/0.964/0.826 with kicks at 1.26x truth on Hard. The measured position rules above raised Hard K F1 from 0.81 to 0.85 and Easy `*` from 0.83 to 0.91. Harmonix itself has 64 Medium 3-limb hits and 89 Easy kick+pad hits; we produce none. Using the real fill lanes as "fill bars" made the scores worse (fill lanes mark overdrive activation, not the drummer's fills), so the reducer detects fill bars itself or takes them from `build_expert`.

### (b) Validator on all 184 corpus charts (structure and playability only; `rb3f validate --corpus`)

Final: **178 of 184 charts have no hard error; all 115 Harmonix charts have 0 hard errors.**

The 6 remaining charts are not Harmonix:

| chart | errors | explanation |
|---|---|---|
| Mess, Nokia | 184 `note_outside_phrase` | previous STRUM auto-chart: vocal notes outside every phrase, a real bug |
| Mess, Billy Joel *Vienna*, Monkees *Daydream Believer* | 3 `od_missing` | customs without guitar/keys overdrive |
| Taylor Swift *I Knew You Were Trouble*, *Vienna* | 11 `fill_past_bar_line` | custom fill lanes run past the downbeat with no gem at their end |
| Plain White T's *Hey There Delilah* | 1 `after_end` | practice section after `[end]` |

False positives found on the corpus and how each was resolved:

| rule (first version) | Harmonix hits | resolution |
|---|---|---|
| vocals note outside phrase | 1200 in 30 charts | Harmonix PART VOCALS uses note 106 (player-2) phrases too. Coverage now counts 105 + 106. **Rule was wrong.** |
| keys 3-note chord with G+O on Expert; GO on Hard; GB/GO/RO on Medium; 3-note on Hard | 557 / 220 / 925 / - | [K5] allows any keys shape and 3-note chords up to Hard. Exempt for keys. **Rule was wrong for keys.** |
| keys overlapping sustains | 104 in 17 charts | [K5] allows up to 3 overlapping notes on X/H. Warning for keys X/H. |
| fill does not end on a bar line | 208 in 24 charts | Harmonix sometimes ends a fill on a later activation gem (e.g. *Jukebox Hero*, 2 ticks before an 8th-note crash). The hard error is now only "ran past the bar line onto the next first note with no gem at its end" (0 Harmonix). Not ending on a bar line is a house rule. |
| fill overlaps overdrive | 19 in 15 charts | Harmonix authors identical fill + overdrive spans. House rule. |
| last BEAT one beat before `[end]` / BEAT 12 on downbeats | 7 / 10 charts | Harmonix `[end]` is often 1 tick before a bar line with the last BEAT half a beat before it, and odd-meter BEAT counting differs. House rule. Our writer always satisfies it (full mode checks the written MIDI). |
| guitar chords on Easy / 3-note on Hard / G-O Hard | 71 (8 charts) / 65 (3) / 4 (1) | Older Harmonix charts (e.g. *Pinball Wizard*) really author them. House rule. |
| drums Easy kick+pad / Medium 3-limb | 86 (9 charts) / 58 (2) | Real in Harmonix. House rule. |
| forced HOPO/strum on Medium/Easy | 127 318 | Harmonix lays force-strum spans over all of M/E. Only a forced **HOPO** on M/E warns now (53 in 19 charts). |
| overdrive none in last 8 bars / about 1 per 40 beats | 13 (8 charts) / 10 charts | Warnings. The generator enforces both. |
| harm2/3 note without lyric | 1 | House rule for HARM2/3; hard for PART VOCALS/HARM1. |

"House rule" (`Issues.style`) means a hard error for our own charts (`mode="full"`, as DESIGN §7 asks) and a warning on the corpus. Rules that stay hard in both modes:
- tpq 480, empty difficulty, gem before 2.5 s, no `[end]`, events/notes/sections/tempo after `[end]`;
- every track ends at `[end]` (raw MIDI), BEAT notes other than 12/13;
- guitar/bass sustain overlap, more than 2 pads, cymbal and tom on the same lane, missing overdrive;
- vocals: pitch outside 36-84, no lyric, non-Latin-1, overlapping notes or phrases, note outside every phrase;
- fill past the bar line; audio not >= 2 s longer than `[end]`; song_id non-numeric, out of range or already in the library.

These stay warnings in full mode too: punctuation and capitalisation (Harmonix 41 charts start a phrase lowercase), vocal gaps under 1/64, vocal overdrive not equal to a phrase, every Expert lane used on lower difficulties, sustain gap under 1/32, section coverage, tempo density.

### Fun-metric norms (Harmonix, `rb3f validate --corpus-norms`, embedded as `validate.DEFAULT_NORMS`)

Longest identical-gem run per song p50/p90:

| part | p50 | p90 |
|---|---|---|
| guitar | 10 | 27 |
| bass | 10 | 32 |
| drums | 7 | 31 |
| keys | 6 | 16 |

Other norms:
- Lane entropy p10: guitar 2.01, bass 1.92, drums 1.61, keys 2.12 bits.
- Per-section Expert NPS p5/p50/p95: guitar 0.54/3.25/5.96, drums 1.23/4.24/6.13.
- Motif consistency (bars identical across repeats of a section) p50: about 0.32-0.43.
- Chorus/verse density ratio p50: about 1.0.

Song-level NPS p10/p90 per part and difficulty are read from `corpus/profile.json` (`subsets.harmonix.<part>.<diff>.nps`).

### (c) Drums Expert baseline on real analysis vs the human Expert drums

Reference times are shifted with `beatgrid.trim.source_offset_seconds`; scanning offsets confirmed it is the best alignment.

| song | any onset F1 (50 ms) | K | R | hats/cym | toms | gems ours / ref | regularity ours / ref | fill bars per min ours / ref (tom bars) |
|---|---|---|---|---|---|---|---|---|
| Starman (human chart) | **0.986** | 0.93 | 0.99 | 0.89 | 0.87 | 755 / 758 | 0.65 / 0.29 | 1.5 / 0.8 |
| You're Welcome (human chart) | **0.733** | 0.58 | 0.79 | 0.85 | 0.54 | 597 / 693 | 0.20 / 0.00 | 6.8 / 17.4 |
| Mess (old auto-chart, not truth) | 0.733 | 0.96 | 0.79 | 0.33 | 0.23 | 282 / 436 | 0.38 / 0.00 | 1.0 / 2.0 |

- **Starman:** almost every miss is the human's ride/open-hat on B (40 gems) that we put on Y.
- **You're Welcome:** a triplet-feel log-drum song. We correctly choose triplet grids in 52 bars. Tom recall is limited by the detector: log-drum hits are labelled `kick`, which costs K and tom F1.
- **Mess:** the old chart has 2.5x our hat/ride count and no repeated bars, so low agreement there is not a defect.
- **Effect of regularisation:** turning it off raises Starman kick F1 from 0.93 to 0.98 but drops bar-to-bar regularity from 0.65 to 0.18. Grouping repeats raised drums motif consistency to 0.90 on Starman (from 0.18), 0.22 on You're Welcome (from 0.00) and 0.44 on Mess (from 0.00).
- **Sync** (gem vs drums.json hit): median 10 ms; 5-10 % of gems have no hit within 60 ms. These are the regularised gems the detector missed.

### (d) Full chart → validate → build on real songs

- `rb3f chart` now runs on all three test songs with the sibling's `fivelane` and `reduce_five`.
- `validate` reports exactly one hard error on each: `part_missing vocals`. `rb3f.vocals.tochart` does not exist yet, so without `--force` the build is correctly blocked.
- `rb3f build test_starman --force --no-dist` (`magma: require`) built `dist/test_starman.pkg` (26.3 MB, folder `O875045050STARMANDAVIDBOWIE`) in 45 s. Magma reported no errors, only Onyx's `missing key "genre"` (song.json has genre null).
- `rb3f build test_yourewelcome --force --no-dist` also built (14.6 MB, `O239645889YOUREWELCOMEDWAYN`, 31 s, no Magma errors).
- A synthetic song with generated click stems also built with zero Magma messages. Practice sections, fills and overdrive were all accepted.
- Nothing was deployed.

## 3. Known weaknesses

- Open hat and ride both end up on Y/B as detected. No "open hat on blue where sparse" logic, so Starman's ride/open-hat B gems are missed.
- In percussion mode the tom pitch split is two-way (b/g) by brightness only. There is no y-tom figure, and kit-mode songs whose toms are misread as kick (You're Welcome) are not repaired.
- Regularisation favours consistency (regularity 0.65 vs the human 0.29 on Starman). Small real variations (kick pickups) can be flattened.
- Easy kick/snare vs hands-only is chosen from section labels (verse/hook) and energy, not from the audio's loudness inside the section.
- No 2x-kick, rolls/swells, drum solos, disco flip or BRE are generated.
- Fills before the first overdrive phrase and right before an overdrive bar are suppressed. Songs with dense overdrive get about 3-4 fills/min against the corpus 6.9.
- The validator's motif consistency compares whole bars exactly, so corpus values are low (p50 about 0.33). Use it as a relative number.
- Vocals: no generator here. The pipeline only places overdrive on what `vocals_to_chart` returns.

## 4. Follow-up: first production song (`where_you_are`, hand percussion)

- **Magma rejection:** `MIDI Compiler: (PART DRUMS): No gems after drum fill at [98:1:000] for easy difficulty`. Easy hands-only mode had removed a kick-only outro.

  How it is prevented now:
  1. `place_fills` first requires an Expert gem at the fill end.
  2. The pipeline then re-reduces the drums with `reduce_all(keep_ticks=fill ends)`. Every tier keeps that gem in a legal shape (`legal_shape`: at most 2 pads, no 3 limbs on Medium, no kick+pad on Easy).
  3. Easy never empties a bar that Medium plays.
  4. `drop_unsupported_fills` removes any fill still lacking an end gem, for example after a hand edit.

  New validator rules:
  - `fill_no_gem_after` (the Magma rule) is hard in both modes. The corpus has 0 Harmonix violations.
  - `fill_no_end_gem` (a gem exactly at the fill end on every difficulty) is a house rule: hard for our charts, a warning on the corpus (447 corpus hits).

  After the fix `where_you_are`, `test_starman` and `test_yourewelcome` built with `--force --no-dist`. Magma reported no errors.
- **Percussion mapping:** `drums.json` has perc_low 623 / perc_mid 264 / perc_high 45 hits. The old charter produced a degenerate all-kick part: a 35-gem kick run, entropy 0.9-1.2. A new `low_dense` plan applies when the median bar has 4 or more perc_low hits:
  - low hits on beats 1/3 → kick;
  - low hits on beats 2/4 → snare (backbeat);
  - 8th off-beats → yellow (the steady pulse);
  - loud 16ths → kick;
  - mid log-drum figures → b/g toms by brightness.

  Result: longest run 5, entropy 2.31, and every section has K, R and Y with toms in the figures.
- `resolve_crossovers` stale-list crash: kept the coordinator's fix and added a regression test.

## 5. Piece-stem evidence, swing, fills and groove-preserving reductions (2026-12-30)

Driven by two hand-arranged references (`evil_woman`: straight rock on ride; `uprising`: glam
shuffle on the floor tom, no hats). All numbers below were measured on this machine; scripts were
kept in the drums agent's scratchpad.

### What changed

**Transcription (`audio/drums.py`).**
- `stem_onsets(pieces, sr)`: positive mel flux of the *linear* magnitude of every DrumSep piece
  stem (a silent stem stays near zero), its peaks and a 20 Hz RMS track. `transcribe_drums`
  writes it to `analysis/drum_stem_onsets.json` (~0.5 MB; drums.json stays ~60 kB and points at
  it with `stem_onsets_file`).
- `refine_kit_hits(hits, stem_onsets, tom_audio)`, applied in `transcribe_drums` and, for songs
  analysed before this change, on the fly by the chart stage (`evidence_for_song`, read-only):
  - crash only with the crash stem's own attack (>= 0.25 of its loud attacks and >= 1.5x the
    ride/hh attack); a "crash" with no cymbal attack at all is dropped (the ringing crash);
  - ride <-> hi-hat moved only on a 2x stem difference (the two stems bleed into each other);
  - a tom detected *together with* a kick/snare hit needs a tom-stem attack >= 3x the song's
    kick/snare bleed level (median tom/kick ratio at kick and snare hits) and >= 0.12 of the tom
    stem's loud attacks; a tom detected alone needs only 0.04 (You're Welcome's log drums);
  - tom pitch = strongest 50-400 Hz peak of the tom stem; clusters split only at gaps > 2.5
    semitones (one drum measures ~4 semitones wide: uprising 88-112 Hz), or by k-means when
    there is no gap but p10-p90 > 7 semitones (melodic log drums).
- Measured against the hand charts (+-35 ms): evil_woman crash P/R 0.19/0.79 -> 0.56/0.61 (231 -> 62
  crash hits; the remaining misses are bar-line crashes the detector put on the ride), uprising
  tom precision 0.44 -> 0.76 (1127 -> 645 tom hits, recall 0.83 -> 0.80).

**Expert (`chart/drums.py`).**
- `swing_by_section`: median off-beat position of the hits; a section swings when the hits at
  0.56-0.70 of the beat outnumber both the straight 8th (0.42-0.56) and the 16th "a" (0.70-0.82)
  by 1.5x. Swung sections are quantised on the triplet grid. uprising 0.625 (31 sections),
  You're Welcome 0.635, baby_its_cold_outside 0.648; smells_like_teen_spirit (early-played 16th
  syncopation at ~0.70) is correctly straight.
- `pulse_plan` / `stamp_pulse`: per section, on its kit bars, for the hh (Y) and ride (B) stems:
  stem p90 RMS within 25 dB of the kick/snare stems; pulse-slot attacks >= 1.4x the in-between
  slots; >= 60 % of pulse slots attacked; and on those slots the cymbal attack is >= 0.25 of the
  kick/snare/tom attack there (uprising's "pulse" is tom bleed at 0.04). Kinds: straight 8ths,
  swung 8ths (0, 2/3), 16ths (only on top of an accepted 8th pulse). One lane per song unless a
  section only has the other. Sections without a section-wide pulse are stamped only in bars
  with >= 75 % attacked pulse slots. Stamped bars lose the detector's own Y/B hits; tom slots
  and a fill half with >= 2 toms are left alone.
  evil_woman: 12 of 19 sections, 90 bars (ride 10 sections, hh 4); hand arranger 14-126 "8ths
  throughout". The stem contrast in evil_woman is 2.5-9.6 (arranger 1.6-2.6 with a different
  window). uprising: none (correct).
- `crashes_from_stem`: a G on an 8th (triplet: 0, 2/3) slot where the crash stem attacks clearly
  (>= 0.35 of its loud attacks, 1.5x the ride/hh and the previous crash slot, >= 0.1 of the drum
  attack); detected G without its own attack is removed. Section downbeats get crash+kick only
  where such a G exists (before: whenever there was any accent). Crashes are kept out of the
  bar-to-bar regularisation (each bar keeps its own; a groove's crash slot without a crash falls
  back to the timekeeping cymbal).
- Regularisation with piece stems (`REG_STEM`): strict-majority consensus, 2-bar grooves need 3
  bars per phase and win at +0.01 mean F1 (was 0.06: lost evil_woman's crash-bar / groove-bar
  kick figure; K F1 0.84 -> 0.91), and a bar that adds its own tom/snare figure (>= 2 new toms,
  a tom on a groove kick/snare slot counting half, or >= 3 new snares) is never replaced by the
  groove. Hand-percussion songs and kit songs without piece stems keep the old settings and
  fill rule (`REG_LEGACY`): we_know_the_way Expert is identical to before.
- Fill bars are judged against the groove (`fill_deviation`): a floor-tom groove is not a fill;
  a 2-bar figure whose one bar adds >= 3 toms (or 2 toms + 2 snares) marks that phase as fills
  (evil_woman 123/125). Tried and dropped: centring stem lookups on a per-bar grid lag measured
  from kick/snare attacks (lost 0.03 X F1 on evil_woman and a third of smells_like's crashes).

**Reductions (`chart/reduce_drums.py`).**
- Tempo thresholds use the mean tempo over +-2 bars (`_Ctx.bpm`). Uprising's map flips 125.0 /
  130.4 BPM beat to beat across the 130 BPM Easy-spacing threshold; identical bars now reduce
  identically (test). Corpus scores are unchanged by it (Harmonix maps are smooth).
- Hard keeps the 2/4 kick under the snare in four-on-the-floor bars *without* a hat/ride pulse
  (`HARD_FOTF_MODE = "no_timekeeping"`): there the kick is the pulse (uprising). Harmonix drops
  it on Hard even in long four-on-the-floor runs (kept 11 % of 1871 hits in 26 songs < 140 BPM,
  2 % at >= 140 BPM; Medium 0 %); keeping it everywhere costs Hard K F1 0.852 -> 0.823 on the
  corpus. `"runs"` keeps it in runs of >= 4 such bars below 140 BPM (evil_woman 111-117).
- Medium keeps a shuffle's right hand: a pad on the swung 8th of most beats stays after beats 1
  and 3 (`_swing_timekeeping`). The floor tom is folded into blue only in bars that also use
  another tom (a floor-tom groove keeps its drum).
- Easy uses kick/snare where hands-only would leave nothing but the snare.
- `canonicalise` (Medium and Easy): same Expert figure (cymbals as one class, timekeeping lane,
  fill status and Easy section mode in the key) within a run of bars <= 2 apart -> the most
  common reduction; each bar keeps its own crash. Not on Hard (corpus Hard B F1 0.962 -> 0.939
  with it). Song-wide groups lowered corpus Easy K F1 0.587 -> 0.405: Harmonix varies Easy by
  section on purpose.
- `ensure_min_gems`: every bar, and every span in `reduce_all(od_spans=...)`, keeps
  min(2, gems above) gems. `_protect` now also keeps a gem *after* every fill-end gem (spacing
  gives way if needed).

**Validator.** `fill_no_gem_after` now needs a gem strictly after the lane's end gem: Magma
rejected you_get_what_you_give's lane ending on the part's last gem ("No gems after drum fill at
[141:1:000]") while the old rule saw the gem at the end tick. Corpus: all 3773 fill lanes of 180
charts have >= 1 gem after their end tick on every difficulty (minimum exactly 1, on 1-8 lanes per
difficulty); no current song chart violates the tightened rule.

### Numbers before -> after

Reducer on the Harmonix corpus (115 charts, median onset F1, `evaluate_corpus`):

| diff | * | K | B | Y | count ratio | kick ratio | violations |
|---|---|---|---|---|---|---|---|
| Hard | 0.961 -> 0.960 | 0.852 -> 0.850 | 0.962 -> 0.962 | 0.978 -> 0.978 | 1.02 -> 1.02 | 0.97 -> 0.97 | 0 |
| Medium | 0.963 -> 0.965 | 0.807 -> 0.810 | 0.774 -> 0.786 | 0.945 -> 0.952 | 1.03 -> 1.03 | 0.83 -> 0.84 | 0 |
| Easy | 0.913 -> 0.917 | 0.555 -> 0.587 | 0.763 -> 0.770 | 0.751 -> 0.761 | 1.02 -> 1.02 | 0.66 -> 0.66 | 0 |

Generated vs hand-arranged, lane-aware F1 (+-35 ms or same tick; regenerated from analysis):

| song | X | H | M | E |
|---|---|---|---|---|
| evil_woman | 0.701 -> 0.780 | 0.701 -> 0.785 | 0.673 -> 0.783 | 0.640 -> 0.877 |
| uprising | 0.525 -> 0.890 | 0.411 -> 0.909 | 0.540 -> 0.922 | 0.627 -> 0.922 |

Reducer alone on the hand Expert vs the hand H/M/E: evil_woman 1.000/1.000/0.976 -> 1.000/0.999/0.974
(its H/M/E were made by the old reducer plus 4 hand-fixed Easy bars); uprising 0.862/0.799/0.869 ->
0.954/0.929/0.941 (hand-written H/M/E).

Official charts: transcription (drums.json, 50 ms) Starman 0.981/0.996/0.965 (overall/kick/snare)
unchanged; You're Welcome 0.877 -> 0.874 overall, kick/snare unchanged. Expert vs chart (any lane,
50 ms): Starman 0.984 -> 0.987 (hats 0.84 -> 0.95, toms 0.80 -> 0.91); You're Welcome 0.753 -> 0.837
(K 0.68 -> 0.80, G 0.30 -> 0.88) but its Y 0.86 -> 0.65: the hh stem carries a swung pulse the
human did not chart (they charted Y on the beats there).

Fills: musical fill bars vs the arranger's lists - evil_woman [13, 34, 119, 121] -> [13, 119, 121,
123, 125] (real: 13, 61 half, 119, 121, 123, 125); uprising [5, 42, 46, 62, 65, 66, 82, 86, 90, 102,
141, 148, 151, 152, 156, 158] -> [65, 66, 86, 130, 132, 133, 151, 152] (real: 15 bars incl. six
descending-tom fills on one drum that pitch cannot reveal, and 102/148 whose triplet toms the
detector misses). Activation lanes after a full `rb3f chart` on scratch copies: uprising 26 -> 27
(5.4 / min), evil_woman 17 -> 17 (4.1 / min); corpus 6.9 / min (p10 5.1). The count is set by
`overdrive.place_fills`' every-4th-bar filler, not by the fill list.

### Known weaknesses (new)

- Hi-hat vs ride per section rests on stem attacks that bleed into each other; evil_woman 63-66,
  92 and 111-118 come out on Y where the arranger heard ride.
- Ghost notes (uprising's 4T snare, 6 dB under the backbeat) are not recovered from the snare stem.
- Easy mode still follows section labels; bars at mislabelled section edges (evil_woman 31-32,
  110, 124) can differ from the neighbouring bars of the same figure.
- smells_like_teen_spirit loses about a third of its crashes (145 -> 99) where the crash stem's
  attack sits under the hh stem's.
