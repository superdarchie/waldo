# Section detection notes (`rb3f/audio/sections.py`)

`analysis/sections.json` labels bars; it never renumbers them (bar numbers come from the beat grid).
This note covers how sections are found, how the result was measured and what is still open.

## 1. What was wrong

Arrangers on two songs reported the same problems with the old detector: 5- and 7-bar sections in
songs built from 4- and 8-bar phrases, real choruses named `verse_8` or `verse_9d`, `chorus_*` on
bars where the featured instrument is silent, labels a bar or more away from the music, and a
15-bar "verse" at the end. The old detector found boundaries as novelty peaks with a 4-bar minimum
gap, so phrase lengths were arbitrary. Its groups came from 2-bar chroma alone, so a verse and a
chorus over the same riff ended up in one group. Labels were based on energy. Measured on all 15
analysed songs, 40 % of its sections were 4 bars long, 12 % were 8 bars, and 43 % had a length
outside 2/4/8/12/16.

All numbers in this note were measured on 2026-12-30. Other agents were re-running stages on some
of these songs at the time, so later runs can differ slightly.

## 2. How it works now

All steps run on bars.

1. **Features** (`extract_features`):
   - chord sequence: half-bar chroma of mix − drums − 0.8·vocals;
   - timbre: MFCC 1-13;
   - instrumentation: the level of every stem (drums, bass, guitar, keys, vocals, backing vocals);
   - drum pattern: a 16-step drum-stem onset vector per bar;
   - singing: lead and backing vocal activity from the `stems.json` spans, gated by the
     vocal-stem level so that bleed more than 14 dB under the singing does not count;
   - words: when `analysis/vocals.json` exists, the sung words per bar. They are used only as
     bags of words and bigrams for repetition scores. They are never written or printed.
2. **Boundary evidence** per bar line (`boundary_evidence`), with these weights:
   - 0.32 checkerboard novelty, 2/4/8-bar kernels on the combined self-similarity matrix;
   - 0.18 repetition-structure novelty: a Serra-style time-lag matrix of the chord sequence;
   - 0.25 stem entries and exits: the step must happen on that bar line and persist for 2 bars;
   - 0.10 drum-pattern change;
   - 0.15 start or end of a vocal block.
3. **Phrases** (`dp_segment`): semi-Markov dynamic programming over bar lines.
   - Each phrase pays a length prior (`LEN_PRIOR`: 8 > 4 > 16 > 12 > 6/10/2 > odd lengths).
   - Each cut earns 2.4 × its evidence.
   - So 4- and 8-bar phrases win unless the music clearly changes somewhere else. Examples: the
     3-bar stops in Evil Woman, the 2-bar bridge in Uprising.
4. **Groups** (`segment_similarity`, `group_segments`):
   - lag-aligned chord-sequence similarity (±1 bar tolerated), instrumentation and timbre;
   - minus penalties for a different amount of singing, of backing vocals and of loudness. These
     are what separate a verse from a chorus over the same riff (Evil Woman);
   - average-linkage clustering.
5. **Roles** (`label_roles`):
   - **chorus**: the vocal material that comes back in separate occurrences, with the same words
     when the lyrics are known, and that is loudest with the most backing vocals.
     - A lyric cluster that always precedes it as a full 8-bar phrase joins it, so a chorus can
       span two phrases (Starman 28-38).
     - Music-group mates join unless their words clearly differ.
   - **verse**: other vocal material whose music comes back, including with different words.
   - **prechorus**: a vocal phrase of 6 bars or fewer that leads into the chorus at least twice.
   - **intro / outro**: everything before the first or after the last verse-or-chorus. An intro
     exists whenever the song does not open with that material.
   - **instrumental blocks** in between, labelled as a whole and split at strong boundaries:
     - **break** when the band drops out (drum or band activity below 0.35);
     - **solo** when guitar or keys rises 6 dB or more above its usual level;
     - **interlude** otherwise.
   - **bridge**: a one-off vocal block between choruses.
   - Lyrics are trusted only where the lead voice carries the phrase. ASR on backing or gang
     vocals proved unreliable: Evil Woman's chorus words differ between repeats.
6. **Sections** (`merge_phrases`, `split_run`, `assemble`):
   - Consecutive phrases with one role form a run.
   - A run is cut at strong boundaries (evidence ≥ 0.8), and where a chorus starts over with the
     same words.
   - Each run is then cut on phrase boundaries into Harmonix section lengths (`SECTION_PRIOR`,
     log share measured on 1515 sections of the 115 Harmonix charts: 8 48 %, 4 13 %, 16 6.5 %,
     10/6/12 ≈ 5.5 % each), with a split cost of 1.0. A 12-bar verse stays one section; 16 bars
     become 8 + 8.
   - Names come from `research/rb3_practice_sections_all.txt`:
     - `verse_1`, `chorus_2`, …;
     - continuations of one occurrence get letters: `verse_1a`, `verse_1b`;
     - several intros: `intro_a` to `intro_e`;
     - past 9: `chorus_9b`, `_9c`, `_9d`, as `chart/events.py` does;
     - every name is checked against the list.
   - A final ring-out of 2 bars or less is folded into the outro.
7. **Confidence and fallback**:
   - Section confidence = 0.45 role margin + 0.25 start-boundary evidence + 0.30 group cohesion,
     scaled by 0.85 + 0.15 × beat-grid confidence.
   - A section below 0.50 gets the neutral label `section`, named `prc_a1`, `prc_b1`, … by
     material (same group = same letter).
   - A song below 0.50 overall falls back to a regular 8-bar grid (`fallback_grid`). The grid is
     aligned to the phase that collects the most boundary evidence. It keeps an instrumental intro
     and outro and gives every other section a neutral, lettered name.
   - None of the 15 analysed songs falls back. The lowest song confidence is 0.60 (where_you_are);
     5 sections in 3 songs come out neutral.

### Output (`sections.json` entries)

The old keys are kept: `t0`, `t1`, `label`, `group`, `energy`, `bar0`, `bars`, `vocal_ratio`.
`label` is one of intro / verse / prechorus / chorus / bridge / solo / interlude / break / outro,
plus `section` for neutral labels. New keys:

- `confidence`: 0-1;
- `prc`: the practice-section name, already numbered and checked against the list;
- `phrases`: bar numbers of the phrase starts inside the section;
- `neutral`: true for neutral labels.

`segment(..., return_all=True)` also returns:

- song-level `confidence` and `fallback`;
- the phrase list (bar0, bars, group, role, evidence);
- the per-bar evidence curves.

## 3. How it was measured

Ground truth:

- **Starman, You're Welcome**: the `[prc_*]` events of the reference charts, mapped to our bars by
  the nearest downbeat. Both grids match their reference charts: 100 % of downbeats matched,
  `eval.json`.
  - Caveat for You're Welcome: `docs/CORPUS_FINDINGS.md` §10 notes that this charter used one
    section template for three songs ("a template, not an analysis"). Its labels say little about
    the music. Its boundaries sit about 2 bars away from every instrument entry we measure.
- **Evil Woman, Uprising**: bar ranges from the four arranger notes per song.
  - Evil Woman: intro 3, verse 14, stop/prechorus 32/57/82/107, chorus 35/60/85/110, bridge 68,
    outro 118. Bars 9, 18, 75 and 126 are accepted but not required: one arranger puts a boundary
    there and another does not.
  - Uprising: boundaries from the bass and drums notes (8-bar V/C cycles, 4-bar D pedals, 2-bar
    bridge at 131).
  - Uprising roles: the arrangers disagreed, and lyric repetition settled it. The words of the
    phrases at bars 47/87/133 and 55/95/141 come back; those at 27/35/67/75 do not. So 47-62,
    87-102 and 133-148 are the choruses, as the keys arranger says.

Metrics:

- **hit rate**: share of reference boundaries with an estimated boundary within ±1 bar;
- **precision**: share of estimated boundaries near a reference or accepted boundary;
- **exact**: share of reference boundaries hit on the same bar;
- **label agreement**: share of bars whose coarse label matches. The coarse labels are intro,
  verse, pre, chorus, instrumental and outro; bridge, solo, interlude and break all count as
  instrumental.

"Old" is each song's current `analysis/sections.json`. "New (no lyrics)" is the same run without
`vocals.json`, which is the situation at first `analyze`.

| song | hit ±1 bar old → new (no lyrics) | precision old → new | exact old → new | label agreement old → new (no lyrics) |
|---|---|---|---|---|
| Starman (reference chart) | 0.58 → 0.58 (0.67) | 0.50 → 0.58 | 0.33 → 0.42 | 0.73 → 0.96 (0.80) |
| You're Welcome (template chart) | 0.33 → 0.42 (0.42) | 0.40 → 0.56 | 0.08 → 0.17 | 0.56 → 0.46 (0.46) |
| Evil Woman (arrangers) | 0.77 → 0.92 (0.92) | 0.67 → 0.74 | 0.31 → 0.46 | 0.23 → 0.85 (0.85) |
| Uprising (arrangers) | 0.92 → 0.96 (0.96) | 0.73 → 1.00 | 0.50 → 0.79 | 0.47 → 0.94 (0.84) |

Section lengths over all 15 songs:

| lengths | 2 | 4 | 8 | 12 | 16 | multiple of 4 |
|---|---|---|---|---|---|---|
| old | 0.00 | 0.40 | 0.12 | 0.03 | 0.02 | 0.59 |
| new | 0.07 | 0.17 | 0.50 | 0.10 | 0.03 | 0.79 |
| Harmonix corpus | 0.01 | 0.13 | 0.48 | 0.05 | 0.07 | 0.73 |

The share of section lengths outside 2/4/8/12/16 drops from 0.43 to 0.13 (corpus: 0.27).

The weights were chosen on Evil Woman, Uprising and Starman. Sweeps of the DP weight (2.0-5.0),
the strong-boundary threshold (0.7-0.9), soft non-maximum suppression (rejected) and the edge
bonus are flat within about one boundary per song. With only three songs to tune on, treat the
numbers as indicative.

## 4. Known limits

- **Lyrics arrive after sections.** The pipeline order is separate → beats → analyze → vocals.
  At first `analyze` there is no `vocals.json`, so verse and chorus over the same chords are told
  apart only by backing vocals and loudness. Without lyrics, Uprising's first verse and chorus
  both come out as chorus: label agreement 0.84 instead of 0.94. Re-run
  `rb3f analyze <slug> --only sections` after `rb3f vocals`.
- **Starman**: our 4/4 grid against a song with odd bars.
  - The chorus runs 11 bars (28-38), and the reference splits the long coda every 8 bars from
    bar 83.
  - Our phrases in the coda sit at 87/90/94/98, so 91/99/107 are missed by 1-3 bars.
  - The 2nd verse starts at 47 instead of 46, which is inside the tolerance, but 53 is missed.
- **Evil Woman 55 vs 57**: the 3-bar stop before chorus 2 is found 2 bars early (55-58). The
  4-bar phrase prior beats the evidence peak at 57. Every other stop is found within a bar.
- **2-bar sections**: 7 % against 1 % in the corpus. Most are real stops: Evil Woman 83-84, the
  Starman break at 59, Time 96. Harmonix tends to fold these into a neighbour; we keep them.
- **Confidence** is only roughly calibrated. On the four reference songs (67 sections), 51
  sections at 0.7 or above have the right coarse label 94 % of the time; the 16 below 0.7 are
  right 56 % of the time. Below 0.5 (neutral) none of the 2 was right.
- Songs not checked against any truth: We Know the Way opens with vocals, so it has no intro.
  Runaway is mostly chorus plus one verse.

## 5. Changes other modules need (not made here)

- **`chart/events.py` `make_sections`**:
  - Use `s["prc"]` when present. Do not re-number and do not split 16+-bar verses and choruses:
    sections are already cut to Harmonix lengths, and continuations carry letters.
  - Keep the current naming for old files without `prc`.
  - Map the `section` label to the letter names (`prc_a1` …) instead of falling back to verse.
- **`audio/cli.py` (analyze)**:
  - Call `segment(..., return_all=True)` and save `confidence`, `fallback` and `phrases` next to
    `sections`.
  - Run the sections step again after the vocals stage, or offer it, so that lyric repetition is
    used.
- **`validate.py`**:
  - Compute `chorus_verse_ratio` / `fun_flat_arc` only over sections with `confidence` ≥ 0.6 and
    `neutral` false.
  - Report it as info, not a warning, when the song fell back or when either side has no
    confident section.
  - `load_analysis` `section_groups` keeps working: group ids still mean "same material".
- **`chart/fivelane.py` `_solos`** keys off the `solo` label. The new solo label requires
  guitar or keys to rise 6 dB or more above its usual level, inside an instrumental block of 4
  bars or more.
