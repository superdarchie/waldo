# Five-lane charting (guitar, bass, keys) — notes

Owner files: `rb3f/chart/fivelane.py` (Expert baseline), `five_events.py` (analysis -> quantised events),
`motifs.py`, `lanes.py`, `five_onsets.py` (sparse-onset workaround), `five_orch.py` (orchestrated figures
for silent-stem stretches), `five_qa.py` (validator rules that need audio / the whole song),
`reduce_five.py` (X -> H -> M -> E), `five_gbm.py` (tree evaluator), `five_train.py` (fits the reducer
models), `five_reduce_model.py` (GENERATED parameters), `five_common.py` (rules, lane helpers),
`five_eval.py` (evaluation), tests in `tests/test_five_reduce.py`, `tests/test_five_expert.py`,
`tests/test_validate.py`.

## 0. Changes of 2026-12-30 (arranger / player feedback) - read first

The tables in §1-§2 describe the original design; these rules now override them where they differ.

* **Silence gate** (`fivelane.AudioGate`, `audio/transcribe.py` level helpers). Every event is dropped when
  its attack sits where the routed stem is *silent* (more than 45 dB below the stem's own p95 frame level,
  or below -75 dBFS), when it is *quiet* (more than 30 dB below) with no stem onset and strength < 0.5, or
  when the whole *mix has faded* (more than 40 dB below its loud level). Nothing is charted after
  `beatgrid.music_end` (it was +0.5 s) and no sustain runs past it. Motif slots filled from another
  instance are dropped when they land on silence. Thresholds: on the arranged evil_woman / uprising parts
  every hand-placed gem is at most 34 dB below its stem's p95, the noise gems the arrangers removed are
  60-80 dB below. New analyses also gate notes in `transcribe_part` (`silence_gated` in the JSON).
* **Every role plays** (`five_orch.py`, ARRANGER_NOTES). After gating, a run of >= 5 bars in which the band
  plays (mix p75 within 20 dB of its loud level) but the part has no events gets one deliberate figure per
  section: (1) the rhythm of an unrouted active stem (other / piano / guitar) on the chords, (2) another
  part's transcribed line moved by octaves into the register (doubling), (3) comping: the chord
  (`chords.json`) on the kick+snare slots hit in >= 40 % of the bars (beats 1 and 3 without drums). At most
  0.75 x the part's own median events per bar and 1-4 slots per bar by section label (verse lighter than
  chorus). A part with no notes at all is orchestrated the same way. `report["sources"]` lists the bar
  ranges per source (`stem:<name>`, `stem:<other stem>`, `double:<part>`, `comp:chords+drums`, with
  `orchestrated` and tick ranges); `report["orchestration"]["gaps"]` the runs filled. The validator reads
  `chart_report.json` and does not flag orchestrated bars as silent-stem gems.
* **Stable lanes** (`lanes.assign_stable`). A part gets one monotone pitch -> lane map for the whole song
  when one fits five lanes flattening <= 4 % of the nearby melodic moves (`fit_monotone`: exact dynamic
  programme over runs of merged neighbouring pitches; costs = flattened consecutive / one-apart moves,
  1 per merge, 0.25 per lane of deviation from the interval spacing); else one map per section group (all
  repeats share it; the section's 4-lane width only when it costs <= 4 %, else 5 lanes and <= 10 %;
  chords may narrow to one lane above the root to keep the roots apart); else sticky windows (each window
  reuses the lanes its pitches had before when that is still a strictly increasing map, and moves only when
  the range demands it; direction kept at window steps). Chord anchors are the voicing's own root
  (`chord_root_pc`: fifth 2, third 1.5, lowest 0.5, chords.json agreement 0.75) in one fixed octave window
  per part - the label-plus-voice-leading root put one chord on several lanes. Transposed motif instances
  keep their own lanes. `break_long_runs` no longer moves repeated pitches; one-pitch runs longer than
  24 / 28 / 14 gems (guitar / bass / keys, below the corpus p90 of the longest run) become root / octave
  (off-beat gems two lanes up, three on bass). Report: `pitch_lane_stability`, `lane_maps`.
* **Density** (`_thin`). The section target rises to 0.9 x the density of well-evidenced events (stem
  onset >= 0.2, strength >= 0.35, not a re-strike), capped at 1.1 x the corpus song p90 (guitar 4.55, bass
  4.14, keys 3.28 notes/s) - evil_woman keys were thinned from 3.5-4.5 supplied to 1.7 notes/s (the
  arranger kept 2.6), uprising bass from 4.2 to 2.9 (arranger 4.3).
* **Swing / lag** (`five_events.quantise`). The part's median near-beat position is subtracted first
  (pYIN / flux detections of slow attacks run late: uprising bass +0.11 beat). Then per section group the
  off-beat ratio of this part's events (`offbeat_stats`) decides the grid: triplet when the median
  off-beat sits at >= 0.60 of the beat with most off-beats nearer 2/3, straight at <= 0.56; a bar overrides
  only when its own fit is strongly the other way (cost ratio outside 0.4-1.6); groups with < 6 off-beats
  use the part's ratio; otherwise the old per-bar fit. Report: `swing` (lag, ratio per group, decision).
  Measured: uprising bass 0.61 -> triplet, keys 0.65 -> triplet, guitar 0.59 (undecided; per group);
  evil_woman 0.52-0.53 straight.
* **Sustains**. The hold is the transcribed duration cut where the stem envelope falls 12 dB below the
  attack (`AudioGate.hold_end`; arranged bass notes that are not sustained are 31 dB down after 3/4 beat,
  sustained ones 2.4 dB); minimum length 0.625 beat (corpus p10), share cap the corpus p50 (was p75);
  a motif copies the canonical sustain only up to each instance's own cap (`_sustain_caps`).
* **Reducer** (`reduce_five`): Medium / Easy lanes come from one monotone Expert-lane -> lane map per
  region (`_region_lanes`, regions = rests >= 2 beats or 4 bars), chosen by the lane-shift model's
  log-probabilities minus 1.5 per flattened move, 3.0 for a direction break into the region, 1.0 per
  collapsed Medium chord, keeping the previous region's map within 1.0 (hysteresis); identical bars are
  still stamped. A bar whose accents (chords among singles, or held notes among short ones) all fall out
  swaps a light survivor for its best accent (`_keep_accents`). Colour coverage may now place a lane two
  away at a local extreme and recolours that Expert lane through its region. Runs of > 12 (M) / 10 (E)
  identical gems that the reduction created get the Expert motion back (`_break_child_runs`).
  `fill_phrases()` (for the pipeline, after overdrive placement) puts parent gems back into phrases with
  fewer than 3 / 3 / 2 gems on H / M / E.
* **Onsets** (`transcribe.onsets`): timed at 30 % of the flux rise instead of the flux peak (peaks ran
  17-28 ms behind the arranged attacks, the rise point 6-16 ms). Applies to new analyses only.
* **Validator** (`five_qa.py`): `five_after_music_end` (error), `five_silent_stem` (warning, orchestrated
  bars exempt), `fun_long_rest` (> 12 bars after the part's entry, all-rest bars ignored) and
  `fun_low_presence` (< 60 % of the song's bars) for guitar / bass / keys / drums, `od_thin` (phrase with
  < 3 / 3 / 2 gems on H / M / E and none held), five-lane sync counted with onsets from 40 ms before to
  90 ms after the gem and silent-stem gems left out (`sync.median_signed_ms`, `silent_skipped`).
  Harmonix corpus pass rates (Expert): rest <= 12 bars guitar 92 %, bass 93 %, drums 96 %, keys 76 %;
  presence >= 0.6 guitar 95 %, bass 97 %, drums 96 %, keys 74 % (Harmonix keys parts are often
  section-only); at 8 bars 89 / 87 / 93 / 69 %.

Interfaces (unchanged from the brief):

```
rb3f.chart.fivelane.build_expert(slug, part, tempo_map) -> {"X", "solos", "trills", "tremolos", "report"}
rb3f.chart.reduce_five.reduce_all(expert_gems, tempo_map, part, sections=None) -> {"H", "M", "E"}
```
`slug` may also be a song folder path. Gems are `[tick, dur, lanes, flags]` (chart.json form).

Commands:
```
python -I -m rb3f.chart.five_eval reducer [--holdout|--train] [--oracle]   # reducer vs real H/M/E
python -I -m rb3f.chart.five_eval expert [slug ...]                        # baseline vs human Expert
python -I -m rb3f.chart.five_eval violations                               # rule check of the real charts
python -I -m rb3f.chart.five_train                                         # refit five_reduce_model.py
```

---------------------------------------------------------------------------------------------------

## 1. Expert baseline (`build_expert`)

Inputs read from `songs/<slug>/analysis/`: `notes_<part>.json` (and `notes_guitar.json` for keys),
`beatgrid.json`, `sections.json`, `chords.json`, `stems.json`. Missing optional files are listed in
`report["fallbacks"]`; a missing notes file gives an empty part.

| Step | What it does | Parameters (source) |
|---|---|---|
| 0. Onset repair | If `onsets` has < max(20, 25 % of notes) entries, recompute onsets from the routed stem wav (mean-aggregated flux) and split held notes at re-attacks >= 0.25 strength | thresholds hand-set; triggered on Mess / You're Welcome bass and on all three piano/guitar stems (see §5) |
| 1. Events | note starts within 40 ms -> one event (pitch set, velocity normalised to the song's p95); time = mean of note start and matched stem onset (<= 50 ms); strength = 0.55 onset + 0.45 velocity; onset-only re-strikes (strength >= 0.35) of notes still ringing become events (strummed chords that the transcriber reports as one long note) | 40/50 ms from basic-pitch timing jitter; hand-set |
| 1k. Keys line | (a) keys stem = guitar stem, keys from guitar, or >= 80 % onset overlap with >= 60 % same pitch classes -> **counter-line**: top voice (skyline), onsets that duplicate a guitar event dropped; (b) fallback from `other` (strings/brass/woodwinds/mallets) -> per **section group** pick the voice (full / top skyline / low skyline) with the best score 0.4 onset-backed share + 0.3 IOI regularity + 0.3 closeness to the keys NPS norm; (c) piano -> direct | CHARTER_GUIDE "orchestrating a fallback part" |
| 2. Quantise | per bar: weighted squared snap error on straight 16ths vs 8th triplets; triplet only if its cost < 0.6 x straight; bars follow their section's majority unless their own preference is strong (ratio outside 0.4-1.6); events on one slot merge | hand-set; DESIGN §6.1 |
| 3. Thin | drop chatter (no onset and strength < 0.22; re-strike < 0.30), then per section keep the strongest events (strength + 0.35 metric weight + note/onset bonuses) down to target NPS = min(p75, p50 x section factor x (0.9 + 0.2 energy)) | p50/p75 from `corpus/profile.json` (guitar 3.10/3.71, bass 2.86/3.59, keys 1.67/2.35); section factors chorus 1.08, solo 1.15, verse 0.95, intro 0.85, outro 0.9, break 0.6 — mild because Harmonix NPS by section type is flat (verse 3.44 vs chorus 3.20, CORPUS_FINDINGS §2) |
| 4. Classify | chord = (stem polyphonic) and some strong (>= 0.6 x max vel) pitch is **not an overtone** of the lowest strong pitch (+0,12,19,24,28,31,34,36 semitones are treated as harmonics); anchor pitch: chord -> root of the `chords.json` label at that time, octave by voice leading (nearest to the previous root); single note -> lowest strong pitch (fundamental). Chord share capped at the corpus p75 (guitar 0.56, keys 0.77) by chord evidence; bass never chords | harmonic set from basic-pitch behaviour; cap from profile.json |
| 5. Motifs | bar figure = slot ticks + anchor pitches; similarity = weighted rhythm F1 x (0.4 + 0.6 interval agreement, transposition-invariant, octave-tolerant); greedy clustering in bar order at >= 0.62; bars at the same offset of a repeated `sections.json` group join their counterpart's motif at >= 0.5 ("verse 2 = verse 1"); consensus = slots present in >= half the instances (and >= 2), most common interval per slot; every instance is replaced by the consensus transposed to its own level (missing slots filled from the nearest instance, flagged `motif`) | thresholds swept on the three test songs (0.72 -> 0.62 raised bar recurrence toward the Harmonix 73-86 % without losing F1); CORPUS_FINDINGS §1 "stamp at section level" |
| 6. Lanes | phrases split at rests >= 1 beat (and >= 1.5 beats onset gap), section starts, 4 bars max. Phrase with <= width distinct anchors: **rank map** with interval-aware spacing (<= 4th: 1 lane, 5th-7th: 2, octave: 2, bass octave: 3), compressed largest-gap-first, offset by the phrase register within the part (low left, high right; 4-lane sections use G-B or R-O by register). Wider phrases: **one window per bar** (greedy <= width distinct pitches inside a bar), each placed by its register in the phrase, nudged so the step into it keeps the pitch direction (G-R-Y / R-Y-B / Y-B-O wrapping). Width: chorus/solo/bridge/outro 5 lanes, other sections 4; keys always 5 | lane steps from CORPUS_FINDINGS §2 (Harmonix +-1: 48 %, +-2: 17 %) |
| 6c. Chords | root lane from the rank map (roots ordered by pitch = progression order), width 2 (GY/RB/YO) when the voicing spans a fifth or more, else 1; 3-note chords on <= 3 % of gems: strongest chord hits that start a section / follow a rest / ring >= 2 beats (never G+O) | corpus chord3 share p50 0.8 %, p75 7.6 % |
| 6s. Strums | runs of >= 6 identical chord gems with <= 1 beat spacing: strokes below the run's 35th accent percentile (strength + metric weight) become the chord's top note (or root when the low voice is the louder one); a bass-led change becomes root -> chord | CHARTER_GUIDE "riffing" |
| 6r. Runs | identical runs longer than 7 (bass 8) — the corpus p90 — get every other weak gem moved one lane toward the centre | profile.json `max_identical_run_warn` |
| 6m. Stamp lanes | the canonical instance's lanes (and later sustains) are copied to every instance of the motif; transposed instances move as a whole by their own first-root difference | DESIGN §6.2 |
| 7. Sustains | held >= 0.75 beat (>= 0.5 beat at <= 100 BPM), trimmed to leave 1/16 before the next gem, rounded down to 1/16, dropped if < max(1/8, 1/2 beat); longest-held kept up to the corpus p75 sustain share (guitar 0.19, bass 0.33, keys 0.34) | authoring reference §2.3; corpus sustain p50 length 0.75 beat |
| 8. Flags | `s` only where a chord would turn the next single note into an auto-HOPO (<= 170 ticks); otherwise none | reference §2.2 |
| 9. Markers | solos: section labelled `solo`, or an instrumental (vocal_ratio < 0.1) intro/interlude/bridge/outro section with >= 70 % single notes and >= 1.25 x the part's NPS; never bass. Trills: >= 6 alternating adjacent single lanes, each < 160 ms and <= 1/16 apart (span ends 10 ticks after the last note). Tremolos: >= 6 identical gems under the same spacing (span omits the last note) | reference §2.4-2.5 |

Determinism: no randomness anywhere (greedy, ordered processing); `test_deterministic` checks it.

`report` keys: `routing`, `fallbacks`, `raw_events`, `quantised_events`, `triplet_bars`,
`thinning` (chatter dropped, density dropped, per-section supply vs target NPS), `motifs`
(count, instances, share of bars in motifs, largest), `gems`, `nps`, `chord_ratio`, `chord3_ratio`,
`sustain_ratio`, `onset_matched_share`, `motif_filled_gems`, `lane_hist`, `longest_identical_run`,
`sections` (per section gems / NPS / chord share / lanes used), `violations`, and for keys
`keys_source` / `keys_mode`.

## 2. Reducer (`reduce_all`)

The corpus shows Harmonix difficulties are **nested and never shifted**: 99.8 % of Medium onsets are
Hard onsets, 99.5 % of Easy onsets are Medium onsets, 0.1 % of lower-difficulty onsets are not Expert
onsets. So each step is a subset selection plus a lane / chord / sustain rewrite, cascaded X -> H -> M -> E.

1. **Onset survival**: gradient-boosted trees (`five_reduce_model.py`, 120 trees x 15 leaves per
   difficulty) give P(kept) per parent gem from 24 features: position in the beat (1/24 classes), beat
   in bar, strong beat, gaps to +-1 / +-2 neighbours in beats and ms, BPM, chord size, sustain,
   same-lane-as-neighbours, lane jump, local density (+-1 / +-2 beats, also Expert density), metric
   class of the neighbours, part, would-be HOPO, rest before / after. Fitted with teacher forcing (real
   parent difficulty as input) on the 75 % training songs. Kept if P >= 0.5; probabilities are
   averaged over bars whose parent content is identical (repeated riffs reduce identically).
   Guard rails: Medium/Easy minimum spacing 240 ticks and 150 / 250 ms (corpus IOI p1); a parent bar
   with gems never goes empty on H/M, on Easy only when the neighbouring bars are empty too.
   Without the model file the fallback is the measured survival rate by metric class (see table).
2. **Lanes**: Hard keeps the Expert lanes (lane model off: 0.882 vs 0.860 agreement). Medium / Easy:
   a multi-class model predicts the root-lane offset (-3..+2) from the Expert lane range of the
   surrounding selected gems (+-1/2/4/8 beats, past/future windows, gaps, jumps); a second model
   predicts the chord width. Candidates are scored (probability x penalty 0.35 if the direction of
   motion versus the previous gem breaks, 0.5 if a repeated Expert gem would change colour) within the
   window: guitar/bass Medium G-B, Easy G-Y (orange only via colour coverage), keys all five lanes.
   Bars with identical selected rhythm and Expert lanes get the first instance's lanes.
3. **Chords**: Hard <= 2 notes (outer pair of a 3-note chord), no G+O (-> R+O / G+B); Medium <= 2,
   no G+B / G+O / R+O; Easy single (the chord's root). Same rules for keys (DESIGN §7, see §6).
4. **Sustains**: parent tail kept if >= 0 (H) / 480 (M) / 720 (E) ticks, trimmed to leave 1/16 (H) or
   1/8 (M/E) before the next gem, dropped below 1/16 (H) / 1/8 (M/E).
5. **Flags**: Medium/Easy guitar/bass: `s` on every gem (Harmonix strum spans cover 100 %, CORPUS
   §1), keys `s` only where an auto-HOPO would appear; never `h`. Hard drops chord-to-chord HOPOs.
6. **Colour coverage**: a colour used on Expert but missing on a lower difficulty is placed on a
   single-note local extreme next to it (authoring reference §2.4).

`sections` is accepted but unused (the models already keep section downbeats at 95-98 %).

## 3. Reducer evaluation on the Harmonix corpus

115 Harmonix charts (`corpus/library.json` author = Harmonix): 115 guitar, 115 bass, 58 keys parts with
all four difficulties. Hold-out = 25 % of songs by name hash (35 songs, 84 parts), never used for
fitting. Onset metrics are exact-tick; lane / size / sustain agreement are over matched onsets;
contour = sign of root-lane motion between consecutive matched gems vs the real chart; density =
our gems / real gems; violations = `five_common.check_rules` (DESIGN §7 five-lane rules).

**Hold-out, final reducer** (`five_eval reducer --holdout`):

| diff | part | P | R | **F1** | median song F1 | lane agree | chord-size agree | sustain agree | contour | density | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H | all | 0.908 | 0.929 | **0.918** | 0.935 | 0.887 | 0.972 | 0.944 | 0.971 | 1.02 | 0 |
| H | guitar | 0.892 | 0.909 | 0.900 | 0.907 | 0.866 | 0.987 | 0.943 | 0.957 | 1.02 | 0 |
| H | bass | 0.947 | 0.945 | 0.946 | 0.955 | 0.945 | 0.998 | 0.938 | 0.985 | 1.00 | 0 |
| H | keys | 0.824 | 0.952 | 0.883 | 0.936 | 0.723 | 0.791 | 0.974 | 0.974 | 1.16 | 0 |
| M | all | 0.855 | 0.855 | **0.855** | 0.913 | 0.654 | 0.931 | 0.964 | 0.862 | 1.00 | 0 |
| M | guitar | 0.817 | 0.836 | 0.826 | 0.864 | 0.555 | 0.904 | 0.966 | 0.809 | 1.02 | 0 |
| M | bass | 0.926 | 0.884 | 0.905 | 0.940 | 0.781 | 0.997 | 0.960 | 0.919 | 0.95 | 0 |
| M | keys | 0.746 | 0.815 | 0.779 | 0.927 | 0.488 | 0.751 | 0.971 | 0.822 | 1.09 | 0 |
| E | all | 0.828 | 0.789 | **0.808** | 0.859 | 0.641 | 0.996 | 0.952 | 0.791 | 0.95 | 0 |
| E | guitar | 0.795 | 0.736 | 0.764 | 0.795 | 0.647 | 0.990 | 0.951 | 0.750 | 0.93 | 0 |
| E | bass | 0.907 | 0.834 | 0.869 | 0.929 | 0.677 | 1.000 | 0.966 | 0.840 | 0.92 | 0 |
| E | keys | 0.706 | 0.823 | 0.760 | 0.819 | 0.493 | 1.000 | 0.909 | 0.746 | 1.17 | 0 |

Training split (same code): F1 H 0.943 / M 0.918 / E 0.888, lane agreement 0.88 / 0.70 / 0.71 — a
modest generalisation gap; regularised variants (fewer trees, min leaf 200-500) moved hold-out F1 by
< 0.5 point, so the plain model was kept.

**Iterations** (hold-out, all parts): rule-only fallback (survival by metric class) F1 0.895 / 0.762 /
0.528 -> GBM survival 0.918 / 0.855 / 0.805 (training directly from Expert instead of cascading gave
0.919 / 0.855 / 0.808: no gain) -> lane shift model from the parent difficulty: M/E lane agreement
0.640 / 0.556 -> shift + width models from the Expert lanes, with direction penalties: 0.654 / 0.641
-> Hard on Expert lanes: H lane agreement 0.860 -> 0.887. With oracle onsets (real H/M/E onset sets)
lane agreement is 0.882 / 0.664 / 0.654: lanes, not onsets, are now the weaker half at M/E.

**Real Harmonix charts vs DESIGN §7 rules** (`five_eval violations`): guitar 218 and bass 10
violations in total over all difficulties (a few Easy chords, Medium forced HOPOs, Hard 3-note chords),
**keys 5100** (3-note chords and G+O on Hard, G+B / R+O / G+O on Medium, G..O 3-note chords on
Expert) — Harmonix keys follow the looser 5-lane keys rules of reference §4, which DESIGN §7 does not.
Our reducer obeys DESIGN, which costs keys chord-size agreement (0.79 H, 0.75 M).

**Versus Onyx's built-in reducer** (same 35 hold-out songs / 84 parts; Expert-only MIDI, Onyx
20261111 target `gen/target/rb3/magma/notes.mid`, ~1 s per song, no audio encoding or edat needed):

| diff | Onyx F1 | ours F1 | Onyx lane | ours lane | Onyx contour | ours contour | Onyx density | ours density |
|---|---|---|---|---|---|---|---|---|
| H | 0.909 | **0.918** | 0.882 | **0.887** | 0.962 | **0.971** | 1.09 | 1.02 |
| M | 0.835 | **0.855** | 0.485 | **0.654** | 0.836 | **0.862** | 0.93 | 1.00 |
| E | 0.727 | **0.808** | 0.357 | **0.641** | 0.736 | **0.791** | 0.76 | 0.95 |

Both produce zero DESIGN violations on guitar/bass. Ours is closer to Harmonix at every difficulty,
by a wide margin on Medium/Easy lanes (Onyx keeps far fewer Easy notes and maps lanes almost
by identity-and-clamp).

## 4. Expert baseline evaluation on real audio analysis

Test songs: `test_starman` (human custom, multitrack), `test_mess` (the previous **STRUM automatic**
chart — a baseline, not ground truth), `test_yourewelcome` (human custom), `where_you_are` (no human
chart: corpus-norm statistics only). Time alignment: `padded_t = chart_t + trim.source_offset_seconds`.
F1@50ms = one-to-one onset matching within 50 ms over the span of the human chart; F1 grid = human
onsets snapped to our grid (nearest 16th / 8th-triplet), exact tick; contour = sign agreement of root-lane
motion between consecutive matched gems (incl. "same"); dir(moving) = sign agreement when both move.

**Important data caveat.** Between my evaluation runs the audio stage re-padded `test_mess` (pad 5.54 ->
5.33 s) and `test_yourewelcome` (3.25 -> 3.21 s) beat grids and stems at 15:32-15:37 but did **not**
regenerate `notes_*.json` (15:05-15:12), so those notes are now 0.21 s / 0.04 s late on the new grid.
`build_expert` now reports this as a `STALE:` fallback. Numbers below are from the consistent state
(final code, before the re-pad), with the post-re-pad numbers in brackets where they differ; the
chord-ratio and lane-histogram columns of the Mess / You're Welcome rows are from the post-re-pad run.
Bar recurrence = share of non-empty bars whose exact (tick, lanes) pattern occurs in another bar.

| song / part | F1@50ms | F1 grid | NPS ours / human | chord ratio ours / human | contour | lane-hist sim | bar recurrence ours / human |
|---|---|---|---|---|---|---|---|
| Starman guitar | **0.767** | 0.765 | 3.15 / 3.17 | 0.64 / 0.73 | 0.35 | 0.83 | 0.85 / 0.58 |
| Starman bass | **0.805** | 0.807 | 1.93 / 2.51 | 0 / 0 | 0.70 (moving 0.79) | 0.94 | 0.90 / 0.66 |
| Starman keys (fallback: strings stem) | 0.341 | 0.341 | 1.62 / 1.39 | 0.17 / 0.34 | 0.61 | 0.88 | 0.25 / 0.99 |
| Mess guitar (vs STRUM) | 0.746 [0.682] | [0.725] | 3.52 / 3.24 | 0.51 / 0.23 | 0.60 | 0.60 | 0.83 / 0.12 |
| Mess bass (vs STRUM) | 0.417 [0.323] | [0.408] | 1.40 / 3.72 | 0 / 0 | 0.59 | 0.53 | 0.66 / 0.00 |
| You're Welcome guitar | 0.408 [0.256] | [0.231] | 2.55 / 1.48 | 0.59 / 0.04 | 0.22 | 0.87 | 0.52 / 0.65 |
| You're Welcome bass | 0.730 [0.630] | [0.620] | 2.67 / 3.35 | 0 / 0 | 0.51 | 0.61 | 0.74 / 0.69 |
| You're Welcome keys (piano) | 0.699 [0.686] | [0.690] | 1.81 / 1.36 | 0.61 / 0.85 | 0.58 | 0.68 | 0.53 / 0.89 |

Corpus-norm checks (Harmonix Expert p25-p75): guitar NPS 2.54-3.71 (ours 2.4-3.5), chord ratio 0.24-0.56
(ours 0.50-0.64: at the top), identical-run p90 <= 7 (ours 3-6), same-lane repeat 28 % (ours 28-36 %),
bar recurrence 73 % (ours 45-85 %); bass NPS 2.10-3.59 (ours 1.4-2.7: low where the transcription is
sparse), same-lane 49 % (ours 27-59 %); keys NPS 0.89-2.35 (ours 1.5-1.8). `where_you_are`: guitar NPS
2.99, chords 0.52, bar recurrence 0.71; bass 1.54 / 0.78; keys (fallback from `other`) 1.49 / 0.22.
All generated charts and all their reductions pass `check_rules` with zero violations, and
reduction ratios on our charts are H 0.73-0.96, M 0.43-0.84, E 0.26-0.58 of Expert.

What the comparison exposed and what changed: (1) chords everywhere (basic-pitch overtones looked
like chord tones) -> overtone-aware chord test + corpus-p75 cap; (2) chord lanes jumping inside one
chord -> chord-label roots with voice-leading octaves as anchors (same chord = same shape); (3) too
much orange and too-wide leaps -> smaller lane gaps (corpus step histogram); (4) low bar recurrence ->
section-group stamping and a lower motif threshold (Starman guitar 0.54 -> 0.85, bass 0.74 -> 0.90);
(5) bass with almost no onsets (17 / 3 in the JSON) -> onset recompute from the stem; (6) keys of
You're Welcome mistaken for a guitar copy (60 % shared onsets) -> relatedness needs same stem or
>= 80 % onsets with the same pitch classes (keys F1 0.55 -> 0.70, chord agreement 0.05 -> 0.95);
(7) fallback keys switching voices between repeats -> voice chosen per section group.

## 5. Known weaknesses (where an AI arranger should look first)

1. **Lane direction on guitar is close to chance against the human charts** (dir-when-moving 0.29-0.64).
   The transcribed pitch itself barely predicts the human's lane motion (55-62 % for any anchor choice
   I tried: lowest, highest, mean, loudest, chord root, bass note). Bass is fine (0.75-0.91). Arrangers
   should re-shape chorus/verse guitar figures by ear, starting from bars with `chords` > 0.5 in
   `report.sections`.
2. **Keys from a fallback `other` stem** (Starman strings): F1 0.34 and low repetition; the human
   charted a much more repetitive figure (bar recurrence 0.99). Pick one figure per section by hand.
3. **Guitar density on sparse arrangements**: the density target is the corpus norm, so a part that the
   human charted sparsely (You're Welcome guitar 1.5 NPS) comes out at ~2.5 NPS; check the
   `thinning.sections` supply vs target table and thin verses.
4. **Chord share sits at the corpus p75 cap on strummed songs**; Starman human 0.73 vs ours 0.64,
   You're Welcome human 0.04 vs ours 0.59 (the human chose the melody line). Whether a strummed part
   should be chords or a single-note line is an arranging decision the algorithm does not make.
5. **Sustains**: guitar sustain share is below the human (0.03-0.12 vs 0.17-0.32) because transcribed
   durations are short on strummed stems; bass is above (0.29-0.36 vs 0.17). Look at held chords at
   phrase ends.
6. **Bass density** follows the transcription (pYIN merges repeated notes; the onset recompute helps
   only partly: Mess 1.4 NPS vs corpus p50 2.9).
7. **Motif stamping fills missing slots** from other instances (`motif_filled_gems` in the report):
   good for detector misses, wrong when the repeat really differs — check stamped bars against
   `tab show --analysis`.
8. **Reducer lanes at Medium/Easy** agree with Harmonix only 65 % (oracle onsets: 66 %); Easy guitar
   contour 0.75. Medium/Easy keys apply DESIGN chord rules that Harmonix itself does not follow for keys.
9. Triplet detection is per bar with a strict prior (0.6); swung songs may be quantised straight.
10. Solos are only marked from section labels / instrumental featured sections; no detection of solos
    inside vocal sections.

## 6. Shared-module issues and deviations from DESIGN

* `rb3f/audio/transcribe.py` onsets use a median-aggregated flux: on bass stems it returns almost
  nothing (Mess 17 onsets for 251 notes, You're Welcome 3 for 443), and piano/guitar lists are thin.
  Worked around in `five_onsets.py` (recompute from the stem wav, split held notes).
* Re-padded beat grids / stems without regenerated `notes_*.json` (test_mess, test_yourewelcome, see §4).
* `rb3f/midi_io.read_midi` reports a flag (`s` or `h`) on nearly every gem of Harmonix charts because
  of their long force-strum spans; correct, but it means per-gem flags in chart.json are mostly `s`.
* Deviation: DESIGN §7 forbids 3-note chords on Hard and G+B / R+O / G+O on Medium for **all**
  five-lane parts; authoring reference §4 allows 3-note keys chords on Hard and all five colours on
  keys, and Harmonix keys break those DESIGN rules 5100 times in the corpus. We follow DESIGN so the
  validator passes; proposal: relax §7 for keys (Hard 3-note, Medium any 2-note).
* Deviation: section dynamics are mostly width (5 vs 4 lanes) plus a mild density factor (chorus
  x1.08 vs verse x0.95), because Harmonix guitar density by section type is flat.
* The reducer is a fitted model (`five_reduce_model.py`, 1.3 MB generated Python, refit with
  `five_train`) with rule guard rails, rather than hand-written rules alone; the rule-only fallback
  is kept for when the model file is absent.
* Expert flags: `s` only after chords; Medium/Easy guitar/bass get `s` on every gem (CORPUS
  recommendation), which the writer emits as per-gem force-strum notes.
