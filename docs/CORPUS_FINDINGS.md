# Corpus findings: what professionally authored RB3 charts look like

Generated 2026-12-29 15:13 by `rb3f corpus-profile` from `corpus/mid/*.mid` + `corpus/library.json` (184 charts: 115 Harmonix-authored, 67 other human customs, 2 STRUM auto-charts). Machine-readable numbers (every metric, every subset, per difficulty) are in `corpus/profile.json`; `recommendations` in that file holds the parameter block below. Unless stated otherwise numbers are for the **Harmonix subset** and are percentiles across songs (p25 / p50 / p75). No lyric text is used or shown.

Definitions: **NPS** = gems per second (a chord is one gem) between the first and last Expert gem of the part; **peak** = densest 4-second window; **run** = consecutive identical gems (same lane set, a rest > 2 beats breaks it); **kept** = share of Expert gems whose tick also carries a gem on the lower difficulty; metric positions from the tempo map (downbeat, other beats, 8th off-beats, 16ths, triplets, 32nds).

## 1. Parameters for the automatic charter and reducer (quotable)

| part | diff | NPS p25/p50/p75 | peak NPS p90 | chord ratio p25/p50/p75 | sustain share p50 | identical run p90 / p99 | longest run per song p50 / p90 | min gap ms p10 / p50 | gems vs X (p50) |
|---|---|---|---|---|---|---|---|---|---|
| guitar | Expert | 2.54 / 3.10 / 3.71 | 8.50 | 0.24 / 0.41 / 0.56 | 0.11 | 7 / 16 | 10 / 25 | 53 / 82 | 1 |
| guitar | Hard | 1.91 / 2.23 / 2.90 | 5.00 | 0.27 / 0.46 / 0.66 | 0.10 | 7 / 14 | 8 / 31 | 110 / 178 | 0.75 |
| guitar | Medium | 1.21 / 1.46 / 1.79 | 3.00 | 0.29 / 0.50 / 0.71 | 0.06 | 4 / 15 | 7 / 24 | 211 / 331 | 0.48 |
| guitar | Easy | 0.74 / 0.91 / 1.07 | 2.00 | 0.00 / 0.00 / 0.00 | 0.05 | 4 / 10 | 5 / 15 | 340 / 538 | 0.29 |
| bass | Expert | 2.10 / 2.86 / 3.59 | 6.15 | 0.00 / 0.00 / 0.00 | 0.16 | 8 / 16 | 10 / 31 | 65 / 120 | 1 |
| bass | Hard | 1.77 / 2.29 / 2.87 | 4.75 | 0.00 / 0.00 / 0.00 | 0.08 | 7 / 14 | 8 / 27 | 134 / 218 | 0.85 |
| bass | Medium | 1.24 / 1.51 / 1.89 | 3.00 | 0.00 / 0.00 / 0.00 | 0.04 | 5 / 12 | 6 / 16 | 221 / 361 | 0.55 |
| bass | Easy | 0.78 / 0.95 / 1.10 | 2.00 | 0.00 / 0.00 / 0.00 | 0.04 | 4 / 8 | 4 / 11 | 356 / 574 | 0.33 |
| keys | Expert | 0.89 / 1.67 / 2.35 | 6.00 | 0.22 / 0.56 / 0.77 | 0.17 | 7 / 14 | 4 / 16 | 65 / 162 | 1 |
| keys | Hard | 0.77 / 1.34 / 1.81 | 4.25 | 0.22 / 0.59 / 0.84 | 0.16 | 6 / 13 | 6 / 16 | 134 / 229 | 0.81 |
| keys | Medium | 0.66 / 0.97 / 1.23 | 2.50 | 0.15 / 0.57 / 0.85 | 0.13 | 4 / 9 | 4 / 11 | 244 / 389 | 0.61 |
| keys | Easy | 0.53 / 0.74 / 0.96 | 2.00 | 0.00 / 0.00 / 0.00 | 0.15 | 4 / 8 | 3 / 8 | 388 / 529 | 0.48 |
| drums | Expert | 3.56 / 4.31 / 4.88 | 7.90 | - | - | 3 / 7 | 7 / 31 | 64 / 88 | 1 |
| drums | Hard | 3.23 / 3.70 / 4.06 | 6.15 | - | - | 4 / 9 | 7 / 27 | 96 / 144 | 0.89 |
| drums | Medium | 2.42 / 2.76 / 3.15 | 4.50 | - | - | 3 / 11 | 7 / 18 | 176 / 252 | 0.65 |
| drums | Easy | 2.04 / 2.29 / 2.61 | 4.00 | - | - | 3 / 14 | 7 / 37 | 207 / 270 | 0.53 |

Concrete rules derived from these numbers:

- **Density targets.** Expert guitar NPS p50 3.10 (p25-p75 2.54-3.71), bass 2.86, drums 4.31, keys 1.67. Hard keeps about 75% of the Expert guitar gems, Medium 48%, Easy 29% (bass 85% / 55% / 33%; drums 89% / 65% / 53%).
- **Monotony threshold.** Among runs of >= 2 identical gems, Expert guitar p90 = 7, p99 = 16; bass p90 = 8, p99 = 16. Warn above the p90, flag above the p99. Even so, the longest run in a typical Harmonix song is 10 (guitar) / 10 (bass): long repeated notes are allowed once or twice per song (pedal-tone 8ths), not as the default texture.
- **Lane movement.** On Expert guitar, consecutive single notes repeat the same lane 28% of the time (bass 49%, keys 16%). Shape entropy p50 = 3.13 bits (bass 2.23).
- **Chords.** Expert guitar chord share p50 41%; Hard 46%, Medium 50% (Medium keeps chords but moves them to legal 2-note shapes), Easy none. Bass is single notes (0% chords at p75).
- **Sustains.** Expert guitar sustain share p50 11%, length p50 0.75 beats (p25 0.75, p75 1.25). Lower difficulties keep 73% (H) / 40% (M) / 31% (E) of the sustains on gems they keep, at 97% / 93% of the Expert length (M / E).
- **Forcing markers.** Forced HOPOs are an Expert/Hard tool: Expert guitar p50 8.4% of gems (p90 33.0%), Hard p50 0.7%, Medium/Easy ~0. Harmonix instead lays long force-strum (HOPO-off) spans over most of the chart: they cover 92% of Expert guitar gems (p50) and 100% / 100% on Medium / Easy, so auto-HOPOs only appear where the charter leaves a gap in the strum span. Our writer emits flags per gem; the chart stage should set `s` on every Medium/Easy gem and on Expert/Hard gems outside intended HOPO passages.
- **Motifs.** Exact bar repetition is lower than expected: an Expert guitar bar equals the previous bar in 2% of cases, the bar two earlier in 13%, four earlier in 22%, but 73% of bars recur somewhere in the song (drums: prev 16%, anywhere 78%). So: stamp motifs at the section level (verse 2 = verse 1), but vary bar-to-bar inside a section; 2- and 4-bar riffs are the norm.
- **Overdrive** phrases per 40 beats of the part's span (p50): guitar 0.92, bass 0.92, drums 0.96, keys 0.85; length p50 4.00 beats (p25-p75 3.95-4.25). Vocals: 0.23 OD phrases per vocal phrase (about 1 in 4.3).
- **Drum fills** every 4 bars (p25-p75 3-4), length p50 4 beats (p10 2), 6.9 per minute; 100% end within a 16th of a bar line.
- **Lead-in / ending.** First gem p50 4.30 s (p10 3.48 s), in bar 3; `[music_end]` -> `[end]` p50 4.03 s = 8.0 beats.

## 2. Five-lane parts (guitar, bass, keys)

### guitar (115 Harmonix songs)

| diff | NPS | chord share | sustain share | sustain beats | same-lane repeat | shape entropy | forced HOPO / strum | runs>=2 p50/p90/p99 | bar = prev / = 2 earlier / recurs | highest lane (0=G) |
|---|---|---|---|---|---|---|---|---|---|---|
| Expert | 2.54 / 3.10 / 3.71 | 0.24 / 0.41 / 0.56 | 0.11 | 0.75 / 0.75 / 1.25 | 28% | 3.13 | 8.4% / 91.6% | 2 / 7 / 16 | 2% / 13% / 73% | 4 |
| Hard | 1.91 / 2.23 / 2.90 | 0.27 / 0.46 / 0.66 | 0.10 | 0.75 / 1.00 / 1.75 | 27% | 3.06 | 0.7% / 99.3% | 2 / 7 / 14 | 3% / 15% / 81% | 4 |
| Medium | 1.21 / 1.46 / 1.79 | 0.29 / 0.50 / 0.71 | 0.06 | 1.00 / 1.50 / 3.00 | 30% | 2.73 | 0.0% / 100.0% | 2 / 4 / 15 | 5% / 17% / 85% | 4 |
| Easy | 0.74 / 0.91 / 1.07 | 0.00 / 0.00 / 0.00 | 0.05 | 1.33 / 2.50 / 3.06 | 35% | 1.64 | 0.0% / 100.0% | 2 / 4 / 10 | 9% / 30% / 91% | 4 |

Lane usage (share of lane hits) and most common chord shapes (share of chords):

| diff | G | R | Y | B | O | top chord shapes |
|---|---|---|---|---|---|---|
| Expert | 17% | 24% | 24% | 23% | 12% | RB 17%, YB 12%, GY 11%, YO 10%, RY 9%, BO 8% |
| Hard | 17% | 22% | 25% | 24% | 12% | RB 18%, GY 15%, YB 14%, YO 11%, RY 11%, GB 9% |
| Medium | 18% | 29% | 32% | 20% | 1% | RY 26%, GY 21%, RB 21%, YB 18%, GR 15%, BO 0% |
| Easy | 30% | 35% | 33% | 1% | 1% | RY 56%, GR 39%, GY 5% |

Expert single-note lane transitions P(next | previous):

| from \ to | G | R | Y | B | O |
|---|---|---|---|---|---|
| G | 41% | 30% | 14% | 8% | 7% |
| R | 18% | 30% | 33% | 12% | 7% |
| Y | 12% | 32% | 21% | 26% | 9% |
| B | 7% | 17% | 33% | 26% | 17% |
| O | 9% | 10% | 21% | 39% | 21% |

Expert step sizes between consecutive single notes: -4: 1%, -3: 3%, -2: 9%, -1: 24%, +0: 28%, +1: 24%, +2: 8%, +3: 3%, +4: 1%

Expert inter-onset intervals (share): 1/8 48%, 1/16 29%, 1/4 9%, 1/8T 3%, dotted 1/4 2%, dotted 1/8 2%, >1/2 2%, 1/32 2%, 1/2 1%, 1/16T 1%, 1/4T 1%

Expert NPS by practice-section type (sections where the part plays): bridge 1.98 / 3.08 / 4.25; chorus 2.02 / 3.20 / 4.07; interlude 1.68 / 5.27 / 5.44; intro 2.01 / 2.99 / 4.03; other 2.75 / 3.44 / 4.23; outro 1.45 / 2.66 / 3.61; postchorus 1.82 / 2.03 / 4.03; prechorus 2.01 / 2.89 / 4.12; riff 3.01 / 4.05 / 4.37; solo 2.85 / 3.36 / 4.33; verse 2.30 / 3.44 / 4.17

### bass (115 Harmonix songs)

| diff | NPS | chord share | sustain share | sustain beats | same-lane repeat | shape entropy | forced HOPO / strum | runs>=2 p50/p90/p99 | bar = prev / = 2 earlier / recurs | highest lane (0=G) |
|---|---|---|---|---|---|---|---|---|---|---|
| Expert | 2.10 / 2.86 / 3.59 | 0.00 / 0.00 / 0.00 | 0.16 | 0.75 / 0.75 / 1.25 | 49% | 2.23 | 5.3% / 94.7% | 3 / 8 / 16 | 1% / 13% / 86% | 4 |
| Hard | 1.77 / 2.29 / 2.87 | 0.00 / 0.00 / 0.00 | 0.08 | 0.75 / 1.00 / 1.50 | 49% | 2.19 | 0.0% / 100.0% | 3 / 7 / 14 | 2% / 15% / 90% | 4 |
| Medium | 1.24 / 1.51 / 1.89 | 0.00 / 0.00 / 0.00 | 0.04 | 1.00 / 1.50 / 2.00 | 44% | 1.96 | 0.0% / 100.0% | 2 / 5 / 12 | 3% / 22% / 93% | 4 |
| Easy | 0.78 / 0.95 / 1.10 | 0.00 / 0.00 / 0.00 | 0.04 | 1.00 / 1.50 / 3.00 | 36% | 1.65 | 0.0% / 100.0% | 2 / 4 / 8 | 8% / 30% / 96% | 4 |

Lane usage (share of lane hits) and most common chord shapes (share of chords):

| diff | G | R | Y | B | O | top chord shapes |
|---|---|---|---|---|---|---|
| Expert | 17% | 23% | 24% | 22% | 14% | BO 33%, YB 17%, RB 14%, YO 11%, GR 9%, RO 5% |
| Hard | 16% | 23% | 24% | 22% | 14% | BO 33%, YB 19%, RB 15%, YO 11%, GR 9%, GB 5% |
| Medium | 21% | 30% | 28% | 20% | 1% | YB 40%, RY 27%, GY 15%, GR 13%, RB 5%, BO 0% |
| Easy | 31% | 35% | 31% | 1% | 1% | - |

Expert single-note lane transitions P(next | previous):

| from \ to | G | R | Y | B | O |
|---|---|---|---|---|---|
| G | 50% | 23% | 14% | 9% | 4% |
| R | 12% | 52% | 21% | 9% | 6% |
| Y | 12% | 15% | 46% | 20% | 7% |
| B | 9% | 12% | 18% | 47% | 14% |
| O | 8% | 10% | 14% | 18% | 49% |

Expert step sizes between consecutive single notes: -4: 1%, -3: 3%, -2: 7%, -1: 13%, +0: 49%, +1: 17%, +2: 6%, +3: 3%, +4: 1%

Expert inter-onset intervals (share): 1/8 56%, 1/16 17%, 1/4 12%, dotted 1/4 4%, dotted 1/8 3%, 1/2 3%, 1/8T 2%, >1/2 2%, 1/4T 1%, 1/16T 1%, 1/32 0%

Expert NPS by practice-section type (sections where the part plays): bridge 1.58 / 2.52 / 3.85; chorus 2.09 / 3.01 / 3.96; interlude 3.22 / 3.73 / 3.98; intro 0.98 / 2.01 / 3.02; other 1.98 / 2.86 / 3.77; outro 1.05 / 2.17 / 3.44; postchorus 0.74 / 1.78 / 1.93; prechorus 2.04 / 2.87 / 3.72; riff 2.66 / 3.62 / 4.37; solo 2.72 / 3.41 / 4.13; verse 1.93 / 2.85 / 3.66

### keys (58 Harmonix songs)

| diff | NPS | chord share | sustain share | sustain beats | same-lane repeat | shape entropy | forced HOPO / strum | runs>=2 p50/p90/p99 | bar = prev / = 2 earlier / recurs | highest lane (0=G) |
|---|---|---|---|---|---|---|---|---|---|---|
| Expert | 0.89 / 1.67 / 2.35 | 0.22 / 0.56 / 0.77 | 0.17 | 1.00 / 1.75 / 3.50 | 16% | 2.94 | 1.2% / 98.8% | 2 / 7 / 14 | 0% / 8% / 85% | 4 |
| Hard | 0.77 / 1.34 / 1.81 | 0.22 / 0.59 / 0.84 | 0.16 | 1.00 / 1.77 / 3.50 | 21% | 2.95 | 0.0% / 100.0% | 2 / 6 / 13 | 0% / 8% / 87% | 4 |
| Medium | 0.66 / 0.97 / 1.23 | 0.15 / 0.57 / 0.85 | 0.13 | 1.50 / 2.50 / 3.50 | 26% | 2.87 | 0.0% / 0.0% | 2 / 4 / 9 | 1% / 13% / 89% | 4 |
| Easy | 0.53 / 0.74 / 0.96 | 0.00 / 0.00 / 0.00 | 0.15 | 1.50 / 2.50 / 3.50 | 30% | 2.17 | 0.0% / 0.0% | 2 / 4 / 8 | 2% / 15% / 93% | 4 |

Lane usage (share of lane hits) and most common chord shapes (share of chords):

| diff | G | R | Y | B | O | top chord shapes |
|---|---|---|---|---|---|---|
| Expert | 20% | 22% | 22% | 20% | 16% | RB 11%, GY 9%, YO 7%, GRB 7%, GYB 6%, RBO 6% |
| Hard | 19% | 22% | 22% | 21% | 16% | RB 13%, GY 13%, YO 9%, RY 8%, GB 8%, GR 7% |
| Medium | 17% | 21% | 23% | 21% | 18% | RB 16%, GY 13%, YO 13%, RY 11%, GB 10%, RO 9% |
| Easy | 15% | 19% | 26% | 23% | 17% | RB 70%, YB 20%, RY 10% |

Expert single-note lane transitions P(next | previous):

| from \ to | G | R | Y | B | O |
|---|---|---|---|---|---|
| G | 18% | 23% | 17% | 18% | 24% |
| R | 26% | 13% | 31% | 15% | 15% |
| Y | 24% | 30% | 12% | 23% | 11% |
| B | 13% | 20% | 34% | 14% | 18% |
| O | 10% | 7% | 26% | 32% | 26% |

Expert step sizes between consecutive single notes: -4: 2%, -3: 4%, -2: 14%, -1: 25%, +0: 16%, +1: 19%, +2: 9%, +3: 6%, +4: 5%

Expert inter-onset intervals (share): 1/8 47%, 1/4 17%, 1/16 12%, >1/2 6%, 1/2 5%, dotted 1/4 5%, dotted 1/8 4%, 1/8T 2%, 1/4T 1%, 1/32 1%, 1/16T 0%

Expert NPS by practice-section type (sections where the part plays): bridge 0.29 / 0.68 / 1.02; chorus 0.86 / 1.75 / 3.05; interlude 2.52 / 3.43 / 3.54; intro 0.88 / 2.27 / 3.05; other 0.57 / 1.30 / 2.24; outro 0.43 / 1.37 / 2.44; postchorus 0.38 / 1.41 / 4.42; prechorus 0.90 / 1.86 / 3.07; riff 0.26 / 2.05 / 4.37; solo 1.18 / 2.00 / 2.69; verse 0.64 / 1.47 / 3.17

## 3. Reductions (what Hard / Medium / Easy keep of Expert)

| part | diff | downbeat | beat | 8th | 16th | triplet | 32nd | gems vs X |
|---|---|---|---|---|---|---|---|---|
| guitar | Hard | 96% | 91% | 75% | 34% | 52% | 6% | 0.75 |
| guitar | Medium | 92% | 76% | 26% | 15% | 17% | 3% | 0.48 |
| guitar | Easy | 90% | 36% | 18% | 5% | 10% | 2% | 0.29 |

| part | diff | downbeat | beat | 8th | 16th | triplet | 32nd | gems vs X |
|---|---|---|---|---|---|---|---|---|
| bass | Hard | 100% | 96% | 77% | 40% | 57% | 0% | 0.85 |
| bass | Medium | 98% | 90% | 24% | 21% | 10% | 0% | 0.55 |
| bass | Easy | 98% | 42% | 14% | 10% | 8% | 0% | 0.33 |

| part | diff | downbeat | beat | 8th | 16th | triplet | 32nd | gems vs X |
|---|---|---|---|---|---|---|---|---|
| keys | Hard | 97% | 89% | 75% | 35% | 56% | 14% | 0.81 |
| keys | Medium | 96% | 70% | 37% | 23% | 32% | 8% | 0.61 |
| keys | Easy | 94% | 47% | 28% | 12% | 26% | 4% | 0.48 |

| part | diff | downbeat | beat | 8th | 16th | triplet | 32nd | gems vs X |
|---|---|---|---|---|---|---|---|---|
| drums | Hard | 100% | 99% | 92% | 43% | 43% | 4% | 0.89 |
| drums | Medium | 98% | 96% | 62% | 2% | 3% | 0% | 0.65 |
| drums | Easy | 94% | 88% | 41% | 1% | 2% | 0% | 0.53 |

Read: Hard keeps nearly every downbeat/beat gem, about three quarters of 8th off-beats and a third of 16ths; Medium keeps downbeats and most beats and only a quarter of 8ths; Easy keeps downbeats and about a third/half of other beats. Drums keep almost all 8ths on Hard and ~60% on Medium (the hat pattern), but drop 16ths early.

**guitar: lane remapping of single notes (Expert lane -> lower-difficulty lane, row share)**

| diff | X lane | G | R | Y | B | O |
|---|---|---|---|---|---|---|
| Hard | G | 94% | 6% | 0% | 0% | 0% |
| Hard | R | 2% | 90% | 7% | 1% | 0% |
| Hard | Y | 1% | 3% | 89% | 7% | 0% |
| Hard | B | 0% | 2% | 7% | 86% | 6% |
| Hard | O | 0% | 0% | 1% | 11% | 88% |
| Medium | G | 89% | 8% | 3% | 0% | 0% |
| Medium | R | 16% | 69% | 13% | 1% | 0% |
| Medium | Y | 3% | 34% | 58% | 5% | 1% |
| Medium | B | 1% | 8% | 56% | 35% | 1% |
| Medium | O | 0% | 2% | 8% | 85% | 5% |
| Easy | G | 84% | 13% | 2% | 1% | 0% |
| Easy | R | 33% | 53% | 14% | 1% | 0% |
| Easy | Y | 18% | 46% | 34% | 1% | 1% |
| Easy | B | 6% | 32% | 56% | 3% | 2% |
| Easy | O | 2% | 11% | 78% | 2% | 6% |

| diff | Expert chords become | most common X shape -> result | sustains kept | sustain length ratio p50 |
|---|---|---|---|---|
| Hard | same chord 78%, other chord 20%, single note 2% | RB: RB 88%, GY 7%, YB 2%; YB: YB 94%, Y 2%, YO 2%; GY: GY 96%, RY 3%, RB 0%; YO: YO 95%, BO 2%, Y 1%; RY: RY 96%, R 3%, Y 1%; BO: BO 93%, YB 4%, O 1% | 73% | 1.00 |
| Medium | other chord 67%, same chord 24%, single note 9% | RB: RY 48%, RB 26%, GY 16%; YB: RY 39%, RB 31%, YB 21%; GY: GY 58%, GR 28%, R 7%; YO: YB 48%, RB 37%, B 8%; RY: RY 51%, GY 19%, GR 15%; BO: YB 76%, B 16%, RB 4% | 40% | 0.97 |
| Easy | single note 99%, other chord 1%, same chord 0% | RB: R 68%, Y 16%, G 15%; YB: Y 47%, R 44%, G 9%; GY: G 76%, R 21%, Y 3%; YO: Y 79%, R 17%, G 3%; RY: R 56%, G 36%, Y 8%; BO: Y 87%, R 7%, O 2% | 31% | 0.93 |

**bass: lane remapping of single notes (Expert lane -> lower-difficulty lane, row share)**

| diff | X lane | G | R | Y | B | O |
|---|---|---|---|---|---|---|
| Hard | G | 98% | 2% | 0% | 0% | 0% |
| Hard | R | 2% | 95% | 3% | 0% | 0% |
| Hard | Y | 0% | 1% | 96% | 2% | 0% |
| Hard | B | 0% | 0% | 4% | 94% | 2% |
| Hard | O | 0% | 0% | 0% | 6% | 93% |
| Medium | G | 93% | 4% | 2% | 0% | 0% |
| Medium | R | 17% | 79% | 3% | 0% | 0% |
| Medium | Y | 3% | 38% | 57% | 1% | 0% |
| Medium | B | 1% | 7% | 58% | 34% | 0% |
| Medium | O | 0% | 1% | 6% | 88% | 5% |
| Easy | G | 91% | 6% | 3% | 0% | 0% |
| Easy | R | 39% | 54% | 6% | 1% | 0% |
| Easy | Y | 17% | 52% | 28% | 2% | 0% |
| Easy | B | 7% | 41% | 49% | 2% | 1% |
| Easy | O | 2% | 6% | 87% | 1% | 4% |

| diff | Expert chords become | most common X shape -> result | sustains kept | sustain length ratio p50 |
|---|---|---|---|---|
| Hard | same chord 86%, single note 7%, other chord 7% | BO: BO 100%, YB 0%; YB: YB 95%, YO 5%, B 1%; RB: RB 90%, B 8%, RY 1%; YO: YO 82%, YB 14%, O 2%; GR: GR 97%, R 3%; RO: O 51%, RB 30%, Y 11% | 74% | 1.00 |
| Medium | other chord 61%, single note 27%, same chord 12% | BO: YB 89%, O 4%, RB 2%; YB: RY 77%, Y 9%, R 8%; RB: GY 50%, R 24%, Y 11%; YO: Y 41%, B 33%, RB 19%; GR: GR 88%, GY 8%, R 3%; RO: RY 41%, B 36%, R 15% | 33% | 0.97 |
| Easy | single note 100% | BO: Y 93%, O 7%; YB: R 86%, Y 11%, G 3%; RB: G 77%, R 23%; GR: G 94%, R 4%, O 2%; YO: R 57%, Y 43%; RO: R 73%, Y 23%, O 3% | 24% | 0.86 |

**keys: lane remapping of single notes (Expert lane -> lower-difficulty lane, row share)**

| diff | X lane | G | R | Y | B | O |
|---|---|---|---|---|---|---|
| Hard | G | 93% | 1% | 6% | 0% | 0% |
| Hard | R | 2% | 96% | 2% | 0% | 0% |
| Hard | Y | 1% | 2% | 94% | 3% | 0% |
| Hard | B | 0% | 2% | 3% | 93% | 2% |
| Hard | O | 0% | 0% | 0% | 2% | 97% |
| Medium | G | 90% | 3% | 7% | 0% | 0% |
| Medium | R | 2% | 94% | 3% | 0% | 0% |
| Medium | Y | 2% | 4% | 88% | 5% | 1% |
| Medium | B | 1% | 4% | 9% | 83% | 3% |
| Medium | O | 0% | 0% | 2% | 3% | 95% |
| Easy | G | 78% | 6% | 16% | 1% | 0% |
| Easy | R | 5% | 78% | 6% | 10% | 1% |
| Easy | Y | 3% | 3% | 88% | 5% | 0% |
| Easy | B | 0% | 10% | 12% | 74% | 4% |
| Easy | O | 0% | 3% | 14% | 6% | 77% |

| diff | Expert chords become | most common X shape -> result | sustains kept | sustain length ratio p50 |
|---|---|---|---|---|
| Hard | same chord 68%, other chord 23%, single note 9% | RB: RB 85%, R 8%, Y 2%; GY: GY 88%, Y 4%, G 3%; YO: YO 82%, Y 10%, O 5%; GRB: GRB 47%, GB 32%, GR 12%; GRY: GY 40%, GR 31%, GRY 23%; RY: RY 85%, Y 7%, R 5% | 91% | 1.00 |
| Medium | same chord 43%, other chord 40%, single note 17% | RB: RB 70%, Y 11%, B 7%; GY: GY 80%, G 6%, R 6%; YO: YO 75%, Y 16%, O 6%; GYB: RB 31%, RY 30%, YB 18%; GRB: GB 67%, RB 18%, GR 9%; RBO: BO 32%, YO 19%, RB 18% | 64% | 0.86 |
| Easy | single note 100%, same chord 0%, other chord 0% | RB: B 33%, Y 33%, R 26%; GY: G 54%, Y 23%, R 20%; GYB: Y 42%, R 33%, B 21%; GRB: B 31%, Y 24%, G 23%; GRY: Y 38%, G 34%, R 27%; YO: O 52%, B 22%, Y 16% | 63% | 0.86 |

## 4. Drums

| diff | gems/s | kicks/s | gems with kick | tom share of Y/B/G | songs with toms | K | R | Y | y | B | b | G | g |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Expert | 3.56 / 4.31 / 4.88 | 1.39 / 1.83 / 2.31 | 43% | 9% | 102/115 | 28% | 22% | 29% | 2% | 11% | 3% | 4% | 2% |
| Hard | 3.23 / 3.70 / 4.06 | 1.01 / 1.21 / 1.47 | 35% | 7% | 101/115 | 23% | 21% | 33% | 2% | 11% | 4% | 5% | 1% |
| Medium | 2.42 / 2.76 / 3.15 | 0.55 / 0.69 / 0.85 | 25% | 6% | 100/115 | 17% | 23% | 36% | 2% | 12% | 4% | 6% | 1% |
| Easy | 2.04 / 2.29 / 2.61 | 0.15 / 0.26 / 0.35 | 11% | 6% | 98/115 | 9% | 33% | 28% | 2% | 15% | 4% | 8% | 1% |

Simultaneous-hit patterns (share of gems) and number of limbs per gem:

| diff | top gem patterns | limbs |
|---|---|---|
| Expert | Y 18%, KY 16%, R 12%, RY 9%, K 7%, KB 7%, B 5%, RB 4%, KG 3%, KR 3% | 2 48%, 1 48%, 3 5% |
| Hard | Y 22%, KY 15%, RY 13%, R 9%, B 6%, K 6%, KB 5%, RB 5%, KG 4%, b 3% | 1 50%, 2 49%, 3 1% |
| Medium | Y 24%, RY 17%, KY 13%, B 8%, R 8%, RB 6%, KG 5%, KB 4%, b 3%, K 3% | 2 50%, 1 50%, 3 0% |
| Easy | Y 22%, R 20%, B 12%, K 11%, RY 11%, G 7%, RB 6%, b 4%, RG 2%, y 2% | 1 79%, 2 21% |

Share of Expert hits (per lane) that survive on the lower difficulty, and share of gems pairing kick with a pad:

| diff | K | R | Y | y | B | b | G | g | kick+pad gems |
|---|---|---|---|---|---|---|---|---|---|
| Hard | 67% | 77% | 88% | 73% | 81% | 79% | 89% | 62% | 28% |
| Medium | 38% | 66% | 71% | 35% | 68% | 56% | 86% | 35% | 23% |
| Easy | 14% | 63% | 36% | 24% | 58% | 43% | 78% | 16% | 0% |

Fills: 6.9 per minute (p25-p75 5.7-8.2), length p50 4.0 beats (p10 2.0, p90 4.0), spacing p50 4 bars; fill end offset from the nearest bar line p5/p50/p95 = -0.00 / 0.00 / 0.00 beats. Songs where an overdrive phrase overlaps a fill: 15. Mix: drums4 26%, drums2 23%, drums0 23%, drums3 16%, drums1 10%, drums2d 2%; disco-flip/mix changes mid-song in 6 songs; 2x kick (note 95) in 0; roll lanes in 8.

Most common one-bar Expert grooves (4/4 bars outside fills, 8450 bars; tab format of DESIGN §4; share of bars, number of songs):

```
| KY Y | RY KY | KY Y | RY Y |                        2.1%   11 songs
| KY Y | RY Y | KY Y | RY Y |                         2.1%    8 songs
| KY Y | RY Y | KY KY | RY Y |                        1.7%   15 songs
| KY Y | KRY Y | KY Y | KRY Y |                       1.2%    9 songs
| K | K | K | K |                                     1.0%    8 songs
| KY Y | RY KY | KY Y | RY KY |                       1.0%    7 songs
| KY KY | RY Y | KY KY | RY Y |                       1.0%   10 songs
| KY | KRY | KY | KRb |                               0.8%    1 songs
| KG Y | RY KY | KY Y | RY KY |                       0.6%    4 songs
| Kbg | . Ky | Kbg | Ry |                             0.6%    1 songs
| KG Y | RY Y | KY KY | RY Y |                        0.6%    9 songs
| KY Y | RY KB | Y Y | RY KY |                        0.6%    1 songs
| KY | Y | RY | Y |                                   0.6%    1 songs
| KY | RY | KY | RY |                                 0.5%    5 songs
| K Y | KR . Y Y | KY Y | KR Y |                      0.5%    1 songs
| KR R R R | KY . R R | K R R R | KY R R R |          0.5%    1 songs
| KY Y | KRY Y | KY KY | RY B |                       0.5%    1 songs
| KR . R R | KR . R R | KR . R R | KR . R R |         0.5%    1 songs
| RY KY | KY RY | KY KY | RY KY |                     0.5%    1 songs
| KY Y | Y Y | RY Y | Y KY |                          0.5%    1 songs
```

Drum NPS by section type (Expert): bridge 3.54 / 4.40 / 4.88; chorus 3.46 / 4.26 / 5.04; interlude 5.46 / 5.52 / 5.74; intro 2.15 / 3.32 / 4.63; other 2.85 / 4.00 / 4.92; outro 1.96 / 3.34 / 4.21; postchorus 2.72 / 3.56 / 5.00; prechorus 3.25 / 4.03 / 4.50; riff 3.99 / 4.79 / 5.58; solo 3.67 / 4.42 / 4.94; verse 3.51 / 4.37 / 5.08

## 5. Overdrive, solos, unisons

| part | OD per 40 beats | OD per minute | OD length (beats) | songs with OD in last 8 bars | songs with solos | solo length (beats) |
|---|---|---|---|---|---|---|
| guitar | 0.83 / 0.92 / 1.00 | 2.22 / 2.63 / 3.14 | 3.95 / 4.00 / 4.25 | 1 | 53/115 | 33 / 40 / 61 |
| bass | 0.85 / 0.92 / 0.99 | 2.19 / 2.69 / 3.15 | 4.00 / 4.00 / 4.25 | 0 | 2/115 | 18 / 20 / 22 |
| drums | 0.88 / 0.96 / 1.01 | 2.36 / 2.82 / 3.26 | 3.75 / 4.00 / 4.00 | - | 1/115 | - |
| keys | 0.66 / 0.85 / 0.97 | 1.97 / 2.40 / 2.70 | 4.00 / 4.00 / 5.00 | 1 | 2/58 | 26 / 29 / 41 |

Share of guitar OD phrases that are full guitar+bass+drums unisons (p50 per song): 40%.

## 6. Vocals and harmonies

| metric | p10 | p50 | p90 |
|---|---|---|---|
| phrase_beats | 4.38 | 7.81 | 13.50 |
| phrase_sec | 2.43 | 3.98 | 6.45 |
| notes_per_phrase | 6.00 | 11.00 | 17.00 |
| phrase_gap_sec | 0.00 | 0.17 | 4.08 |
| note_beats | 0.12 | 0.31 | 0.79 |
| nps | 1.37 | 2.13 | 2.97 |
| pitch_range | 14.00 | 19.00 | 26.00 |
| pitch_min | 46.00 | 52.00 | 56.00 |
| pitch_max | 65.40 | 70.00 | 76.00 |
| talky_share | 0.00 | 0.00 | 0.06 |
| slide_share | 0.06 | 0.17 | 0.27 |
| od_per_phrase | 0.19 | 0.23 | 0.36 |
| n_phrases | 24.00 | 36.00 | 50.00 |

Harmonies: HARM2 in 78 of 115 songs, covering p50 38% (p10 17%, p90 65%) of lead notes; median HARM2 offset from the lead's median pitch 3.0 semitones. HARM3 in 61 songs, coverage p50 24%. Gaps between phrases longer than 600 ms (OD deploy window): 37%. Vocal percussion in 26 songs.

## 7. Structure, tempo map, practice sections

| metric | p10 | p50 | p90 |
|---|---|---|---|
| first_gem_sec | 3.48 | 4.30 | 5.85 |
| first_gem_bar | 2.00 | 3.00 | 4.00 |
| music_start_sec | 4.51 | 5.95 | 8.73 |
| music_start_to_first_gem_sec | -3.78 | -1.26 | -0.61 |
| last_gem_to_music_end_sec | -5.85 | -0.20 | 0.64 |
| music_end_to_end_sec | 2.34 | 4.03 | 8.09 |
| music_end_to_end_beats | 4.20 | 8.00 | 15.30 |
| n_tempo | 15.20 | 86.00 | 144.80 |
| tempo_per_min | 3.74 | 24.17 | 38.45 |
| tempo_delta_median | 0.02 | 0.83 | 2.00 |
| bpm_median | 86.88 | 116.54 | 153.07 |
| n_sections | 9.00 | 13.00 | 17.00 |
| song_minutes | 3.04 | 3.62 | 4.91 |

First gem exactly on a bar line in 71% of songs. Constant-tempo songs: 7 of 115; Harmonix maps follow the band (p50 86 tempo events, 24.2 per minute). Time-signature changes in 14 songs; meters used: 4/4 82%, 2/4 5%, 6/4 4%, 3/4 2%, 5/4 2%, 5/8 1%, 7/4 1%, 7/8 1%, 1/4 1%.

Practice-section base names (suffixes like `_1a` removed), share of all sections: `chorus` 31.2%, `verse` 27.0%, `intro` 6.5%, `prechorus` 5.9%, `outro` 4.9%, `gtr_solo` 4.7%, `bridge` 4.5%, `main_riff` 2.4%, `ending` 1.1%, `outro_solo` 0.9%, `alt_chorus` 0.9%, `postchorus` 0.8%, `break` 0.6%, `gtr_riff` 0.5%, `gtr_line` 0.5%, `band_enters` 0.5%, `breakdown_chorus` 0.5%, `gtr_intro` 0.4%, `postverse` 0.4%, `bre` 0.3%

Section length in bars by type (p25 / p50 / p75): bridge 8.0 / 8.0 / 10.0; chorus 8.0 / 8.0 / 10.0; interlude 4.5 / 7.0 / 8.0; intro 4.0 / 8.0 / 8.3; other 8.0 / 8.0 / 8.0; outro 7.8 / 8.0 / 12.0; postchorus 4.0 / 8.0 / 8.0; prechorus 4.0 / 5.0 / 8.0; riff 4.0 / 8.0 / 8.0; solo 8.0 / 8.0 / 8.1; verse 8.0 / 8.0 / 10.0

Share of songs containing each section type: intro 87%, verse 100%, prechorus 30%, chorus 100%, bridge 44%, solo 43%, outro 67%

## 8. Difficulty ranks (songs.dta) vs chart complexity

Rank values in this library are not continuous: every chart uses one of seven values per instrument, i.e. the lower bound of a difficulty tier (1 = no dots/Warmup ... 7 = devils/Impossible). Inferred cutoffs:

| instrument | tier lower bounds (rank) | values seen (count) |
|---|---|---|
| guitar | 1, 139, 176, 221, 267, 333, 409 | 1:17, 139:28, 176:51, 179:1, 221:46, 267:22, 333:3, 409:5, 504:1 |
| bass | 1, 135, 181, 228, 293, 364, 436 | 1:24, 20:1, 135:61, 181:45, 228:30, 231:1, 278:1, 293:10, 364:7, 436:2 |
| drum | 1, 124, 151, 178, 242, 345, 448 | 1:14, 73:1, 124:30, 151:40, 154:1, 178:46, 242:36, 252:1, 345:10, 448:4 |
| keys | 1, 153, 211, 269, 327, 385, 443 | 1:10, 153:18, 164:1, 185:1, 211:26, 269:32, 327:13, 385:6, 443:1 |
| vocals | 1, 132, 175, 218, 279, 353, 427 | 1:6, 39:1, 132:16, 175:38, 218:53, 221:1, 279:45, 353:14, 382:1, 427:8 |
| band | 1, 163, 215, 243, 267, 292, 345 | 1:15, 44:1, 163:38, 165:8, 215:48, 218:1, 243:38, 267:18, 292:13, 333:1, 345:4 |
| real_keys | 1, 153, 211, 269, 327, 385, 443 | 1:7, 153:17, 164:1, 206:1, 211:23, 269:27, 327:17, 385:5, 443:3 |

Cutoffs are read from the Harmonix entries (one value per tier); other customs add a few off-scale values (e.g. guitar 179/504, drums 73/154/252); how the game bins those is not verified. Rank 1 is used as a placeholder for parts that exist but were not rated (Harmonix subset: guitar 11 (NPS p50 3.05), bass 10 (NPS p50 2.03), drums 8 (NPS p50 3.10), keys 5 (NPS p50 0.64), vocals 6 (NPS p50 1.61)), so it is excluded from the fits. Fits use Expert features; `tier` is 1..7.

| part | n | one-variable fit | multi-variable fit | Expert NPS p50 by tier | correlation with tier |
|---|---|---|---|---|---|
| guitar | 104 | tier = 2.126 + 0.49*NPS (R2 0.178, MAE 0.843) | tier = 1.189 + 0.231*nps + 0.308*nps_peak - 0.644*chord_ratio + 0.954*hopo_ratio + 0.184*fast_share (R2 0.466, MAE 0.712) | T2: 2.85, T3: 2.79, T4: 3.34, T5: 3.32, T6: 5.76, T7: 4.42 | nps 0.422, nps_peak 0.635, chord_ratio -0.193, hopo_ratio 0.299, fast_share 0.391 |
| bass | 105 | tier = 1.277 + 0.691*NPS (R2 0.273, MAE 0.888) | tier = 0.525 + 0.417*nps + 0.284*nps_peak + 0.49*chord_ratio + 2.13*hopo_ratio - 0.658*fast_share (R2 0.361, MAE 0.821) | T2: 2.24, T3: 2.91, T4: 3.16, T5: 2.94, T6: 3.77, T7: 4.84 | nps 0.522, nps_peak 0.52, chord_ratio -0.068, hopo_ratio 0.297, fast_share 0.305 |
| drums | 107 | tier = 1.033 + 0.676*NPS (R2 0.329, MAE 0.76) | tier = 0.34 + 0.763*nps + 0.112*nps_peak + 0.838*kick_ps - 0.311*hits_ps + 0.921*tom_share (R2 0.449, MAE 0.693) | T2: 4.01, T3: 3.46, T4: 4.28, T5: 4.81, T6: 5.63, T7: 4.96 | nps 0.574, nps_peak 0.497, kick_ps 0.483, hits_ps 0.513, tom_share 0.1 |
| keys | 53 | tier = 2.233 + 0.799*NPS (R2 0.475, MAE 0.664) | tier = 1.202 + 0.495*nps + 0.268*nps_peak + 0.757*chord_ratio + 0.545*hopo_ratio + 0.172*fast_share (R2 0.622, MAE 0.53) | T2: 0.52, T3: 1.49, T4: 2.10, T5: 2.26, T6: 2.69 | nps 0.689, nps_peak 0.664, chord_ratio 0.057, hopo_ratio 0.391, fast_share 0.332 |
| vocals | 109 | tier = 2.666 + 0.645*NPS (R2 0.096, MAE 0.926) | tier = 1.633 + 0.747*nps + 0.068*pitch_range - 2.66*talky_share - 1.34*note_beats_p50 (R2 0.224, MAE 0.863) | T2: 1.75, T3: 1.82, T4: 2.15, T5: 2.38, T6: 2.44, T7: 2.67 | nps 0.31, pitch_range 0.261, talky_share -0.131, note_beats_p50 -0.211 |

Use: compute the tier from the multi-variable formula, round, clamp to 1-7, and write the tier's lower-bound rank from the cutoff table. The fits are weak for guitar and vocals (rank also reflects technique: HOPO runs, chord changes, range), so treat the predicted tier as +/-1.

## 9. Harmonix vs other human customs vs all

| metric | Harmonix | other customs | all |
|---|---|---|---|
| guitar X NPS p50 | 3.10 | 2.63 | 3.04 |
| guitar X chord share p50 | 0.41 | 0.48 | 0.42 |
| guitar X same-lane repeat | 0.28 | 0.24 | 0.27 |
| guitar X runs>=2 p90 | 7.00 | 7.00 | 7.00 |
| guitar E gems vs X p50 | 0.29 | 0.38 | 0.30 |
| bass X NPS p50 | 2.86 | 2.14 | 2.54 |
| drums X NPS p50 | 4.31 | 3.67 | 4.04 |
| drums X kicks/s p50 | 1.83 | 1.24 | 1.62 |
| drums X tom share p50 | 0.09 | 0.10 | 0.09 |
| keys X NPS p50 | 1.67 | 1.54 | 1.63 |
| vocal phrase beats p50 | 7.81 | 7.00 | 7.50 |
| first gem sec p50 | 4.30 | 4.05 | 4.28 |
| tempo events p50 | 86.00 | 56.00 | 76.00 |

## 10. Style exemplars for ensemble musical-theatre / Polynesian pop

Three human-charted customs of film-musical numbers. The author field is empty, but the shared `dp` shortname prefix and identical section template suggest one charter. They had to map orchestral / choral arrangements onto a rock band; the numbers below show how.

### You're Welcome (Dwayne "The Rock" Johnson)

Parts present: bass, drums, guitar, harm1, harm2, harm3, keys, vocals; ranks guitar 176, bass 181, drum 151, keys 1, vocals 175, band 1; vocal parts 3; BPM ~135.0 (42 tempo events), meter 4/4, 2.66 min of charted music, first gem at 4.05 s.

Sections: intro / verse_1a / verse_1b / bridge_a / verse_2a / verse_2b / chorus_1a / gtr_solo / verse_3a / verse_3b / verse_3c / chorus_2a / outro

| part | diff | NPS | peak | lane use (%) | texture | longest run | bar = prev / recurs |
|---|---|---|---|---|---|---|---|
| guitar | Expert | 1.48 | 4.00 | G16 R28 Y26 B14 O16 | chords 4%, sustains 32%, top YO, RY, RO | 3 | 0% / 65% |
| guitar | Easy | 0.78 | 1.50 | G27 R42 Y31 | chords 0%, sustains 19%, top  | 3 | 0% / 75% |
| guitar | OD/solo/fills | 6 OD | 0 solos | fills - |  |  |  |
| bass | Expert | 3.35 | 6.25 | G29 R34 Y18 B12 O8 | chords 0%, sustains 56%, top  | 8 | 26% / 69% |
| bass | Easy | 1.05 | 1.25 | G52 R26 Y22 | chords 0%, sustains 1%, top  | 23 | 31% / 91% |
| bass | OD/solo/fills | 6 OD | 0 solos | fills - |  |  |  |
| drums | Expert | 4.38 | 6.00 | B21 G12 K337 R96 Y142 b226 g6 y177 | toms 70%, kicks/s 2.11 | 7 | 0% / 35% |
| drums | Easy | 1.13 | 1.25 | B12 G7 R2 Y70 b2 g1 y86 | toms 50%, kicks/s 0.00 | 38 | 52% / 91% |
| drums | OD/solo/fills | 6 OD | 0 solos | fills 8 |  |  |  |
| keys | Expert | 1.36 | 2.50 | G23 R33 Y20 B15 O9 | chords 84%, sustains 7%, top GRB, RYO, GRY | 12 | 22% / 89% |
| keys | Easy | 0.77 | 1.25 | G37 R47 Y16 | chords 0%, sustains 5%, top  | 6 | 22% / 95% |
| keys | OD/solo/fills | 6 OD | 0 solos | fills - |  |  |  |

Most used drum bars: `| Ky . y | b . b | y b Kb | Ky |` x4; `| y b y | b . b | y b y | b . b |` x4; `| Ky . y | b . Kb | Ky b b | Ky |` x4

Vocals: 462 notes in 43 phrases (p50 7.38 beats), 3.01 notes/s, range 26 semitones, talky 37%; HARM2 40 notes (covers 8% of lead notes), HARM3 40 notes (8%); vocal OD phrases 6.

### A Whole New World (Lea Salonga and Brad Kane)

Parts present: bass, drums, harm1, harm2, keys, vocals; ranks bass 1, drum 1, keys 327, vocals 218, band 215, real_keys 327; vocal parts 2; BPM ~125.3 (56 tempo events), meter 4/4, 2.63 min of charted music, first gem at 4.0 s.

Sections: intro / verse_1a / verse_1b / bridge_a / verse_2a / verse_2b / chorus_1a / gtr_solo / verse_3a / verse_3c / verse_3b / chorus_2a / outro

| part | diff | NPS | peak | lane use (%) | texture | longest run | bar = prev / recurs |
|---|---|---|---|---|---|---|---|
| guitar | absent (no gems) |  |  |  |  |  |  |
| bass | Expert | 0.77 | 1.50 | G15 R23 Y18 B31 O13 | chords 0%, sustains 99%, top  | 1 | 10% / 92% |
| bass | Easy | 0.66 | 1.25 | G42 R31 Y28 | chords 0%, sustains 94%, top  | 2 | 29% / 97% |
| bass | OD/solo/fills | 4 OD | 0 solos | fills - |  |  |  |
| drums | Expert | 0.25 | 1.25 | B15 G15 | toms 0%, kicks/s 0.00 | 5 | 0% / 80% |
| drums | Easy | 0.05 | 0.25 | B3 G3 | toms 0%, kicks/s 0.00 | 1 | - / 67% |
| drums | OD/solo/fills | 3 OD | 0 solos | fills 3 |  |  |  |
| keys | Expert | 1.87 | 4.50 | G21 R25 Y28 B17 O9 | chords 40%, sustains 6%, top GY, RB, YO | 2 | 3% / 24% |
| keys | Easy | 0.90 | 1.50 | G29 R40 Y31 | chords 0%, sustains 11%, top  | 3 | 11% / 72% |
| keys | OD/solo/fills | 4 OD | 0 solos | fills - |  |  |  |

Most used drum bars: `| . | . | . | G G G G |` x2; `| . | . | . | B B B B |` x2; `| . | B B B B | B | . |` x1

Vocals: 242 notes in 33 phrases (p50 7.62 beats), 1.79 notes/s, range 20 semitones, talky 0%; HARM2 151 notes (covers 61% of lead notes), HARM3 0 notes (0%); vocal OD phrases 6.

### Let it Go (Idina Menzel)

Parts present: bass, drums, guitar, keys, vocals; ranks guitar 139, bass 1, drum 124, keys 269, vocals 353, band 243, real_keys 327; vocal parts 1; BPM ~137.1 (85 tempo events), meter 4/4, 3.63 min of charted music, first gem at 3.56 s.

Sections: intro / verse_1a / verse_1b / bridge_a / verse_2a / verse_2b / chorus_1a / gtr_solo / verse_3a / verse_3b / verse_3c / chorus_2a / outro

| part | diff | NPS | peak | lane use (%) | texture | longest run | bar = prev / recurs |
|---|---|---|---|---|---|---|---|
| guitar | Expert | 2.62 | 4.75 | G16 R21 Y28 B26 O10 | chords 53%, sustains 27%, top GYB, RYB, RBO | 13 | 2% / 60% |
| guitar | Easy | 0.91 | 1.50 | G40 R34 Y26 | chords 0%, sustains 6%, top  | 6 | 4% / 86% |
| guitar | OD/solo/fills | 5 OD | 0 solos | fills - |  |  |  |
| bass | Expert | 2.05 | 4.75 | G15 R31 Y27 B18 O10 | chords 0%, sustains 14%, top  | 8 | 2% / 25% |
| bass | Easy | 0.63 | 1.50 | G14 R32 Y26 B21 O6 | chords 0%, sustains 16%, top  | 4 | 2% / 60% |
| bass | OD/solo/fills | 6 OD | 0 solos | fills - |  |  |  |
| drums | Expert | 3.62 | 5.50 | B26 G40 K155 R98 Y338 b65 g2 y103 | toms 30%, kicks/s 1.00 | 14 | 11% / 51% |
| drums | Easy | 1.00 | 1.25 | B15 G21 R51 Y38 b29 | toms 28%, kicks/s 0.00 | 15 | 41% / 95% |
| drums | OD/solo/fills | 7 OD | 0 solos | fills 11 |  |  |  |
| keys | Expert | 2.93 | 8.50 | G17 R23 Y27 B20 O12 | chords 50%, sustains 24%, top GRY, RYB, YBO | 12 | 3% / 39% |
| keys | Easy | 1.06 | 1.50 | G31 R42 Y27 | chords 0%, sustains 24%, top  | 6 | 9% / 66% |
| keys | OD/solo/fills | 11 OD | 1 solos | fills - |  |  |  |

Most used drum bars: `| Kyb . . y | y y | yb . . y | y y |` x7; `| Y KY | KY Y | RY Y | Y KY |` x4; `| KY Y | Y Y | RY Y | Y KY |` x3

Vocals: 420 notes in 30 phrases (p50 14.03 beats), 2.11 notes/s, range 22 semitones, talky 0%; HARM2 0 notes (covers 0% of lead notes), HARM3 0 notes (0%); vocal OD phrases 6.

**What the three exemplars have in common (charting a non-rock arrangement):**

- You're Welcome (closest to the target): bass carries the song (3.35 NPS, 56% sustains, forced HOPO 46%), guitar is sparse (1.48 NPS, 32% sustains, almost no chords), drums are tom-heavy hand percussion (70% of pad hits on toms, kick 2.11/s) in a recurring log-drum pattern, keys play block chords (84% chords, mostly 3-note). Easy drums drop the kick entirely (hands only). Vocals use 3 parts but harmonies only cover 8% of lead notes (gang/choir answers), and 37% of lead notes are talky (rap verse).
- A Whole New World: no guitar part at all; bass plays held roots (99% sustains, 0.77 NPS); drums are only 30 cymbal swells (rank 1); keys carry the arrangement (1.87 NPS, 40% chords). Duet = HARM2 covering 61% of lead notes.
- Let it Go: piano-led ballad-to-anthem: keys densest (2.93 NPS, peak 8.50), guitar plays 3-note chord pads (53% chords), drums 3.62 NPS with 30% toms; solo vocal, long phrases (p50 14.03 beats).
- Common pattern: when an instrument is absent from the arrangement the charter either leaves it out (guitar in AWNW) or gives it a sparse sustained role; the instrument that carries the orchestra (keys/bass) gets Harmonix-like density. Drums follow the actual percussion (toms for hand drums, swells for orchestral cymbals) instead of inventing a rock beat.

## 11. The previous automatic system (rbchart STRUM auto-chart) vs Harmonix

Two of the three STRUM charts could be decrypted and are analysed (Mess, NOKIA); NOKIA (test B - no vocals) has no readable MIDI (its `.mid.edat` failed to decode). Harmonix p50 [p10-p90] in brackets.

| metric | Mess | NOKIA | Harmonix p50 [p10-p90] |
|---|---|---|---|
| guitar X NPS | 3.24 | 0.27 | 3.10 [2.09-4.55] |
| guitar X chord share | 0.23 | 0.16 | 0.41 [0.10-0.79] |
| guitar X same-lane repeat | 0.77 | 0.80 | 0.28 |
| guitar X longest identical run | 44 | 6 | 10.00 [4.00-24.60] |
| guitar X runs>=2 p90 | 8.00 | 4.00 | 7 |
| guitar X shape entropy (bits) | 2.53 | 1.36 | 3.13 [2.45-3.56] |
| guitar X bars recurring | 0.12 | 0.27 | 0.73 [0.39-0.93] |
| guitar X forced HOPO share | 0.00 | 0.02 | 0.08 [0.00-0.33] |
| guitar H gems vs X | 0.75 | 0.79 | 0.75 [0.59-0.88] |
| guitar M gems vs X | 0.30 | 0.42 | 0.48 [0.37-0.60] |
| guitar E gems vs X | 0.01 | 0.25 | 0.29 [0.19-0.43] |
| guitar E NPS | 0.05 | 0.07 | 0.91 [0.60-1.31] |
| guitar overdrive phrases | 0 | 3 | ~1 per 40 beats |
| bass X NPS | 3.72 | 0.34 | 2.86 [1.49-4.14] |
| bass X same-lane repeat | 0.86 | 0.68 | 0.49 |
| bass X longest identical run | 35 | 10 | 10.00 [4.00-30.60] |
| bass X min gap ms | 45.70 | 141.50 | 119.51 [64.61-228.74] |
| bass E gems vs X | 0.02 | 0.31 | 0.33 [0.23-0.58] |
| drums X NPS | 2.48 | 5.17 | 4.31 [3.06-5.60] |
| drums X min gap ms | 45.70 | 13.00 | 88.24 [63.89-149.41] |
| drums X bar = previous bar | 0.01 | 0.03 | 0.16 [0.02-0.52] |
| drums X bars recurring | 0.24 | 0.09 | 0.78 [0.53-0.95] |
| drums H gems vs X | 0.99 | 0.94 | 0.89 [0.71-0.98] |
| drums E kicks/s | 1.15 | 1.25 | 0.26 [0.10-0.43] |
| drum fills | 8 | 8 | every 4 bars |
| vocal talky share | 0.01 | 0.65 | 0.00 [0.00-0.06] |
| vocal phrase beats p50 | 5.47 | 5.02 | 7.81 [4.38-13.50] |

**Where the STRUM charts differ from professional ones (what the new charter must fix):**

- **Lane stasis.** Mess Expert guitar repeats the previous lane 77% of the time (Harmonix 28%); its longest identical run is 44 gems (Harmonix p90 of per-song longest runs 25); bass 86% same-lane vs 49%. This is the 'mechanical' feel.
- **Skewed lanes.** Mess guitar puts 47% of hits on Blue and 22% on Orange (Harmonix Expert guitar: Y 24%, R 24%, B 23%, G 17%, O 12%); NOKIA guitar uses only Blue/Orange. Absolute pitch was mapped to lanes instead of relative contour.
- **No motif reuse.** Only 12% of Mess guitar bars recur anywhere (bass 0%, drums 24%) vs Harmonix p50 73% / 86% / 78%: every repeat of a riff was transcribed slightly differently.
- **Broken reductions.** Mess Easy guitar has 10 gems (0.05 NPS; Harmonix Easy p50 0.91), Hard drums are 100% of Expert (Harmonix 89%) and Easy drums keep 1.15 kicks/s (Harmonix Easy 0.26). The reducer must follow the metric-position keep rates in section 3.
- **Drums without grooves.** Mess drums: bar = previous bar 1% (Harmonix 16%), Expert NPS 2.48 vs 4.31; the top 'grooves' are sparse kick/ride hits, not a hat/snare backbeat.
- **Overdrive by formula.** Mess guitar has 0 OD phrases; every STRUM OD phrase is 8 beats long (Harmonix p50 4.00 beats, one bar, placed on a musical phrase).
- **Detector noise passes through.** NOKIA drums have a 13 ms minimum gap (Harmonix p10 64 ms) and 5.17 NPS (Harmonix p90 5.60); NOKIA guitar has only 57 Expert gems (0.27 NPS) because the stem routing found little guitar; 65% of its vocal notes are talky (Harmonix p90 6%).
- **Practice sections** are mostly numbered verses (Mess: 15 of 19 sections named verse*, NOKIA: 15 of 21 sections named verse*) instead of musical labels, and the tempo map is (near-)constant (tempo events: Mess 2, NOKIA 1; Harmonix p50 86).

## 12. Caveats

- Percentiles are across songs; gem-level distributions (IOIs, run lengths, sustain lengths) pool all gems of the subset.
- "kept" matches exact ticks; a lower difficulty that moves a gem by a few ticks counts as dropped+added (the `not_in_x` share in profile.json is the added part, typically small).
- Ranks: the library's rank numbers are tier lower bounds, so only the tier (1-7) carries information.
- Exemplar and STRUM sections describe single songs; treat them as style references, not targets.
