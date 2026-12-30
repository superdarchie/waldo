# Rock Band 3 custom-song authoring reference (RBN2 / Magma C3 / Onyx)

Compiled 2026-12-29. Paraphrased; every rule is tagged **VERIFIED** (I read it on the cited page this session) or **UNVERIFIED** (secondary source, search-result snippet, or memory).

## 0. Sources and access notes

The authoritative text is the Harmonix RBN2 authoring wiki as hosted by C3: `RBN/C3 Documentation`. Page base: `http://docs.c3universe.com/rbndocs/index.php?title=<Page>`.

- The site serves over plain **http only**. Its https certificate has expired, so tools that upgrade to https fail. I read the pages with plain-http `curl` and converted them to text. The wiki pages were last edited 25 Jan 2024, so they are current.
- Short names used below: **[MIDI]** = `Mix_and_MIDI_Setup`; **[GB]** = `Guitar_and_Bass_Authoring`; **[DR]** = `Drum_Authoring`; **[K5]** = `5_Lane_Keyboard_Authoring`; **[PK]** = `Pro_Keyboard_Authoring`; **[VOC]** = `Vocal_Authoring`; **[HARM]** = `Harmony_Authoring`; **[LYR]** = `Lyrics_and_Spelling`; **[OD]** = `Overdrive_and_Big_Rock_Endings`; **[PRC]** = `Practice_Sections`; **[ALLPRC]** = `All_Practice_Sections`; **[ERR]** = `Magma_Compilation_Errors`; **[MAGMA]** = `Magma`; **[CM]** = `Common_Authoring_Mistakes`; **[REV-D/G/V/N]** = `Drum_Review_Process`, `Guitar/Bass_Review_Process`, `Vocal_Review_Process`, `Non-instrument_Review_Process`; **[DTA+]** = `Additional_Supported_DTA_Values`.
- Other pages read:
  - **[NATH]** = https://thenathannator.github.io/GuitarGame_ChartFormats/ (community format spec; subpages `Chart-File-Formats/mid-format/Tracks/{5-Fret-Guitar,Drums,Vocals,Beats,Global-Events}` and `Implementation-Specific/Rock-Band/MIDI-Tracks/{Guitar,Drums}`).
  - **[GRINNZ]** = https://gist.github.com/Grinnz/a20b1dadce6af7923811ac9a7abee2f8 (modern drum colour-mapping guidelines).
  - **[CUSTPROJ]** = https://rock-band-customs.gitlab.io/authoring-dtas.html (DTA field reference).
  - **[CSC]** = https://customsongscentral.com/diff-guitar.
- Not reachable: web.archive.org (blocked by the fetch tool), rhythmgamingworld.com `?p=` posts (404), fretsonfire.org (403), milo.ipg.pw (DNS failure), pksage.com mirror (HTTP 521).
- Complete list of 2,511 `[prc_*]` practice-section names, extracted from [ALLPRC]: `research/rb3_practice_sections_all.txt` (same folder as this file).
- Files with these cached page texts (untrusted data) are in the session scratchpad `...\scratchpad\pages\*.c`.

---

## 1. MIDI file structure and global events

### 1.1 Format

| Rule | Status | Source |
|---|---|---|
| Time division must be **480 ticks per quarter**. Magma error text: "Time division must be 480 ticks per quarter; this file is 960 ticks per quarter". | VERIFIED | [ERR] |
| File is SMF type 1, ticks-per-quarter (no SMPTE). | VERIFIED (community spec) | [NATH] Format-Overview |
| Each track starts with a Track Name meta event at tick 0. Missing, moved or text-typed name gives "Track PART X required but not found". Also check the track is not muted. | VERIFIED | [ERR] |
| Tempo map: one tempo marker per measure is typical; **never more than one tempo marker per beat**. An accurate map must exist before authoring. | VERIFIED (advice) | [MIDI] |
| Tempo / time signatures live on the tempo (conductor) track, which is track 0. Magma calls it "(Conductor)" or "TEMPO TRACK" in errors. Nothing may sit after `[end]` on it. | PARTIAL: the conductor naming and after-[end] rule are VERIFIED [ERR]. "Time sigs only on track 0" is UNVERIFIED (general SMF convention). |
| Allowed BPM range: no official figure found. Forum reports say Magma rejects tempo maps near 300+ BPM. | UNVERIFIED | search snippets only |
| Time-signature changes are allowed. The BEAT track must be adjusted to match each meter change, or animations, vocal-percussion animation, some cuts and crowd clapping go out of time. | VERIFIED | [MIDI] |
| Practical MIDI size limit of about 1 MB (override.mid trick for custom practice names). | UNVERIFIED | search snippet |

### 1.2 Required tracks (Magma minimum)

Table from [MIDI] ("MIDI file minimum requirements"). VERIFIED.

| Track | Required text events | Required notes |
|---|---|---|
| PART DRUMS | drum mix events `[mix 0..3 drumsN]` | 1 gem, all difficulties |
| PART BASS / PART GUITAR / PART KEYS | none | 1 gem, all difficulties |
| PART REAL_KEYS_X/H/M/E | none | 1 gem each |
| PART REAL_KEYS_ANIM_RH / _LH | none | none |
| PART VOCALS | 1 lyric aligned with the note | 1 note tube, 1 phrase marker |
| HARM1 | 1 lyric aligned with the note | 1 note tube, 1 phrase marker |
| HARM2, HARM3 | none | none |
| EVENTS | `[music_start]`, `[music_end]`, `[end]` | none |
| BEAT | none | note 12 (downbeat), note 13 (other beats) |
| VENUE | none | none |

- At least one of the instrument tracks (marked *) must exist, or all the KEYS tracks together. VERIFIED [MIDI].
- A practice section is required for venue autogeneration. VERIFIED [MIDI].
- The Magma page says ticking the Keys box "requires full authoring for Keys and Pro Keys to build correctly". So **PART KEYS needs all four REAL_KEYS tracks**. VERIFIED [MAGMA].
- The pro-keys animation track name is inconsistent in the docs: `PART REAL_KEYS_ANIM_RH/LH` in [MIDI] but `PART KEYS_ANIM_RH/LH` in [PK]. Not resolved. Onyx can generate a placeholder pro-keys track and lane ranges (README, https://raw.githubusercontent.com/mtolly/onyx/master/doc/onyx.md, VERIFIED), but Onyx's exact behaviour when pro keys are missing is UNVERIFIED.
- Harmony: HARM1 is required whenever harmonies exist. Dry-vocal flags in Magma tie to this: Harmony 2 dry vocals ticked means PART VOCALS, HARM1 and HARM2 must be authored. Harmony 3 requires Harmony 2. VERIFIED [MAGMA].

### 1.3 Lead-in and count-in

| Rule | Status | Source |
|---|---|---|
| No gem within the first **2.50 s** of the song. Magma ERROR: "Gem at 1:1:210 is only 0.23 seconds into the song; gems cannot appear before 2.50 seconds into the song". Compile fails. | VERIFIED | [ERR] "Early Notes"; [MIDI] ("absolutely no gems prior to 2.5 seconds") |
| Gems between 2.5 and 3.5 s give a **warning only** (an Audition-mode display bug hides them on first load). Advice is to slide everything up a measure. | VERIFIED | [ERR] |
| The game needs 3 s to show and remove the gamertag, so gems should preferably start after 3 s. | VERIFIED | [MIDI] |
| Add a 2-measure count-in ("One, two, one two three four") to the start of the TRKS/backing stem unless the music has a strong count-in. Put it in the backing stem, not the drum KIT stem, or it is muted when a player hits pads. Match its tempo to the first bars. | VERIFIED | [MIDI], [CM], [REV-N] |
| Fast songs: 3-measure count-in at 160 BPM and above; 4 measures near 210 BPM. | VERIFIED | [MIDI] |
| Review expectation: count-in roughly 3 s, 2 measures. | VERIFIED | [REV-N] |
| Character animation events ([idle], [play] etc.) must not be placed in bars 1-3. | VERIFIED | [GB] |

### 1.4 EVENTS track

All text events, no notes (except the optional practice-timekeeping notes below).

| Event | Rule | Status |
|---|---|---|
| `[end]` | Stops playback, removes the tracks, tallies score. Place it after all stems have faded to zero. It must be the **last item in the MIDI file**: no notes, text events or tempo markers after it. Magma ERROR: "Found event(s) after the [end] event; [end] is at [155:1:000], last event is at [156:2:051]". | VERIFIED [MIDI], [ERR] |
| `[music_start]` | Switches crowd audio from intro to play state and triggers a cheer. Place where the crowd would recognise the song (main riff / full band). | VERIFIED [MIDI] |
| `[music_end]` | Switches crowd to the outro state and triggers a cheer. Put right after the last note. Must be before `[end]`. | VERIFIED [MIDI], [ERR] |
| `[coda]` | Marks the start of a Big Rock Ending. Required with the BRE lanes. | VERIFIED [MIDI], [OD] |
| Crowd intensity | `[crowd_realtime]` (default at song start), `[crowd_mellow]`, `[crowd_normal]`, `[crowd_intense]`. Each persists until the next. It sets the maximum intensity; the band meter still moves it. Place one (usually `[crowd_intense]`) near the start. | VERIFIED [MIDI] |
| Crowd clap | `[crowd_clap]` (default) and `[crowd_noclap]`. Clapping follows the BEAT track. Use `[crowd_noclap]` in quiet or broken-rhythm parts and just before the last note, or the crowd keeps clapping to `[end]`. | VERIFIED [MIDI] |
| Practice-mode timekeeping notes in EVENTS | Notes 24 (kick sample), 25 (snare sample), 26 (hi-hat sample) play alongside the stem when slowed below 100%. Only use if the song has stems. | VERIFIED [MIDI] |

### 1.5 Practice sections

| Rule | Status | Source |
|---|---|---|
| Practice sections exist only for RBN2/RB3 songs. They are **text events** in EVENTS at the start of each section. If entered as lyric events they compile but do not work in game. | VERIFIED | [PRC] |
| At least one practice section is required for a correct compile. If none are placed, Magma autogenerates percentage-named sections ("10-20%") by splitting the song into 5, 10 or 20 parts. (The two statements sit on the same page; treat "at least one" as the safe rule for validators.) | VERIFIED | [PRC] |
| Same-name sections may repeat but appear as one entry in Practice mode, so distinct names are preferred. | VERIFIED | [PRC] |
| Venue autogeneration needs at least one each of `[prc_intro]`, `[prc_verse]`, `[prc_chorus]`, `[prc_bridge]`, `[prc_outro]`. Matching is by substring (`[prc_chorus_1]`, `[prc_chorus_3]` also count). | VERIFIED | [PRC] |
| Names must come from the engine's list (2,511 entries, each `[prc_xxx]` mapped to a display string such as `[prc_intro_a]` = "Intro a"). Custom names are invalid in RBN/Magma. See `rb3_practice_sections_all.txt`. | VERIFIED list [ALLPRC]; "custom names invalid" UNVERIFIED (forum snippet) | |
| Naming pattern: base name plus optional suffix `_a`.`_e` or `_1`.`_9` with a letter (e.g. `bridge_1a`..`_9d`, `chorus_1a`..`_9d`, `verse_*`, `solo_*`, `riff_*`, `breakdown_*`, plus `[prc_a1]`..`[prc_e9]`-style letter+digit and bare `[prc]`). | VERIFIED (observed in list) | [ALLPRC] |
| `[section name]` text form: documented by the community spec as equivalent to `[prc_name]`. Not confirmed for Magma. | UNVERIFIED | [NATH] Global-Events |

### 1.6 BEAT track

| Rule | Status | Source |
|---|---|---|
| Notes only. **Note 12 (C-1)** = downbeat (beat 1). **Note 13 (C#-1)** = all other beats. (Community spec lists 14 as "weak beat", which Magma docs do not use.) | VERIFIED | [MIDI]; [NATH] Beats |
| 4/4: one 12 followed by three 13s per measure. 3/4: one 12 and two 13s. Half-time or double-time beat patterns are allowed for very slow or fast songs (affects animation speed). | VERIFIED | [MIDI] |
| The **last BEAT note must be exactly one beat before `[end]`**. Delete any beat notes after `[end]`; extend notes if the song is longer than the template's 120 measures. | VERIFIED | [MIDI] |
| BEAT also sets how fast Overdrive depletes and drives clapping and animation. | VERIFIED | [MIDI] |
| For odd meters (e.g. 7/8 counted 1 2, 1 2, 1 2 3) beats follow the counting, giving 3 beats per measure. | VERIFIED | [OD] |

### 1.7 What must be true at the end of the song

1. `[music_end]` after the last note; `[end]` after it and after all stems fade to zero. VERIFIED.
2. `[end]` is the last event in every track (including the tempo track). VERIFIED.
3. Last BEAT note is one beat before `[end]`. VERIFIED.
4. `[crowd_noclap]` just before the last note. VERIFIED (advice).
5. If a solo runs to the end, end the solo marker early so the solo bonus pops up before the track pulls out. VERIFIED.
6. If using a BRE: `[coda]` placed, BRE lanes 120-124 (all five), at least one final note after the lanes on every difficulty and instrument, no notes overlapping the BRE start or end, no vocals authored during the BRE, no sustains after the BRE. VERIFIED [OD], [REV-G], [REV-D].

---

## 2. 5-lane Guitar / Bass (PART GUITAR, PART BASS)

### 2.1 Note numbers

Gems and forcing: VERIFIED [GB] for Expert 96-100 and F/F# forcing; full table VERIFIED [NATH] 5-Fret-Guitar.

| Difficulty | Open (not RB) | Green | Red | Yellow | Blue | Orange | Force HOPO on | Force HOPO off (strum) |
|---|---|---|---|---|---|---|---|---|
| Expert | 95 | 96 | 97 | 98 | 99 | 100 | 101 | 102 |
| Hard | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 |
| Medium | 71 | 72 | 73 | 74 | 75 | 76 | 77 | 78 |
| Easy | 59 | 60 | 61 | 62 | 63 | 64 | 65 | 66 |

Note: [GB] prints "Medium 72-75" and "Easy 60-62" as the *focus* ranges (Medium focuses on the first four lanes, Easy on the first three). Orange exists on both (76 and 64). Open notes are unsupported in RB.

| Marker | Note | Status / source |
|---|---|---|
| Overdrive / unison phrase | 116 (G#7) | VERIFIED [OD] |
| Solo | 103 (G6); allowed on guitar, bass, drums and keys in RB3 | VERIFIED [GB] (C3 note) |
| Tremolo lane | 126 (any chord or single note) | VERIFIED [GB] |
| Trill lane | 127 (two adjacent frets only) | VERIFIED [GB] |
| BRE / fill lanes | 120-124, all five | VERIFIED [OD] |
| Left-hand position | 40-59 (E1..B2); 40 near the nut, 59 near the body | VERIFIED [GB]; full range 40-59 per [NATH] |
| Tap marker | 104 | not supported by RB (VERIFIED [NATH]) |

### 2.2 HOPO rules

| Rule | Status | Source |
|---|---|---|
| A HOPO is generated automatically when the starts of two notes of different colour are within a **1/16th note** (docs wording). | VERIFIED | [GB] |
| Exact RB tick threshold: classic value is **170 ticks** at 480 TPQN. The modern community-spec default is `(res/3)+1` = 161. Forum says 170 is slightly more than an 8th-note triplet (160). Treat 170 as the planning value and keep decisions at least about 10 ticks clear of it. | UNVERIFIED (conflicting secondary sources) | [NATH] 5-Fret-Guitar, search snippets |
| Auto-HOPO is not applied if the note is the same colour as the previous note, or if it is a chord. | VERIFIED (community) | [NATH] |
| Force HOPO on = 101 / 89 / 77 / 65; force strum (HOPO off) = 102 / 90 / 78 / 66, placed over the note or chord and the same length. Works on single notes and chords. | VERIFIED | [GB], [NATH] |
| **Do not force HOPOs on Medium or Easy.** Use forcing sparingly on Hard/Expert. | VERIFIED | [GB] |
| A forced HOPO after the same colour does not work as intended (player must lift and re-press, or strum). Repeated same-colour notes should be strummed. | VERIFIED | [REV-G] |
| Chord-to-chord HOPOs are reduced to single-note-to-chord HOPOs on Hard. | VERIFIED | [GB] |
| Do not add forced strums in quick rhythms (makes parts harder than intended). | VERIFIED | [REV-G] |
| Chord snapping: notes within 10 ticks are merged into a chord at the earliest start; chord sustain length = shortest note. Author chord notes with identical start and end. | VERIFIED [NATH] (RB/GH behaviour); identical start/end VERIFIED [GB] | |

### 2.3 Sustains, gaps, overlap

| Rule | Status | Source |
|---|---|---|
| Non-sustained notes must be no longer than a 1/16 note; anything longer gets a tail. No note shorter than 1/64. | VERIFIED | [GB] |
| Gap between the end of a sustain and the next note: at least 1/32; **1/16 is standard**. | VERIFIED | [GB], [CM] |
| Notes must not overlap: a note starting before the previous note or chord ends is dropped. Chord members start and end together. | VERIFIED | [GB] |
| Expert sustain only if longer than a **dotted 8th at over 100 BPM**, or longer than a regular 8th under 100 BPM. | VERIFIED | [GB] |
| Hard sustains = Expert, unless the slower scroll makes them visually too short. | VERIFIED | [GB] |
| Medium: pull sustains back so about a **quarter note** of space follows (simply shorten each by an 8th). If the tail looks stumpy, cut to a 16th. | VERIFIED | [GB] |
| Easy: pull back a further 1/16 beyond Medium, leaving at least a 1/4 gap; if stumpy, reduce to a single strum. | VERIFIED | [GB] |
| "Reasonable to whammy" test: if you cannot expect a player to whammy it, it should not be a sustain. | VERIFIED | [CM], [REV-G] |
| After a BRE: no sustains. | VERIFIED | [REV-G] |

### 2.4 Chord and density rules by difficulty

| Difficulty | Chord rules | Pacing rules | Source |
|---|---|---|---|
| Expert | All shapes allowed (G-R, G-Y, G-B, G-O, 3-note). A 3-note chord must **not contain both Green and Orange**. G-O chords sparingly. | Literal transcription. Never intentionally harder than the real part. Quantise to 16ths (32nds or triplets sometimes). | [GB] VERIFIED |
| Hard | **No 3-note chords. No Green-Orange chord.** G-B and R-O are the replacements. Keep all Expert chords otherwise. Avoid quick Green-to-Orange jumps (wrap to Blue at about 130 BPM with 8ths). | "Reasonable" Expert: remove 16th-note motion and subtle variations. Over 160 BPM, thin continuous 8ths by removing every fourth note per half measure. 16th triplets: drop the 2nd or 3rd. No nuanced pickups or muted passing notes. | [GB], [CM], [REV-G] VERIFIED |
| Medium | 2-note chords only. **Forbidden: G-B, G-O, R-O, any 3-note.** Keep chords from Hard where possible, drop fast changes (170+ BPM) to single notes. | Playable notes about on quarter-note beats; avoid quick 3-4-lane jumps (e.g. G to B/O). Triplets: keep only the downbeat. Prefer extra space over deleting syncopated notes. | [GB], [CM] VERIFIED. (A fansite guide disagrees on G-B; the Harmonix doc wins.) |
| Easy | **No chords.** | About half-note spacing; remove remaining quarter notes where possible. Do not leave giant empty sections. | [GB], [CM] VERIFIED |

Other lane rules:
- Every colour used on Expert must appear at least once on every lower difficulty. VERIFIED [GB].
- Orange on Medium/Easy: place by priority: (1) a unique single moment (slide, bridge, solo, final note), (2) an infrequent section, (3) a sonic or rhythmic change in a repeated section, (4) arbitrary. Keep patterns within four lanes (Medium) or the top three (Easy: Y-B-O). VERIFIED [GB].
- Fastest note spacing is not stated as a hard number. The doc gives only the tempo-relative heuristics above. A hard-coded rule I found: tremolo and trill lanes are for alternation faster than 160 ms, and free-form lanes disappear if the player slows below 160 ms. VERIFIED [GB].

### 2.5 Overdrive, solos, BRE, lanes

- Overdrive details are in section 7. Solo marker 103: use only for an obvious solo, not short fills or repeated lead lines; end it early if the song ends with the solo; no solo ending directly into a BRE. VERIFIED [GB], [REV-G].
- Trill/tremolo lanes: Expert only by default. To have them on Hard author the marker with **velocity 41-50**. Velocity 40 or below on markers triggers a Magma "note spacing" error. VERIFIED [GB]; [NATH] agrees.
- Harmonix pulls the trill lane to cover just the start of the last trill note (add .01 to the trill note length). VERIFIED [GB]. A C3 tip: omit the final note from a tremolo lane to avoid combo breaks. VERIFIED [GB].
- Left-hand animation (40-59) is not required by C3. If used: each note holds that fret; in RB3 the gap between notes is ignored (the hand snaps just before the next note), and smooth slides need evenly spaced very short notes. Cover long gaps and the song start with long notes. VERIFIED [GB].
- Notes must exist in Expert guitar/bass during a BRE so the left-hand animation has rhythm. VERIFIED [OD].
- Hand maps (text events on the track): `[map HandMap_Default]`, `_NoChords`, `_AllChords`, `_Solo`, `_DropD`, `_DropD2`, `_AllBend`, `_Chord_C`, `_Chord_D`, `_Chord_A`. Bass-only right hand: `[map StrumMap_Default]`, `_Pick`, `_SlapBass`. VERIFIED [GB].
- Character events (text): `[idle_realtime]`, `[idle]`, `[idle_intense]`, `[play]`, `[mellow]`, `[intense]`, `[play_solo]` (not for keys). VERIFIED [GB], [NATH].

### 2.6 Harmonix mapping philosophy (paraphrased)

- Expert is a rhythmically literal transcription; then adjust to fit five buttons, then simplify downward. [GB]
- **Note consistency:** the same pitch keeps the same colour, and repeated riffs keep the same pattern all song. Same for chord shapes (the same shape for the same chord). [GB]
- **Preserve motion over consistency:** if a line rises, the colours must rise even if that breaks the pitch-to-colour mapping. Chord shapes must also move correctly (R-B sits above G-Y and below Y-O). [GB]
- **Wrapping:** when the line has more than five pitches, wrap with patterns like G-R-Y, R-Y-B, Y-B-O. After removing notes for a lower difficulty, re-wrap so motion stays linear, because the extra time allows more linear motion (e.g. an O-B-Y-R, B-Y-R-G 8th line instead of O-Y, B-R). [GB]
- Chord flavour: G-R small/bar/stop chords and chord sequences with motion (a 7-chord descent would be B-O, Y-O, Y-B, R-B, R-Y, G-Y, G-R); G-Y power/bar chords (the bulk of chords); G-B octaves and suspended; G-O octaves (Expert, minimal); 3-note chords for augmented, seventh, diminished or "big" chords. [GB]
- Author intention over sloppiness: clean up sloppy playing to a grid; solos may be intentionally loose but an on-grid chart is still preferred. [GB]
- Pick-up notes before a chord change: chart them as the single root note of the chord you are moving to, not the previous chord. Muted strums and percussive chord accents are single notes (the lowest note of the nearest chord). Pitch bends: an extra 16th one button lower before the target. Trills: a stream of 16ths between two adjacent buttons. Ambient noise: streams of 16ths beat long sustains. [GB], [CM]
- Author only one guitarist at a time (you may jump between guitarists to pick the most fun part). [CM]
- Removing notes: never extend the previous note to fill the space; the space is part of the design. Keep syncopation and upbeat emphasis; do not mechanically delete every other 16th. [GB]
- Bass: register changes are common, so author sections separately, keeping consistency within each section. All the guitar rules apply to bass. Make bass audible (EQ the attack). [GB], [CM]

---

## 3. Drums (PART DRUMS)

### 3.1 Note numbers

VERIFIED [DR] (gems), [NATH] Drums (table, 5-lane greens, markers).

| Difficulty | Kick | Red (snare) | Yellow | Blue | Green | (5-lane Green, not RB3-supported) |
|---|---|---|---|---|---|---|
| Expert | 96 | 97 | 98 | 99 | 100 | 101 |
| Hard | 84 | 85 | 86 | 87 | 88 | 89 |
| Medium | 72 | 73 | 74 | 75 | 76 | 77 |
| Easy | 60 | 61 | 62 | 63 | 64 | 65 |

| Marker | Note | Notes |
|---|---|---|
| Expert+ (2x kick) | 95 | Not supported by RB3 (VERIFIED [NATH]). Real 2x kick charts use a duplicate track instead; see 3.5. |
| Tom marker: yellow | 110 | VERIFIED [DR] |
| Tom marker: blue | 111 | VERIFIED [DR] |
| Tom marker: green | 112 | VERIFIED [DR] |
| Standard roll lane (1 pad) | 126 | VERIFIED [DR] |
| Special roll lane (2 pads, cymbal swell) | 127 | VERIFIED [DR]. C3 notes people find it too strict; a one-lane swell is preferred. |
| Fill / BRE lanes | 120-124 | VERIFIED [DR], [OD] |
| Overdrive | 116 | VERIFIED [OD] |
| Solo | 103 | VERIFIED [GB] note |
| Flam marker | 109 | VERIFIED [NATH]; RB does not use it. Harmonix flams are two adjacent gems (see 3.3). |

- **Pro drums:** Y/B/G default to **cymbals**; a 110/111/112 note over a gem (same span) turns that gem into a tom. Red is always a tom. VERIFIED [DR], [NATH].
- Rolls on Hard: author the marker with velocity 41-50; lower velocity triggers a Magma note-spacing error. VERIFIED [DR].
- Do not author a fill over a drum roll. Rolls are for passages too fast for the kit. Prefer 32nds inside a roll lane for ultra-fast parts. Avoid rolls across multiple pads. VERIFIED [DR].

### 3.2 Colour mapping and Expert conventions

Default: Green = crash or floor tom; Blue = ride or tom 2; Yellow = hi-hat or tom 1; Red = snare; Kick = kick. VERIFIED [DR].

- Hi-hat and ride keep a consistent colour, because they have a distinctive role. Crashes should "almost always" be Green. Different toms should use different gems. VERIFIED [DR], [CM].
- Open hi-hat on Blue only where there are few other Blue gems and the open/closed contrast is clear and methodical (not for gradual opening). VERIFIED [DR].
- Hi-hat on Green is acceptable when the left hand needs two toms or percussion while the right rides. Ride on Green likewise. VERIFIED [DR].
- Double crash = Green+Yellow. Accent crash can fall on Blue among Green crashes. VERIFIED [DR].
- Syncopated open-hat patterns (hat on every 8th, open on upbeats): chart only the upbeats. VERIFIED [DR].
- Fills with more tom pitches than three: wrap (Yellow, Blue, Green, then back to Yellow), setting up the wrap with the left hand; avoid crossovers. Keep fills ending in a Green tom followed by a Green crash. VERIFIED [DR].
- Only author what is audible in the full mix; ghost notes only if clearly audible. VERIFIED [DR], [CM], [REV-D].
- Avoid hand crossovers except in extreme technical songs. VERIFIED [CM].
- Modern community alternative (open hat stays on the closed hat colour, etc.) differs from the older Harmonix conventions. UNVERIFIED as a replacement; see [GRINNZ].
- Flams: red + yellow together (snare), or two adjacent colours for toms (Y+B or B+G). The extra gem has no audio link. VERIFIED [DR], [REV-D].

### 3.3 Reduction rules (Harmonix)

| Tier | Rules | Source |
|---|---|---|
| Hard | Complete limb independence allowed (kick/snare between right-hand timekeeping). 16th-note roll alternation only if it lasts a beat or two; **no 16th rolls at 140 BPM or above**. Kick count about halfway between Medium and Expert; start by removing kicks on adjacent 8ths/16ths; **remove kicks under fills the drummer played**. Remove about half of small snare accents, consistently. Even out odd-length 16th rolls so they start on an 8th or quarter grid. Constant 8ths at the right hand tops out around **170 BPM**. Put all crashes on one colour; un-flip disco beats (hat back to yellow, snare to red, delete in-between 16ths, add a yellow hat on the snare); no double crashes unless plenty of empty space (a quarter note) before. Remove crossovers. Turn a snare flam followed by a crash into one hand. | [DR], [REV-D] VERIFIED |
| Medium | Skeleton of the part. **No kick or snare between right-hand timekeeping gems.** **No 3-limb hits** (never kick+snare+crash together; usually remove the kick). Right hand not asked to keep 8ths at **140 BPM and above** (use quarters). At 170 BPM and above, **one kick per measure** is enough. Above about 100-110 BPM consider kicks on quarters only. Consecutive same-colour gems assumed one-handed: reduce fills/rolls to 8ths or slower. Crash on a downbeat gets a kick; syncopated or off-beat crashes get none. At fast tempos remove gems right after a crash. Triplets reduce to quarters. **No kick on off-beats. Remove kicks from fills.** | [DR], [CM], [REV-D] VERIFIED |
| Easy | Like Medium but never more than two limbs: **nothing is ever paired with the kick**. A section is either 2-hand (no kick) or kick+snare alternation (one kick between snares at fast tempos). Quiet verse = kick/snare, loud chorus = hands only; keep right hand steady in 2-hand beats. At 170 BPM or above, one kick per measure. About an **8th note of space** between hits (more at fast tempos). Prefer snare and crash over kick. An extra kick per measure is fine if it sits on a quarter or 8th. | [DR], [CM], [REV-D] VERIFIED |

- Gem weighting: missing kicks and snares hurt the crowd meter more than cymbals/toms, so reduce cymbals/toms first. VERIFIED [DR].
- Reduction consistency: whatever you remove from a beat, remove the same way every time. VERIFIED [DR].
- Tooling: C3 recommends CAT (Reaper) drum reduction actions Expert to Hard to Medium to Easy. VERIFIED [DR].

### 3.4 Fills, overdrive, solos

| Rule | Status |
|---|---|
| Fill lanes 120-124. Default pacing: a 1-measure fill every 4 bars. Very fast songs: a 2-measure fill every 8. Very slow songs: a half-measure fill every 2. | VERIFIED [DR] |
| Fills end at the important transition (e.g. last bar before a chorus), on the actual last expected hit, and **must not run past the bar line onto the next first note**. | VERIFIED [DR] |
| Fills enable overdrive deployment; avoid a fill right before a long rest. At least a fill after Overdrive is authored. Fills not allowed inside drum-solo sections. Fills should not be too short. Do not place a fill so it sits too close to gems on either side. | VERIFIED [DR], [CM], [REV-D] |
| Overdrive/unison phrases may not be on the same measure as a drum fill, must not touch a fill, and must not start so that the fill-ending crash is the phrase's first note (game bug; CARV scripts check it). | VERIFIED [OD] |
| Never more than 4 overdrive phrases in a drum-solo section (2 if a unison phrase immediately precedes it). | VERIFIED [OD] |
| A drum solo must not run directly into a BRE (the solo bonus covers the BRE bonus). | VERIFIED [REV-D] |
| Kicks during an authored Hard fill: forbidden if from the original performance. | VERIFIED [REV-D] |

### 3.5 Mix events and 2x kick

Format: `[mix <diff> drums<config><variant>]` placed at the start of PART DRUMS (e.g. spread over the first four 16th notes). `<diff>`: 0 Easy, 1 Medium, 2 Hard, 3 Expert. Add one per difficulty. VERIFIED [DR].

| Config | Stem layout (what Magma was given) | Variants |
|---|---|---|
| `drums0` | one stereo stem for the whole kit (hitting any pad unmutes it) | `drums0d`, `drums0dnoflip` |
| `drums1` | mono kick, mono snare, stereo "else" (kit/cymbals/toms/room/perc) | `drums1d`, `drums1dnoflip` |
| `drums2` | mono kick, stereo snare, stereo kit | `drums2d`, `drums2dnoflip` |
| `drums3` | stereo kick, stereo snare, stereo kit | `drums3d`, `drums3dnoflip` |
| `drums4` | mono kick, snare and "else" mixed in one stereo stem | `drums4d`, `drums4dnoflip` |

- `d` = disco flip: yellow acts as snare, red as "else" (also changes scoring weight). `dnoflip` = disco-style stem swap that does **not** flip the pro-drum hat/snare. `easy` and `easynokick` variants are **no longer supported** and are generated by the game. VERIFIED [DR].
- For customs without multitrack stems: only `drums0` and `drums0d` are needed. Turn disco flip on with `[mix 3 drums0d]`, off with `[mix 3 drums0]` anywhere in the song. VERIFIED [DR] (C3 note).
- Use the flip for fast two-hand 16th hat patterns with the snare on beats 2 and 4 (never when the drummer plays all 16ths one-handed). The flip applies on Expert, and must be un-flipped on Hard. VERIFIED [DR].
- Magma C3 "Add to MIDI" can insert the recommended mix event automatically. VERIFIED [MAGMA].
- **2x kick:** author the full 2x chart in PART DRUMS, duplicate the track, rename the copy `PART DRUMS_2X`, then reduce the original to a 1x chart (CAT has a 2x-reduction action). Magma auto-detects and writes two CON files. A release labelled "(2x Bass Pedal)" is allowed so long as a one-foot version exists. VERIFIED [DR]. Note 95 is not supported. VERIFIED [NATH].
- Double bass by default: chart only what the right foot can play, or reduce creatively; too many consecutive kicks causes fatigue. VERIFIED [DR], [REV-D].

### 3.6 Animation notes (PART DRUMS, notes 24-51) and events

| Note | Animation | Note | Animation |
|---|---|---|---|
| 24 | kick (right foot) | 38 / 39 | Crash2 hard / soft, RH |
| 25 | hi-hat pedal up (open) for the note's duration; default closed | 40 / 41 | Crash1 / Crash2 choke |
| 26 / 27 | snare LH / RH | 42 | ride RH |
| 28 / 29 | soft snare LH / RH | 43 | ride LH |
| 30 / 31 | hi-hat LH / RH | 44 / 45 | Crash2 LH hard / soft |
| 32 | percussion RH (LH percussion does not work in RB3) | 46 / 47 | Tom1 LH / RH |
| 34 / 35 | Crash1 LH hard / soft | 48 / 49 | Tom2 LH / RH |
| 36 / 37 | Crash1 RH hard / soft | 50 / 51 | floor tom LH / RH |

VERIFIED [DR]. Which are required: the doc recommends authoring animations (copy Expert with kick on 24, map green to RH Crash2 hard, blue to RH ride, yellow to RH hat, red to LH snare, then refine). It does not list a mandatory subset. What Onyx/Magma auto-generates when they are missing: UNVERIFIED (Onyx README only says it can generate drum mix events, BEAT and reductions). [DR] tips: vary crash soft/hard, add double crashes to the animation even if gems lack them, drop a hand's note before an accent, let the left hand fall slightly after the right for flams.

Text events on PART DRUMS: `[idle_realtime]`, `[idle]`, `[idle_intense]`, `[play]`, `[mellow]`, `[intense]`, `[ride_side_true]`, `[ride_side_false]`. VERIFIED [DR].

---

## 4. Keys (PART KEYS, PART REAL_KEYS_*)

- 5-lane keys use the same note numbers as guitar (Expert 96-100, Hard 84-88, Medium 72-76, Easy 60-64; [K5] prints 96-100, 84-88, 72-75, 60-62 as the focus ranges), solo 103, trill 127, overdrive 116. VERIFIED [K5].
- All five colours are allowed at every difficulty (the hand never shifts). VERIFIED [K5].
- 3-note chords: Expert only has extra shapes; Hard permits 3-note chords; Medium does not; Easy has no chords. Medium 2-note chords allowed; avoid fast changes. VERIFIED [K5].
- Overlaps: up to 3 overlapping notes (Expert/Hard) in 5-lane; none on Easy; generally none on Medium (2-note overlap spaced a quarter or more is a rare exception). Pro Keys up to 4 overlapping notes within an octave on Expert/Hard. VERIFIED [K5], [PK].
- Sustains: chords need an **8th-note gap** after the sustain (no sustain pedal); quarter-note chords have no duration. Gap formula for stem-mute avoidance: <=60 BPM 16th; 61-120 8th; 121-160 dotted 8th; 161-239 quarter; 240+ dotted quarter. Medium: chords with a quarter-note space; sustains under a quarter note become a 16th. Easy sustains = Medium. VERIFIED [K5].
- Pro Keys author first (Harmonix recommends it), then write 5-lane separately rather than copying. VERIFIED [K5].
- Overdrive must be on PART KEYS and PART REAL_KEYS_X and **must match**. VERIFIED [OD], [K5], [PK].

Pro Keys ([PK], VERIFIED):

| Item | Rule |
|---|---|
| Gem range | 48 (C2) to 72 (C4) on each of REAL_KEYS_X / H / M / E |
| Lane shift notes | 0 (C2-E3), 2 (D2-F3), 4 (E2-G3), 5 (F2-A3), 7 (G2-B3), 9 (A2-C4); white-key notes only; prefer 0, 5, 9; each difficulty needs one at the song start; shift about one bar before the first out-of-range note; avoid shifting for a single note or chord and keep at least a bar between shifts |
| Expert | up to 4-note chords within an octave (12 semitones); sustains followed by 1/16 gap (single to single or into a chord containing it) or 1/8 gap (chord to chord or non-complementary note); lane shifts optional |
| Hard | 2- and 3-note chords within a 7th (11 semitones); avoid jumps larger than a 7th (else double the space); sustains as Expert except after big jumps; remove solo/glissando/trill markers and unneeded lane shifts |
| Medium | quarter-note space between gems; sustains pulled back a quarter (under 3/16 becomes a 16th); 2-note chords within a 6th (9 semitones) or reduce to one note; avoid jumps beyond a 6th; **no lane shifts** (all in one 10th, 16 semitones) |
| Easy | about a half-note space between notes; sustains like Medium; **no chords**; avoid jumps beyond a 5th (7 semitones); no lane shifts; range same as Medium |
| Solo | 115 (G7), same start and end as the solo notes |
| Glissando lane | 126 (F#8), Expert only, white notes evenly spaced, usually at least a quarter note long, not over the first note |
| Trill | 127, two-note trills only (3+ notes break the game) |
| Animation | PART ...ANIM_RH / _LH in C2-C4; the centre octave is shared by hands; copy the Expert Pro Keys part into RH as a base |
| BRE | use only note 120 in PART REAL_KEYS_X |

---

## 5. Vocals and harmonies

### 5.1 PART VOCALS note numbers

| Item | Value | Status |
|---|---|---|
| Pitched notes | 36 (C1... per Harmonix naming) to 84; **avoid 84** ("will not show up correctly in Blitz") | VERIFIED [VOC] |
| Phrase marker (P1) | 105; P2/versus 106 (not used in Magma docs) | 105 VERIFIED [VOC]; 106 [NATH] |
| Overdrive | 116 (copy of the phrase marker, must align exactly with it) | VERIFIED [VOC] |
| Percussion, displayed/playable | 96 (C6) | VERIFIED [VOC] |
| Percussion, not displayed (sample only) | 97 (C#6) | VERIFIED [VOC] |
| Range shift | note 0 (C-2); its length sets the shift speed | VERIFIED [HARM] |
| Lyric shift | note 1 (C#-2), use rarely | VERIFIED [HARM] |
| Vocal animation text events | `[play]`, `[intense]`, `[mellow]`, `[idle]`, `[idle_intense]`, `[idle_realtime]` | VERIFIED [VOC] |
| Percussion animation events | `[tambourine_start]` / `_end`, `[cowbell_start]` / `_end`, `[clap_start]` / `_end` (on PART VOCALS; one type per song) | VERIFIED [VOC] |

### 5.2 Lyric syntax

| Symbol | Meaning | Status |
|---|---|---|
| `-` at end of a syllable | joins to the next syllable of the same word (`Hel- lo`) | VERIFIED [VOC] |
| `=` at end | joins and shows a literal hyphen (`Ex= Girl- friend`) | VERIFIED [VOC] |
| `+` as the lyric of an extra note | continues the same syllable on a new note, drawn as a connecting line; for slides, bends, trills. Needs a gap between notes or it renders as a separate lyric-less note. For a mid-word case the dash stays on the syllable (`Thun- der- + struck`) | VERIFIED [VOC] |
| `#` at end | non-pitched (talky), standard scoring; place the hyphen before it (`in-# de-#`). Do not mix pitched and non-pitched syllables within a word | VERIFIED [VOC] |
| `^` at end | non-pitched, **more lenient** scoring; use for phrases of only 1-3 short syllables or soft/glide consonants (w, y) | VERIFIED [VOC] |
| `%` at end of the last lyric of a phrase | range divider: splits the static-HUD pitch range there (static HUD only, for ranges wider than about 2-2.5 octaves) | VERIFIED [VOC] |
| `$` | on HARM2/HARM3 only: hide this lyric (only one of the two parts can show text); on HARM1/PART VOCALS it is simply stripped | VERIFIED [HARM], [NATH] |
| `§` | two words sung on one syllable (Spanish authoring); Alt+0167 | VERIFIED [HARM] |
| `*`, `/`, `_`, `<...>` | other symbols from the community spec (`/` splits a static phrase, `_` = space, `<...>` action text) | UNVERIFIED [NATH] |

Text conventions ([VOC], [LYR], [REV-V], VERIFIED):
- Capitalise the **first syllable of every phrase** (hard rule, flagged in review), proper nouns, words after `!` or `?` mid-phrase, and acronyms such as CIA.
- No commas, periods or quotation marks. Periods only inside abbreviations (A.M., U.S.S.R.). `?` and `!` allowed, used sparingly (exclamation only for much louder delivery).
- Spell numbers out as words. Use Merriam-Webster (then dictionary.com) syllable breaks; stay consistent. Contractions are split `It- 'd`, `Should- n't`. Glottal stops get extra syllables (`i-is`).
- Each tube = one syllable. Compound words keep real hyphens (Jack-in-the-box).
- Harmony exception: when HARM2/3 lyrics differ and offset, capitalisation follows each line's own sentence (see [LYR]).

### 5.3 Timing, spacing and phrases

| Rule | Status |
|---|---|
| Vocals are not grid-quantised. Use 1/64 snap (C3), 1/128 below about 90 BPM; harmonies quantise to 1/64. | VERIFIED [VOC], [HARM] |
| Dry and wet stems should be aligned; 30-40 ms offset is acceptable. | VERIFIED [VOC] |
| Each note needs a lyric event at exactly its start. | VERIFIED [VOC] |
| Never place two notes with no gap. A gap at least a 64th is needed so same-pitch syllables do not merge and slides draw. Larger gap = slower slide. | VERIFIED [VOC], [CM] |
| If the last tube of a phrase is pitched and the next phrase starts non-pitched: leave a **16th (four 64ths)** between them (RB3 combo bug). | VERIFIED [VOC] |
| Phrase marker starts on or before the first note and ends on or after the last note. **Minimum length: a quarter note**; shorter triggers the Magma "Vocal Phrase Overlap"/"Confused by vocal phrase overlap" error. Keep a 64th-128th gap between phrase edges and note tubes where possible. | VERIFIED [VOC], [ERR] |
| End phrase markers on a strong beat (quarter or eighth) where possible; the phrase boundary is drawn at the exact end of the marker note in RB3. | VERIFIED [HARM] |
| Phrase length: about one breath; about 2 measures in mid-tempo songs; maximum is whatever lyrics fit the static HUD (test on 4:3). No maximum number is given; never make a whole chorus one phrase. | VERIFIED [VOC], [REV-V] |
| An overdrive-deploy window appears automatically where the gap between phrases exceeds **600 ms**. | VERIFIED [VOC] |
| Note tubes cover the vowel: leave out leading/trailing consonants (include the end of a loud, long consonant like "sh"/"s" at the start so it does not feel late). Note-on timing must be precise; note-off less so. Skip vibrato and tiny lead-ins. | VERIFIED [VOC] |
| Octave: author in the same octave as the original singer. | VERIFIED [VOC] |
| Phrase overlaps (overdubbed words): usually drop the last word of the first phrase. | VERIFIED [VOC] |
| Author the part you would sing along to; be consistent across repeats (do not chart lead in chorus 1 and harmony in chorus 2); when singers trade lines you may include both. Author the most prominent part, not the hardest. | VERIFIED [VOC], [CM] |
| Non-pitched: keep a whole word one way; avoid mixing in a phrase, group a few syllables; ensure "Awesome" is reachable on all phrases containing talkies. | VERIFIED [VOC], [REV-V] |
| Lead-in rules: none specific beyond the 2.5 s gem rule in 1.3 (not stated for vocals). | UNVERIFIED |
| Vocal parts cannot be authored during a BRE; do not author the last phrase if it overlaps the BRE. | VERIFIED [OD] |
| Melisma: use `+` notes with gaps for each pitch change; do not chart every slide or vibrato. Spoken/rap parts: `#`/`^` talkies. Call and response and gang vocals: no specific Harmonix rule found beyond HARM1 phrase coverage below. | VERIFIED (melisma) / **not found** for rap, gang vocals |

### 5.4 Percussion sections

- Tambourine, cowbell or handclap; only one type per song; Magma chooses the sample. Notes 96 (playable) and 97 (non-playable). VERIFIED [VOC], [MAGMA].
- Put percussion inside phrases (about **2 measures per phrase**); do not make the whole section one phrase. Entire tambourine section under a single phrase marker in harmony mode (PART VOCALS only; not in HARM tracks). Leave at least a measure between singing and percussion. Skip percussion at song starts, and when the mood does not fit. VERIFIED [VOC], [HARM], [CM].
- No percussion in harmonies. VERIFIED [HARM].

### 5.5 Harmony tracks

| Item | Rule | Source |
|---|---|---|
| HARM1 | Lead part (blue); usually similar to PART VOCALS but **may differ**. Phrase markers here drive scoring for **all** harmony notes, so they must cover every HARM2 and HARM3 note. Best method: copy PART VOCALS phrases then extend them. | [HARM] VERIFIED |
| HARM2 | Red line (high part in 3-part songs). Phrase markers required but do not affect scoring; they control static-lyric shifts and must cover all HARM3 notes. Usually copy HARM1's. | [HARM] VERIFIED |
| HARM3 | Gold line (middle/low), 3-part songs only. **No phrase markers.** | [HARM] VERIFIED |
| Block harmonies | Give all parts exactly the same timing, even if the audio differs slightly. | [HARM] VERIFIED |
| Overdrive | Author on PART VOCALS and HARM1; they must be identical because of an RB3 bug. HARM2/3 take theirs from HARM1. | [HARM], [OD], [NATH] VERIFIED |
| Lyric sharing | When HARM2/3 sing different words at the same time, hide one using `$`. | [HARM] VERIFIED |
| `vocal_parts` in songs.dta | number of vocal parts (1, 2, 3); should not exceed 3. | [CUSTPROJ] VERIFIED |
| Which harmony gets which singer when singers trade lead | not found | NOT FOUND |

### 5.6 Other vocal metadata

- Vocal gender (male/female) is set in Magma for the PART VOCALS/HARM1 singer. VERIFIED [MAGMA], [CUSTPROJ].
- Scroll speed Normal or Fast (Fast if the HUD is crowded); guide pitch volume -10.0 to 0.0 (default -3.0). VERIFIED [MAGMA].
- Vocal tonic note and scale (`vocal_tonic_note` 0=C, 1=D... no accidentals; `song_tonality` 0 major, 1 minor) in DTA: VERIFIED [CUSTPROJ]. Any MIDI scale event: not found.

---

## 6. Difficulty reductions: where each rule lives

Reduction rules are written into the instrument sections above. Quick map:
- Guitar/bass: 2.4 (Expert to Hard to Medium to Easy), source [GB], [CM], [REV-G].
- Drums: 3.3, source [DR], [CM], [REV-D].
- 5-lane keys: section 4, source [K5].
- Pro keys: section 4, source [PK].
- Vocals: no reductions (authored once; difficulty changes pitch leniency only). VERIFIED [VOC].
- Workflow: author Expert first, copy down an octave, simplify; keep removals consistent across the song; remove markers and lane shifts (solo/glissando/trill) from Hard and below on pro keys. VERIFIED.

---

## 7. Overdrive and unison conventions

All VERIFIED [OD] unless noted.

| Rule | Value |
|---|---|
| Note | 116 on guitar, bass, drums, keys, vocals |
| Meaning | Unison = overdrive phrases placed together on guitar, bass and drums (keys too where present); the band bonus. Vocals are never part of a unison. |
| Authoring | A phrase is either single-instrument or a full unison. Do not make partial unisons (e.g. guitar+bass but not drums on the same measure) except: omit a sparse instrument (usually keys), which is allowed; a 2-instrument unison is non-standard and needs justification. Overdrive phrases must not overlap other overdrive phrases except in a unison. |
| Length | about **one measure** (shorter for pickups or breaks). Vocals: cover a whole phrase (can cross barlines). |
| Frequency (instruments) | about **1 per 40 beats** (every 10 measures in 4/4; 2/4: 20 measures; 3/4: 13; 5/4: 8; 6/4: 6-7; 7/4: 5-6; for others count beats with the BEAT track). Unison count about **half** the overdrive count. Subtract bars where the instrument is idle. |
| Frequency (vocals) | 1 per **5 phrases** |
| End of song | no unison in roughly the last 12 measures; no overdrive in the last 8 measures |
| Spacing | evenly spread, not clustered; zoom out and check symmetry |
| Drum interplay | none on the same measure as a fill, never touching a fill, never a fill-ending crash as the first note; max 4 in a drum solo (2 after a unison) |
| Keys | KEYS and REAL_KEYS_X must match |
| Vocals | PART VOCALS and HARM1 must match; place on repeating melodies consistently; each phrase must have a usable deploy window; no more than 4 overdrive phrases before the first possible activation |
| Gold stars | check 4-player gold-star feasibility; extra overdrive for very short songs is allowed. [REV-N] |
| Identical across difficulties | not stated on the pages read. Standard practice and Magma's own phrasing ("every Overdrive phrase has at least one note per difficulty", forum snippet) imply lower difficulties must have at least one gem in every phrase. UNVERIFIED |

BRE: lanes 120-124 (all five), `[coda]` required at the start, final hit after the lanes required on all difficulties for guitar/bass/drums/keys (without it the BRE score does not count), animation notes still required, no vocals, nothing overlapping its start or end. VERIFIED [OD], [REV-G], [REV-D].

---

## 8. songs.dta fields

[DTA+] (Rock Band 3 Deluxe additions, VERIFIED): `(author 'x')`, `(strings_author 'x')`, `(keys_author 'x')`, `(loading_phrase 'text')`, and `(game_origin ...)` which requires `(Version 30)`. Full origin list: hmxmilohax/rock-band-3-deluxe `_ark/dx/locale/dx_locale_sources.dta` (not opened).

Core fields ([CUSTPROJ], VERIFIED unless noted; the page itself warns some info may be inaccurate):

| Field | Values |
|---|---|
| `name`, `artist`, `album_name`, `album_track_number`, `year_released` | string / number |
| `song_id` | number or songname symbol, unique |
| `format` | page lists it as unknown (example 10); `version` usually 1; (RB3 DX needs `Version 30` for game_origin) |
| `vocal_parts` | 0-3 |
| `vocal_gender` | `male` or `female` |
| `song_scroll_speed` | ms, default recommended **2300**; smaller scrolls faster (UNVERIFIED reading of "Fast" in Magma) |
| `anim_tempo` | `kTempoSlow` (<100 BPM, value 16), `kTempoMedium` (100-160, 32), `kTempoFast` (>160, 64), or a number. Numeric mapping UNVERIFIED (search snippet of a Haskell DTA library) |
| `bank` | `sfx/tambourine_bank.milo`, `sfx/cowbell_bank.milo`, `sfx/handclap_bank.milo` |
| `drum_solo` seqs / `drum_freestyle` seqs | cue lists, e.g. `(kick.cue snare.cue tom1.cue tom2.cue crash.cue)` and `(kick.cue snare.cue hat.cue ride.cue crash.cue)` |
| `preview` | start and end, ms; no more than 30 s (Magma previews are always 30 s) |
| `song_length` | ms (Magma: longest wav excluding dry vocals) |
| `rating` | 1 family friendly, 2 supervision recommended, 3 mature, 4 unrated |
| `game_origin` | e.g. `rb1`, `rb1_dlc`, `rb2`, `rb2_dlc`, `rb3_dlc`, `lego`, `ugc_plus`, `ghwt` (RB3 DX list is longer) |
| `tracks`, `pans`, `vols`, `cores`, `crowd_channels` | audio channel assignments (0-based) |
| `rank` | per instrument: `drum`, `guitar`, `bass`, `vocals`, `keys`, `real_guitar`, `real_bass`, `real_keys`, `band`; 0 = not present |
| `vocal_tonic_note`, `song_tonality` | 0 = C, 1 = D, ...; 0 major / 1 minor |

- Magma-side limits: title 99 chars, artist and album 74; track number 1-100; art ends up 256x256 24-bit bmp; text limited to listed Latin characters. Guide pitch volume range -10.0 to 0.0, default -3.0. Audio quality above 3 will not load on Wii/PS3. VERIFIED [MAGMA].
- Magma audio prerequisites: wav, 44.1/48 kHz (dry vocals 16 kHz mono), 16 or 24 bit. VERIFIED [MAGMA], [MIDI].
- Difficulty dots: Warmup, Apprentice, Solid, Moderate, Challenging, Nightmare, plus Impossible (devil head). Rate on Expert parts; band rating usually an average. VERIFIED [MAGMA], [REV-N].
- `tuning_offset_cents`, `guide_pitch_volume`, `encoding`, `sub_genre` valid lists, `genre` list: **not found** in any page I could read. Search snippet only: `tuning_offset_cents` is a rarely used pitch-reading offset (UNVERIFIED); `guide_pitch_volume` is a float (UNVERIFIED).

### Rank tier cutoffs (CONFLICTING, UNVERIFIED)

Tier 1 (0 dots / Warmup) starts at 1, tier 7 is Impossible. `rank_index_min 1`, `rank_index_max 7` per a forum snippet.

| Source | Instrument | Tier lower bounds (Warmup...Impossible) |
|---|---|---|
| [CUSTPROJ] page (read, table labelled minimums per tier) | drums | 1, 133, 169, 208, 294, 349, 401 |
| | guitar | 1, 145, 194, 247, 301, 354, 406 |
| | bass | 1, 166, 220, 259, 298, 349, 401 |
| | vocals | 1, 139, 180, 220, 259, 298, 373 |
| | band | 1, 159, 219, 274, 328, 383, 454 |
| | keys, real_* | TBD in the source |
| RGW forum post (search-tool summary, page not retrievable) | guitar | 1, 139, 176, 221, 267, 333, 409 |
| | drums | 1, 124, 151, 178, 242, 345, 448 |
| | vocals | 1, 132, 175, 218, 279, 353, 427 |
| | bass, keys, real_*, band | listed in the post but not captured |

The two sets disagree. Pick one deliberately, or compute a value and verify the displayed dots in game. For custom songs: [CSC] rubric (diff 0-6, with example songs) is a usable calibration for judging Expert difficulty. UNVERIFIED.

---

## 9. Magma / validator checklist

Each item is a check you can re-implement. V = VERIFIED on the cited page.

**File-level**
1. Ticks per quarter == 480. [ERR] V
2. Every required track has a Track Name meta event at tick 0 (not a generic text event) and is not muted; required tracks per table 1.2. [ERR, MIDI] V
3. PART DRUMS has drum mix events `[mix 0..3 drumsN...]`; N matches the stems; no `easy`/`easynokick` variants. [MIDI, DR] V
4. At least one instrument track present (or all KEYS tracks); if PART KEYS exists, all four REAL_KEYS tracks exist. [MIDI, MAGMA] V
5. PART VOCALS and HARM1 each have at least one lyric, one note and one phrase marker. [MIDI] V
6. EVENTS contains `[music_start]`, `[music_end]`, `[end]`, in that order, `[end]` last. [MIDI, ERR] V
7. No events of any kind (notes, text, tempo, time sig) after `[end]` on any track. [ERR, CM] V
8. BEAT: notes 12/13 only, one 12 at each measure start, the rest 13, last note exactly one beat before `[end]`, no beat notes after `[end]`. [MIDI] V
9. At least one practice section; they must be text events (not lyrics); names from the 2,511-entry list; the five autogen sections present (intro, verse, chorus, bridge, outro) if VENUE is empty. [PRC] V
10. Venuegen: LIGHTING and CAMERA tracks muted, otherwise "Got a text event, but had no current track". [ERR] V
11. Every gem (all instruments, all difficulties) at or after 2.50 s into the song, or the build fails; warn between 2.50 and 3.50 s. [ERR] V
12. No tempo marker density above one per beat (advice). [MIDI] V
13. Crowd event present near the start; `[crowd_noclap]` before the last note (advice). [MIDI, CM] V

**Per-instrument gem checks (guitar, bass, keys)**
14. Each difficulty has at least 1 gem. Every lane used on Expert is used at least once on each lower difficulty. [GB, MIDI] V
15. No overlapping notes; chord members share start and end; singles/chords end before the next starts. [GB] V
16. Sustain gaps at least 1/32 (use 1/16); sustains only where longer than a dotted 8th (over 100 BPM) or 8th (under); no note shorter than 1/64; non-sustained notes at most 1/16. [GB] V
17. Hard: no 3-note chord, no G-O chord. Medium: no 3-note, no G-B, G-O, R-O. Easy: no chords. Expert: no 3-note chord containing both G and O. [GB, CM] V
18. Forced-HOPO notes (Medium 77, Easy 65) not present on Medium or Easy. Forced-strum notes (Medium 78, Easy 66) are allowed and normal there: the Harmonix corpus covers about 100 % of Medium/Easy guitar and bass gems with strum spans (docs/CORPUS_FINDINGS.md §1; the reducer writes them). Force markers span exactly the notes they affect. [GB, corpus] V (corrected 2026-12-30: [GB] read as "no force markers at all" contradicts every Harmonix chart)
19. Solo 103 / overdrive 116 / BRE 120-124 / tremolo 126 / trill 127: markers cover gems at the marker's difficulty; Hard lanes use velocity 41-50; lower velocity gives a "note spacing" error. [GB, DR] V
20. Keys: overdrive in KEYS equals REAL_KEYS_X; pro keys lane-shift only on white notes; each difficulty has one at start; none on Medium/Easy; ranges 48-72; chord limits per difficulty. [OD, PK] V

**Drums**
21. Medium: no kick/snare between right-hand timekeeping gems; no 3-limb hits. Easy: no gem coincident with a kick. Hard: no kicks in original-performance fills; crashes on one colour. [DR, REV-D] V
22. Tom markers 110/111/112 cover only matching gems. Fills 120-124 not in solo sections and not overlapping rolls (126/127). [DR] V
23. Fills must not touch overdrive phrases; no unison on the same measure as a fill. [OD] V

**Vocals / harmony**
24. Phrase marker at least a quarter note, covering its notes; no overlapping phrases ("Vocal phrase overlap" error). [VOC, ERR] V
25. Every note has a lyric at its exact start; note spacing at least about a 64th; 16th gap between pitched end and non-pitched start across phrases. [VOC] V
26. First syllable of each phrase capitalised; no commas/periods/quotes (other than abbreviation periods); numbers written out. [VOC, LYR, CM] V
27. Overdrive 116 aligned exactly with the phrase marker; identical in PART VOCALS and HARM1. [VOC, HARM] V
28. HARM1 phrases cover all HARM2/HARM3 notes; HARM2 phrases cover all HARM3 notes; HARM3 has none. [HARM] V
29. No vocal notes inside BRE. [OD] V
30. Percussion events and notes: one type per song, 2-measure phrases. [VOC] V
31. Dry vocal audio must match note pitches (Phase-3 "Weights Compiler Failed"); dry vocal 16 kHz mono. [ERR, MIDI] V (audio side; not a MIDI check)

**Ending / BRE**
32. `[coda]` present if BRE lanes exist; final hit after the BRE lanes on all difficulties for all four instruments; nothing overlapping BRE edges; no sustains after it. [OD, REV-G] V

---

## 10. What I could not find / open problems

- Allowed BPM range and a formal tempo-on-track-0-only rule from Harmonix (only forum reports of a roughly 300 BPM ceiling).
- Exact RB3 HOPO tick threshold (170 vs 161 vs 160); docs say only "within a 1/16th note".
- Whether Magma requires overdrive phrases to be identical across difficulties (docs do not say). Expected: at least one gem per difficulty inside each phrase.
- Fastest allowed note spacing per difficulty as a number (docs use tempo-relative heuristics only).
- Which drum animation notes Magma/Onyx auto-generates, and Onyx behaviour when pro keys are missing.
- Mapping between pitch and a vocal "tonic"/scale MIDI event (only DTA fields found).
- Harmonix rules for rap/spoken parts beyond the `#`/`^` convention, call-and-response, gang vocals, and which harmony line gets which singer.
- Valid genre and sub_genre symbol lists, `encoding`, `tuning_offset_cents` and `guide_pitch_volume` semantics, and authoritative rank cutoffs for keys/real_* (sources conflict). The C3 "Subgenre Descriptions" page was not in the page index reachable here.
- Per-field `format`/`version` meaning for RB3 customs (`Version 30` is only required for game_origin on Deluxe).
- Official page for lead-in beyond [MIDI] and [ERR] (those two agree: 2.5 s hard floor, 3 s recommended).
- The wiki has a separate `Venue_Autogeneration` and `RBN2_Camera_And_Lights` page; I did not read them in detail (venue content is optional for the stated use).
