# RB3 Custom Factory — design (v1)

Turns one local audio/media file into a playable Rock Band 3 custom for a modded PS3
(BLUS30463 + Rock Band 3 Deluxe): guitar, bass, drums, keys, vocals (+ harmonies), four
difficulties each, built with Onyx and installed over FTP/webMAN.

## 0. Ground rules

- **Input is a local media file the user supplies** (`input/`). Songbook can stage the user's
  uploads or import files from an explicitly shared Drive folder before ingestion. Nothing is
  looked up or downloaded. Lyrics come from a user-supplied file (`--lyrics`, `Track.lyrics.txt`,
  or a `lyrics.txt` alone with one recording), an embedded lyrics tag, or from
  speech recognition on the user's own file. Never print lyric text to stdout/logs/reports beyond
  counts and timings (lyrics live only in the song's own working files). Covers are generated
  (`rb3f cover`) unless given explicitly; images next to the audio are never adopted.
- **One song, one folder, one song ID.** A queue request for a song that already exists in
  `songs/` or on the console is linked to it (`rb3f.catalog.link_request`); finished and
  hand-arranged songs are never rebuilt by a request.
- **Console safety.** Every tool here that uses the PS3's FTP goes through `rb3f/consolelock.py`
  (`tmp/ps3_install.lock` with owner token + heartbeat, per-holder pause flags, waiting marks).
  Only a lock whose owner process is no longer running (pid gone, or reused by a process with
  another start time) is ever taken over; a lock without an owner record, written by older
  tools, counts as dead after 20 minutes without a refresh. A holder that finds its lock gone
  stops between whole files. The song installers (`rb3f deploy`, `sheets approve`,
  `batch_songs.py --install`) check a copy of the package and of its chart with
  `rb3f/installcheck.py` (validation, package, chart unchanged since the build, end-of-song check)
  under the lock and install exactly that copy; `rb3f vocals-ab` installs its comparison packages
  the same way, holding the lock for the whole set. A git worktree of the factory keeps its own
  data root but uses the main checkout's lock (`consolelock.lock_dir()`): there is one console.
  Songbook installs are approved on the factory PC (`rb3f sheets approve`), never by the
  hosted site. `rb3f/connected.py` lists what the hosted site may see (`HOSTED_SONG_FIELDS`,
  `HOSTED_PLAYTEST_FIELDS`); a playtest's play id is keyed (`corpus/playtests.key`), not a hash of
  a folder, shortname or song ID.
- **Charts must be fun, not literal.** Rhythm follows what is audible in the instrument's stem;
  lane choices follow contour, are consistent for repeated riffs, and move enough to stay
  interesting. Previous attempt ("STRUM auto-chart") mapped detected notes rigidly and felt
  mechanical — we are replacing that with: analysis -> algorithmic baseline -> motif-level
  arrangement -> validator -> AI charter/reviewer edits through a text tab format.
- Every stage is a pure function of files on disk, re-runnable, and writes JSON other stages read.

## 1. Environment (facts, verified)

| Thing | Value |
|---|---|
| Project root | the checkout (`rb3f.config._project_root`); `R:\` when a `subst` drive maps to it (Windows long paths are disabled: use the short drive for a checkout under a long path) |
| Python | `R:\.venv\Scripts\python.exe` (CPython 3.11, torch 2.5.1+cu124, numpy<2, scipy, librosa 0.11, soundfile, mido, pyyaml, cryptography). Install with `uv pip install --python R:\.venv\Scripts\python.exe ...`. Extra isolated envs, if a tool conflicts, go in `R:\envs\<name>` and are called via subprocess. |
| Run convention | `R:\.venv\Scripts\python.exe -I -m rb3f <cmd>` (isolated mode; package is installed editable). Never `cd` into data folders to run Python. |
| GPU | RTX 2070, 8 GB VRAM (no bf16 — use fp16/fp32). 16 GB RAM, i7-9700. One GPU job at a time. |
| Onyx | `R:\tools\onyx\onyx.exe` (20261111). `onyx unwrap x.mid.edat --to x.mid`, `onyx unwrap x.mogg --to x.ogg`, `onyx import`, `onyx build`, hidden `onyx debug song.yml gen/target/<t>/rb3-ps3.pkg`, `onyx pkg`, `onyx edat`, `onyx midi-text`. See `research/onyx_toolchain.md`. |
| ffmpeg | not on PATH; use the `imageio-ffmpeg` wheel's binary (wrapper in `rb3f/config.py`). |
| PS3 | address in `config.yaml`, webMAN MOD FTP :21 (anonymous) + HTTP :80. Game dir `/dev_hdd0/game/BLUS30463`. The FTP server cannot handle aborted transfers: always read/write whole files. **Only the build/deploy module may talk to the PS3, and only the orchestrator runs writes.** |
| Research | `research/rb3_authoring_reference.md` (rules, cite it), `research/autochart_survey.md` (models), `research/onyx_toolchain.md`, `research/rb3dx_ps3_install.md`, `research/rb3_practice_sections_all.txt` |
| Reference corpus | `corpus/library.json` (185 installed customs, 115 Harmonix-authored), decrypted charts in `corpus/mid/*.mid` (184). Audio for three of them in `corpus/ps3_raw/USRDIR/<FOLDER>/songs/<short>/<short>.mogg`: *Mess* (previous STRUM auto-chart, the A/B baseline), *Starman* (multitrack, keys, harmonies), *You're Welcome* (human-charted Moana number — closest style reference for the first target song). |

## 2. Layout and ownership

```
rb3f/
  config.py        paths, config.yaml, ffmpeg/onyx locations        [core]
  dta.py           songs.dta reader (done)                           [core]
  timing.py        TempoMap: seconds<->ticks, bars/beats             [core]
  model.py         Chart dataclasses + chart.json (de)serialisation  [core]
  midi_io.py       RB3 MIDI <-> model                                [core]
  tab.py           text tab view / apply                             [core]
  corpus_profile.py corpus statistics                                [core]
  cli.py           `python -m rb3f ...`                              [core owns; others add subcommands in their own files via register()]
  audio/           ingest.py separate.py beats.py transcribe.py drums.py sections.py chords.py   [audio]
  vocals/          lyrics.py notes.py harmony.py                     [vocals]
  chart/           fivelane.py drums.py reduce.py overdrive.py events.py pipeline.py            [chart]
  validate.py      hard rules + fun metrics                          [chart]
  build.py         Onyx project + PKG                                [build]
  ps3.py           FTP/webMAN deploy, library scan                   [build]
  consolelock.py   the one-console-user lock + pause flag            [build]
  installcheck.py  checks before any install (QA, package, end of song) [build]
  sheets.py        Google Sheets queue/library                       [later]
  approvals.py     Songbook install requests, approved on this PC    [later]
docs/              DESIGN.md, CHARTER_GUIDE.md, CORPUS_FINDINGS.md
songs/<slug>/      one working folder per song (see §3)
corpus/            reference data + profile.json
scripts/           one-off operational scripts (PS3 mirror/backup/install)
```
Agents edit only files in their own area; propose changes to shared contracts in their report
instead of editing another area's files.

## 3. Per-song working folder and JSON contracts

```
songs/<slug>/
  song.json                 metadata + stage status
  audio/source.<ext>        the user's file, untouched
  audio/mix.wav             44.1 kHz 16-bit stereo, padded (see beatgrid) + >= 4 s trailing silence
  stems/{drums,bass,guitar,keys,vocals,backing}.wav   padded identically to mix.wav, same length;
                            these six sum (approximately) to mix.wav. Also stems/vocals_lead.wav,
                            vocals_backing.wav, and any extra analysis stems under stems/extra/.
  analysis/beatgrid.json    analysis/stems.json   analysis/notes_<part>.json   analysis/drums.json
  analysis/sections.json    analysis/chords.json  analysis/vocals.json
  chart/chart.json          THE chart (source of truth, all parts and difficulties)
  chart/history/            snapshots before each automated/agent edit
  onyx/                     generated Onyx project (song.yml, notes.mid, links to stems, cover.png)
  qa/report.json            validator output
  dist/<slug>.pkg
```

**song.json**: `{slug, title, artist, album, year, genre, sub_genre, vocal_gender, song_id, author,
source_file, cover (path or null), lyrics_source ("file"|"asr"|"none"), stages: {name: {done, at, notes}}}`

**beatgrid.json** (all times are seconds in *padded* audio):
```
{"duration": 215.30, "pad_seconds": 4.10, "tail_silence": 4.0,
 "beats": [{"t": 0.0, "bar": 1, "beat": 1, "synthetic": true}, ...],   # strictly increasing, t[0] == 0.0 exactly
 "time_signatures": [{"bar": 1, "num": 4, "den": 4}],
 "music_start": 4.10, "music_end": 208.9,                               # first/last audible music
 "confidence": {"overall": 0.0-1.0, "low_spans": [[t0, t1, "reason"]]}}
```
Rules: bar 1 beat 1 is at t = 0; beats are extrapolated backwards at the opening tempo to fill
the count-in (`synthetic`), and forwards past the end of the audio; the first real downbeat of
the music lands on a bar line, at bar >= 3 and t >= 3.0 s (Magma: no gems before 2.5 s, 2-bar
count-in). Beats continue >= 4 bars after `music_end`.

**stems.json**: per stem `{rms_db, active_ratio, active_spans:[[t0,t1]]}` and the **routing**:
`{"guitar": {"stem": "guitar", "fallback": false, "why": "..."}, "bass": ..., "keys": ..., "drums": ..., "vocals": ...}`.
Every instrument always gets a playable part: keys <- piano, else `other` (strings/brass/mallets/
synths), else upper guitar voicings; bass <- bass, else low roots of guitar/keys; guitar <- guitar
(incl. ukulele/acoustic), else other/piano; drums <- drums stem (hand percussion counts), else a
groove synthesised from rhythmic onsets of the other stems.

**notes_<part>.json** (part in guitar,bass,keys): `{"stem": "...", "notes": [{"t", "dur", "pitch" (MIDI), "vel" 0-1}],
"onsets": [{"t", "strength" 0-1}], "polyphony_hint": "mono"|"poly"}` — raw transcription, *not* quantised.

**drums.json**: `{"hits": [{"t", "cls", "vel" 0-1}], "classes": [...], "kit": "kit"|"percussion", "class_map_note": "..."}` with
`cls` in `kick, snare, hihat_closed, hihat_open, tom_high, tom_mid, tom_low, ride, crash, perc_low, perc_mid, perc_high`.
For non-kit percussion, cluster onsets into perc_low/mid/high consistently across the song.

**sections.json**: `{"sections": [{"t0","t1","label" (intro|verse|prechorus|chorus|bridge|solo|interlude|outro|break), "group" (int: same group = same musical material), "energy" 0-1}]}`.

**chords.json**: `{"key": "F major", "chords": [{"t0","t1","label" ("F", "Dm", "N")}]}`.

**vocals.json**: `{"lead": {"phrases": [{"t0","t1","words":[{"text","t0","t1","syllables":[{"text","t0","t1","pitch" (MIDI float or null),"voiced": bool}]}], "spoken": bool, "singer_hint": str|null}]},
"backing": {"notes": [{"t","dur","pitch","conf"}]}, "lyrics_source": "..."}`.

**chart.json** (ticks, 480 per quarter note):
```
{"tpq": 480, "tempo_map": [[tick, bpm]], "time_signatures": [[tick, num, den]],
 "events": {"music_start": tick, "music_end": tick, "end": tick, "coda": null},
 "sections": [[tick, "prc_verse_1"]],                     # names from research/rb3_practice_sections_all.txt
 "parts": {
   "guitar"|"bass"|"keys": {"kind": "five",
       "diffs": {"X": [[tick, dur, "GY", ""]], "H": [...], "M": [...], "E": [...]},   # lanes subset of GRYBO; flags: "h" force hopo, "s" force strum
       "overdrive": [[tick, dur]], "solos": [[tick, dur]], "trills": [], "tremolos": []},
   "drums": {"kind": "drums",
       "diffs": {"X": [[tick, "KRy"]], ...},              # K kick, R snare, Y/B/G cymbals, y/b/g toms
       "overdrive": [[tick, dur]], "fills": [[tick, dur]], "solos": [], "mix": "drums0"},
   "vocals": {"kind": "vocals", "phrases": [[tick, dur]],
       "notes": [[tick, dur, pitch|null, "lyric", flags]],   # flags: "#" talky, "^" lenient talky, "+" slide continuation
       "overdrive": [[tick, dur]], "percussion": [tick, ...]},
   "harm2", "harm3": same shape as vocals without phrases (HARM1 = vocals)
 }}
```
`dur` for a non-sustained gem is 0 in chart.json (the MIDI writer emits a 1/32 note); sustains carry
their real length. `midi_io.write()` is the only thing that knows RB3 note numbers.

## 4. Text tab format (how AI charters read and edit a chart)

`python -m rb3f tab show <slug> --part guitar --diff X --bars 17-24 [--analysis]` prints, and
`python -m rb3f tab apply <slug> edits.rbtab` replaces exactly the bars present in the file.

```
@part guitar X
# bar 17  verse_1  4/4  bpm 126.0  chords: F . | C .
#  on : 9 . . . | 7 . 3 . | 8 . 8 . | 6 . . .        (stem onset strength 1-9 on this grid)
#  pc : c . . . | f . a . | g . g . | e . . .        (pitch class of strongest transcribed note)
17 | G . . . | GY - - . | R . R . | Y . . . |
```
- One line per bar: `<bar> | beat | beat | ... |`. Tokens inside a beat divide it evenly, so a beat
  may hold 1, 2, 3, 4, 6, 8, 12 or 16 tokens (4 = sixteenths, 3 = triplets).
- Token = `.` (nothing), `-` (previous gem's sustain continues through this slot), or a gem:
  five-lane `G R Y B O` letters combined (`GY`); drums `K R Y B G` + toms `y b g` combined (`KY`, `Rg`).
  Optional suffix `^` forced HOPO, `!` forced strum. `!` is normal on Medium/Easy (Harmonix
  covers every Medium/Easy guitar/bass gem with strum markers; the reducer writes it); `^` is
  rejected there.
- `show` prints exactly what is in the chart and `apply` writes exactly what the text says: a
  plain token has no sustain; a `-` run sustains to the next non-`-` slot (stopping a 1/16 before
  a following gem). `=N` gives a sustain's exact length in ticks (`G=600`), used by `show` only
  where a `-` run cannot say it; `apply` rejects a `-` run that disagrees with `=N`. `@+N` /
  `@-N` (five-lane and drums) puts a gem N ticks after / before its slot, for gems off every
  grid. Full token reference: `docs/CHARTER_GUIDE.md` "Tool reference".
- `#` lines are comments (the analysis view) and are ignored on apply. Apply validates token
  counts and lane legality for the difficulty and rejects the whole file on any error, saving a
  snapshot to `chart/history/` first (`--dry-run` shows counts and warnings only).
- Vocals use a list form instead: `17 | 1.00 0.50 C4 "syl-" | 1.50 0.50 D4 "la" |` (beat position,
  length in beats, pitch, lyric token); phrases as `@phrase 17.1 - 18.3`.
- **Markers** (`rb3f marks show|apply|unison`, `rb3f/marks.py`): overdrive, solo, trill/tremolo
  and drum fill/roll/swell lanes as `@marks <part>` blocks of `<kind> <start> - <end>` lines
  (`bar.beat[.frac]` or `t<tick>`), with gem counts per difficulty and unison partners as
  comments. `apply` replaces the kinds present in the block and rejects the file when a new or
  moved marker breaks a rule (a phrase with no gem on some difficulty, overlapping markers, a
  phrase overlapping a *different* phrase on another part, fill rules). `unison <slug> A B
  [--apply]` lines one span up across parts.
- **Provenance** (`rb3f/provenance.py`): `chart.json extra.provenance[part][diff] = {by, at,
  sig}` records who last wrote each difficulty (`generator`, `reducer`, `tab`); a signature that
  no longer matches means a script or merge changed it (`edited`). `chart --only-reduce` keeps
  `tab`/`edited` difficulties unless `--force`; `scripts/merge_arranged.py` carries the records.
- **Partial chart runs**: `chart --only <part>` (rebuild one part; refuses over hand-written
  difficulties without `--force`), `--only-reduce <part>` (H/M/E from the current Expert),
  `--only-overdrive <part>` (re-place one part's phrases, drums also its fill lanes, around the
  other parts' unisons; gems untouched except that thin phrases on reducer-written difficulties
  get gems back), `--only events` (practice sections from `analysis/sections.json`). None of
  them moves `[end]` or touches another part.

## 5. Pipeline stages (CLI)

```
rb3f new <media-file> --title T --artist A [--album --year --genre --cover img --lyrics lyrics.txt
         --vocal-gender male|female]
rb3f separate <slug>      # stems (+ lead/backing vocals, drum pieces if available)
rb3f beats <slug>         # beat/downbeat tracking, padding, beatgrid.json; pads mix + stems
                          # (refuses on a hand-arranged song unless --force-arranged)
rb3f analyze <slug>       # stems.json routing, notes_*.json, drums.json (+ drum_stem_onsets.json),
                          # sections.json (no lyrics yet), chords.json
rb3f vocals <slug>        # lyrics (file or ASR) -> alignment -> pitch -> vocals.json
rb3f sections <slug>      # sections.json again, now using lyric repetition (= analyze --only sections)
rb3f chart <slug>         # baseline charter: chart.json for every part + reductions + OD + events
rb3f tab show|apply ...   # AI charter / reviewer edits (gems)
rb3f marks show|apply|unison ...   # overdrive / solo / lane markers
rb3f validate <slug>      # qa/report.json; exit 1 on any hard error
rb3f build <slug>         # Onyx project -> dist/<slug>.pkg (only if validate passes)
rb3f deploy <slug>        # FTP upload + webMAN install + library update
rb3f run <slug> [--from STAGE] [--through STAGE] [--force-arranged]
```
`run` order: separate -> beats -> analyze -> vocals -> sections -> chart -> validate -> build. On a
hand-arranged song (`chart/notes_*.md` or `chart/review.md`) `run` and `scripts/batch_songs.py`
skip `beats` and `chart` unless `--force-arranged`. `song.json vocal_gender_source: "user"` marks
a stated singer gender (`new --vocal-gender`, queue `vocal_gender`); `rb3f vocals` only guesses
when none is set, and `validate` warns (`vocal_gender_guessed`) while a guess is in use.

## 6. Charting approach

1. **Quantise to the beat grid** per bar: choose straight (16ths) or triplet grid by fit; snap
   onsets within tolerance; drop weak detections; density targets come from `corpus/profile.json`
   percentiles for the chosen difficulty tier, not from raw detector output.
2. **Motifs**: bars (or 2-bar units) whose quantised rhythm + pitch-interval pattern match are one
   motif; chart each motif once and stamp it everywhere, so repeated riffs are identical.
3. **Five-lane lanes**: relative pitch within a phrase (same pitch = same colour inside a phrase;
   ascending = rightwards), wrapping windows (G-R-Y / R-Y-B / Y-B-O) when range exceeds 5; chords:
   strong polyphonic hits become 2-note chords whose root lane follows the chord root's pitch
   order in the progression; reserve 3-note chords for accents; strummed patterns alternate
   chord / single-note or bass-note/chord shapes by accent so long repeated-chord passages still
   move; sustains only on held notes (>= ~1 beat) with a 1/16 gap before the next gem.
4. **Drums**: map classes to lanes (kick K, snare R, hats Y, ride B, crash G, toms y/b/g; for
   hand percussion: low K, sharp mid R, high short Y, pitched mids b/g). Regularise to the
   section's dominant 1-2 bar groove, keep real deviations as fills, crashes on section starts,
   max two hands + kick, no impossible crossovers. Fill lanes + overdrive per §7.
5. **Reductions** X -> H -> M -> E follow the Harmonix rules in the authoring reference *and* the
   measured corpus ratios (which metric positions survive, lane compression, chord simplification).
6. **Overdrive / solos / sections / BEAT / EVENTS** generated last, identical across difficulties.
7. **AI charter pass** (an agent per instrument) reads `tab show --analysis`, rewrites weak bars
   motif by motif (boring drones, awkward shapes, missed accents, sections that deserve a signature
   pattern), then a reviewer agent audits the flagged bars from `validate`.

## 7. Validation (hard errors block the build)

Structure: 480 TPQ; all parts present with all four difficulties; no gem before 2.5 s (warn < 3 s);
`[end]` is the last event in the file on every track; last BEAT note exactly one beat before
`[end]`; BEAT has 12 on downbeats / 13 otherwise; >= 1 practice section with valid names (aim for
intro/verse/chorus/bridge/outro coverage); audio at least 2 s longer than `[end]`; unique numeric
`song_id` (checked against `corpus/library.json`; ours come from 1950000000-1999999999).
Five-lane: no overlaps; sustain gaps; Easy no chords; Medium <= 2-note chords, no G+B / G+O / R+O;
Hard no 3-note chords, no G+O; Expert 3-note chords never contain both G and O; overdrive present,
~1 phrase per 40 beats, none in the last 8 bars.
Drums: Easy never kick + pad; Medium no 3-limb hits; never > 2 pads at once; fills never touch
overdrive and end on a bar line.
Vocals: pitches 36-84; every note inside a phrase; phrase >= a quarter note; lyric on every note;
first syllable of a phrase capitalised; no , . " in lyrics; Latin-1 only; gaps >= 1/64 between notes.
Fun metrics (warnings + numbers for the reviewer): longest identical-gem run vs corpus p90, lane
entropy, per-section density vs corpus percentiles, motif consistency, sync error of gems vs stem
onsets (median |ms|), percentage of gems with no audible onset nearby.

## 8. Build / deploy facts

Verified by running Onyx (details and the exact recipe: `docs/BUILD_NOTES.md`):
- Onyx project: `song.yml` + `notes.mid` + stems + `cover.png`; build the PS3 PKG with the hidden
  target `onyx debug song.yml gen/target/rb3/rb3-ps3.pkg` (plain `onyx build` only makes Xbox
  CONs). Use Onyx >= 20261111 (earlier builds made PS3 songs hang at the end).
- **Onyx cannot build under `R:\`**: it resolves the `subst` alias back to the 180-character real
  path and fails on MAX_PATH. `rb3f build` copies the project to a short real directory
  (`%TEMP%\rb3fb\<slug>\`) and builds there. A 4-minute song builds in about 40 s.
- We must author: Expert gems for every part, vocals/harmonies, real practice-section names.
  Onyx + bundled Magma generate: H/M/E reductions when a lower difficulty is absent, BEAT,
  `[music_start]`/`[music_end]`/`[end]`, drum mix events, drum/keys animations, venue, lipsync, and
  pro-keys tracks (as an unplayable rank-0 placeholder). We still write our own reductions, BEAT
  and events so the chart is what we validated; Onyx's reducer is the fallback and the benchmark.
- With `magma: require` any Magma error fails the build in about a second (use it; `try` packages
  an invalid chart anyway). Gems before 2.5 s are **not** rejected: Onyx silently pads the whole
  song by a second, so our validator must enforce the lead-in itself.
- Genre and sub-genre must be RB3 symbols that belong together, or Onyx falls back to `other`.
- Folder name on the console: `"O" + hash + TITLE + ARTIST`, ASCII letters/digits, uppercase,
  27 characters; the hash depends on song-id, title, artist and target options (not on the MIDI or
  audio). `build.json` records the folder read back from the built PKG; deploy uses that.
- Song IDs: a third-party custom already sits at 1962600299, so allocation starts at 1962600300.
- Deploy: upload PKG to `/dev_hdd0/packages/`, then `GET http://<ip>/install.ps3/dev_hdd0/packages/<file>`
  (installs and deletes the PKG). The console must be on the XMB.
