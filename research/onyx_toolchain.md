# Onyx toolchain research (as of 2026-12-29)

Method: GitHub REST API (releases, trees) plus raw source of mtolly/onyx `master`, read in full where cited.
**Nothing was executed or downloaded as a binary** (source text only). So every behaviour below is VERIFIED *from source*, not from a run.
Source base: `https://github.com/mtolly/onyx/blob/master/haskell/packages/onyx-lib/src/Onyx/` (abbrev. `SRC/`). Line numbers are from master fetched 2026-12-29 and may drift.

---------------------------------------------------------------------
## 1. Latest release

- VERIFIED (API `https://api.github.com/repos/mtolly/onyx/releases`): latest = tag `20261111`, published 2026-11-12T06:37:53Z. Prior: 20261016, 20261011-1, 20251011, 20240928.
- Windows assets (VERIFIED, sizes in bytes from API):
  - GUI installer/exe: `onyx-20261111-windows-x64.exe` (69,463,054) -> https://github.com/mtolly/onyx/releases/download/20261111/onyx-20261111-windows-x64.exe
  - **CLI zip**: `onyx-command-line-20261111-windows-x64.zip` (62,681,577) -> https://github.com/mtolly/onyx/releases/download/20261111/onyx-command-line-20261111-windows-x64.zip
- VERIFIED from packaging script `haskell/package-cli` (https://github.com/mtolly/onyx/blob/master/haskell/package-cli): the Windows CLI package is a folder `win/` containing `onyx.exe` (built from the `onyx-cli` target), the needed `*.dll`s, `onyx-resources/` (this includes the bundled Magma exes and `pkg-contents/rb3`), LICENSE/CHANGES/CREDITS. I did not open the zip itself, so exact top-level layout inside the zip is UNVERIFIED (script strongly implies `onyx.exe` + `onyx-resources\`).
- The GUI exe (`onyx-...-windows-x64.exe`) also accepts CLI args: VERIFIED `onyx-exe-toolkit/src/Main.hs` (https://github.com/mtolly/onyx/blob/master/haskell/packages/onyx-exe-toolkit/src/Main.hs): no args -> GUI; `open ...` -> GUI; anything else -> `commandLine argv`. But as a GUI-subsystem binary it may not show console output, so use the CLI zip. (Console-subsystem behaviour of the GUI exe: UNVERIFIED.)
- Invocation: `onyx.exe <command> [files] [--options]`; `onyx.exe --help` prints the list; `onyx.exe <command> --help` prints per-command help (VERIFIED, `SRC/CommandLine.hs` ~L1942-1970).
- Release notes 20261111 (VERIFIED, release page): Spanish l10n; **"Fixes a bug where the Ogg Vorbis output's end page caused looping songs to end incorrectly on RB PS3. A Quick Convert flag can fix existing moggs."** (relevant to PS3); other items are not RB-PS3 related. Use >= 20261111 for PS3 output.
- Wine check only runs on non-Windows (Main.hs). On Windows Magma is run natively (`Harmonix/Magma.hs` `withWin32Exe`, VERIFIED).
- License: README says GPL v3 (VERIFIED via README text; GitHub API reports `license: null`).
- Docs are thin: README has no CLI usage; `doc/onyx.md` is a "NOT FINAL, WORK IN PROGRESS" feature blurb; the `build` command text itself says "This is not documented yet" (VERIFIED). **Source is the real documentation.** No wiki.

---------------------------------------------------------------------
## 2. CLI commands (from `SRC/CommandLine.hs`)

Global options (`optDescrs`, ~L1975): `--target T`, `--plan P`, `--to PATH`, `--2x PATH`, `--game {rb3,rb2}`, `--separate-lines`, `--in-beats/--in-seconds/--in-measures`, `--match-notes`, `--resolution N`, `--speed X`, `--rb2-version`, `--wii-no-fills`, `--wii-mustang-22`, `--wii-unmute-22`, `--venuegen`, `--index N`, `-h/--help`, `--crypt`, `--bin-sources`.

Listed commands (commandList=True): `import build web-player reaper pro-keys-hanging stfs mogg encrypt-mogg-rb1 u8 milo encrypt-gh-fsb fsb pak pkg edat port-gh-ps3 extract unwrap midi-text midi-merge bin-to-dta dta-to-bin chart-to-midi elite-to-pro fix-mogg ch-combine js xma dolphin-midi install-ark scoring amp-pack gh-pack coop-max-scores make-qb make-wor-database test-rb3-venue to-xma2` (some hidden: `debug`, `midi-text-git`, `add-track`, `import-audio`, `lipsync-midi`, `lipsync-gen`, `lipsync-track-gen`, `scoring`...). Note **`magma-check` is in `_oldCommands` = dead/not registered** (VERIFIED, L1563). There is **no Quick Convert (RB pack/platform-convert) CLI command** (only `ch-combine` for Clone Hero) - Quick Convert is GUI-only (`Onyx/QuickConvert/RockBand.hs` is called from the GUI; no CLI hook found).

### 2.1 Import PS3 RB3 customs -> Onyx project
`onyx import <path> [--to <outdir>] [--index N]` (L472-486, VERIFIED).
- `<path>` = file or folder (default `.`). Output dir default `<path>_import` (created with `createDirectoryIfMissing False`, so parent must exist), contains `song.yml`, `notes.mid`, audio etc. (copy of the temp import project).
- Folder detection (`Import.hs` ~L440-470, VERIFIED): a folder with `songs/songs.dta` (or `songs/gen/songs.dtb`) is imported as "Rock Band Extracted". So point it at the installed `USRDIR/<FOLDER>` (the dir that *contains* `songs/`). A dir holding many songs in one songs.dta yields several importables; choose with `--index N` (0-based, assigned when >1 song; and output name gets `_N`).
- `.pkg` input: `Import.hs` `foundPKG/foundPS3` (L262-285, VERIFIED) loads the PS3 pkg, **auto-decrypts every .edat** via `getDecryptedUSRDIR` -> `tryDecryptEDATs`, which derives the klic from the top-level folder inside USRDIR and the content ID in the edat header (`PlayStation/PKG.hs`: game ID must be an RB title id, e.g. BLUS30050/BLUS30463; RAP needed only for license type 2 and looked up in `onyx-resources/raps/<contentID>.rap`).
- **GOTCHA (VERIFIED, `Import/RockBand.hs` L171-179): importing a *loose folder* does NOT decrypt `.mid.edat`.** If `<short>.mid` is absent and `<short>.mid.edat` doesn't start with `MThd` it fails: "Found .mid.edat but it's encrypted (unsupported for folder import)". Workaround = decrypt first with `unwrap` (below), which writes `<short>.mid` next to the edat; the importer prefers `<short>.mid`.
- **Encrypted .mogg**: folder import just wraps the mogg as `file-mogg` in a MoggPlan (`ImpRB.hs` ~L636-656); no decryption at import time. Decryption happens at audio use/build via `moggToOggFiles` (native C++ VorbisReader in `onyx-moggcrypt`). Which encryption versions are supported: UNVERIFIED (the `.cpp` was not read; Build.hs has `decryptSilent` option = treat undecryptable audio as silence; `decryptMOGGIfNewerThan` comments mention versions > 0x10 for RB3 being force-decrypted).
- Cover art `*_keep.png_ps3` and `.milo_ps3` are picked up by import (tries xbox, ps3, wii suffixes) (VERIFIED, ImpRB.hs L190-210). Milo is parsed for lipsync (`loadFlatMilo`).

Recommended per-song recipe for an installed folder `USRDIR/FOLDER/songs/short/short.mid.edat`:
```
copy USRDIR\FOLDER  ->  work\FOLDER       (keep the folder NAME; klic depends on it)
onyx unwrap work\FOLDER\songs\short\short.mid.edat          # -> work\FOLDER\songs\short\short.mid
onyx import work\FOLDER --to work\FOLDER_proj
```
(`unwrap` for `.edat`: `CommandLine.hs` L1235-1250 VERIFIED: output = path minus `.edat`; **package dir = 3 levels above the file**: `<pkg>/songs/<song>/<file>.mid.edat`; so don't flatten the path.) Multi-song folders: loop `unwrap` over each edat, then `import --index`.

### 2.2 Standalone utilities (all VERIFIED in CommandLine.hs)
| Task | Command |
|---|---|
| decrypt mid.edat | `onyx unwrap in.mid.edat --to out.mid` (needs `.../FOLDER/songs/x/in.mid.edat` path) |
| decrypt mogg -> ogg | `onyx unwrap in.mogg --to out.ogg` (any encryption the native reader supports) |
| png_ps3 -> png | `onyx unwrap in.png_ps3 --to out.png` (decodes Harmonix image) |
| decrypt Neversoft fsb/bink | `unwrap in.fsb.xen`, `unwrap in.bik` |
| encrypt edat | `onyx edat <content-id> <klic> file-in [--to out.mid.edat]`; content-id like `UP8802-BLUS30463_00-FOLDERNAME`; klic = 32 hex, or `rb-FOLDERNAME` (derives RB klic), or `neversoft`. "the output filename affects encryption" (name goes in the header) |
| ogg -> unencrypted mogg | `onyx mogg in.ogg [--to out.mogg]` (type 0x0A) |
| mogg RB1 encrypt (0x0B, required for PS3 RB3) | `onyx encrypt-mogg-rb1 in.mogg --to out.mogg` |
| fix old C3 keymask mogg | `onyx fix-mogg in.mogg [--to out.mogg]` |
| extract pkg (decrypts edats) | `onyx extract in.pkg [--to dir]` (default `<pkg>_extract`) |
| extract milo | `onyx extract in.milo_ps3 [--to dir]` (default `<milo>_extract`) |
| repack milo | `onyx milo dir [--to out.milo_xbox]` (output is named `.milo_xbox` by default; PS3 milo repack variant not confirmed) |
| make pkg | `onyx pkg <content-id> <folder> --to new.pkg` e.g. `UP0006-BLUS30050_00-RBSTILLALCCF005D`. NOTE it re-wraps only files ending `.PS3` (Neversoft) into edats; it does **not** create RB `.mid.edat` - for RB use the build output instead |
| MIDI <-> text | `onyx midi-text file.mid` -> `file.midtxt`; `onyx midi-text file.midtxt` -> `file.mid` (format: https://github.com/mtolly/midiscript) |
| MIDI merge (retempo) | `onyx midi-merge base.mid tracks.mid [pad\|drop N] --to out.mid` |
| dta bin<->dta (Amplitude) | `bin-to-dta`, `dta-to-bin` |
| lipsync (hidden) | `onyx lipsync-gen in.mid [--game rb3]` writes `_solovox.lipsync`, `_harm1..3.lipsync`, `_empty.lipsync`; `lipsync-track-gen in.mid`; `lipsync-midi` |
| venue test | `onyx test-rb3-venue song.anim in.mid --to out.mid` |
| open a "reaper project" | `onyx reaper <song.yml>` -> `notes.RPP` |

`unwrap`'s `--to` is honoured per input only when 1 file is given (it maps over many files with the same `--to`).

### 2.3 Build a project / PS3 output (IMPORTANT)
`onyx build [song.yml] --target <name> --to <out>` (L490-510 + `buildTarget` L397-426, VERIFIED).
- **`build` for an `rb3` target ALWAYS builds `gen/target/<name>/rb3con` (Xbox 360 STFS CON), regardless of the `--to` extension. There is no PS3 branch for RB3/RB2 in `build`** (only GH3/GH5/RR check for `.pkg`). So `onyx build --target rb3 --to x.pkg` would just copy a CON under a .pkg name. Do not use it for PS3.
- PS3 outputs exist in the build rules (`Build/RockBand.hs` L652-696, VERIFIED): `gen/target/<name>/rb3-ps3/` (loose folder tree: `songs/songs.dta`, `songs/<short>/<short>.mogg`, `<short>.mid.edat`, `gen/<short>_keep.png_ps3`, `gen/<short>.milo_ps3`) and `gen/target/<name>/rb3-ps3.pkg`. These are reachable from the CLI only through the hidden **`debug`** command: `onyx debug song.yml gen/target/<name>/rb3-ps3.pkg` (`debug` = `onyx debug mysong.yml file1 [file2 ...]`; builds the named intermediate files and logs "Done! Created files:" with full paths; the `gen/` prefix is rewritten to the real gen folder `gen-<exe mtime>-<yaml mtime>` in `Build.hs` ~L400-412). This is how the GUI does it too (`Import.hs` `buildRB3PKG`, `buildRB3LoosePS3`). I read the code path but **did not run it - UNVERIFIED in practice.** Output lands under `<yaml dir>/gen-*/target/<name>/rb3-ps3.pkg`; copy from there (the printed path).
- PS3 folder name / content ID (VERIFIED): `makePS3Name (hashRB3 ...)` in `Build/Common.hs` L85: `"O" + <hash> + title + artist`, ASCII alnum only, uppercased, truncated to 0x1B (27) chars. Content ID = `UP8802-BLUS30463_00-<that folder name>` (`onyx-npdata/.../NPData.hs` `rb3CustomMidEdatConfig`, comment: "actually this probably doesn't have to be the same"). Klic = `MD5("Ih38rtW1ng3r" + FOLDERNAME + "10025250")` (NPData.hs L245-246) - **same scheme Nautilus uses** (Nautilus PS3Converter.cs L1355). pkg is made with `makePKG` and also bundles `onyx-resources/pkg-contents/rb3`. **The folder name is not user-configurable** (no yaml key found); it derives from song hash + title + artist. `label` (target key) is a title *suffix*, not the content ID.
- PS3 specifics in build (VERIFIED, RockBand.hs L664-690): numeric `song_id` on PS3 DTA (`makeRB3DTA ... True`), mid is edat-encrypted when `ps3-encrypt: true` (default true), mogg: if type byte `0x0A` it is re-encrypted as `0x0B` ("PS3 RB3 can't play unencrypted moggs"), else copied as-is; art `cover.png_ps3`; milo copied; no weights.bin/pan for RB3.
- **Multi-song PS3 pack**: no CLI path found. The GUI "Multiple songs"/"Quick Convert" builds packs (`QuickConvert/RockBand.hs` header: "Create packs from songs; change platform 360<->PS3"). Pipeline workaround: build each song's loose `rb3-ps3` folder via `debug`; you would then have to merge `songs.dta` entries and `songs/` dirs under one `USRDIR/<FOLDER>` yourself and re-encrypt every `.mid.edat` with the *new* folder name (klic depends on folder name): `onyx edat UP8802-BLUS30463_00-<FOLDER> rb-<FOLDER> in.mid --to <short>.mid.edat` then package (`onyx pkg` does not do RB edats, so you would need to write the pkg another way). Max songs per pack: UNVERIFIED (no limit found in QuickConvert source; SectionsMinimal comment in Project.hs L1107 mentions an "end screen crash if too many sections" in album-style RB3 targets).

### 2.4 Auto-generation (VERIFIED in `Build/RB3CH.hs`, `Reductions.hs`, `Build/RockBand.hs`)
Applied automatically at build for RB3 targets when the thing is absent:
- BEAT track generated from time signatures if no BEAT track (`basicTiming`, RB3CH.hs ~L194-200).
- `[end]` (placed after the later of last MIDI event / audio end + 4 beats, min 30.05 s), `[music_start]` (min 2 beats), `[music_end]` (= end - 2), crowd events, `[coda]`passthrough (RB3CH.hs L164-224, L478-505).
- Reduced difficulties Hard/Medium/Easy for 5-fret (`gryboComplete`, uses `orIfNull`: a difficulty is only generated if the authored one has <= 5 note groups), drums (`drumsComplete`/`drumsReduce`), pro keys (`pkReduce`), pro guitar (`protarComplete`).
- Pro keys from basic keys (white keys placeholder, `F.keysToProKeys`), auto lane ranges (`completeRanges`), keys->mood.
- Mood events (`makeMoods`) for drums/guitar/vox when absent; drum mix events (`setDrumMix`); `[idle]`/`[play]` etc.; BACKING events from drums if absent (RB3CH.hs L487-500).
- `PART VOCALS` from harmonies; fix of lyric positions, `fixNotelessOD`, `fixBrokenUnisons`, overdrive unison handling (`Overdrive.hs`).
- Lipsync `.milo`: auto-generated from vocal tracks (`autoLipsync ... englishSyllables`) unless `lipsync-rb3` sources are given (RockBand.hs ~L587-640). English syllable table only. If no vocal part: empty lipsync milo.
- Drum animations: RockBand.hs comment L~420 says "We already generate moods and drum animations ourselves" (VERIFIED comment), but I did not read the generator itself - treat drum animation quality as UNVERIFIED.
- Venue/camera/lighting: if `global.autogen-theme` is set (default is `Just DefaultTheme`!), venue is produced by **Magma's MIDI export** and merged (RockBand.hs L~425-455: Onyx takes lighting/postproc/camera from user MIDI if present else from Magma export); if `autogen-theme: null` -> black venue. Magma setting `require` (default) fails the build when Magma errors; `try` falls back to a black venue; `disable` = black venue always. Onyx also has its own `VenueGen.hs` (`buildCamera`, `buildLighting`) and `--venuegen` import flag (converts to Onyx's VENUEGEN tracks) - not fully read, UNVERIFIED.
- 2x bass pedal: `drums.kicks: 1|2|both`; 1x version generated from 2x chart (`Drums/OneFoot.hs`; `doc/onyx.md` "1x Bass Pedal reduced version of a 2x Bass Pedal drums chart"). `label-2x` adds "(2x Bass Pedal)" to title.
- 5-fret -> drums conversion: NOT found (UNVERIFIED/likely absent). There is `elite-to-pro` (drums) only.
- Tempo legalisation: `legal-tempos: true` (default) pads/adjusts tempos into Magma-legal 40-300 BPM (adds audio padding).
- You must still author: expert charts for every part, vocal notes+lyrics (+ phrases), sections (`[section ...]` events; if only one section it is dropped with a warning), audio stems, art. Anything else can be auto-filled but quality is "starting base".

---------------------------------------------------------------------
## 3. song.yml schema (from `SRC/Project.hs`; VERIFIED unless noted)
Top level (`asStrictObject "SongYaml"`, L1713): `metadata`, `global`, `audio`, `jammit`, `plans`, `targets`, **`parts` (required)**. Strict objects: unknown keys are errors.

- `metadata` (L~984-1030): `title, title-jp, artist, artist-jp, album, genre, subgenre, year, file-album-art, track-number, comments[], key, author, rating (Family Friendly|Supervision Recommended|Mature|Unrated), preview-start, preview-end (seconds number, "m:ss.mmm", "prc_chorus" section, or "measure|beats"), languages[], convert, rhythm-keys, rhythm-bass, cat-emh, expert-only, cover, difficulty, loading-phrase`. Missing title/artist/genre/year/author emit warnings. Defaults: preview = a `chorus`/`verse` section else middle, 30 s.
- `global`: `file-midi` (default `notes.mid`), `file-midi-original`, `file-song-anim`, `autogen-theme` (null = black venue; default DefaultTheme), `anim-tempo` (slow|medium|fast|int), `background-video`, `file-background-image`.
- `audio`: map name -> `{file-path, md5, frames, commands[], rate, channels (default 2)}` | `{expr: ...}` | `{samples: {group-polyphony, group-crossfade}}`. Audio found by md5/frames via preferences audio dirs (`prefAudioDirs`).
- `plans`: map name -> **standard plan** `{song, parts: {<part>: expr | {kick,snare,toms,kit}}, crowd, comments, tuning-cents, file-tempo}` (audio expressions like `mix: [..]`, `pad: [secs, name]`, `only:`, `channels:` ...) or **mogg plan** `{file-mogg, mogg-md5, parts: {part: [channel idx] | {kick,snare,kit}}, crowd: [idx], pans[], vols[], karaoke, multitrack, tuning-cents, file-tempo, decrypt-silent}` (`pans`/`vols` required). Mogg plan = how an imported song's existing mogg is reused. Full audio-expression grammar is in `Onyx/Audio.hs` (not read: UNVERIFIED).
- `parts`: map partname (`guitar bass drums keys vocal` etc.) -> `{grybo{difficulty,hopo-threshold(170),fix-freeform,sustain-gap(60),smooth-frets,detect-muted-opens}, ghl, pro-keys{difficulty,fix-freeform}, pro-guitar{difficulty,hopo-threshold,tuning,fix-freeform,tones,picked-bass}, drums{difficulty, mode: 4|5|pro|real|elite (default pro), kicks: 1|2|both, fix-freeform, kit, layout, fallback, ...}, vocal{difficulty, count: 1|2|3, gender: male|female, key, lipsync-rb3{sources:[...], member-2/3/4}}, mania}`. Difficulty = `N` (tier 1-7), `{tier: N}` or `{rank: N}`.
- `targets`: map name -> `{game: rb3, ...}`. RB3 fields (L1160-1192): common `{speed, plan, title/artist/... overrides (metadata keys), label, label-2x, start, end, sections}` + `2x-bass-pedal, song-id (default auto symbol; int allowed), harmonix, magma (require|try|disable|true|false), guitar, bass, drums, keys, vocal (part names), ps3-encrypt (true), legal-tempos (true), encoding (UTF8|Latin1)`. Other games: rb2, ps, gh1.., rs, dtx, pg, rr.
- Not found in schema: sample-rate field for RB output (audio is resampled by Onyx; RB3 mogg rate requirement 44.1k handled internally - UNVERIFIED), silence handling (silent parts are generated automatically; magma uses dummy-mono/stereo wavs - see RockBand.hs L~215), explicit PS3 folder/content-id keys (none).

### Minimal realistic example (modelled on real files; NOT executed)
Real example in the wild, VERIFIED present: https://raw.githubusercontent.com/mtolly/onyxite-customs/master/songs/alex-skolnick-trio/tom-sawyer/song.yml (uses `targets: rb3: {game: rb3, label: (O)}` and a 1-plan, drums-only part). Many others under https://github.com/mtolly/onyxite-customs/tree/master/songs (646 `song.yml` files in repo tree).
```yaml
metadata:
  title: My Song
  artist: My Band
  album: My Album
  genre: rock
  subgenre: alternative
  year: 2024
  author: me
  file-album-art: cover.png     # 256x256+ square PNG/JPG
  preview-start: prc_chorus_1   # or seconds, e.g. 45.0
audio:
  backing: {file-path: backing.wav, channels: 2}
  drums:   {file-path: drums.wav,   channels: 2}
  bass:    {file-path: bass.wav,    channels: 2}
  guitar:  {file-path: guitar.wav,  channels: 2}
  vocal:   {file-path: vocals.wav,  channels: 2}
plans:
  main:
    song: backing
    parts:
      drums: drums
      bass: bass
      guitar: guitar
      vocal: vocal
parts:
  drums:  {drums: {mode: pro, kicks: 1, difficulty: 3}}
  bass:   {grybo: {difficulty: 3}}
  guitar: {grybo: {difficulty: 4}}
  vocal:  {vocal: {count: 1, gender: male, difficulty: 3}}
global:
  autogen-theme: null           # black venue; avoids dependence on Magma venue export
targets:
  rb3:
    game: rb3
    magma: require              # or try / disable
    ps3-encrypt: true
```
Whether the audio-expression shorthand `song: backing` (a bare audio name) is accepted: the expression parser is in Audio.hs (UNVERIFIED), but the real example above uses `mix:`/`pad:` objects and `parts: {…: grybo: {}}`; named string references are the documented basic form in `doc/plans-audio.txt` (UNVERIFIED). Ask Onyx itself: `onyx import-audio a.wav b.wav --to proj` generates a valid starter `song.yml` (L1390, VERIFIED) with audio-1.. entries and a plan named `plan` with `song: {Named audio-1}`.

---------------------------------------------------------------------
## 4. Validation and failure behaviour
- Magma IS run (VERIFIED): `Harmonix/Magma.hs` copies bundled `magma-v2/MagmaCompilerC3.exe` (https://github.com/mtolly/onyx/blob/master/haskell/resources/magma-v2/MagmaCompilerC3.exe, in repo resources) to a temp dir and runs `-export_midi project.rbproj out.mid` natively on Windows (Wine elsewhere). Called once per RB3 target (`pathMagmaExport`). With `magma: require` (default) any Magma error aborts and the error text is appended with advice to disable Magma in Preferences. So Magma's own checks (notes vs [end], overlapping, vocal phrase problems, tempo limits, section names, etc.) are what you get; Onyx does not reimplement them. A full RBA compile (`runMagma`) exists but is used only for the `magma` RBA output target, not the CON/PS3 path.
- Onyx's own pre-fixes (warnings, not failures): music_start too early, only one practice section dropped, section renames for Magma, tempo legalisation, noEarlyMood, fixNotelessOD, fixBrokenUnisons, lyric position fixes. Notes after `[end]` / missing BEAT: [end]/BEAT are auto-generated if missing; behaviour when authored `[end]` precedes notes is Magma's check (UNVERIFIED specifics).
- `checkDefined songYaml` in `shakeBuild` rejects undefined audio/plan references (VERIFIED call, body not read).
- Exit codes (VERIFIED `Main.hs`): success = 0; failure prints `ERROR!` + message stack to **stderr** and `exitFailure` = exit code 1. Logs go to stdout; success prints `Done! Created files:` + paths. No finer-grained codes.
- Build caching: Shake; output dir `gen-<exe mtime>-<yaml mtime>` is recreated whenever the exe or song.yml mtime changes (full rebuild) - CI note.

---------------------------------------------------------------------
## 5. Known limitations / gotchas for PS3
1. `onyx build` cannot emit PS3 for RB3 (above); use `debug ... rb3-ps3.pkg`.
2. Folder-import cannot decrypt `.mid.edat`; use `unwrap` first; path must keep `<FOLDER>/songs/<short>/` for klic.
3. PS3 pkg/folder name and content ID are derived (`O<hash><TITLE><ARTIST>` <= 27 chars; `UP8802-BLUS30463_00-<FOLDER>`); same-song rebuilds with different title/artist/target hash produce different folder names (and thus different klic). Song hash `hashRB3` includes the target; GUI builds randomise `song-id` per build (`randomRBSongID`), CLI uses the yaml `song-id` (default auto symbol; for PS3 a number is generated from the hash: RockBand.hs L921 shows that for RB2 path). Set an explicit integer `song-id` for stable IDs (UNVERIFIED that RB3 PS3 honours it as-is).
4. PS3 mogg must be 0x0B (RB1 style) - Onyx does that for 0x0A moggs. Moggs of other types are copied unchanged. Pre-20261111 builds had a looping end-page bug on PS3.
5. rating: Unrated(4) is rewritten to 2 on PS3 in the RB2 code path (RockBand.hs L913-914; "Unrated causes it to be locked on PS3"). For RB3 PS3 check the DTA output (UNVERIFIED).
6. Importing songs whose moggs are encrypted with unsupported types fails at audio load unless `decrypt-silent: true`.
7. RB3 Deluxe vs vanilla: no code distinguishing them found; `harmonix: true` only sets `game_origin` dta field.
8. No CLI for multi-song PS3 packs (GUI only).

---------------------------------------------------------------------
## 6. Alternatives / complements
| Tool | URL | License | Maintained | Use in pipeline |
|---|---|---|---|---|
| Nautilus (now `NemosNautilus/Nautilus`; `trojannemo/Nautilus` redirects) | https://github.com/NemosNautilus/Nautilus | MIT (API) | Yes (push 2026-12-25) | WinForms GUI. VERIFIED `Program.cs`: args are only GUI-mode switches (`-help`, `-creator`, `-pack`, `-quickpack`, ...) that open forms; **no headless batch CLI found**. Has PS3Converter (decrypt/encrypt edat w/ klic `MD5("Ih38rtW1ng3r"+folder+"10025250")`, same as Onyx) - can be used as a manual cross-check, not automated. Needs runtime binaries from Releases (`nautilusFREE.dll`, `KV.bin`). |
| Magma C3 Roks Edition | (C3 forum release, not verified) | closed | legacy | Windows .exe; Onyx already bundles Magma v1/v2 (`haskell/resources/magma-v1|v2`). `MagmaCompilerC3.exe project.rbproj out.rba` / `-export_midi` is CLI-callable (VERIFIED from Onyx's invocation). Use for independent validation if desired. UNVERIFIED: C3 Roks edition URL/version. |
| LibForge | https://github.com/maxton/LibForge | LGPL-3.0 | No (last push 2021-02) | RB4/PS4 + Fuser formats; **not relevant** to RB3 PS3. |
| themethod3 | https://github.com/DarkRTA/themethod3 | GPL-3.0 | push 2025-05 | Rust; documents/implements MOGG (de)crypt (found via search; README not read, UNVERIFIED capability). Candidate for a Python-free mogg decryptor. |
| RB-Tools (AddyMills) | https://github.com/AddyMills/RB-Tools | GPL-3.0 | Low (2023-10) | Python; DTA-related conversion (PS4 songdta -> songs.dta). Not edat/mogg. |
| wii-rockband3-scripts | https://github.com/parannoyed/wii-rockband3-scripts | GPL-3.0 | No (2020) | Python; basic DTA parser (ported from C# CON-Tools). |
| DtxCS | https://github.com/InvoxiPlayGames/DtxCS | no license in API | push 2026-05 | C# DTA/DTB parser/serializer (readable+encrypted dtb). |
| dtab (Hackage) | https://hackage.haskell.org/package/dtab | (Hackage) | - | Haskell DTA/DTB lib (Onyx's author). |
| midiscript | https://github.com/mtolly/midiscript | none stated | No (2016) | MIDI <-> text; Onyx's `midi-text` is its integrated version. |
| C3 CAT (C3 Automation Tools) | forum thread https://rhythmgamingworld.com/forums/topic/c3-automation-tools-2/ | (not verified) | community | REAPER Python 2.7 script: auto-reductions (with chord translation), animations for all instruments, sustain fixes. Per forum users drum reductions/animations are flaky ("starting base"). Onyx's built-in reductions largely supersede for automation. Search-snippet based, UNVERIFIED beyond that. |
| rbtools / CON-Tools | https://github.com/RBTools/CON-Tools | none | No (2017) | C# CON/STFS and DTA parser (basis of C3 tools). |
| Python edat decrypt | none found | - | - | No Python EDAT lib found. Implement yourself: klic = MD5("Ih38rtW1ng3r"+FOLDER+"10025250") (VERIFIED, NPData.hs L245) + NPDATA decrypt (ps3 `make_npdata`/`ungenerate` algorithm; Onyx wraps C code in `onyx-npdata`), or simply shell out to `onyx unwrap`. |

---------------------------------------------------------------------
## 7. Could NOT confirm
- Contents/top-level layout of the CLI zip (script suggests `onyx.exe` + dlls + `onyx-resources`).
- That `onyx debug song.yml gen/target/<t>/rb3-ps3.pkg` works end-to-end (source-only).
- Whether bare audio-name strings are valid in plan expressions (see Audio.hs) and the exact expression grammar.
- Which mogg encryption versions the native reader accepts; behaviour with RB3 Deluxe-only features.
- Drum animation / VENUEGEN generator details; exact Magma checks list.
- Max songs per PS3 pack; any CLI for packs.
- Magma C3 Roks Edition URL; C3 CAT license/repo; Nautilus additional hidden CLI (only Program.cs read).
- Whether the `onyx` GUI exe prints to console when launched from cmd.
