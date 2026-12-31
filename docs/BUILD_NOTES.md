# Build / deploy notes (Onyx 20261111, verified by running it on 2026-12-29)

Everything below was run, not just read from the source. Experiments are kept in `songs/_buildtest_*`:
`_buildtest_import/` (Starman import + rebuild), `_buildtest_scratch/` (synthetic stems, `gen_src/make_mid.py`,
`gen_src/make_stems.py`, `gen_src/exp.py` harness, one folder per experiment with `build.log`, `out.pkg`, `x/`
extracted pkg, `rt.mid` decrypted edat), `_buildtest_song1..3/` (end-to-end `rb3f build`). Tests: `tests/test_ps3.py`.
**Nothing here touched the PS3**: deploy was exercised only against `ps3.LocalConsole` (fake).

## 1. The working command sequence

```
# 0. Onyx cannot build on R:\ (see 2.1). Mirror the project to a short REAL path first:
#    %TEMP%\rb3fb\<slug>\onyx\{song.yml,notes.mid,cover.png}  +  %TEMP%\rb3fb\<slug>\stems\*.wav
cd %TEMP%\rb3fb\<slug>\onyx
onyx debug song.yml gen/target/rb3/rb3-ps3.pkg
#  -> exit 0, stdout ends "Done! Created files:\n.\gen-<exe mtime>-<yml mtime>\target/rb3/rb3-ps3.pkg"
#  -> the target key in song.yml must be `rb3` for this path (gen/target/<key>/...)
python -I scripts/ps3_pkg.py list gen-*/target/rb3/rb3-ps3.pkg
onyx unwrap <extracted>/USRDIR/<FOLDER>/songs/<short>/<short>.mid.edat --to rt.mid   # round-trip check
```
`rb3f build <slug>` does all of this (and the checks in §4); `rb3f deploy <slug>` installs it.

Import an installed custom and rebuild it (verified with Starman, `O610443DAVIDBOWIESTARMAN`):
```
copy USRDIR\O610443DAVIDBOWIESTARMAN  work\O610443DAVIDBOWIESTARMAN      # keep the folder name (klic)
onyx unwrap work\O610443...\songs\davidbowiestarman\davidbowiestarman.mid.edat   # writes .mid beside it
onyx import work\O610443DAVIDBOWIESTARMAN --to work\starman_proj          # 0.9 s
# (copy starman_proj to a short real path)
onyx debug song.yml gen/target/rb3/rb3-ps3.pkg                            # 5.1 s
```
- Import produces `song.yml`, `notes.mid`, `original.mid`, `audio.mogg`, `cover.png_ps3`, `song.lipsync`,
  `part2.lipsync`, and a **mogg plan** (channel map, pans, vols, `crowd: [12, 13]`). Difficulties come back as
  `tier:` values. Without the `.mogg` the import still succeeds, but the build fails with
  `Couldn't locate a plan for this target`.
- `onyx import some.pkg --to proj` also works on a PS3 pkg and decrypts the edat itself (tested on our own pkg).
  Rebuilding that reuses the mogg (1.1 s).
- In the rebuilt pkg the mogg is **byte-identical** to the original (type 0x0B is copied unchanged). Ranks, song_id,
  preview, crowd channels, `solo (guitar)`, harmonies (vocal_parts 2) and pro keys (real_keys 269) all survive.
  The folder becomes `O572118843STARMANDAVIDBOWIE`, which is not the original `O610443DAVIDBOWIESTARMAN` (that one
  was not made by Onyx). The song_id stays the same, so **never install a rebuild next to the original**.

Pkg layout (every build, 13 items):
```
ICON0.PNG (flags 0x03, no overwrite)  PARAM.SFO (0x03, no overwrite)  PS3LOGO.DAT (0x80000003, overwrite)
USRDIR/<FOLDER>/songs/songs.dta
USRDIR/<FOLDER>/songs/<short>/<short>.mid.edat     (flags 0x80000002 = NPDRM edat)
USRDIR/<FOLDER>/songs/<short>/<short>.mogg
USRDIR/<FOLDER>/songs/<short>/gen/<short>.milo_ps3
USRDIR/<FOLDER>/songs/<short>/gen/<short>_keep.png_ps3
```
The root files come from `onyx-resources/pkg-contents/rb3`. ICON0/PARAM.SFO lack the overwrite flag, so the
PS3 installer keeps RB3 Deluxe's copies. PS3LOGO.DAT is overwritten, but it is byte-identical to both the vanilla
and the RB3DX copy (same sha256), so it does no harm.
The pkg is a debug (non-finalized) pkg, revision 0x0000. Its header content ID is cut to 36 chars
(`UP8802-BLUS30463_00-O502289841BUILDT`). The real folder name is the 27-char one in the item paths.

## 2. Gotchas

### 2.1 MAX_PATH: never build on R:\
Onyx resolves `R:` (a `subst`) to the real 180-char path, even when started from PowerShell with `R:\` paths.
The `gen-*/target/rb3/rb3-ps3/songs/<short>/gen/<short>_keep.png_ps3` temp file then goes past 260 chars:
`copyFile:atomicCopyFileContents:withReplacementFile:openBinaryTempFile: invalid argument`.
The fix is to build in `%TEMP%\rb3fb\<slug>\` (overridable with `build.work_dir` in config.yaml). Junctions would
not help because Onyx canonicalises them too.

### 2.2 Magma
- Magma v2 (`MagmaCompilerC3.exe -export_midi`) runs on every build. It writes the VENUE, the animations, the
  practice-mode EVENTS notes 24-26 and validates the chart.
- **`magma: require`** (default): any Magma ERROR fails the build (exit 1, about 1 s). Example:
  `ERROR: MIDI Compiler: (PART GUITAR): MIDI events at [20:1:000] after the end event at [19:1:000]`, followed by
  `Magma returned an error; ... consider ... making Magma optional or disabling it.` `rb3f build` echoes these lines.
- **`magma: try`**: the same chart **builds anyway** (`Falling back to black venue MIDI due to a Magma error`). The
  invalid chart (notes after [end]) is still in the pkg. Also, `magma` is part of the target hash, so **switching
  to `try` changes the console folder name**. Use `require`. `rb3f build --magma try` exists only for debugging.
- Normal warnings: `No authoring found for drum fills`, `... for overdrive phrases` (vocals), and
  `No practice sections found in your EVENTS track` (Magma then invents `[prc_ugc_section_20_N]` sections).
- Gems before 2.5 s are not an error. Onyx prints `Warning: Padding song by 1s due to early notes.` and shifts
  the whole song, including the audio, by 1 s. Our validator should still keep gems at 3 s or later.
- Declaring `pro-keys:` in song.yml without `PART REAL_KEYS_*` tracks fails:
  `Could not find MIDI track authored for real_keys`.
- Onyx itself warns on the Starman MIDI: `Simultaneous events found, dropping all but one per timestamp`.

### 2.3 Build time
- 40 s song, 6 stereo stems: 7.3-8.8 s.
- 240 s song: 40 s, mostly Vorbis encoding of 12 channels.
- Import rebuild that reuses the mogg: 1-5 s.
- Shake caches per `gen-<exe mtime>-<yml mtime>`. `rb3f build` keeps yml/stem mtimes (copy2, no rewrite when the
  content is unchanged), but in practice a rebuild still takes about the same time.

## 3. What Onyx requires vs auto-generates (tested: expert-only MIDI, no BEAT, no EVENTS markers, no mix events, no sections)

| Thing | Result |
|---|---|
| Expert notes for each part | **required** (a part is any `PART X` track present + listed in song.yml) |
| Hard/Medium/Easy (5-lane and drums) | generated when absent |
| BEAT | generated from time signatures when absent. Ours was accepted: last beat 1 beat before [end] |
| `[music_start]` / `[music_end]` / `[end]` | generated. `[end]` lands after the audio: 40 s audio gave song_length 42000 |
| `[mix 0..3 drums0]` | generated when absent (one stereo drum stem means drums0) |
| practice sections | none: Magma makes `[prc_ugc_section_20_*]` and warns. Author real `[prc_*]` names |
| pro keys from 5-lane keys | `PART REAL_KEYS_X/H/M/E` + `PART KEYS_ANIM_RH` are generated (so Magma passes), **but `real_keys` rank = 0**, so pro keys is not playable |
| drum animations (24-51), guitar/bass/keys/vocal `[play]`/`[idle_realtime]` | generated by Magma ("Autogenerating PART DRUMS animations...") |
| VENUE (camera, lighting, post-proc) | generated by Magma (default theme). Needs sections, see warning above |
| EVENTS practice-tempo notes 24/25/26 | generated |
| lipsync | generated into `gen/<short>.milo_ps3` (4.3 KB solo, 6.1 KB with 2 harmonies) |
| HOPO | `grybo.hopo-threshold` is **baked into explicit force markers** (notes 101/102 etc. change). songs.dta `hopo_threshold` is always 170 |
| vocal overdrive, drum fills | not generated (warnings only) |

## 4. song.yml fields -> songs.dta (all observed in built dtas)

- `targets.rb3.song-id: <int>` goes to `('song_id' N)` verbatim. Without it, song_id = the hash (as in the old
  *Mess* build, `285625156`).
- `metadata.author` -> `('author' "...")` + comment. `year` -> `year_released`. `album` -> `album_name`
  (`""` if missing). `track-number` -> `album_track_number`.
- `genre`/`subgenre` must be **RB3 symbols that belong together**: `rock`+`alternative` gave `subgenre_rock`.
  `alternative`+`alternative` gave `subgenre_alternative`. `pop` gave `other`/`subgenre_other`. `glam`/`glam`
  worked. `rb3f build` warns when the dta value differs from song.json.
- `preview-start`: seconds work exactly (`10` -> `(preview 10000 40000)`, `12.5` -> `12500 42500`).
  `prc_chorus_1` (bar 9 = 16.0 s) gave 15400. If omitted, Onyx picks one.
- `rating`: default (omitted) -> 2. `Family Friendly` -> 1. Avoid `Unrated` (4): parental control greys it out.
  `rb3f build` defaults to "Supervision Recommended".
- `file-album-art: cover.png` -> `album_art 1` and `gen/<short>_keep.png_ps3`. Without art: `album_art 0`.
- `parts.vocal.vocal.count: 1|2|3` -> `vocal_parts`. `gender: male|female` -> `vocal_gender`.
- **Difficulty**: `{rank: N}` is passed through verbatim. `{tier: n}` or a bare int maps to the table below
  (measured, tiers 1-7). It matches the RGW numbers for guitar/drums/vocals, not the [CUSTPROJ] table.
  `metadata.difficulty` is the **band** rank. If omitted, band = 1.
  ```
  tier:    1   2    3    4    5    6    7
  guitar   1  139  176  221  267  333  409
  bass     1  135  181  228  293  364  436
  drums    1  124  151  178  242  345  448
  keys     1  153  211  269  327  385  443
  vocals   1  132  175  218  279  353  427
  band     1  163  215  243  267  292  345
  ```
- Drums: `mode: pro, kicks: 1`. The DTA has no drum-mode field. `mode: 4` changes only the MIDI handling.
  `drum_bank sfx/kit01_bank.milo` unless a `kit` is given (the import keeps `kit: Vintage Kit` = kit03).
- Fixed fields in every Onyx dta: `version 30`, `format 10`, `game_origin 'ugc_plus'`, `encoding 'utf8'`,
  `song_scroll_speed 2300`, `bank tambourine`, `anim_tempo 'kTempoMedium'` (a symbol, where Starman has `32`),
  `tuning_offset_cents 0.0`, `guide_pitch_volume -3.0`, `mute_volume`/`crowd_channels` only with crowd audio.
- `song_length` = position of `[end]`.

**Audio plan.** Six stereo stems map like this:
```yaml
audio:  {drums: {file-path: ../stems/drums.wav, channels: 2}, bass: ..., guitar: ..., keys: ..., vocals: ..., backing: ...}
plans:
  main:
    song: backing                      # or {mix: [backing, keys]} when a stem has no charted part (verified)
    parts: {drums: drums, bass: bass, guitar: guitar, keys: keys, vocal: vocals}
```
- Mogg channels come out in the order drums, bass, guitar, vocals, keys, song: 12 ch, pans -1/1, vols 0.
- Bare audio names in plan expressions are valid (`onyx import-audio` writes them too).
- **Silent stem** (all zeros): kept as 2 real channels, which wastes space.
- **Missing stem** (a part with no plan entry): Onyx adds one silent mono channel (`keys (8)`, pan 0.0).
- `rb3f build` drops stems whose peak is below -60 dBFS and lets Onyx do the latter.

**Folder name / content ID.** `"O" + hash + TITLE + ARTIST`, keeping only ASCII letters and digits (accents are
dropped: "Café Testé" -> `CAFTEST`), uppercased and cut to 27 chars. Content ID = `UP8802-BLUS30463_00-<FOLDER>`.
Short name = `o<hash>_<title>_<artist>`, lowercased and cut to 26 chars.
- The hash is deterministic. It changed with `song-id`, title, artist and target settings (`magma`). It did
  **not** change with album, year, MIDI, audio, parts, hopo or difficulty.
- Same song.json + same song_id gives the same folder, so a rebuild replaces the installed song in place.
- The hash is not computed outside Onyx. `rb3f build` reads the folder from the built pkg into
  `songs/<slug>/dist/build.json`, and deploy predicts `/dev_hdd0/game/BLUS30463/USRDIR/<FOLDER>/songs/songs.dta`
  from there.

## 5. Encryption checks
- `.mid.edat` round-trip: `onyx unwrap .../USRDIR/<FOLDER>/songs/<short>/<short>.mid.edat --to x.mid` decrypts
  to a valid MThd with every track (klic = MD5("Ih38rtW1ng3r"+FOLDER+"10025250"). The path must keep the folder
  name). This is done on every `rb3f build`.
- mogg: our built moggs start `0b 00 00 00 ... 10 00 00 00 20 4e 00 00` (type 0x0B). This is the same header
  form as the three installed customs that play on this console (Starman, Mess, You're Welcome are all 0x0B).
  `onyx unwrap x.mogg` decodes both ours (12 ch) and Starman's (14 ch, 44.1 kHz, 264.1 s). `rb3f build` refuses
  a pkg whose mogg is not 0x0B.

## 6. Deploy (implemented in rb3f/ps3.py, tested only against the fake console)
1. `dist/build.json` + pkg sha256 check.
2. song_id clash check against `corpus/library.json`.
3. `GET /cpursx.ps3` checks for the webMAN home screen. This console shows `(XMB)` beside the
   memory reading between the temperature and disk readings. The in-game page has an Exit action
   and a running title. Waldo also accepts the older empty title field. Missing or conflicting
   status information blocks installation. Waldo checks HDD free space when reported.
4. Refuse if the folder is already installed (`--reinstall` overrides).
5. Whole-file STOR to `/dev_hdd0/packages/<slug>.pkg.part`, then SIZE, then a full RETR read-back with SHA-256,
   then RNFR/RNTO to `<slug>.pkg`.
6. `GET /install.ps3/dev_hdd0/packages/<slug>.pkg`.
7. Poll SIZE of `.../USRDIR/<FOLDER>/songs/songs.dta`. Then check every USRDIR file size against the pkg and
   check that songs.dta is byte-identical.
8. Merge into `corpus/library.json` + `library.csv`. Existing keys such as `mid`/`decrypt` are kept, keyed by
   (folder, shortname).

`rb3f library` walks `USRDIR/*/songs/songs.dta`. `--local corpus/ps3_raw/USRDIR` reproduces the 185 entries
(0 new / 0 gone). `--fake DIR` and `--dry-run` are also available.

`allocate_song_id()` returns max(used ids in range)+1, using ids from library.json and every songs/*/song.json.
Note that a third-party custom already sits inside our range (1962600299, *Dark Necessities*), so the next id
is 1962600300 or later. Library rows mark `origin: rb3f` by slug/author, not by id range.

## 7. Corrections to DESIGN.md §1/§8
- Onyx cannot run on `R:\` paths (MAX_PATH after it resolves the subst). Build in a short real directory.
- "pro-keys placeholder": the tracks are generated, but `real_keys` rank is 0, so there is no playable Pro Keys
  and the placeholder exists only to satisfy Magma.
- "BEAT/[end] if missing": also mix events, reductions, practice sections (ugc), animations, venue (via Magma),
  practice notes 24-26 and lipsync.
- Folder name: `O<hash><TITLE><ARTIST>` is right. The hash includes song-id and target options, and accents are
  dropped. The pkg also writes ICON0/PARAM.SFO/PS3LOGO.DAT at the game root (harmless, see §1).
- Early gems are padded by 1 s with a warning, not rejected.
