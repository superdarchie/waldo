# RB3 Custom Factory — instructions for Claude

Local pipeline that turns an audio file the user owns into a playable Rock Band 3 custom
(guitar, bass, drums, keys, vocals + harmonies, four difficulties) and installs it on their
modded PS3 running Rock Band 3 Deluxe. Read `docs/DESIGN.md` before changing anything; the
arranging brief for charter agents is `docs/CHARTER_GUIDE.md`.

## Non-negotiables

- **Input is a local media file.** Do not add or run anything that downloads recordings, lyrics or
  album artwork. Lyrics come from a `lyrics.txt` the user supplies (`--lyrics`) or from speech
  recognition on their file. Covers are generated or given explicitly (`--cover`); an image next to
  the audio is never adopted. Never print lyric text in chat, logs or reports — refer to bars and timings.
- **Console safety.** PS3 is at the address in `config.yaml` (webMAN MOD FTP + HTTP). Its FTP
  server handles one transfer at a time and breaks on aborted transfers: whole-file reads/writes
  only, one job at a time. Back up before overwriting anything in the game folder
  (`scripts/ps3_rb3dx.py` shows the pattern; vanilla 1.05 backup is in `ps3/backup_pre_rb3dx`).
  Every tool in this repo that opens FTP to the console (`rb3f deploy`/`library`, `rb3f vocals-ab`
  installs, Songbook, and `scripts/batch_songs.py`, `ps3_*.py`) goes through `rb3f/consolelock.py`
  (`tmp/ps3_install.lock` owned by a process; taken over only once that process is gone; a git
  worktree uses the main checkout's lock); new console code must too and should call
  `Held.check()` between whole files. Never install a song
  whose `qa/report.json` has hard errors or that fails the end-of-song check: the song installers
  (`rb3f deploy`, `rb3f sheets approve`, `batch_songs.py --install`, `rb3f vocals-ab`) check a copy
  of the package with `rb3f/installcheck.py` under the lock and install exactly that copy. The low-level tools
  (`ps3_install_folder.py`, `ps3_replace_file.py`, `ps3_upload_repairs.py`, `ps3_rb3dx.py`) take
  the lock but do not run those checks: run them by hand only on files you have checked.
- **Songbook** (hosted request page): the hosted side can only ask for an install; the owner
  approves each one on this PC with `rb3f sheets approve`. Never send it paths, IDs, folder
  names, the console address, error text or lyrics (`rb3f/connected.py` decides what it sees;
  playtests reach it only as a keyed play id, a chart hash, times, parts and issue codes).
  Access is default-deny: one gate in `songbook/worker.mjs` admits only the owner (`FACTORY_OWNER` e-mail on
  the pinned account id) and members who redeemed an in-app invite, and who filed a request or playtest is
  never put in anything the factory receives.
- **Paths.** Windows long paths are off on this machine. If the project sits under a long path, map
  a short drive (`subst R: <project>`); `rb3f.config` uses `R:\` only while it maps to the
  checkout. Run Python as `.venv\Scripts\python.exe -I -m rb3f ...` (`python -I rb3f_dev.py ...`
  runs a worktree's own code).
- Song IDs come from `rb3f.ps3.allocate_song_id()` (1950000000-1999999999, checked against the
  library). Duplicate or non-numeric IDs hide songs and wipe scores.

## "Make me <song>" — what to do

1. Find the audio: `python -m rb3f sheets queue` / `rb3f.sheets.find_audio(title, artist)` searches
   `input/` and the folders in `config.music_library`. If nothing matches, say so and stop — the
   user supplies the file.
2. `rb3f new <file> --title .. --artist .. [--vocal-gender male|female]` (ask the user for the
   lead singer if unsure: the pitch guess has built male leads as female), then
   `rb3f run <slug> --through chart` (separate -> beats -> analyze -> vocals -> sections -> chart;
   `sections` re-runs section detection with the lyrics). Check `analysis/beatgrid.json`
   confidence, `analysis/stems.json` routing and `analysis/sections.json` confidence before
   trusting anything downstream. `run` skips `beats` and `chart` on a hand-arranged song
   (`chart/notes_*.md`, `chart/review.md`) unless `--force-arranged`.
3. Arrange: spawn one charter agent per instrument (guitar, bass, drums, keys) with
   `docs/CHARTER_GUIDE.md` and `docs/ARRANGER_NOTES.md` as its brief, working through
   `rb3f tab show/apply` (gems), `rb3f marks show/apply` (overdrive, solos, lanes) and
   `rb3f chart <slug> --only-reduce|--only-overdrive <part>`; then a reviewer agent that reads
   `rb3f validate` + `rb3f stats` output and the charter notes, lines unisons up with
   `rb3f marks unison`, and sends back specific bars to fix. Every role plays: no part may be
   bored, so where a stem is silent while the band plays, the part gets a deliberate figure from
   the song (ARRANGER_NOTES). Vocals get a lighter review (phrase breaks, talkies, harmonies).
4. `rb3f validate <slug>` must pass with zero errors; then `rb3f build <slug>`.
5. `rb3f deploy <slug>` only when the user has asked for the song to be installed (the console
   must be on the XMB), then `rb3f sheets sync-library`.

## Where things are

`rb3f/` package (audio/, vocals/, chart/, build.py, ps3.py, consolelock.py, installcheck.py,
sheets.py, approvals.py, connected.py, tab.py, marks.py, provenance.py, midi_io.py, ...), `songbook/`
(hosted Songbook worker), `scripts/` (batch_songs.py, make_arranger_copies.py,
merge_arranged.py, PS3 tools),
`docs/` (design, charter guide, corpus findings, build/audio notes, Sheets setup),
`research/` (authoring rules, model survey, Onyx and Deluxe notes),
`corpus/` (reference charts from the user's console — private, git-ignored),
`songs/<slug>/` (one working folder per song — private, git-ignored), `tools/` (Onyx CLI).
