# RB3 Custom Factory — instructions for Claude

Local pipeline that turns an audio file the user owns into a playable Rock Band 3 custom
(guitar, bass, drums, keys, vocals + harmonies, four difficulties) and installs it on their
modded PS3 running Rock Band 3 Deluxe. Read `docs/DESIGN.md` before changing anything; the
arranging brief for charter agents is `docs/CHARTER_GUIDE.md`.

## Non-negotiables

- **Input is a local media file.** Do not add or run anything that downloads recordings, lyrics or
  album artwork. Lyrics come from a `lyrics.txt` the user supplies or from speech recognition on
  their file. Never print lyric text in chat, logs or reports — refer to bars and timings.
- **Console safety.** PS3 is at the address in `config.yaml` (webMAN MOD FTP + HTTP). Its FTP
  server handles one transfer at a time and breaks on aborted transfers: whole-file reads/writes
  only, one job at a time. Back up before overwriting anything in the game folder
  (`scripts/ps3_rb3dx.py` shows the pattern; vanilla 1.05 backup is in `ps3/backup_pre_rb3dx`).
  Never deploy a song whose `qa/report.json` has hard errors.
- **Paths.** Windows long paths are off on this machine. If the project sits under a long path, map
  a short drive (`subst R: <project>`) and use `R:\` everywhere. Run Python as
  `.venv\Scripts\python.exe -I -m rb3f ...`.
- Song IDs come from `rb3f.ps3.allocate_song_id()` (1950000000-1999999999, checked against the
  library). Duplicate or non-numeric IDs hide songs and wipe scores.

## "Make me <song>" — what to do

1. Find the audio: `python -m rb3f sheets queue` / `rb3f.sheets.find_audio(title, artist)` searches
   `input/` and the folders in `config.music_library`. If nothing matches, say so and stop — the
   user supplies the file.
2. `rb3f new <file> --title .. --artist ..` then `rb3f run <slug> --through chart`
   (separate -> beats -> analyze -> vocals -> chart). Check `analysis/beatgrid.json` confidence
   and `analysis/stems.json` routing before trusting anything downstream.
3. Arrange: spawn one charter agent per instrument (guitar, bass, drums, keys) with
   `docs/CHARTER_GUIDE.md` as its brief, working through `rb3f tab show/apply`; then a reviewer
   agent that reads `rb3f validate` + `rb3f stats` output and the charter notes and sends back
   specific bars to fix. Vocals get a lighter review (phrase breaks, talkies, harmonies).
4. `rb3f validate <slug>` must pass with zero errors; then `rb3f build <slug>`.
5. `rb3f deploy <slug>` only when the user has asked for the song to be installed (the console
   must be on the XMB), then `rb3f sheets sync-library`.

## Where things are

`rb3f/` package (audio/, vocals/, chart/, build.py, ps3.py, sheets.py, tab.py, midi_io.py, ...),
`docs/` (design, charter guide, corpus findings, build/audio notes, Sheets setup),
`research/` (authoring rules, model survey, Onyx and Deluxe notes),
`corpus/` (reference charts from the user's console — private, git-ignored),
`songs/<slug>/` (one working folder per song — private, git-ignored), `tools/` (Onyx CLI).
