# Waldo

Waldo builds Rock Band 3 customs for PS3 from media you supply. Its **Songbook** lets you and your roommate request songs, attach files, follow builds and explore the library from your phones.

## Open Songbook on your phone

On the Windows factory computer, open PowerShell in the Waldo checkout. Use your existing factory environment and short drive mapping if applicable.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[songbook]"
.\.venv\Scripts\python.exe -I -m rb3f sheets serve --lan
```

If the environment uses uv without pip, install with `uv pip install --python .\.venv\Scripts\python.exe -e ".[songbook]"`. For a fresh environment, create it first with `py -3.11 -m venv .venv`. The Songbook extra installs the service, library reader, Sheets client and media import tools. **Full builds need the existing audio models, vocal tools and Onyx installation** described in [the factory design](docs/DESIGN.md), [audio notes](docs/AUDIO_NOTES.md) and [build notes](docs/BUILD_NOTES.md). You can browse and collect requests without them using `--no-worker`.

1. Connect both phones to the computer's trusted home network. If Windows asks, allow access on private networks only. Scan the QR code printed in the terminal with each phone. If several appear, use the computer's Wi-Fi address. The default port is 8765.
2. Tap **Request**. Enter a title and artist or use **Add several songs** and paste up to 50 lines of `Artist - Title`. Two tab-separated columns copied from a spreadsheet also work.
3. Attach a file or let Waldo search `input/` and the `music_library` folders in `config.yaml`. Use a locally synced folder for media you share. If nothing matches, open **Requests → Attach file** or drop the recording into the folder for the next pass.
4. Follow progress in **Requests**. Leave the computer running. The worker checks every minute by default, processes one job at a time and picks up interrupted builds on restart. Use `--interval 30` to change the delay. A failed job can be retried from its card after fixing the problem.
5. Search **Library** by title, artist, album or genre. Tap **Harmony**, or use **Filters** to find e.g. songs with three voices and a guitar solo. Select a part and sort by **Hardest** to rank that instrument. Tap a song for the breakdown.

**Keep the link private.** Anyone with the current link and network access can read the library, upload files and request builds. The key changes on restart. `--lan` binds all IPv4 interfaces over plain HTTP. Use it only on trusted Wi-Fi, keep the port off the public internet and omit `--lan` for computer-only access. The interface has no deploy or delete controls. Use [Google Sheets on your phone](docs/GOOGLE_SHEETS_SETUP.md) for requests away from home. You can share the spreadsheet with your roommate without sharing the service-account key.

## What a request does

| Output | Result |
|---|---|
| RB3 package (`Song` in Sheets) | Ingest the original recording, separate, analyze, chart, validate, then build `songs/<slug>/dist/<slug>.pkg`. |
| Song + MP3 | Same build plus an MP3 copy in `dist/media/`. The original feeds the factory. |
| MP3 only (`Media`) | Extract the first audio stream from a local recording or video. Skip lyrics, charting and Onyx. Artist is optional on the phone. |

Uploads are stored under `input/mobile/` in a separate directory per request. The total request limit is 300 MB. Choose one recording at a time to attach UTF-8 lyrics and a JPEG, PNG or WebP cover. For larger files, use a music folder. Keep the original file available until the request finishes.

- **Matching** favors track tags and excludes unrequested versions marked live, cover, karaoke, remix and similar. Explicit file choices win. Check the version yourself if the distinction matters. For optional YouTube **suggestions**, enable YouTube Data API v3 and set the worker's `WALDO_YOUTUBE_API_KEY` environment variable before startup. Missing songs send artist and title to Google for a metadata search that uses API quota. Waldo prefers an exact Topic match or official audio on an artist-named channel. A channel name alone cannot verify a release. A suggested link never starts a download or satisfies the audio requirement.
- **Lyrics** come from a supplied file or an embedded plain lyrics tag, then Waldo's existing speech recognition on your recording. For `Track.flac`, use `Track.lyrics.txt` or `Track.txt`. A generic `lyrics.txt` works in a single-recording directory. Use your own official text when accuracy matters. Lyrics stay in the project files. See [vocal notes](docs/VOCALS_NOTES.md) for singer tags and duet handling.
- **Artwork** uses `Track.png`, `Track.jpg`, `Track.jpeg` or `Track.webp`, then a matching `cover.*` in the same folder. Onyx uses Waldo's generated cover when no file is supplied. The phone displays available local Onyx covers and a record graphic otherwise.
- **QA** blocks builds with hard errors. **Built** means a package was produced. Install separately from the computer using the existing deploy workflow. The Library shows **Installed** from the console inventory. The queue records the result of the request.

## Library and storage

The library combines the last `corpus/library.json` inventory with local `songs/*/dist/build.json` records. To refresh from the console, run `python -m rb3f library` on the configured factory computer, or point `library --local` at an existing USRDIR mirror. Songbook does not connect to the console. Its worker syncs the library to the selected backend on startup and every five minutes between jobs. Run `python -m rb3f sheets sync-library` for an immediate update.

Difficulty uses the Sheets scale of 0–6. A dash means absent or unknown. Expert counts come from the local chart or the inventory's existing MIDI file. A chord counts once. **Busiest** identifies the highest note count, including ties. **Distinct** counts lane combinations or pitched vocal notes by pitch. **Notes/s** uses the chart's music duration. Solos use authored markers. These metrics describe the chart and do not measure a player's scores. Missing charts keep their available metadata.

Local mode uses `queue.csv` and `corpus/songbook.csv`. On first use Waldo copies a legacy Sheets-format `corpus/library.csv` if present. The PS3 scanner keeps its own CSV. All are private and ignored by Git. Switching to Google changes where requests are stored. Finish existing local jobs first or copy pending rows to the Google tab. Use one worker computer for each queue.
