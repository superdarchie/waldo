# Waldo

[**Open Waldo Songbook**](https://waldo-songbook.unhurriedheron2048.chatgpt.site) on either phone. Sign in with an invited account and bookmark that address or add it to your home screen. It works away from home. Songbook saves new requests while the factory is offline and displays its last library snapshot.

## Request a new song

1. Tap **Request**, enter a title, and leave **RB3 package** selected. Add an artist to narrow the search. **Add several songs** accepts up to 50 lines of `Artist - Title` or two tab-separated columns.
2. Attach a recording to specify the exact version, or let Waldo search your music folders and optional shared Google Drive. A song can be entirely new to the PS3. For example, **Let It Grow** will match a unique file called `Let It Grow.wav` or `Cast - Let It Grow.wav` in the shared folder. Include the artist or attach the film recording to distinguish it from other songs with that title.
3. Follow **Requests**. **Queued** waits for the home worker. **Needs audio** means there is no unique recording for the title. Use **Attach file** or add your file to a searched folder and let Waldo check again. Waldo can import recordings you supply, including from a connected library. A title cannot obtain commercial audio or official lyrics from YouTube.
4. The worker imports the recording, charts it, runs validation and builds the package. **Built** means it is on the factory computer. The owner can check **Install on PS3 when ready** on a new single-song request or choose **Install on PS3** after the build. **Installed** means Waldo verified installation. Check playability in the game.
5. Search **Library** by song, artist, album or genre. Tap **Harmony**, or use **Filters** to find songs with three voices and a guitar solo. Select a part and sort by **Hardest** to rank that instrument. Tap a song for the breakdown.

## Test the vocals

For **Little Talks** and **Where You Are**, close the running factory and launch **Compare Vocals.cmd**. It prepares separate **A Original**, **B Experimental** and **C Consensus** copies, skips identical vocal charts and offers PS3 installation after validation. [Read the comparison guide](docs/VOCAL_AB.md) for setup, listening suggestions and how to collect feedback from both phones.

For the four-song follow-up, use **Playtest Vocals.cmd**. It builds only **D Playtest** and leaves the earlier versions in place. The [playtest guide](docs/VOCAL_AB.md#d-playtest) covers private cues, reference MIDI comparisons and resuming an installation.

The comparison launcher can also install new song folders over FTP with Rock Band 3 Deluxe idle at its main menu. Wait for **Transfers complete**, then use **Refresh Library**. To resume a completed build, use [the install-only command](docs/VOCAL_AB.md#powershell-options). Regular Songbook package installations still use the XMB.

Tap a vocal song in **Library** and go to **Vocal playtest**. Pick Solo or a harmony part, enter the song time in minutes and seconds, choose what happened and tap **Save moment**. Either household member can mark a passage while the factory is offline. The hosted site shares these reports. Reconnect the updated home factory once to enable the controls for your songs.

Run [a vocal comparison](docs/VOCAL_LAB.md) to check the flagged passages across the available models. The phone shows measurements for the local chart after a fresh vocal check. Songs known only from PS3 metadata can still collect reports.

## Connect the home factory

Use the existing Windows factory checkout with its models, vocal tools, Onyx and short drive mapping if applicable. Save your local work before switching branches. In PowerShell from Waldo, update to this branch.

```powershell
Set-Location C:\dev\waldo
git fetch origin
git switch codex/songbook-vocals
git pull --ff-only
& ".\Start Songbook.cmd"
```

Alternatively, double-click **Start Songbook.cmd**. It installs missing Songbook dependencies in the existing `.venv` using uv or pip, starts the worker and opens a private pairing link. Sign in as the **site owner** on that computer. Use Chrome or Edge and allow local network access when prompted. If sign-in loses the pairing link, open the printed `#factory=` address again on the same computer. Wait for **Factory online**. Leave both the terminal and the desktop tab open and keep the computer awake. A sleeping tab can delay pickup. Restart the launcher to pair again.

**Keep the pairing link private.** Only the plain bookmark belongs on the phones. The paired tab exchanges requests, progress and library metadata with a local service bound to 127.0.0.1. Each start creates a new key. No public ports, VPN or router changes are needed. The site stores pending uploads privately and deletes its upload copy on factory acknowledgement. The worker keeps your project and source files locally. Hosted library snapshots omit cover images and lyric text.

**PS3 checks.** The factory checks webMAN on the configured console (default `10.0.0.246`). Quit games to the XMB. Waldo automatically reads the console's installed RB3 song metadata over FTP when paired at the XMB. Wait for **Library synced**. A fresh checkout can take several minutes. Keep FTP and webMAN on the home network.

**Installation.** The launcher enables installation for the site owner. While the factory is connected, the owner can approve a single new song for the next two hours. Use **Cancel approval** before the installation request is sent to withdraw it. A report of missing audio, failed validation or a build error cancels approval. Retries require fresh confirmation. Waldo requires a validated build, Magma, an unchanged package and a fresh XMB check. Unclaimed install requests expire after two minutes. Waldo checks the uploaded bytes and the installed files and metadata. It refuses to replace an installed song. Leave the console and factory running until the check completes.

### Manual startup or builds only

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[songbook]"
.\.venv\Scripts\python.exe -I -m rb3f sheets serve --connect
```

If your environment uses uv without pip, install with `uv pip install --python .\.venv\Scripts\python.exe -e ".[songbook]"`. Open the printed pairing link on the PC. Add `--allow-install` for owner-confirmed installation and `--open-browser` to launch the tab automatically. A fresh environment created with `py -3.11 -m venv .venv` and the Songbook extra can host the queue. **Full builds require the existing factory setup** in [the factory design](docs/DESIGN.md), [audio notes](docs/AUDIO_NOTES.md) and [build notes](docs/BUILD_NOTES.md).

### Optional shared Google Drive

1. Create a service account and key using steps 1, 3 and 4 of [Google setup](docs/GOOGLE_SHEETS_SETUP.md). Enable **Google Drive API** in the same project. Share just your recording folder with the service account as a **Viewer**.
2. Copy the ID after `/folders/` from the folder URL to the top-level `drive_folder_id` in `config.yaml`. Set `google_sheets.credentials_file` to the key path. You can leave `google_sheets.enabled` false. Keep the key on the factory computer.
3. Put files directly inside the folder. Use `Artist - Title.flac` with optional `Artist - Title.lyrics.txt` and `Artist - Title.jpg`. After checking `input/` and `music_library`, the worker looks for a unique filename match and imports the files into `input/drive/`. Title-only requests use the recording's artist tag or the filename credit when available, otherwise **Unknown Artist**.

### Local Wi-Fi only

For a separate local interface, run `.\.venv\Scripts\python.exe -I -m rb3f sheets serve --lan` and scan the terminal QR code. Use the computer's Wi-Fi address if several appear. Allow private networks only. The default port is 8765. Anyone with the current link and network access can read the library, upload files and request builds. Use plain HTTP only on trusted Wi-Fi. Omit `--lan` for computer-only access. Add `--no-worker` to browse and collect requests without processing. This interface has no deployment controls. Run one service per factory.

## What a request does

| Output | Result |
|---|---|
| RB3 package (`Song` in Sheets) | Ingest the original recording, separate, analyze, chart, validate, then build `songs/<slug>/dist/<slug>.pkg`. |
| Song + MP3 | Same build plus an MP3 copy in `dist/media/`. The original feeds the factory. |
| MP3 only (`Media`) | Extract the first audio stream from a local recording or video. Skip lyrics, charting and Onyx. Artist is optional on the phone. |

Uploads are stored under `input/mobile/` in a separate directory per request. The total request limit is 24 MB on the hosted site and 300 MB on the local service. Choose one recording at a time to attach UTF-8 lyrics and a JPEG, PNG or WebP cover. For larger files, use a music folder. Keep the original file available until the request finishes.

- **Matching** favors track tags and excludes unrequested versions marked live, cover, karaoke, remix and similar. Explicit file choices win. Check the version yourself if the distinction matters. For optional YouTube **suggestions**, enable YouTube Data API v3 and set the worker's `WALDO_YOUTUBE_API_KEY` environment variable before startup. Missing songs send artist and title to Google for a metadata search that uses API quota. Waldo prefers an exact Topic match or official audio on an artist-named channel. A channel name alone cannot verify a release. A suggested link never starts a download or satisfies the audio requirement.
- **Lyrics** come from a supplied file or an embedded plain lyrics tag, then Waldo's existing speech recognition on your recording. For `Track.flac`, use `Track.lyrics.txt` or `Track.txt`. A generic `lyrics.txt` works in a single-recording directory. Use your own official text when accuracy matters. Lyrics stay in the project files. See [vocal notes](docs/VOCALS_NOTES.md) for singer tags and duet handling.
- **Artwork** uses `Track.png`, `Track.jpg`, `Track.jpeg` or `Track.webp`, then a matching `cover.*` in the same folder. Onyx uses Waldo's generated cover when no file is supplied. The local interface displays available Onyx covers. The hosted site uses a record graphic.
- **QA** blocks builds with hard errors. **Built** means a package was produced. Install from an authorized phone session or use the existing deploy command on the computer. The Library shows **Installed** from the console inventory. The queue records the result of the request.

## Library and storage

The library combines the last `corpus/library.json` inventory with local `songs/*/dist/build.json` records. Connected Songbook reads `USRDIR/*/songs/songs.dta` on the PS3 at the XMB and retries a failed scan after two minutes. Successful scans repeat every 30 minutes. Scans add and update entries and keep previously known songs if folders disappear. To reconcile intentional removals, stop the factory and run `python -m rb3f library --dry-run` first, then `python -m rb3f library` if the results are complete. You can also point `library --local` at an existing USRDIR mirror. The connected tab requests a snapshot every two minutes and receives new metadata after scans and installations. The worker syncs the library to the selected backend on startup and every five minutes between jobs.

Difficulty uses the Sheets scale of 0–6. A dash means absent or unknown. Expert counts come from the local chart or the inventory's existing MIDI file. A chord counts once. **Busiest** identifies the highest note count, including ties. **Distinct** counts lane combinations or pitched vocal notes by pitch. **Notes/s** uses the chart's music duration. Solos use authored markers. These metrics describe the chart and do not measure a player's scores. Missing charts keep their available metadata.

The hosted source lives in [songbook/](songbook/) and shares [web assets](rb3f/web/) with the local service. Only requests made on the hosted site appear in its Requests view. Both interfaces show the same factory library once synced.

Local mode uses `queue.csv` and `corpus/songbook.csv`. On first use Waldo copies a legacy Sheets-format `corpus/library.csv` if present. The PS3 scanner keeps its own CSV. All are private and ignored by Git. Switching to Google changes where requests are stored. Finish existing local jobs first or copy pending rows to the Google tab. Use one worker computer for each queue.
