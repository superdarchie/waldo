# Waldo

[**Open Waldo Songbook**](https://waldo-songbook.unhurriedheron2048.chatgpt.site) on either phone. Sign in, open the invitation link the owner sent you once and tap **Join Songbook** (see [Invite people](#invite-people)), then bookmark the plain address or add it to your home screen. It works away from home. Songbook saves new requests while the factory is offline and displays its last library snapshot.

## Request a new song

1. Tap **Request**, enter a title, and leave **RB3 package** selected. Add an artist to narrow the search. **Add several songs** accepts up to 50 lines of `Artist - Title` or two tab-separated columns.
2. Attach a recording to specify the exact version, or let Waldo search your music folders and optional shared Google Drive. A song can be entirely new to the PS3. For example, **Let It Grow** will match a unique file called `Let It Grow.wav` or `Cast - Let It Grow.wav` in the shared folder. Include the artist or attach the film recording to distinguish it from other songs with that title.
3. Follow **Requests**. **Queued** waits for the home worker. **Needs audio** means it is waiting for a file: there is no unique recording for the title. Use **Attach file** or add your file to a searched folder and let Waldo check again. Waldo only processes recordings you supply through uploads or connected folders. A request for a song the factory already has (or that is already on the PS3) is linked to that song instead of starting a second copy.
4. The worker imports the recording, charts it, runs validation and builds the package. **Built** means it is on the factory computer. The owner can tick **Ask to install on PS3 when ready** on a new single-song request or choose **Install on PS3** after the build. Either one only *asks*: the owner approves every install on the factory computer (see [Installation](#installation)). **Installed** means Waldo verified installation. Check playability in the game.
5. Search **Library** by song, artist, album or genre. Tap **Harmony**, or use **Filters** to find songs with three voices and a guitar solo. Select a part and sort by **Hardest** to rank that instrument. Tap a song for the breakdown.

## Pick Expert or Hard

Choose **Filters → Part**, then sort by **Fastest runs**. This orders songs by the busiest five seconds of Expert for that instrument. Without a filter, it uses the fastest Expert part. **Hardest** still sorts by the published difficulty tier.

Tap a song and select an instrument under **Note speed**. Compare the time and speed of the busiest five seconds on each difficulty, the quickest single second, song average and average rest. A chord or simultaneous drum hit counts once. Rest is time from release to the next hit, including internal breaks. Overlapping holds give zero rest. A single hit has no average rest. Tied peaks show the first occurrence. Vocals share one note chart. These measurements come from the local chart or a readable local MIDI. A PS3 inventory entry alone only supplies tiers.

**Play preview** requests up to 15 seconds of the project's decoded recording or mix, starting one third of the way through. Leave the paired PC tab open to load a new clip. The private site caches only the fixed excerpt for playback. It stops serving it after 30 minutes and removes expired clips on the next paired media check. The console scan never fetches recordings.

**Album artwork** lets either signed-in household member choose a cover on their phone or restore the default. When artist and album are known, tap **Find album art** to search MusicBrainz and the Cover Art Archive. Only that action sends the artist and album to MusicBrainz. The site saves a thumbnail for the shared library. This does not change a PS3 package.

**Duplicates.** The hosted queue skips already installed titles and repeat requests in the same output mode, including repeats in a batch. Use **Attach file** on an existing request. Matching ignores case, accents and punctuation. Include the artist to distinguish namesakes. The worker checks the inventory and local projects again before building. An existing validated local package can still be requested for installation. A renamed or alternate version can be a separate match.

## Test the vocals

For **Little Talks** and **Where You Are**, close the running factory and launch **Compare Vocals.cmd**. It prepares separate **A Original**, **B Experimental** and **C Consensus** copies, skips identical vocal charts and offers PS3 installation after validation. [Read the comparison guide](docs/VOCAL_AB.md) for setup, listening suggestions and how to collect feedback from both phones.

For the four-song follow-up, use **Playtest Vocals.cmd**. It builds only **D Playtest** and leaves the earlier versions in place. The [playtest guide](docs/VOCAL_AB.md#d-playtest) covers private cues, reference MIDI comparisons and resuming an installation.

To compare **D** with **E Handoffs**, close the factory and run **Handoffs.cmd**. It checks vocal starts, releases and singer turns on the same four projects. Only changed E copies that pass the checks are eligible for installation. See the [listening guide and measurements](docs/VOCAL_AB.md#e-handoffs).

The comparison launcher can also install new song folders over FTP with Rock Band 3 Deluxe idle at its main menu. Installs hold the console lock for the whole set and run the same checks as every other install (validation, unchanged package and chart, end-of-song check); the checked copy is what is sent. Wait for **Transfers complete**, then use **Refresh Library**. To resume a completed build, use [the install-only command](docs/VOCAL_AB.md#powershell-options). Regular Songbook package installations still use the XMB.

Tap a vocal song in **Library** and go to **Vocal playtest**. Pick Solo or a harmony part, enter the song time in minutes and seconds, choose what happened and tap **Save moment**. Either household member can mark a passage while the factory is offline. The hosted site shares these reports. Reconnect the updated home factory once to enable the controls for your songs.

Run [a vocal comparison](docs/VOCAL_LAB.md) to check the flagged passages across the available models. The phone shows measurements for the local chart after a fresh vocal check. Songs known only from PS3 metadata can still collect reports.

## Invite people

Songbook admits only the owner and people the owner invited from inside the app. Anyone else who signs in sees an **Invitation needed** page and nothing else.

**Who is the owner.** The account with the `FACTORY_OWNER` e-mail *and* one account id. If the site sets `FACTORY_OWNER_ID`, that id is the owner's. Otherwise Songbook pins the id of the first sign-in with the owner's e-mail (in the `owner_account` table). From then on another account that carries the same e-mail is treated as an ordinary visitor. **People** shows the owner their account id with **Copy**; setting it as `FACTORY_OWNER_ID` in the hosting settings makes the pin permanent. If you ever see **Invitation needed** on your own account, the pin holds a different id: set `FACTORY_OWNER_ID` to your id, or delete the `owner_account` row with the hosting platform's database tools and sign in again.

**Invite someone.** Signed in as the owner, tap **People**, optionally type a name that only you will see, and tap **Invite someone**. Use **Copy** or **Share** and send the link privately. Each link works once, expires after 7 days and is shown only at that moment; Songbook stores only a hash of it. The person opens the link while signed in and taps **Join Songbook**. The browser removes the link's secret part from the address bar straight away. If signing in drops the link, they can paste it into the **Invitation needed** page. **Revoke** cancels an unused link. **Remove** ends a member's access at once. Their requests the factory has not picked up yet are ended as **Error** ("Removed by the owner.") and those uploads are deleted; everything else, playtests included, stays without their name. **Cancel song request** on a queue entry does the same for any one request the factory has not reported on. Both are final on the site: a member cannot retry such a request (the owner still can), and later reports from the factory do not bring it back. A job the factory tab had already taken may still be built on the PC; it just no longer shows as active here. An upload that never finished (for example, the site stopped mid-upload) is ended after 10 minutes with "The upload did not finish. Attach the file again." and stops counting toward the limits.

**What members can do.** Browse the library, request songs (with a recording up to 24 MB), attach a file to or retry their own requests, and save vocal playtests. They see every request's title and status but not who asked, and never see anyone's e-mail address. They cannot pair the factory, ask for a PS3 install or manage people. Only the owner sees who asked for a request and members' e-mail addresses. The factory never receives who asked.

**Limits** (the owner is exempt): 3 songs in progress per member; 5 new requests or retries per member in 24 hours; 3 member retries per request (the owner's retries don't count; after that the owner decides); no new member requests while 20 songs are in progress in total; and 20 playtest moments per song and 60 in all per member in 24 hours. In progress means queued or being processed; requests that need audio, failed or are built do not count. Each limit is checked in the same database statement that writes the request, so requests sent at the same moment cannot slip past it, and an upload is stored only once its request is accepted. The constants are at the top of `songbook/worker.mjs`.

**Deployment order.**

1. Deploy this version. It immediately restricts Songbook to the owner and in-app members. Existing household accounts are locked out until they join: earlier requests do not record who filed them, so they cannot be turned into members automatically. Those earlier requests stay; only the owner can retry them.
2. Open Songbook once as the owner so your account id is pinned (or set `FACTORY_OWNER_ID`).
3. Send each existing household member a link and check that they appear under **Members**.
4. Only then, if wanted, set `FACTORY_OWNER_ID` to the id shown under **People** (this is required before admitting strangers) and widen the hosting platform's sign-in policy so that accounts that are not on the platform's own list can reach the site. That is a setting on the hosting platform, which this repository cannot see or check. If the platform cannot admit signed-in accounts beyond its own invite list, friends must still be added there as well, and in-app invites then only control what they can do.

## Connect the home factory

Use the existing Windows factory checkout with its models, vocal tools, Onyx and short drive mapping if applicable. For an update, let any build or installation finish, stop the running factory with **Ctrl+C** and close its paired browser tab. Save your local work before switching branches. Run these commands in PowerShell, then refresh your phone after **Factory online** appears. Requests stay in the queue.

```powershell
Set-Location C:\dev\waldo
git fetch origin
git switch codex/songbook-vocals
git pull --ff-only
& ".\Start Songbook.cmd"
```

Alternatively, double-click **Start Songbook.cmd**. It installs missing Songbook dependencies in the existing `.venv` using uv or pip, starts the worker and opens a private pairing link. Sign in as the **site owner** on that computer. Use Chrome or Edge and allow local network access when prompted. If sign-in loses the pairing link, open the printed `#factory=` address again on the same computer. Wait for **Factory online**. Leave both the terminal and the desktop tab open and keep the computer awake. A sleeping tab can delay pickup. Restart the launcher to pair again.

**Keep the pairing link private.** Only the plain bookmark belongs on the phones. The 127.0.0.1 link opens the PC's local queue. Use the HTTPS link containing `#factory=` in a new PC tab to connect the hosted site. The browser hides that suffix immediately after reading it. Each start creates a new key. The paired tab exchanges requests, progress and library metadata with a local service bound to 127.0.0.1. No public ports, VPN or router changes are needed. The factory treats everything from the paired tab as coming from the hosted site.

**What the hosted site sees.** For each song: title, artist, album, year, genre, whether it is built or on the PS3, and the chart statistics the Library filters use (difficulty tiers, note counts, voices, solos, length, sections, timing averages and peak speeds). For each request: its status and a fixed status note. For vocal playtests: an opaque play id per song (a keyed hash that cannot be turned back into a folder, shortname or song ID), a hash of the vocal chart's timing and pitch, the local vocal check's pitch match, missing and talky seconds and up to six times to check; each saved moment is a time, a part and an issue code. Never file paths, the console's address, song IDs, folder names or shortnames, author names, lyric text, error text or tokens. Uploads wait in the site's private storage until the factory has imported them; the site deletes its copy as soon as the factory reports the request (normally within one 15-second sync), and also when the factory refuses an upload. If the factory stays offline, uploads wait until it reconnects. Request titles, thumbnails and the last library snapshot stay on the site. The paired tab relays thumbnails and on-demand preview clips using opaque selectors. See the playback cache limits above.

**PS3 checks.** The factory checks webMAN on the console set in `config.yaml`. Quit games to the XMB. Waldo automatically reads the console's installed RB3 song metadata over FTP when paired at the XMB. Wait for **Library synced**. A fresh checkout can take several minutes. Keep FTP and webMAN on the home network.

**Console lock.** The PS3's FTP server serves one transfer at a time. Every tool here that uses the console's FTP goes through `rb3f/consolelock.py`: `rb3f deploy`, `rb3f library`, `rb3f vocals-ab` installs, Songbook installs and the Songbook library scan, `scripts/batch_songs.py` and the `scripts/ps3_*.py` tools. A git worktree of the factory uses the main checkout's lock. The lock (`tmp/ps3_install.lock`) names its owner process (pid, start time, command) and is refreshed every minute while held. It is taken over only when that process is no longer running; a running holder is never displaced, and a waiting job says which process to stop (`another job is using the PS3 link: pid … (…) since …`). A holder that finds its lock gone stops between whole files. Installers also raise a pause flag that long-running readers (scans, mirrors) obey. The Songbook scan never waits: while another job holds or waits for the console it skips the round and tries again two minutes later.

### Installation

Songbook can only *ask* for an install. The owner approves each one on the factory computer:

1. Someone taps **Install on PS3** (or a request was ticked **Ask to install on PS3 when ready**). The factory records the request in `tmp/songbook/installs.json` and the console window prints `rb3f sheets approve <row>`. Nothing is sent to the PS3.
2. On the factory PC, double-click **Approve Songbook installs.cmd** (or run `.\.venv\Scripts\python.exe -I -m rb3f sheets approve`), pick the queue row and type `yes`.
3. Waldo waits for the console lock (up to 10 minutes; otherwise "console busy" and the request stays), then copies the package and checks that copy (validation without hard errors, Magma, unchanged since the build, and the end-of-song check on its audio), checks the XMB, uploads exactly that copy, and verifies the installed files and metadata. It refuses to replace an installed song.

Each approval installs one song once. Requests expire after two hours; `rb3f sheets approve --decline ROW` refuses one. **Cancel approval** on the hosted page only withdraws a pre-approval the factory has not received yet; a request already listed by `sheets approve` must be declined there (or left to expire). A build that failed the checks is answered with the same refusal, without asking you again, until the song is rebuilt. Only songs this factory built can be installed; the hosted side cannot name a song, folder or file. No HTTP route of the local service installs anything, and there is no setting that lets the hosted site install on its own.

### Manual startup or builds only

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[songbook]"
.\.venv\Scripts\python.exe -I -m rb3f sheets serve --connect
```

If your environment uses uv without pip, install with `uv pip install --python .\.venv\Scripts\python.exe -e ".[songbook]"`. Open the printed pairing link on the PC. Add `--open-browser` to launch the tab automatically. Approve installs with `rb3f sheets approve`. A fresh environment created with `py -3.11 -m venv .venv` and the Songbook extra can host the queue. **Full builds require the existing factory setup** in [the factory design](docs/DESIGN.md), [audio notes](docs/AUDIO_NOTES.md) and [build notes](docs/BUILD_NOTES.md).

### Optional shared Google Drive

1. Create a service account and key using steps 1, 3 and 4 of [Google setup](docs/GOOGLE_SHEETS_SETUP.md). Enable **Google Drive API** in the same project. Share just your recording folder with the service account as a **Viewer**.
2. Copy the ID after `/folders/` from the folder URL to the top-level `drive_folder_id` in `config.yaml`. Set `google_sheets.credentials_file` to the key path. You can leave `google_sheets.enabled` false. Keep the key on the factory computer.
3. Put files directly inside the folder. Use `Artist - Title.flac` with optional `Artist - Title.lyrics.txt` (images are not imported). After checking `input/` and `music_library`, the worker looks for a unique filename match and imports the files into `input/drive/`. Title-only requests use the recording's artist tag or the filename credit when available, otherwise **Unknown Artist**.

### Local Wi-Fi only

For a separate local interface, run `.\.venv\Scripts\python.exe -I -m rb3f sheets serve --lan` and scan the terminal QR code. Use the computer's Wi-Fi address if several appear. Allow private networks only. The default port is 8765. Anyone with the current link and network access can read the library, upload files and request builds. Use plain HTTP only on trusted Wi-Fi. Omit `--lan` for computer-only access. Add `--no-worker` to browse and collect requests without processing. This interface has no deployment controls. Run one service per factory.

## What a request does

| Output | Result |
|---|---|
| RB3 package (`Song` in Sheets) | Ingest the original recording, separate, analyze, chart, validate, then build `songs/<slug>/dist/<slug>.pkg`. |
| Song + MP3 | Same build plus an MP3 copy in `dist/media/`. The original feeds the factory. |
| MP3 only (`Media`) | Extract the first audio stream from a local recording or video. Skip lyrics, charting and Onyx. Artist is optional on the phone. |

Uploads are stored under `input/mobile/` in a separate directory per request, under fixed names (`track.<ext>`, `lyrics.txt`, `cover.png`); an uploaded file name is never used as a path. The total request limit is 24 MB on the hosted site and 300 MB on the local service. Audio must have an audio/video extension and is decoded only by ffmpeg restricted to local files; lyrics must be UTF-8 text under 512 KB; a cover must be a JPEG, PNG or WebP image and is re-encoded. Choose one recording at a time to attach lyrics and a cover. For larger files, use a music folder. Keep the original file available until the request finishes.

- **Matching** favors track tags and excludes unrequested versions marked live, cover, karaoke, remix and similar. Explicit file choices win. Check the version yourself if the distinction matters.
- **Existing songs.** A request whose title (and artist, if given) matches a song in `songs/` or on the PS3 is linked to it: no second folder, no second song ID, and a finished or hand-arranged song is never rebuilt. A song still in progress keeps the request **Queued** until it is built. Different songs whose names give the same folder name get their own folders (`name_2`, ...).
- **Lyrics** come from a supplied file (`--lyrics`, or an uploaded lyrics file) or an embedded plain lyrics tag, then Waldo's existing speech recognition on your recording. For `Track.flac`, `Track.lyrics.txt` or `Track.txt` next to it is used. A plain `lyrics.txt` counts only when the recording is the only one in its folder. Use your own official text when accuracy matters. Lyrics stay in the project files. See [vocal notes](docs/VOCALS_NOTES.md) for singer tags and duet handling.
- **Artwork** is Waldo's own generated cover (`rb3f cover`) unless one is given explicitly: `rb3f new --cover`, or a cover uploaded with the request. Images that sit next to a recording (album artwork such as `cover.jpg` or `Track.jpg`) are never picked up. Both interfaces can display embedded front artwork from your recording or the Onyx cover. An explicitly chosen package cover takes priority over embedded artwork. The hosted library can also display a shared override.
- **QA** blocks builds with hard errors. **Built** means a package was produced. Install with an approved Songbook request or the existing deploy command on the computer. The Library shows **Installed** from the console inventory. The queue records the result of the request.

## Library and storage

The library combines the last `corpus/library.json` inventory with local `songs/*/dist/build.json` records. Connected Songbook reads `USRDIR/*/songs/songs.dta` on the PS3 at the XMB and retries a failed scan after two minutes. Successful scans repeat every 30 minutes. Scans add and update entries and keep previously known songs if folders disappear. To reconcile intentional removals, stop the factory and run `python -m rb3f library --dry-run` first, then `python -m rb3f library` if the results are complete. You can also point `library --local` at an existing USRDIR mirror. The connected tab requests a snapshot every two minutes and receives new metadata after scans and installations. The worker syncs the library to the selected backend on startup and every five minutes between jobs.

Difficulty uses the Sheets scale of 0–6. A dash means absent or unknown. Expert counts come from the local chart or the inventory's existing MIDI file. A chord counts once. **Busiest** identifies the highest note count, including ties. **Distinct** counts lane combinations or pitched vocal notes by pitch. **Notes/s** uses the chart's music duration. Solos use authored markers. These metrics describe the chart and do not measure a player's scores. Missing charts keep their available metadata.

The hosted source lives in [songbook/](songbook/) and shares [web assets](rb3f/web/) with the local service. Only requests made on the hosted site appear in its Requests view. Both interfaces show the same factory library once synced.

Local mode uses `queue.csv` and `corpus/songbook.csv`. On first use Waldo copies a legacy Sheets-format `corpus/library.csv` if present. The PS3 scanner keeps its own CSV. All are private and ignored by Git. Switching to Google changes where requests are stored. Finish existing local jobs first or copy pending rows to the Google tab. Use one worker computer for each queue.
