# Vocal playtests

## E Handoffs

Close the Songbook factory when its current job finishes. Run **Handoffs.cmd** in the Windows Waldo folder where you ran the comparisons. It uses the same models, source projects and [optional private cues](#d-playtest) as D, plus SwiftF0 from the comparison tools. It skips missing projects and lists the projects it found. The PS3 can stay off until installation.

1. Open `dist/vocal-tests/handoffs.html` for the side-by-side results. Check up to three ten-second passages per mode. Use the exact game title including the four-character suffix. The suffix can differ between D and E.
2. If Waldo offers packages, leave Deluxe idle at its main menu and type **INSTALL** at Waldo's prompt. Wait for **Transfers complete** before using **Refresh Library**. Enter alone keeps the packages on the PC. The [regular comparison precautions](#what-to-expect) also apply. Restart **Start Songbook.cmd** to sync.
3. Keep calibration, mic and difficulty fixed. Test **Twist and Shout** in Solo for repeated pickups and releases before a response. In **Where You Are** check the intro, short answer and character changes in Harmonies. In **Little Talks** try the handoff and shared singing, then swap players. In **Jersey Giant** check the words against the voice at the bookmarked times. Flag a time on the exact version in Songbook.
4. For remote review, share only `dist/vocal-tests/handoffs-summary.json`. It contains song titles, versions, measured values, cue outcomes and suggested listening times. Audio, lyric text, file paths and console details stay on the PC. The local CSV has more identifying information.

Waldo reuses a matching D analysis or makes a new isolated D reference when necessary. A saved D analysis lets E skip the GAME model. It reads the D transcript and adjusts only the E copy. D packages are never required or installed by this command. Existing originals and A through D stay in place. To play a missing D on the console, run **Playtest Vocals.cmd** separately. Both versions keep D's check for an unsupported final guitar tap.

**Unchanged** means Waldo skipped a duplicate. **Review** withholds E if it loses a complete aligned answer or a successful private cue, increases the number of silent targets, loses 150 ms of continuous strong Solo coverage or loses more than the larger of 100 ms and 1% of total strong coverage. A changed Solo lyric sequence stops the comparison. Every offered package still needs Waldo's normal validation, Magma, MIDI track, identity and console checks. A package on disk does not confirm installation.

The private cue rows follow the order of each song's entries. **No match** means the context was missing from the rendered Solo words. Reply checks look for the supplied words on a different lane within three seconds. Sharing checks require the same words on two lanes at the same time. A correction checks the immediately preceding word. These checks cannot establish the correct singer or repair words absent from D. Complete replies use D's aligned backing words as their denominator, which omits anything never aligned. An authorized matching `reference.mid` enables separate onset, pitch and token scores.

For a local comparison without a PS3 connection, run the first command below in PowerShell after saving optional cues in `songs`. The second command resumes installation of existing E packages without running models. Add a source project folder name to either command for a single project, for example `we_know_the_way`.

```powershell
& .\.venv\Scripts\python.exe -I -u rb3f_dev.py vocals-ab --handoffs --project-only
& .\.venv\Scripts\python.exe -I -u rb3f_dev.py vocals-ab --handoffs --install-only
```

See [the controlled evaluation](VOCAL_HANDOFFS.md) for results, limitations and reproduction steps.

## D Playtest

Close the Songbook factory after the current job finishes. Use **Playtest Vocals.cmd** on the same Windows checkout as the original comparisons. It builds a separate D copy of **Twist and Shout**, **Where You Are**, **Little Talks** and **Jersey Giant** when the source projects are present. It skips missing titles and stops on ambiguous titles. An unchanged project reuses its saved D build. The originals and the A/B/C builds stay intact.

The launcher reads optional private feedback from `songs/Waldo-Cues.json`. If that file is absent and you saved it in your Windows Downloads folder, the launcher copies it into `songs` once. Edit the copy in `songs` for later runs. The file maps normalized titles to arrays of cues. Each cue uses a `match` of at least two consecutive words. A match bookmarks the passage in `dist/vocal-tests/playtest.html` and the Songbook feedback suggestions. The report shows times and counts only. The following example uses practice syllables.

```json
{
  "practicesong": [
    {"match": "la ma", "share": true},
    {"match": "da fa", "reply": "ta"},
    {"match": "ra pa", "previous": "ba", "replace": "na"}
  ]
}
```

- **Solo** keeps a single playable melody across character turns. D uses B's pitch tracker, checks nearby onsets and stops extending a held word through an aligned answer. Listen for dropped words and early repeated entries.
- **Harmonies** use singer tags and named section headers. The first three names get separate lanes, then additional characters reuse lanes in order. A shared cue covers the matched words through the end of their lyric line. If a separate pitch is unavailable, an explicit sharing cue uses unison. Replies already on the lead line are tagged for a second player where no other role is given. A new reply after a supplied lyric line needs audible support in the aligned window. In recognition-only projects a reply cue can identify existing words. It cannot supply an absent lyric line.
- **Corrections** change only the specified word immediately before the matching context, before alignment. Unmatched cues leave the text alone. For longer corrections, use a complete, locally supplied `lyrics.txt`. Keep private data under the ignored `songs` directory.
- **Guitar** checks the final detached tap against the stem level, attack and ending. D leaves marked passages protected and records any removal time. New guitar generation applies the same audio check before creating difficulties.

For an optional benchmark, place an authorized, readable MIDI chart of the same recording in the original project's `reference.mid`. The original and D share one estimated offset. See the D project's `qa/vocals/reference.json` for onset, pitch, word and harmony scores. A different edit or performance makes timing scores unreliable. The report also shows the Harmonix reference median where the local profile is available. After a confirmed install the launcher lists possible Beatles game and package paths by name on the internal PS3 drive. It reads directory names only for this check. An installed game can exist without the installer or a standalone MIDI.

Run the following from PowerShell in the checkout to inspect the list, build one song or resume an interrupted transfer. Use only the command you need.

```powershell
& .\.venv\Scripts\python.exe -I rb3f_dev.py vocals-ab --revision --plan
& .\.venv\Scripts\python.exe -I -u rb3f_dev.py vocals-ab --revision --guided little_talks
& .\.venv\Scripts\python.exe -I -u rb3f_dev.py vocals-ab --revision --install-only
```

Keep Deluxe idle at its main menu. Enter **INSTALL** only inside Waldo. Wait for **Transfers complete** before refreshing the library. Restart Songbook after the session.

## Play Little Talks and Where You Are side by side

Close the local Songbook factory after any running job finishes. Double-click **Compare Vocals.cmd** in your Waldo checkout. Use your existing Windows factory with its vocal tools, Onyx and Magma. The first run installs missing comparison dependencies and downloads the pinned RMVPE and GAME models. GAME weights are for noncommercial use. The [vocal lab guide](VOCAL_LAB.md) lists the models and licenses.

The launcher looks for `songs/little_talks` and `songs/where_you_are`. It also recognizes a unique matching title in another local folder. Each source needs a saved vocal chart, beat grid, vocal stem and the rest of the working arrangement. A PS3 inventory row alone lacks these files.

If you moved Waldo, open the folder containing `Compare Vocals.cmd`, `rb3f_dev.py`, `.venv`, `songs`, `models` and `tools`. A fresh Git checkout alone lacks the local projects and tools. The launcher prints its factory folder. Wait for Waldo to ask for `INSTALL` after it lists the test packages. Never type it at the normal Windows prompt.

## What to expect

| Label in the song list | What you sing |
| --- | --- |
| A Original | A copy of the saved local chart, including hand edits. The installed version on the console may differ. |
| B Experimental | FCPE with GAME note boundaries, range-only octave handling, conservative talkies and joint backing assignment. |
| C Consensus | The settings from B with FCPE, SwiftF0 and RMVPE voting on pitch. |

Look for titles like **Little Talks (B Experimental 4E2A)**. The four characters group copies from the same source snapshot. Each distinct version has its own numeric song ID. Unchanged inputs reuse the existing comparison. If two versions have identical vocal charts, Waldo skips the duplicate package and records the match in `dist/vocal-tests/comparison.csv`.

- The original project, PS3 song and scores stay separate. Test projects live in `songs/vab…`. They include independent copies of the audio. Leave room for those copies, Onyx work files and up to six packages.
- Waldo verifies that the instrument charts, tempo, events and sections stay the same. It places vocal overdrive on the new phrase boundaries for B and C. For **Where You Are**, both trials keep the ensemble split off because a prior run lost sung lines. See [the measurements in section 16.5](VOCALS_NOTES.md#165-where_you_are-with-its-lyrics-file---voices-on-vs-off).
- Leave Rock Band 3 Deluxe idle at the main menu or leave the PS3 at the XMB. Keep webMAN and FTP available. When Waldo asks, type **INSTALL** to send the set to the configured PS3, or press Enter to keep the packages on the PC. Only the install choice connects to the console. Waldo then takes the console lock for the whole set (if another console job holds it, Waldo names that process and stops after two minutes), checks every package like any other install (validation, unchanged package and chart, end-of-song check) and sends exactly the checked copy. The launcher checks for conflicts across the set before uploading. It never requests a reinstall.
- With Rock Band 3 running (US title ID `BLUS30463`), Waldo transfers only the five files for each new song over FTP. It verifies each file outside the game library before moving the complete folder into place. Stay out of songs and wait for **Transfers complete** before using **Refresh Library** in Deluxe. If the songs don't appear, restart the game once. Keep the song cache intact. At the XMB, Waldo uses the regular webMAN package installer. Other games block installation.
- If the console disconnects partway through, already installed copies stay installed. Re-run the launcher with the same sources. It skips entries with a matching console identity and a recorded successful deployment. Check any unconfirmed installs or pending uploads on the console before retrying.
- Restart **Start Songbook.cmd**. Once the library syncs, use the exact version title in [Songbook](https://waldo-songbook.unhurriedheron2048.chatgpt.site) on either phone. Check the **Installed** state. **Built** only confirms that the PC has a package.

## A short listening test

Open `dist/vocal-tests/comparison.html` on the PC to see each song's three versions in adjacent columns. The page works offline and can be printed. It lists what was built. Check Songbook for installation status.

1. Keep the microphone, calibration, difficulty and mix fixed. Compare A and B in Solo, then B and C in Harmonies. Swap singers on a second pass.
2. In **Little Talks**, listen for dropped replies and pitches that follow the other singer. In **Where You Are**, check the changes of lead singer and whether overlapping harmony parts stay singable.
3. Start with the times in the console output or the `solo_at` and `harmonies_at` columns of the CSV. Each marks a ten-second window where pitch targets, speech or note attacks changed. **Vocal playtest** suggests the same times first when the corresponding audio check is available.
4. Tap **Save moment** under the exact version you played. Enter the actual time and part. A **Felt right** mark on a good version helps identify which change to keep. Give the paired desktop tab a library refresh cycle to sync.

## PowerShell options

To resume after the console check stopped a completed build, use this command in the Waldo folder. It checks the saved comparisons for both songs, skips verified installs and stops if an input or package changed. It cannot build or run the models.

```powershell
& .\.venv\Scripts\python.exe -I -u rb3f_dev.py vocals-ab --install-only
```

Run the following commands individually from the checkout. The first checks for the two source projects without building. The second shows saved feedback by version.

```powershell
& .\.venv\Scripts\python.exe -I rb3f_dev.py vocals-ab --plan
& .\.venv\Scripts\python.exe -I rb3f_dev.py vocals-ab --results
```

To use different folders, pass one or more exact local folder names after `vocals-ab`. Use `--guided` for setup and the install prompt. With the [optional models installed](VOCAL_LAB.md), omit that flag to build locally or use `--project-only` to validate and export Onyx projects without compiling packages.

The CSV identifies each copy, file, duplicate, voice count, missed singing time and octave-tolerant pitch recall. A common independent audio estimate is used for each song. In a duet or stack it can follow a different singer. Your listening test is the deciding evidence.
