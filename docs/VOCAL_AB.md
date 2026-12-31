# Play Little Talks and Where You Are side by side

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
