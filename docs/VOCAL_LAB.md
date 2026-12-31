# Compare experimental vocals

To play labeled copies on the PS3, use [Compare Vocals.cmd](VOCAL_AB.md). The commands below are for analysis only.

## Find Solo notes during quiet passages

When a vocal target continues after the singer stops, run this from the Windows checkout. Change the folder name to check another song.

```powershell
& .\.venv\Scripts\python.exe -I -u rb3f_dev.py vocals-check we_know_the_way --solo-gaps
```

Waldo prints up to ten time ranges and starting bar numbers from the saved Solo chart. It checks for targets with at least 0.30 seconds of unclear pitch or 0.15 seconds of very quiet audio. A gap with substantial quiet time in both the lead analysis and the full vocal stem is worth checking first. Breath, speech, background singing and imperfect separation can confuse the detector. Listen to each candidate before making changes. The check leaves the saved chart, QA reports and PS3 untouched.

## Compare vocal models

Start with one solo and one duet you can sing from memory. Use local stems, a beat grid, an existing chart and, when available, your own corrected lyrics. See the [listening protocol and definitions](VOCALS_PLAYABILITY.md). All extra models are opt-in. Normal builds still use FCPE, contour segmentation and the existing harmony routing.

## Windows setup

Use a working Waldo vocal environment. Start with the ONNX models and keep the factory's existing GPU dependencies.

```powershell
Set-Location C:\dev\waldo
$py = '.\.venv\Scripts\python.exe'
& $py -I -m pip install -e '.[vocal-comparison]'
& $py -I -m rb3f vocals-models rmvpe game
& $py -I -m rb3f vocals-compare baby_its_cold_outside --swift --include rmvpe consensus game joint
```

Replace the slug with your actual song folder. With uv and no pip in the environment, install the extra with `uv pip install --python $py -e '.[vocal-comparison]'`. The assets take about 0.8 GB of downloads for all three. The installer verifies SHA-256 before extracting specific files into the ignored `models/vocal_lab` directory. An incomplete directory is never overwritten. Existing speech and alignment tools may still need their own cached weights.

SOME needs PyTorch 2.6 or newer for checkpoint loading. If the main environment already has that version, only the last two commands are needed. For the documented factory with torch 2.5.1, create a separate CPU environment once. The worker detects it automatically.

```powershell
uv venv --python 3.11 .\envs\some
uv pip install --python .\envs\some\Scripts\python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .\envs\some\Scripts\python.exe librosa einops pyyaml mido
& $py -I -m rb3f vocals-models some
& $py -I -m rb3f vocals-compare baby_its_cold_outside --include some
```

## Reading a run

Open `songs/<slug>/qa/vocals_compare/summary.csv`. The active chart, active vocal analysis, song settings and validator report are preserved. Each variant gets its own check report and a scratch analysis under `analysis/vocal_candidates/<variant>/vocals.json`. Keep these files local. Scratch analyses can contain lyric text.

| Variant | What changes | What to listen for |
| --- | --- | --- |
| current | The chart already on disk | Hand edits, missing phrases and the original timing |
| default, range, conservative | Fresh baseline, altered octave treatment, or stricter speech detection | Register changes and spoken lines |
| swift, rmvpe | One different pitch tracker each | Wrong-register jumps and broken sustained notes |
| consensus | Start with FCPE. SwiftF0 and RMVPE must agree within 0.75 semitones in absolute pitch to replace an outlier or fill a dropout. | Whether recovered time belongs to the singer |
| game, some | A model may propose a split within one pitched syllable. Both sides need stable measured pitch, sufficient duration and a better fit. | Real vowel changes versus gratuitous short notes |
| joint | Match near-simultaneous backing attacks as a group, reserving held voices. Keep short stacks with two strong backing pitches and a distinct lead for at least 1.5 seconds. | Crossed lines and missing sustained harmonies. Compare `harm2_notes`, `harm3_notes` and `three_part_s`. |

`joint` affects polyphonic backing assignment. A duet already split by singer can be unchanged. Separating previously inseparable singers remains a different problem. The model split count is diagnostic, before final chart cleanup. Voting counts are before energy gating.

An independent torchcrepe track stays fixed across variants. Inspect missed seconds, notes over silence, pitch recall with and without octave credit, and each duet singer's solo passages. The `authoring` object in a check report compares phrase duration, density, pitch range, talkies and continuations with the aggregate of 115 Harmonix vocal charts in `corpus/profile.json`. A median outside the reference range can be musically intentional. These measures do not predict console scores.

If you have a locally licensed reference MIDI for **that recording**, append `--reference 'C:\path\to\reference.mid'` to a single-song comparison. Regenerated variants use the same offset estimated on the default run. Look at pitch-time F1, onset F1 at 50 and 100 ms, and harmony onset F1. The current chart is scored against the audio only. Alternate charts can disagree on perfectly playable lines.

For actual gameplay, play the same passage in Solo and Harmonies, swapping singers on the second pass. Record where the expected answer goes missing, where a pitch changes incorrectly and where a phrase leaves too little breathing room. Test one change at a time. Once chosen, the corresponding `rb3f vocals` flags are `--pitch-tracker`, `--note-model` and `--harmony-routing`. That command replaces active analysis. Follow the normal chart, check and build process before installing a package. Comparisons never install anything.

## Link the listening test to Songbook

Re-pair [Songbook](https://waldo-songbook.unhurriedheron2048.chatgpt.site) after updating the Windows checkout. Use **Library**, open a song and look for **Vocal playtest**. A time chip fills in the start of a flagged window from the local check. Enter the actual moment you heard the issue in minutes and seconds. Choose the part you were singing. Save good moments too so a later change can be checked for regressions.

The phones see the latest household reports for the song. The owner’s paired tab copies new reports to `corpus/playtests.sqlite3` during library refreshes, usually within two minutes. Repeated delivery is safe. Local Wi-Fi entries stay on the PC. The site receives no lyric text, recording, raw note data or filesystem paths from this feature. The short revision identifies the local vocal layout at sync time. It cannot verify what version the PS3 played.

The next `vocals-compare` writes `playtests.csv` beside `summary.csv` for the latest 100 moments on that build's song identity. It covers two seconds either side of each timestamp. Compare note counts, target duration, missed singing, silent targets and folded pitch recall. The solo line uses the same checker audio as the full report. HARM1 and HARM2 use the two separate stems of a detected duet. When individual audio is unavailable, the acoustic fields stay empty. Check `matches_flag_revision` before interpreting old feedback. On the phone, quality metrics are hidden if the check is stale, the local chart has changed or no singing was detected.

## Models and licenses

- [RMVPE via rmvpe-lite](https://github.com/thewh1teagle/rmvpe-lite/releases/tag/model-files-v1.0) runs on CPU with overlapping windows.
- [OpenVPI GAME 1.0.3 small](https://github.com/openvpi/GAME/releases/tag/v1.0.3) uses aligned word durations. [OpenVPI SOME](https://github.com/openvpi/SOME/releases/tag/v1.0.0-baseline) uses the baseline checkpoint with [pinned inference code](https://github.com/openvpi/SOME/tree/e523eef70777c1370199363de03eb37d66dce76e) in a separate process. The weights are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect the noncommercial restriction and attribution and sharing terms. No model files are in Git.
- [ROSVOT](https://github.com/RickyL-2000/ROSVOT) is an experimental adapter. Install the authors' environment and checkpoints separately, set `RB3F_ROSVOT_HOME` to that checkout and `RB3F_ROSVOT_PYTHON` to its interpreter, then include `rosvot`. It exchanges temporary local waveform chunks, word durations and returned MIDI. The authors' checkpoint host was inaccessible during development. Only the file exchange logic has been tested. Leave this option out of routine comparisons.

## Evidence so far

The automated tests use synthetic signals. In the held-chord test, Basic Pitch detected both backing voices, even when the second was about 18 dB quieter. The ordinary four-second part threshold discarded both. With the same lead and backing detections the joint option retained 2.562 seconds of three-part targets in a full comparison. The saved Harmony 3 report at 0:02 went from zero notes in the four-second window to one. A lone backing voice, octave doubles and low-confidence events failed the short-stack exception as intended.

On the alternating duet fixture the baseline and the consensus plus GAME trial both reached 98.2% folded voiced recall. These are regression checks for specific timing and routing behavior. Choosing a default still needs real songs and both console modes.
