# Compare experimental vocals

Start with one solo and one duet you can sing from memory. Use local stems, a beat grid, an existing chart and, when available, your own corrected lyrics. See the [listening protocol and definitions](VOCALS_PLAYABILITY.md). All extra models are opt-in. Normal builds still use FCPE, contour segmentation and the existing harmony routing.

## Windows setup

Use a working Waldo vocal environment. Check the interpreter first. SOME needs matching PyTorch and torchaudio versions in the 2.6–2.8 series for safe checkpoint loading and Waldo's existing forced alignment. The experiment was tested with 2.8 on CPU. Leave a working GPU installation alone if you only want to try the ONNX models.

```powershell
Set-Location C:\dev\waldo
$py = '.\.venv\Scripts\python.exe'
& $py -I -m pip install -e '.[vocal-comparison]'
& $py -I -m rb3f vocals-models rmvpe game some
& $py -I -m rb3f vocals-compare baby_its_cold_outside --swift --include rmvpe consensus game some joint
```

Omit `some` in both commands to skip that dependency. Replace the slug with your actual song folder. The assets take about 0.8 GB of downloads for all three. The installer verifies SHA-256 before extracting specific files into the ignored `models/vocal_lab` directory. An incomplete directory is never overwritten. Existing speech and alignment tools may still need their own cached weights.

## Reading a run

Open `songs/<slug>/qa/vocals_compare/summary.csv`. The active chart, active vocal analysis, song settings and validator report are preserved. Each variant gets its own check report and a scratch analysis under `analysis/vocal_candidates/<variant>/vocals.json`. Keep these files local. Scratch analyses can contain lyric text.

| Variant | What changes | What to listen for |
| --- | --- | --- |
| current | The chart already on disk | Hand edits, missing phrases and the original timing |
| default, range, conservative | Fresh baseline, altered octave treatment, or stricter speech detection | Register changes and spoken lines |
| swift, rmvpe | One different pitch tracker each | Wrong-register jumps and broken sustained notes |
| consensus | Start with FCPE. SwiftF0 and RMVPE must agree within 0.75 semitones in absolute pitch to replace an outlier or fill a dropout. | Whether recovered time belongs to the singer |
| game, some | A model may propose a split within one pitched syllable. Both sides need stable measured pitch, sufficient duration and a better fit. | Real vowel changes versus gratuitous short notes |
| joint | Match near-simultaneous backing attacks as a group, reserving held voices. | Crossed lines and misplaced harmony entries |

`joint` affects polyphonic backing assignment. A duet already split by singer can be unchanged. Separating previously inseparable singers remains a different problem. The model split count is diagnostic, before final chart cleanup. Voting counts are before energy gating.

An independent torchcrepe track stays fixed across variants. Inspect missed seconds, notes over silence, pitch recall with and without octave credit, and each duet singer's solo passages. The `authoring` object in a check report compares phrase duration, density, pitch range, talkies and continuations with the aggregate of 115 Harmonix vocal charts in `corpus/profile.json`. A median outside the reference range can be musically intentional. These measures do not predict console scores.

If you have a locally licensed reference MIDI for **that recording**, append `--reference 'C:\path\to\reference.mid'` to a single-song comparison. Regenerated variants use the same offset estimated on the default run. Look at pitch-time F1, onset F1 at 50 and 100 ms, and harmony onset F1. The current chart is scored against the audio only. Alternate charts can disagree on perfectly playable lines.

For actual gameplay, play the same passage in Solo and Harmonies, swapping singers on the second pass. Record where the expected answer goes missing, where a pitch changes incorrectly and where a phrase leaves too little breathing room. Test one change at a time. Once chosen, the corresponding `rb3f vocals` flags are `--pitch-tracker`, `--note-model` and `--harmony-routing`. That command replaces active analysis. Follow the normal chart, check and build process before installing a package. Comparisons never install anything.

## Models and licenses

- [RMVPE via rmvpe-lite](https://github.com/thewh1teagle/rmvpe-lite/releases/tag/model-files-v1.0) runs on CPU with overlapping windows.
- [OpenVPI GAME 1.0.3 small](https://github.com/openvpi/GAME/releases/tag/v1.0.3) uses aligned word durations. [OpenVPI SOME](https://github.com/openvpi/SOME/releases/tag/v1.0.0-baseline) uses the baseline checkpoint with [pinned inference code](https://github.com/openvpi/SOME/tree/e523eef70777c1370199363de03eb37d66dce76e) in a separate process. The weights are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect the noncommercial restriction and attribution and sharing terms. No model files are in Git.
- [ROSVOT](https://github.com/RickyL-2000/ROSVOT) is an experimental adapter. Install the authors' environment and checkpoints separately, set `RB3F_ROSVOT_HOME` to that checkout and `RB3F_ROSVOT_PYTHON` to its interpreter, then include `rosvot`. It exchanges temporary local waveform chunks, word durations and returned MIDI. The authors' checkpoint host was inaccessible during development. Only the file exchange logic has been tested. Leave this option out of routine comparisons.

The automated tests use synthetic signals. A clean oscillator is useful for testing a detector, though it cannot establish which setting works best for a real singer.
