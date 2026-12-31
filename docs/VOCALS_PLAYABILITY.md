# How to compare Waldo vocals

For the optional pitch vote, note models, harmony assignment and reference comparisons, see [Compare experimental vocals](VOCAL_LAB.md).

**Start with the solo handoffs.** When the other singer answers, a solo player should get that answer. A sustained note should keep its duration, and two simultaneous lines should stay singable by one player per part. Count how often the player gets the right pitch at the right time. Check the feel with the same recording, mix and difficulty on the console.

## What the duet tells us

Recounting the pitched notes in the [review brief](VOCALS_REVIEW_BRIEF.md) gives two different rankings. Both denominators include the notes judged silent and exclude spoken notes.

| Lead note test | Waldo in the brief | rbchart duet in the brief |
|---|---:|---:|
| Same register, within 1.5 semitones | 241 / 342 (70.5%) | 381 / 517 (73.7%) |
| Also credit the octave verdicts | 273 / 342 (79.8%) | 391 / 517 (75.6%) |

These are note counts against one pitch estimate. Neither percentage predicts a game score. A short continuation has the same vote as a sustained vowel. A missing line gets no votes. The mixed track can follow the other singer. The player's preference is good reason to retest the latest builds side by side.

Three details matter before drawing conclusions.

* The brief's 342 pitched notes and 54 talkies total 396, two short of the reported 398. [Round 9, §16.4](VOCALS_NOTES.md#164-duets-octave-verdicts-and-talkies-baby-its-cold-outside) records a different run with 237 same-register matches. Keep the chart hash, analysis settings, recording and reference version together.
* In that earlier run, checking the singer's own stem cleared 10 of 32 octave flags and 20 of 52 wrong-note flags. Only three of the octave flags differed from the analyzed pitch. Waldo already skips whole-phrase octave shifts for singer-tagged parts. The per-note corrections are separate.
* The pinned [rbchart note builder](https://github.com/a-fielding81/rbchart/blob/253749d3e30ecdc0cab429e784e85abf770c7881/vocalnotes.py#L355-L389) can add several continuations per syllable. Its [MIDI writer](https://github.com/a-fielding81/rbchart/blob/253749d3e30ecdc0cab429e784e85abf770c7881/vocalnotes.py#L438-L441) mirrors the lead into HARM1. Treat the particular duet export in the brief as a distinct comparison artifact. The 154-note difference alone cannot establish how many words or seconds were missing. The repository was reviewed as a reference. No rbchart code was imported.

## Run a local comparison

Use the Waldo checkout containing these changes, the existing vocal environment and songs that already have stems and `chart/chart.json`. The examples assume PowerShell and a checkout in `C:\dev\waldo`. Run from the checkout root.

```powershell
Set-Location C:\dev\waldo
$py = '.\.venv\Scripts\python.exe'
& $py -I -m rb3f vocals-compare baby_its_cold_outside
```

`current` reads the saved chart, including hand edits. `default` regenerates with FCPE, automatic octaves and automatic speech. `range` changes just octave treatment. `conservative` changes just speech classification. Each variant uses the same independent torchcrepe measurements from the default run. Keep `lyrics.txt`, the stems, separator, and beat grid fixed. Recognition can add variation when text is missing.

To include SwiftF0 and install the reference evaluation dependencies in an already configured Waldo environment, use the optional extra. If this environment uses uv, the equivalent install is `uv pip install --python $py -e '.[vocal-comparison]'`.

```powershell
& $py -m pip install -e '.[vocal-comparison]'
& $py -I -m rb3f vocals-compare baby_its_cold_outside little_talks where_you_are great_balls_of_fire_live dont_stop_believin twist_and_shout --swift
```

The comparison prints a table. It refreshes `songs/<slug>/qa/vocals_compare/summary.csv`, a numeric `check.json` in each variant folder, and scratch analyses in `analysis/vocal_candidates/<variant>/vocals.json`. The scratch analyses contain private text, like the normal analysis. Keep them local. The comparison leaves `song.json`, the active analysis, `chart.json` and `qa/vocals/check.json` untouched. It can populate model and audio caches. It does not build or install a package.

For pictures of flagged windows, use the scratch file directly. This standalone check uses the candidate's own stem selection. Use the CSV for controlled comparisons.

```powershell
$slug = 'baby_its_cold_outside'
$candidate = ".\songs\$slug\analysis\vocal_candidates\range\vocals.json"
& $py -I -m rb3f vocals-check $slug --candidate $candidate
```

For a song with a matching local human-authored MIDI, run `vocals-compare` for that song first. Set `$slug` and `$reference` to the local song folder name and the MIDI path.

```powershell
$candidate = ".\songs\$slug\analysis\vocal_candidates\range\vocals.json"
& $py -I -m rb3f vocals-eval $slug $reference --candidate $candidate --out ".\songs\$slug\qa\comparison.json"
```

`vocals-eval` renders the saved `analysis/vocals.json` as `main` and applies its reference time offset to `candidate`. Inspect the offset if the song versions differ. A constant shift cannot fix a different arrangement or a live tempo. Reference lyrics stay in memory.

## Read the numbers

| Question | Measure |
|---|---|
| How much singing gets a note? | `voiced_without_note_s` and `inside_phrase_without_note_s` use the actual tubes. `uncovered_s` still means continuous singing outside phrase markers. The checker flags uninterrupted gaps of at least one second inside a phrase. |
| Is the note pitched correctly while it lasts? | `same_register_share` and `octave_folded_share` measure the 10 ms frames with both a voiced signal and a pitched note. Both use ±1.5 semitones. `octave_folded_voiced_recall` uses all voiced frames as the denominator. Missing or spoken notes get no pitch credit. An empty denominator gives no value. |
| Did we gain words or split holds? | `syllables` counts non-continuation notes, including placeholders and talkies. `continuations` counts `+` notes. Read both beside `talky_s`, `unvoiced_under_note_s` and the windows. Voicing can disappear on consonants and speech. |
| Which voice did we follow? | With two separate stems and a duet layout, `duet.harm1` and `duet.harm2` judge each singer on the corresponding stem. `solo_notes` uses unique matches by tick and pitch. Ambiguous unisons and unmatched edits are counted separately. `harmony_reference` labels the older aggregate check. |
| Is a candidate closer to a human chart? | `pitch_time` reports precision, recall and F1 over pitched frames within ±1 semitone, with both register choices. False extra time hurts precision. Missing time hurts recall. Also compare 50/100 ms onset F1, phrase boundaries and talky errors. |

## What changed in charting

* For duet detection, Waldo removes backing audio that was copied into a silent lead passage for solo play. If a second singer gets a separate pass, their audio stays on their own stem. Solo arrangements retain the copied backing. On a synthetic 2.5-second reply, the old detector counted zero seconds of B solo and 2.2 seconds of overlap. The corrected detector found 2.5 seconds of B solo and zero overlap. The exported HARM1 stopped taking a fragment of B's reply.
* In the same test, the combined vocal signal gave all four notes a pass both times. Checking each stem separately caught one HARM1 note over silence before the fix and none afterward. HARM2 missed 0.15 seconds of voicing before and 0.03 seconds afterward. The CSV includes each part's silent notes and missed seconds to expose this case.
* At a handoff, a 100–350 ms apparent overlap can come from the unvoiced end of the previous word. Waldo checks for a confident new attack, leaves the preceding voiced frames intact, and shortens only the unvoiced tail before routing the reply. Explicit spoken hints and genuine overlaps retain their original handling.
* The checker drops the duplicate endpoint of each padded 30-second torchcrepe chunk. Re-run older reports for consistent timing. An edit to HARM1 or a talky flag now invalidates the QA hash.

Use the following independent controls on `rb3f vocals`. A command-line value takes precedence over the same key in `song.json`. Generating with `--out` keeps a trial separate from the active analysis. Re-run analysis when changing options, since some choices occur before chart conversion.

| Flag | Song setting | Effect |
|---|---|---|
| `--pitch-tracker fcpe` or `swift` | `pitch_tracker` | FCPE remains the default. Optional [SwiftF0](https://github.com/lars76/swift-f0) 0.3.0 maps the nearest 16 ms prediction to each 10 ms frame. Confidence below 0.5 stays unvoiced. Both trackers use the same energy gate. |
| `--octaves auto` or `range` | `octaves` | `range` skips the analysis correction, the phrase plan and the stray-note fold. Pitch rounding and legal MIDI bounds 36–83 still apply. |
| `--talkies auto`, `conservative` or `off` | `talkies` | `conservative` protects stable, mostly voiced fast phrases. `off` disables the automatic phrase classifier. Explicit speech hints still apply. The chart writer can fall back to speech if no pitch can be assigned. |

## Decision order

1. Check timing and solo coverage first. Inspect the worst incomplete answers and long gaps on the six songs above, with the supplied text. Recheck the same passages with the current build and a blinded solo and two-player A/B. Look for late entries, clipped vowels, missing answers and awkward register changes.
2. Test the tracker and octave changes independently. Use the local Starman and You're Welcome references as controls. Compare each song separately and summarize by song, so the densest chart cannot dominate. A pure octave change cannot repair a wrong pitch class.
3. Test conservative speech on fast sung passages and a rap control. Keep a per-song choice where performances are ambiguous. Measure speech recall alongside false talkies. Keep transcription experiments separate by withholding the text only for the ASR test.
4. If the remaining misses cluster around attacks and held vowels, benchmark a singing-specific boundary model such as ROSVOT or GAME with the same pitch track and the same text. If errors occur mainly during simultaneous singing on one stem, prioritize voice separation there. A single pitch tracker cannot verify a three-voice chord.

The synthetic fixtures establish timing, routing and evaluation behavior. The preference test, six-song comparison and two official-reference checks require the local recordings and charts.
