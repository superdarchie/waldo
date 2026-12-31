# D and E vocal evaluation

**E Handoffs is an opt-in playtest.** These results are from generated inputs. They do not establish how the four requested recordings sound, whether an individual word is correct or whether an installation reached a PS3. See [the Windows instructions](VOCAL_AB.md#e-handoffs) for the local run.

## What changed

- E starts with an isolated copy of D's analysis. SwiftF0 and local energy changes provide a second measurement of attacks and releases. E can shorten a continuation through faint pitched spill or a louder reply. It leaves speech and deliberate shared holds alone during release trimming. Isolated octave changes need agreement from the new tracker and both neighbors.
- Solo keeps the lyric attacks across singer changes. Harmonies can pass a cued reply to another player, route an entire backing-only phrase when the original analysis promoted it into Solo, or share three or more independently attacked words when a second distinct pitch is audible. E uses the recorded stems and supplied roles. It cannot identify cast members by ear.
- E retries missing pitches for supplied replies at their aligned times. It can join a short unpitched fragment to its neighboring syllable in the same word. It can extend a phrase marker to fit a supplied answer or intro up to eight beats away, subject to length and neighbor checks. No Solo notes are added for those extensions.
- The checks use the rendered chart. The comparison uses the same independent CREPE reference on both sides. E never uses CREPE to choose the timing or pitches. The full pitch score includes quiet frames and can favor a bar that follows bleed. The strong-voice score counts independently voiced frames above the louder of −60 dBFS and 14 dB below the track's reference level. It accepts octave-equivalent pitches and voiced talkies. Disagreements require listening.

## Controlled results

These runs use the same supplied syllables and clocks on both sides. The archived D code at `8421aa9` produced the same baseline counts as the comparison runner. The tests exercise timing, routing and chart rendering after alignment. They do not measure transcription accuracy.

| Generated activity patterns | D | E |
|---|---:|---:|
| Shifted attacks within 50 ms | 0 / 36 | 36 / 36 |
| Median absolute onset error | 100.6 ms | 8.8 ms |
| Excess hold across 9 responses, total | 1.800 s | 0.113 s |
| Complete two-word replies together on one harmony lane | 1 / 4 | 4 / 4 |
| Cued answers separated from caller | 0 / 3 | 3 / 3 |

The last two rows are deliberately difficult examples with known roles or reply times. The turn test varies the caller's assigned lane. They do not estimate a success rate across songs.

### Fresh audio batches

Twelve held-out seeds produced 12 sequences of 59 seconds each. Each sequence has 18 groups of three generated vowel sounds. The pitch varies between groups. Each group includes modulation, reflections and a low-level pitched signal between attacks. Two thirds of the anchors were shifted randomly by 55–140 ms in either direction. The others stayed on time. Both versions used FCPE for D's pitch analysis. The measurements below use MIDI written and read back from each complete chart.

| Measurement | D | E |
|---|---:|---:|
| Shifted starts within 50 ms | 101 / 432 | 430 / 432 |
| On-time controls within 50 ms | 197 / 216 | 215 / 216 |
| Median of batch median errors, shifted starts | 89.94 ms | 9.87 ms |
| Median of batch 90th percentile errors, shifted starts | 131.39 ms | 22.78 ms |
| Target time outside the generated voice intervals | 280.383 s | 17.646 s |
| Generated voice time without a target | 8.369 s | 5.197 s |
| Notes with no overlap with any generated voice interval | 40 | 0 |
| Dropped lyric attacks | 0 | 0 |

The excess holds in D were deliberately provoked by uninterrupted pitched spill. Actual stems may have much less. E still missed the 50 ms threshold on three attacks. The MIDI checks also require no overlapping notes on a lane and full enclosure by phrase markers. Controls cover soft endings, gradual fades, sustained chords, distinct pitches, unison bleed, rests, spoken answers and preserved Solo words.

### Other checks and tradeoffs

- **Synthetic speech.** Four Flite voices, 64 isolated syllables, artificial reflections and noise. A clean energy envelope supplied the timing reference. Both versions kept all 64 attacks and landed 60 within 50 ms. Target time outside the envelope fell from 11.03 to 5.90 s. Uncovered speech rose from 1.44 to 1.47 s. This is a small regression on that measure.
- **Independent pitch check.** On a separate nine-attack project with intentional pitched spill, E covered 2.74 of 2.79 seconds of strong singing vs 2.66 for D. Both had zero silent Solo targets. Unrestricted folded recall fell from 58.2% to 34.5% because the reference also tracked the quiet tone. E's chart passed project validation and exported nine lyric attacks in `onyx/notes.mid`. The synthetic clock supplied the alignment.
- **Clean controls.** The saved synthetic duet and held-chord projects produced identical D and E charts, with 3.70 s and 2.93 s of strong coverage respectively and zero silent Solo or harmony targets. Repeating the comparison reused all four analyses and skipped both duplicate packages. All 42 files in the two D folders matched their originals byte for byte.
- **Installation.** Offline tests use inert package fixtures and a simulated console. They check that only a changed, eligible E is transferred and that existing songs and D stay unchanged. A local Onyx project export, a validated package and an installed song are separate results.

## Reproduce

Use a factory environment with the vocal models, comparison dependencies and pytest installed. From the repository root, point Python at the checkout. The optional speech check needs an FFmpeg build with the local Flite filter. None of the exercises needs song media or console access.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$py = ".\.venv\Scripts\python.exe"
& $py tests/test_vocal_handoffs.py
& $py tests/test_vocal_handoffs.py --candidate
& $py tests/vocal_signal_bench.py 2267 2441 2797 3109 3539 3777 4201 4609 4883 5201 5723 6037
& $py tests/vocal_speech_bench.py
& $py -m pytest -q tests tests/vocal_signal_bench.py -rs
```

Running the signal script without seed arguments uses the eight development batches. The regular unit suite uses generated fixtures. Tests requiring a private corpus, a real built package, a console mirror or a local song chart may skip when those inputs are missing.
