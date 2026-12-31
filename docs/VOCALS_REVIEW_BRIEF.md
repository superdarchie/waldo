# Vocals: where we stand against rbchart, and what to improve

Brief for an outside reviewer. 2026-12-30. Full design: `docs/VOCALS_NOTES.md`. Survey of options:
`research/vocals_options_survey.md`. No lyric text appears in this file.

## The comparison

One song charted by both tools ("Baby It's Cold Outside", a two-singer duet), both charts judged
against the same separated vocal stems with an independent pitch tracker (torchcrepe). "Ours" is
the current build, after this week's fixes; "before" is ours two days earlier.

| Measure | rbchart "(Duet)" | Ours now | Ours before |
|---|---|---|---|
| Lead part: notes on the exact sung pitch | 74% (381 of 517) | 70% (241 of 342) | 65% |
| Lead part: right note, wrong octave | 10 | 32 | 51 |
| Lead part: wrong note | 82 | 48 | 49 |
| Lead part: note over silence | 44 | 21 | 25 |
| Lead part: total notes for a solo singer | 552 | 398 | 383 |
| Notes marked as spoken (talkies) | 35 | 54 | 57 |
| Phrases that equal one lyric line (of 66) | 22 | 36 | 16 |
| Harmony 1 / harmony 2 notes on pitch | 71% / 66% | 81% / 73% | no per-singer parts |

Reading: rbchart leads on lead-line pitch, octave stability, how much a solo singer gets to sing,
and restraint with spoken notes. We lead on phrasing, clean note boundaries and harmony accuracy.
The owner, playing both, finds rbchart's vocals clearly better; the versions of ours they had
played until today predate most of the "now" column.

## What works in rbchart's vocal code (read, not run; GPL-3.0, so ideas only)

1. **Exact lyric text first.** It starts from the full lyric text and force-aligns it to the
   vocal stem (wav2vec2 CTC over the whole song). Words are right by construction. We now do the
   same when the owner supplies a lyrics file; without one we recognise words (about 12-19% wrong).
2. **One lyric line = one phrase**, split inside a line only at a pause over 1.5 s. Simple, and
   phrases always follow the text. We adopted this for the lyrics path.
3. **Notes rebuilt from the pitch contour inside each word** (`vocalnotes`): SwiftF0 pitch,
   5-frame median, a new note when pitch stays more than 0.75 semitone away for 64 ms, at most
   four notes per syllable, note start snapped to the nearest voicing onset, and singing that
   resumes shortly after a syllable becomes continuation notes rather than being cut.
4. **It trusts the pitch tracker's octave.** Notes are only folded into the legal range. We run an
   octave "plan" (per-note fixes plus whole-phrase moves) that creates most of our octave errors.
5. **Composite lead for duets.** The solo part is the union of both singers' lines, each singer
   also has a full part of their own. A solo player always has something to sing. We adopted the
   per-singer parts; our composite is still thinner (398 vs 552 notes).
6. **Conservative spoken notes.** Phrase-level thresholds, raised when exact lyrics are present.
7. **A self-check with pictures** that it iterated against (pitch-right went 32% to 83% on its
   test song). We built an equivalent this week (`rb3f vocals-check`).

Where it is weaker than ours: constant-tempo charts, no real harmony extraction, a smaller
recogniser and aligner, phrase markers that overlap or are left open, no tests, and audio that ends
before the chart's end marker (the pattern behind songs that hang at the end).

## What we should improve, in priority order

1. **Pitch and octave on the lead line.** Compare pitch trackers on our stems (ours is FCPE;
   candidates SwiftF0, RMVPE) against the two official reference charts and the checker, and test
   removing the octave plan entirely in favour of range folding only. Expected to close most of
   the 70% vs 74% and 32 vs 10 gap.
2. **A fuller solo part.** In duets and call-and-response songs, make the solo part the union of
   the lines (as rbchart does) instead of choosing one voice; check against the official charts.
3. **Fewer spoken notes when a lyrics file exists.** Default to pitched unless the evidence for
   speech is strong; add a per-song switch.
4. **Note boundaries from a singing-specific model** (ROSVOT or GAME) as an alternative to
   pitch-contour segmentation, scored with our evaluation before adoption.
5. **Two singers in one stem and stacked harmonies.** Try the male/female chorus separation model;
   today a held three-voice chord is not recovered.
6. **Words without a lyrics file.** Two recognisers are now merged (about 21% to 19% of words
   wrong on six songs, 14% to 12% without the duet); the rest needs a better model or lyric text.

## Questions for the reviewer

- Is the single-song comparison misleading us? It is one duet; we have six songs with exact lyric
  text and two official reference charts to test on.
- Is "exact pitch against an independent tracker" the right target, given the game scores with
  octave tolerance and a pitch window?
- Which of items 1-5 would you do first, and is anything missing?
