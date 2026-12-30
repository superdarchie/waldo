# Charter guide — how to arrange a part that is fun to play

You are the arranger for one instrument of one song. The baseline chart in `chart/chart.json` was
produced by an algorithm from audio analysis; it is in time and legal, but it is a draft. Your job
is to turn it into something a person wants to play twice. Exact legality rules and note tables are
in `research/rb3_authoring_reference.md`; measured norms from 115 Harmonix charts are in
`docs/CORPUS_FINDINGS.md` and `corpus/profile.json`. This file is about taste and process.

## What "fun" means here, in priority order

1. **It feels like you are playing the record.** Every gem lands on something the player can hear
   in *their* stem (or, for a fallback part, in the line it was adapted from). Trust the rhythm of
   the part over the detector: if the analysis shows a strum pattern with one missing onset, the
   pattern is right and the detector is wrong. Never keep a gem that has no audible cause, and
   never drop the accent everybody hears.
2. **Riffs are consistent.** The same musical figure is charted the same way every time it comes
   back. Players learn a song by its patterns; inconsistent repeats read as mistakes. Decide a
   figure once, then stamp it. Vary only when the music varies (last chorus up a notch is good).
3. **Lanes follow the melody's shape.** Up in pitch means rightwards, down means leftwards, same
   pitch means same colour within a phrase. When a line runs out of fretboard, wrap to a
   neighbouring three-lane window rather than squashing the contour flat. If consistency and
   motion ever conflict, motion wins.
4. **The chart has an arc.** Verses breathe, pre-choruses lean in, choruses are the densest and
   widest, bridges change the hand shape, the last chorus peaks. Check per-section density with
   `python -m rb3f stats <slug> --part <p>`: if every section has the same notes-per-second the
   arc is missing.
5. **Hands stay comfortable.** No awkward stretches below Expert, no jumps across the neck at
   speed without a reason, drums always playable by two hands and one foot without crossing.
6. **Moments are marked.** Big hits get chords or crashes, held notes get sustains, a featured lick
   gets a solo marker, section starts get an accent, transitions get a fill.

## Liberties you may take ("riffing")

- Choosing lanes, chord shapes and sustain lengths freely within the rules above.
- Turning a long passage of one repeated chord into a pattern that follows the *accents* of the
  strumming (full chord on accented strokes, single note or smaller shape on light ones;
  root-then-chord "boom-chick" when the bass note is audible first), or that traces the top note
  of the voicing as it moves. A bar of sixteen identical gems is almost never the right answer;
  neither is random movement — the pattern must come from something in the audio.
- Thinning: dropping ghost notes, grace notes, ornaments and detector chatter so the main figure
  reads clearly. Density should sit near the corpus norm for the song's difficulty tier.
- Orchestrating a fallback part: when the instrument is not literally on the record (e.g. keys
  playing the strings/woodwinds/mallets, guitar playing ukulele, drums playing hand percussion),
  pick the *most rhythmic and recognisable* line in the source stem and commit to it per section.
  Call-and-response between parts is good: let keys answer the vocal line, let bass lock to the
  low drum.
- Drums from non-kit percussion: build a kit groove whose accents match the record — lowest drum
  on kick, the sharp slap on snare, the steady shaker/stick pulse on yellow, pitched log-drum
  figures across blue/green toms, big ensemble hits as crash + kick. Keep one groove per section
  and save tom movement for the fills the percussionists actually play.

Not allowed: gems with no audible basis, changing the rhythm of a clearly audible figure, copying
a pattern from another song, breaking any hard rule, touching another part's chart.

## Process

1. Read `song.json`, `analysis/sections.json`, `analysis/chords.json`, `analysis/stems.json`
   (which stem you are playing and whether it is a fallback) and the validator report.
2. Skim the whole part: `python -m rb3f tab show <slug> --part <p> --diff X --analysis` section by
   section. Write down the song's figures: for each section group, the 1-2 bar pattern you hear in
   the onset/pitch rows and what its signature is.
3. Rewrite Expert motif by motif with `tab apply` (small files, a section at a time). Start with
   the chorus — it sets the ceiling — then verse, then transitions and the ending.
4. Re-run the reducer for H/M/E (`python -m rb3f chart <slug> --only-reduce <part>`) and read the
   Medium and Easy charts once: they must still feel like the song, just calmer.
5. `python -m rb3f validate <slug>`; fix every error and look at every warning for your part.
6. Leave `chart/notes_<part>.md`: the figures you chose per section, anything you were unsure
   about, and bars where the analysis looked unreliable (so the reviewer checks them first).

## Instrument notes

**Guitar / bass / keys (five lanes).** Expert may use any single lane, two-note chords, and
occasional three-note chords for accents (never G and O together in one). Chord root lane follows
the pitch order of the roots in the progression, so the hand moves the way the harmony moves.
Sustain only notes that are actually held; leave a sixteenth of air before the next gem. Bass is
mostly single notes locked to the kick, with octave jumps shown as lane jumps and chords almost
never. Keys should not be a copy of guitar: give it the counter-line, the pad changes or the hook.

**Drums.** Green crash, blue ride or second tom, yellow hi-hat or first tom; pro tom markers on
every tom hit. One clear groove per section, a one-bar fill roughly every four to eight bars where
the record has one, crash + kick on section downbeats. Overdrive activation fill lanes follow the
rules in the reference (never touching an overdrive phrase, ending on the bar).

**Vocals.** Charted mainly by the vocal pipeline; an arranger checks phrase breaks (about one
breath, roughly two bars), that spoken lines are talkies, that pitches sit on the sung vowel, and
that trade-offs between singers land in sensible phrases. Harmonies only where a distinct second
line is really audible. Never retype or paraphrase lyrics in notes or reports — refer to bars.

## Reviewer checklist

- Does each section have an identifiable figure, and do repeats match?
- Any run of identical gems longer than the corpus p90 for this instrument? Is it justified by
  the audio (a real pedal tone) or is it laziness?
- Do choruses out-rank verses in density and width? Does the ending land?
- Sync: median gem-to-onset error and share of gems with no nearby onset, per section.
- Reductions: Easy/Medium keep the downbeats and the hook; no rule violations.
- Overdrive spread evenly, unison phrases where several parts play together, none in the last
  eight bars.
- Would you want to play this part again? If not, say which bars and why.
