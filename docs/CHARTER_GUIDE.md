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

Commands are `python -m rb3f ...` (on this machine `R:\.venv\Scripts\python.exe -I -m rb3f ...`).

1. Read `song.json`, `analysis/sections.json`, `analysis/chords.json`, `analysis/stems.json`
   (which stem you are playing and whether it is a fallback) and the validator report.
2. Skim the whole part: `tab show <slug> --part <p> --diff X --analysis` section by section, and
   `stats <slug> --part <p> --diff X` for per-section density, runs and sync
   (`tab show ... --stats` prints the same table). Write down the song's figures: for each
   section group, the 1-2 bar pattern you hear in the onset/pitch rows and what its signature is.
3. Rewrite Expert motif by motif with `tab apply <slug> <file>` (small files, a section at a
   time; `--dry-run` first shows the counts and warnings). Start with the chorus — it sets the
   ceiling — then verse, then transitions and the ending.
4. Lower difficulties: either re-run the reducer (`chart <slug> --only-reduce <part>`) or write
   H/M/E yourself with `tab apply`. The tools remember who wrote each difficulty: `--only-reduce`
   keeps every difficulty written by `tab apply` (or changed by a script) and says which it kept;
   `--force` overwrites them. A kept Hard is the parent the reducer thins for Medium. Read Medium
   and Easy once either way: they must still feel like the song, just calmer.
5. Markers: `marks show <slug> --part <p>` lists overdrive phrases, solos, trill/tremolo lanes and
   (drums) fill / roll / swell lanes with the gem count inside each phrase on every difficulty.
   Fix phrases that sit on a rest or hold one note on a low difficulty with `marks apply`, or let
   `chart <slug> --only-overdrive <part>` re-place your part's phrases (drums: also the fill lanes)
   from your current chart. Unisons are the reviewer's job (below).
6. `validate <slug>`; fix every error and look at every warning for your part.
7. Leave `chart/notes_<part>.md`: the figures you chose per section, whether H/M/E are the
   reducer's or yours, anything you were unsure about, and bars where the analysis looked
   unreliable (so the reviewer checks them first).

## Tool reference

**Tab tokens (five-lane).** `.` empty, `-` the sustain continues, lanes `GRYBO` combined (`GY`),
suffix `^` forced HOPO or `!` forced strum. A beat holds 1, 2, 3, 4, 6, 8, 12 or 16 tokens.
`show` prints exactly what is in the chart and `apply` writes exactly what the text says:

- A plain token has **no sustain**. A `-` run sustains to the start of the next slot that is
  not `-` (or to the end of the last bar of a run of consecutive bars in the file); when a gem
  follows directly the sustain stops a 1/16 before it. A run that would be shorter than a 1/16
  is dropped (`apply` warns).
- `=N` gives a sustain's exact length in ticks (480 = a quarter note, 120 = a 1/16): `G=600`.
  `show` uses it only where a `-` run cannot say the length (an end off the 16th grid, a sustain
  running past the last bar shown); the `-` run is still drawn, and when you change one you must
  change or drop the other (`apply` rejects a run that disagrees with `=N`).
- `@+N` / `@-N` (five-lane and drums): the gem sits N ticks after / before its slot. Only gems
  off every grid need it.
- A sustain that runs into the next gem is refused (keys Expert/Hard: a warning); one that
  leaves less than a 1/32 before the next gem is a warning.
- A sustain coming into the first bar of your file from an earlier bar that is not in the file
  is left alone while the leading `-` run is the one `show` printed; change the run (or remove
  it, which cuts the sustain at the bar line) to re-cut it.
- **Medium/Easy flags.** Forced strum `!` is normal there (Harmonix covers every Medium/Easy gem
  with strum markers and the reducer writes `!` on every guitar/bass Medium/Easy gem); forced
  HOPO `^` is rejected. When you write Medium/Easy by hand, put `!` on every gem; `apply` warns
  about a plain gem that would become an automatic HOPO (a colour change within 170 ticks).

Files written before `=N` / `@` existed still apply; their `-` runs keep their meaning. What
changed: a plain token now removes a sustain the old `show` did not draw, and an off-grid gem in
an old file is moved onto its slot.

**Marks.** `marks show <slug> [--part p] [--out f]` prints one `@marks <part>` block per part:

```
@marks guitar
od 17.1 - 18.1                    # 4 beats | gems X 8 H 6 M 4 E 2 | unison bass drums
solo none
```

Lines are `<kind> <start> - <end> [vN]`; positions `bar.beat[.frac]` (`18.1` is the bar line of
bar 18) or `t<tick>`. Kinds: guitar/bass/keys `od solo trill tremolo`; drums `od fill solo roll
swell`; vocals `od` (must coincide with a phrase marker; HARM1 follows). `marks apply <slug>
<file>` replaces, per part, every kind that appears in the block (`<kind> none` clears it; kinds
not in the block stay). It rejects the whole file when a new or moved marker breaks a rule: an
overdrive phrase with no gem on some difficulty, overlapping markers of one kind, an overdrive
phrase that overlaps a *different* phrase on another part (unisons must be identical spans; in a
single-part arranger copy add `--lenient-unison` and tell the reviewer), a drum fill that does
not end on a bar line, lacks the activation gem at its end on any difficulty, or touches a drum
overdrive phrase. Warnings: phrases in the last 8 bars, partial unisons, empty solo/lane markers.
`marks show` flags old problems with `!!`.

**Unisons (reviewer).** `marks unison <slug> 33.1 34.1 [--parts guitar,bass,drums]` prints, for
the span, the gems each part has on each difficulty and the phrases already there; add `--apply`
to put the phrase on those parts (replacing their phrases that overlap it), with the same checks.

**Chart runs.** `chart <slug> --only-reduce <p>` re-reduces H/M/E (drum fill bars are detected on
the current Expert); `--only-overdrive <p>` re-places one part's overdrive (drums: and fill lanes)
around the other parts' unisons, gems untouched; `--only events` refreshes the practice sections
from `analysis/sections.json`; `--only <p>` rebuilds a part from the audio and refuses while it
has hand-written difficulties (`--force`). None of these partial runs moves `[end]`, changes the
song length or touches another part.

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
  eight bars (`marks show <slug>` lists every phrase with its gem counts and the unisons; line
  them up with `marks unison ... --apply`).
- Would you want to play this part again? If not, say which bars and why.
