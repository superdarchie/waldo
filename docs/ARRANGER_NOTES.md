# Arranger and reviewer working notes

How an arranging round is run, what the tools and the analysis get wrong, and what the first
arranged songs taught us. Read this after `CHARTER_GUIDE.md`. Where the two disagree on a tool
detail, this file is newer.

## Every role plays (the owner's rule)

No role may be bored. This overrides the guide's "never keep a gem that has no audible cause" and
"where the stem is silent, the part rests" wherever they would leave a player with little to do.
Working out what is really on the record is the first step; the goal is a part that is interesting
and fun for the person holding that instrument, for the whole song.

- A part that plays only a few short passages, or sits out long stretches while the band plays, is
  a failed arrangement, however accurate it is. As a guide: once the band is in, no more than
  about eight bars of rest at a time, and the part plays through most of the song. Rests that the
  music makes are fine: a stop the whole band observes, a short break, a few bars of intro.
- Where your instrument is absent or thin, write the role a part from the song itself, in this
  order of preference:
  1. another audible line that no other part is charting (second guitar, synth, strings, horn
     stabs, a backing-vocal line, a percussion pattern);
  2. doubling or answering a line another part plays (a unison riff is fun in co-op; the bass riff
     an octave up; call-and-response with the vocal);
  3. comping built from the song's chord progression (`analysis/chords.json`) and the groove's
     accents (kick and snare pattern, the rhythm guitar's strum pattern), voiced so the lanes
     follow the harmony.
- An orchestrated passage must still feel like playing with the record: it fits the chords, locks
  to the groove, uses one consistent figure per section, and respects the arc (lighter in verses,
  bigger in choruses, something new for the bridge). Not random notes, and not detector noise:
  notes the pitch detector produced on a silent stem are still garbage and still get removed
  before a deliberate figure is written in their place.
- Nothing is charted after the music has ended.
- In your notes, mark which bars follow the instrument's own stem and which are orchestrated, and
  from what. Reviewers check that an orchestrated part does not simply duplicate another part for
  the whole song and that it is fun in its own right.

## How a round runs

- Each instrument is arranged in its own light copy of the song, `songs/<prefix>_<part>` (chart,
  analysis, song.json), made by `scripts/make_arranger_copies.py`. Edit only your part, only in
  your copy. `scripts/merge_arranged.py` brings the four parts back; a reviewer then works on the
  merged chart in the real song folder.
- The real song folder `songs/<slug>` is read-only for arrangers. Its `stems/` folder holds the
  separated audio (guitar, bass, drums, piano, other, vocals, plus per-drum stems). When the
  analysis JSON is not enough, measure on the stems: level, onsets, pitch.
- Nobody can listen. Say in your notes which judgements rest on measurements and which are
  guesses.
- Keep scratch scripts in your own subfolder of the scratchpad (`...\scratchpad\<prefix>_<part>\`).
  Several agents share that folder and generic names (`gen.py`, `ana.py`) get overwritten.
- Commands (run from `R:\` as `R:\.venv\Scripts\python.exe -I -m rb3f ...`; tokens and marker
  syntax in `CHARTER_GUIDE.md` "Tool reference"):
  `tab show <slug> --part <p> --diff X --analysis`, `tab apply <slug> <file> [--dry-run]`,
  `stats <slug> --part <p> --diff X` (per-section density, runs, sync),
  `chart <slug> --only-reduce <p>` (H/M/E from Expert; keeps difficulties you wrote unless
  `--force`), `marks show <slug> --part <p>` / `marks apply <slug> <file>` (overdrive, solos,
  lanes; in your copy add `--lenient-unison`), `chart <slug> --only-overdrive <p>` (re-place your
  phrases, drums also fill lanes), `validate <slug>`. Reviewer: `marks unison <slug> A B --apply`.
- Never print, quote or paraphrase lyric text anywhere. Refer to bars and timings.

## Known tool faults and their workarounds

Fixed on 2026-12-30 (kept here so older notes make sense):

- *Hidden sustains* (FIXED): `tab show` prints exactly what is in the chart and `tab apply` writes
  exactly what the text says; a plain token has no sustain, `=N` gives an exact length. No more
  "apply the bar empty first".
- *Strum flags on Medium/Easy* (FIXED): `!` is accepted there (put it on every hand-written
  Medium/Easy guitar/bass gem); only forced HOPO `^` is rejected.
- *Markers not editable* (FIXED): `marks show/apply` edits overdrive, solos, trill/tremolo and drum
  fill/roll/swell lanes with the game's rules checked; `chart --only-overdrive <p>` re-places one
  part's phrases. No more scripts on `chart.json`.
- *`--only-reduce`* (FIXED): fill bars come from the current Expert, the song length and `[end]`
  never move, hand-written difficulties are kept (`--force` overwrites), and phrases left thin on a
  reduced difficulty get gems back. It still does not move overdrive: use `--only-overdrive`.
- *Merged copies read as "edited"* (FIXED): `merge_arranged.py` brings each part's record of who
  wrote each difficulty along.

Still open:

- **Unisons in single-part copies.** Your copy cannot line a phrase up with the other parts;
  use `marks apply --lenient-unison`, list your phrase bars, and the reviewer runs
  `marks unison`. `validate` warns (`od_partial_unison`) on overlapping but different phrases.
- **The reducer's output usually needs hand work.** Seen so far: melody direction inverted on
  Medium/Easy (a higher pitch placed on a lower lane), the same chord voiced differently from bar
  to bar, accents turned into single notes while light strums became chords, the off-beat hook
  dropped on Easy, and on drums a shuffle or four-on-the-floor groove collapsing (Easy snare only,
  Medium identical to Easy, Hard losing the kick). Read every reduced difficulty. If you write
  H/M/E by hand, say so at the top of your report: re-running the reducer would overwrite them.

## What the analysis gets wrong

- **Section labels are better but not certain.** Since 2026-12-30 sections are cut on 4/8-bar
  phrases and verse/chorus use lyric repetition (after `rb3f sections`); each entry in
  `analysis/sections.json` has a `confidence`, and below 0.5 a neutral `prc_a1`-style name.
  Still group sections by what the music does. `fun_flat_arc` now only compares sections with
  confidence >= 0.6; motif consistency still uses every section.
- **Notes on a silent stem.** The pitch detector produces notes from noise or bleed when the stem
  is silent; one baseline had about 230 guitar gems where the guitar stem was digital silence.
  Check the stem's level before trusting gems in a section; on silence, remove the noise gems and
  apply "Every role plays" above (a short musical rest, or a deliberate orchestrated figure).
- **The timekeeping pulse on drums.** The detector misses most hi-hat or ride hits and labels some
  as crashes; kick and snare bleed can appear as toms. Check the cymbal and tom stems. If the
  pulse is clearly present in part of a section, stamp it through the section; if there is no
  evidence, do not invent one, and say so.
- **Late onsets.** Analysis onsets for slow-attack sounds (bass, distorted guitar) run 25-50 ms
  late, so the validator's sync figure can look bad for gems that are right. Verify against onsets
  you measure on the stem.
- **Swing.** Measure where the off-beats fall as a fraction of the beat (0.50 straight, 0.67
  triplet). Parts of one song should agree with each other unless measurement shows the
  instruments really differ; report the number either way.
- **Beat grid.** Beat times are rounded to 10 ms, so the tempo map flips between two nearby values
  from beat to beat on a steady song. Low-confidence spans are listed in
  `analysis/beatgrid.json` under `confidence.low_spans`; place gems on the instrument's real
  attacks there and keep the result readable.

## What players told us

- Sustains on the low lanes ran far longer than the note was held. Sustain only what is held and
  leave air before the next gem.
- On a reduced difficulty an overdrive phrase held a single note. After reducing, check every
  phrase on Hard, Medium and Easy.
- Vocal tubes appeared where nobody sings, and one song had no vocal chart for a passage sung in
  another language. (Vocal pipeline items; reviewers check tubes against the vocal stem.)
- What they liked: drums and guitar that follow the record, and songs that end cleanly.

## Report format (arrangers)

Keep it short: the figure or groove chosen per section group; Expert gem count before and after;
whether H/M/E are the reducer's or hand-written; the `validate` result line and what you make of
each warning for your part; your swing measurement if the song swings; where your overdrive
phrases are and the fewest gems in any phrase per difficulty; the bars the reviewer should check
first; tool problems (exact command, what happened); and what you did not do or could not verify.
Write the same detail to `chart/notes_<part>.md` in your copy.
