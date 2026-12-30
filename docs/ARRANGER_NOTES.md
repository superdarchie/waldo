# Arranger and reviewer working notes

How an arranging round is run, what the tools and the analysis get wrong, and what the first
arranged songs taught us. Read this after `CHARTER_GUIDE.md`. Where the two disagree on a tool
detail, this file is newer.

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
- Commands (run from `R:\` as `R:\.venv\Scripts\python.exe -I -m rb3f ...`):
  `tab show <slug> --part <p> --diff X --analysis`, `tab apply <slug> <file>`,
  `stats <slug> --part <p> --diff X` (per-section density, runs, sync),
  `chart <slug> --only-reduce <p>` (regenerate H/M/E from Expert), `validate <slug>`.
- Never print, quote or paraphrase lyric text anywhere. Refer to bars and timings.

## Known tool faults and their workarounds

- **Hidden sustains.** `tab apply` keeps an existing gem untouched when the new token renders the
  same, including a sustain that `tab show` did not display (for example one ending exactly on the
  next slot). Baseline sustains survive this way and can overlap the next gem without an error.
  Workaround: apply the bar empty first, then apply the real content. Afterwards scan your part by
  script for sustains you did not intend.
- **Strum flags on Medium/Easy.** `tab apply` rejects forced strum/HOPO flags there, although the
  reducer writes them. Hand-written Medium/Easy gems simply carry no flag; keep them an eighth or
  more apart so no automatic HOPO can occur.
- **Overdrive, drum-fill lanes, solo and tremolo markers** cannot be edited with `tab apply`. If a
  phrase is clearly wrong for your part (it sits on a rest, or holds one note on a lower
  difficulty), edit your own part's data in your copy's `chart.json` with a small script, keep a
  backup, and list the final phrase bars in your notes. Lining unison phrases up across parts is
  the reviewer's job; tell the reviewer where yours are.
- **`--only-reduce`** reuses the baseline overdrive and fill lanes and the baseline list of fill
  bars, and has shortened a song by one bar (after which a tab file containing the old last bar is
  rejected). It never re-places overdrive.
- **The reducer's output usually needs hand work.** Seen so far: melody direction inverted on
  Medium/Easy (a higher pitch placed on a lower lane), the same chord voiced differently from bar
  to bar, accents turned into single notes while light strums became chords, the off-beat hook
  dropped on Easy, and on drums a shuffle or four-on-the-floor groove collapsing (Easy snare only,
  Medium identical to Easy, Hard losing the kick). Read every reduced difficulty. If you write
  H/M/E by hand, say so at the top of your report: re-running the reducer would overwrite them.

## What the analysis gets wrong

- **Section labels are unreliable.** Lengths and names often do not match the song form (real
  choruses labelled as verses, labels offset from the music). Group sections by what the music
  does. The validator's per-section warnings (`fun_flat_arc`, motif consistency) inherit this.
- **Notes on a silent stem.** The pitch detector produces notes from noise or bleed when the stem
  is silent; one baseline had about 230 guitar gems where the guitar stem was digital silence.
  Check the stem's level before trusting gems in a section; silence means the part rests.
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
