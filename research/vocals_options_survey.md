# Vocal charting: survey of online options

Date: 2026-12-30.
How produced: web research by a Claude research agent (web search and page fetches of primary sources, with `docs/VOCALS_NOTES.md` read for context); nothing was downloaded or installed.

**Short version.** The most useful find is the official Harmonix/RBN authoring documentation, which C3 still hosts and edited in 2020–24. It gives a concrete rulebook a validator and reviewer can check. On the technical side, four things are worth trying:
- **Qwen3-ASR-1.7B** as a second recogniser, to catch words Whisper gets confidently wrong.
- **ROSVOT** or **GAME** as singing-specific note segmenters, to compare against our pitch-contour notes.
- **A male/female "chorus" BS-Roformer** for duets where both singers share a stem.
- **Vocal-ensemble multi-F0 with voice assignment** for harmonies.

Most duet-separation research has no usable weights. No open project beats us on vocals overall. The two open auto-charters with vocals (STRUM, AutoRB) are well behind (see section 6).

Method notes:
- Every claim below comes from a page that was fetched unless marked "(snippet)".
- The C3 docs only load over plain HTTP because their certificate has expired.
- `docs/VOCALS_NOTES.md` was read (read-only) to judge what is new to us.
- Nothing was downloaded, installed or edited during the research.
- No lyric text appears in this report. One MIREX task page contains example lyrics; they are left out.

---

## (a) Ranked shortlist

**1. Encode the RBN/C3 vocal conventions into `validate` and the reviewer brief**
- **Problem it solves:** playability and QA (overdrive, harmony phrase rules, consistency between repeats, spelling).
- **Benefit:** high. Effort: low. Risk: none.
- **Rules not yet in VOCALS_NOTES:**
  - Vocal overdrive: about 1 OD phrase per 5 phrases, covering a whole phrase.
  - OD goes on the same melody in each verse, none in the last ~8 bars, and at most 4 OD phrases before the first activation gap.
  - OD must be identical on PART VOCALS and HARM1.
  - HARM1 phrases must cover all HARM2/HARM3 notes, including call-and-response.
  - Chart the same line in every repeat of a section.
  - Numbers are spelled out, plus a list of standard spellings. Whisper emits digits, and WhisperX says it cannot align them.
  - `?` and `!` are allowed, sparingly.
- **Sources:**
  - http://docs.c3universe.com/rbndocs/index.php?title=Vocal_Authoring
  - http://docs.c3universe.com/rbndocs/index.php?title=Harmony_Authoring
  - http://docs.c3universe.com/rbndocs/index.php?title=Overdrive_and_Big_Rock_Endings
  - http://docs.c3universe.com/rbndocs/index.php?title=Lyrics_and_Spelling

**2. Qwen3-ASR-1.7B as a second recogniser (Apache-2.0, released 29 Jan 2026)**
- **Problem:** Whisper being confidently wrong. Run both recognisers, align the two transcripts, and flag or hold words where they disagree.
- **Evidence:**
  - MIREX 2026, independent: a Qwen-ASR-based entry scored WER 0.259 against 0.286 for a Whisper-based entry from the same team on Jam-ALT. On MUSDB-ALT it was 0.218 against 0.274.
  - Self-reported singing figures: M4Singer 5.98, Opencpop 3.08, full English songs with backing music 14.60.
- **Effort:** medium (needs a separate environment).
- **Risks:**
  - VRAM is not stated. It should fit 8 GB given the size, but that is an estimate.
  - Windows support is unverified.
  - The bundled ForcedAligner-0.6B is described as speech-only.
- **Sources:**
  - https://github.com/QwenLM/Qwen3-ASR
  - https://arxiv.org/abs/2601.21337
  - https://www.music-ir.org/mirex/wiki/2026:Lyrics_Transcription_Results

**3. ROSVOT: singing note transcription conditioned on word boundaries (MIT, ACL 2024)**
- **Problem:** fast melismas are under-split and short notes get the wrong pitch. It takes our aligned word durations as input.
- **Reported results** (its own Mandarin test, COnPOff F1, clean/noisy):
  - ROSVOT 77.4/77.0
  - MusicYOLO 58.9/51.5
  - VOCANO 50.2/43.4
  - TONY 43.9/28.4
- **Independent caution:** SheetSage2 (Oct 2026) put it well below its own systems on RWC-Pop vocal F1 (47.04, per a search snippet) and noted a constant timing offset.
- **Effort:** medium. Risks: trained only on Mandarin, and the author calls it a work in progress.
- **How to use it:** as a candidate generator, scored with our own `vocals-eval` against the corpus.
- **Sources:**
  - https://github.com/RickyL-2000/ROSVOT
  - https://arxiv.org/html/2405.09940v2
  - https://arxiv.org/abs/2610.05336

**4. GAME (openvpi), the successor to SOME**
- **Problem:** same as item 3. It handles separated or "dirty" vocals, outputs floating-point pitch, and can align notes to boundaries we supply.
- **Licence:** the code is MIT. The weights are CC BY-NC-SA 4.0 according to a community ONNX mirror, which is fine for private use.
- **Size:** Large is about 100M parameters, about 394 MB as ONNX, and runs on CPU.
- **Accuracy:** no published numbers.
- **Effort:** medium. Try it alongside ROSVOT and keep whichever evaluates better.
- **Sources:**
  - https://github.com/openvpi/GAME
  - https://huggingface.co/aaatmy/game-large-onnx
  - https://github.com/openvpi/SOME (MIT, beta)

**5. Chorus Male/Female BS-Roformer (Sucial)**
- **Problem:** a male and a female voice singing at the same time in one stem. It can also split male and female lines in the backing stem into separate harmony streams.
- **Stated limits:**
  - It explicitly cannot separate singers who alternate. Our clustering already handles alternating singers.
  - Experimental, trained on Chinese songs only (opencpop/M4Singer).
  - Reported validation SDR is about 24 dB on in-domain data, so expect less on our material.
- **Licence:** CC BY-NC-SA 4.0. Runs through ZFTurbo Music-Source-Separation-Training.
- **Effort:** low to medium, since we already run RoFormer models.
- **Source:** https://huggingface.co/Sucial/Chorus_Male_Female_BS_Roformer

**6. Check or upgrade the lead/backing (karaoke) separator**
- MVSEP's benchmark, lead-vocal SDR:
  - BS-Roformer karaoke by anvuew: 10.22
  - BS-Roformer by frazer & becruily: 10.10
  - MelBand Roformer by aufr33/viperx: 9.45
  - The best figures (10.77 lead, 7.03 backing) are MVSep's own models, offered as a service, so not local.
- Backing-vocal SDR is only about 5–7 dB for every model, which helps explain the missed inner voices.
- **Effort:** low. Risk: licences are not stated. Which karaoke model we use now was not established.
- **Source:** https://mvsep.com/algorithms/76

**7. Harmony voice streaming**
- **Cheap option:** Duan-style constrained clustering on our basic-pitch notes. Simultaneous pitches must go to different voices ("cannot-link"), and each voice must keep a consistent timbre. Medium effort, no new dependencies. https://labsites.rochester.edu/air/projects/multipitch/multipitch.html
- **Heavy option:** Cuesta vocal-ensemble multi-F0 (MIT, pretrained, ISMIR 2020) feeding voice-assignment models that output four SATB contours (MIT, TISMIR 2022).
  - Risks: TensorFlow 1.15 / Python 3.6, trained on a cappella quartets rather than pop backing stems. High effort.
  - Sources: https://github.com/helenacuesta/multif0-estimation-vocals and https://github.com/helenacuesta/voas-vocal-quartets

**8. Phoneme-level aligner for the `lyrics.txt` path: schufo/lyrics-aligner (MIT, pretrained, TASLP 2021)**
- Uses ARPAbet/CMU phonemes, works on full mixes, and gives a voice-activity estimate.
- **Benefit:** vowel-onset syllable timing, which matches the RBN rule "author the vowel, not the consonants". It also gives a second opinion against our wav2vec2 CTC timings.
- **Risks:** 2021 code, trained on MUSDB18 only. No accuracy numbers in the README.
- **Source:** https://github.com/schufo/lyrics-aligner

**9. Phrase consistency across repeated sections**
- **Problem:** our phrase boundaries miss when rests are short. RBN requires the same treatment in every repeat.
- **Idea:** copy the phrase segmentation of the best-supported chorus to the other repeats, using our own structure data.
- A MIREX 2026 submission ("Repetition-Aware Phrase Priors") uses this idea for alignment. It did not beat the baseline: mean error 0.241 s against 0.216 s for NUS.
- **Effort:** medium. Risk: low.
- **Source:** https://www.music-ir.org/mirex/wiki/2026:Lyrics-to-Audio_Alignment_Results

**10. UltraSinger as a peer and evaluation reference (MIT, last pushed 16 Dec 2026)**
- Stack: WhisperX, SwiftF0, pyhyphen, key quantisation. Line breaks come from a single silence threshold.
- It has a pitch-evaluation harness and an in-game score calculator. The score calculator is the only idea we lack.
- It is less sophisticated than ours on phrases and syllables. Its YouTube download feature must not be used.
- **Source:** https://github.com/rakuri255/UltraSinger

**Not worth pursuing now:**
- **MedleyVox:** the authors say they do not plan to release weights.
- **UNMIXX** (ICASSP 2026): no code confirmed.
- **ALT_SpeechBrain** (wav2vec2 trained on singing, Apache-2.0): no checkpoints. Training needs DALI audio taken from YouTube, which conflicts with our no-download rule.
- **Spotify contrastive aligner:** not released and patented.
- **SongTrans and STARS:** no code found.
- **MFA:** reported to work poorly on singing.
- **NUS AutoLyrixAlign:** still the best MIREX alignment baseline, but it is Kaldi-based, one wrapper says it needs about 20 GB RAM, and the public demo is an upload service.

---

## (b) Annotated references by area

**1. Human conventions**
- RBN/C3 docs:
  - Vocal Authoring (edited 15 May 2024) and Harmony Authoring (edited 25 Jan 2024).
  - Overdrive & BREs (Aug 2024) and Lyrics & Spelling (Oct 2020).
  - Vocal Review Process (2013), Common Authoring Mistakes (Jan 2024), Automatic Vocal Track (2023; a REAPER/ReaTune audio-to-MIDI method they call "very messy").
  - These are the Harmonix-derived primary sources. Same host, `?title=` with those page names.
- Chart-format reference (community): https://thenathannator.github.io/GuitarGame_ChartFormats/Chart-File-Formats/mid-format/Tracks/Vocals
  - Note numbers 105/106/116/96/97/0/1 and the lyric symbols `- = + # ^ $ % / §`.
  - Note 106 (player-2 phrases) is a legacy of competitive modes, not used for RB3 duets.
- Onyx (GPL-3): https://github.com/mtolly/onyx. Its docs only say it can autogenerate PART VOCALS from the harmonies and preview vocals.
- RB3DX features: https://rb3dx.milohax.org/features/. Lists harmony upgrades, online harmonies, a selectable pitch display and karaoke mode. No charting rules.
- RGW forum threads on harmonies/unison (snippets only; pages now 404):
  - "Use the VOCAL track for what can be comfortably sung."
  - When a note crosses a phrase marker, split it and put `+$` on the second half.
  - Unison harmonies: no consensus.

**2. Singing lyrics: alignment and transcription**
- **MIREX 2026 Lyrics Transcription results:**
  - Jam-ALT WER: Whisper-based 0.286, Qwen-ASR 0.259, a ~132B-parameter system 0.147 (not usable locally).
  - https://www.music-ir.org/mirex/wiki/2026:Lyrics_Transcription_Results
- **MIREX 2024/2026 Lyrics Alignment:**
  - NUS baseline: mean absolute error 0.216 s, 94.6 % of onsets within 0.3 s (Jamendo).
  - The 2024 WavLM+Conformer entry reached 0.547 s.
  - https://www.music-ir.org/mirex/wiki/2024:Lyrics-to-Audio_Alignment_Results
- **Syed et al. 2025:** Whisper large-v2 plus RMS-energy voice detection reached WER 20.35 on Jam-ALT. Separation helped on MUSDB-ALT (21.9 → 20.1). Code at github.com/jaza-syed/mss-alt.
  - We already do energy-based clipping, so this mainly confirms our approach.
  - https://arxiv.org/html/2506.15514v1
- **Jam-ALT benchmark** (ISMIR 2024): https://arxiv.org/abs/2408.06370
- **WhisperX** (BSD-2): wav2vec2 alignment. Does not mention singing; cannot time digits or symbols. https://github.com/m-bain/whisperX
- **Ou et al.,** wav2vec2 transfer to singing (ISMIR 2022): about 25 % relative WER reduction on DSing/DALI/Jamendo/Hansen/Mauch. https://arxiv.org/abs/2207.09747, repo https://github.com/guxm2021/ALT_SpeechBrain
- **Durand et al.,** contrastive alignment (Spotify, ICASSP 2023): first under 0.2 s mean error on Jamendo; not released. https://arxiv.org/abs/2306.07744
- **Huang et al.,** alignment with joint pitch detection (ICASSP 2022): no code found. https://arxiv.org/abs/2202.01646
- **SOFA,** singing-oriented forced aligner (MIT): default dictionary is Mandarin (opencpop); claims only qualitative gains over MFA. https://github.com/qiuqiao/SOFA
- **MFA on singing:** an Aug 2026 preprint reports MFA usable on 8 of 47 sung recordings (snippet). https://arxiv.org/pdf/2608.30823
- **Wav2Karaoke** (ANLP 2026): argues for syllable-level alignment; repo not verified. https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C2-17.pdf
- **SongTrans** (2024): joint lyrics and notes; reports WER far below Whisper on its own data; no code. https://arxiv.org/abs/2409.14619
- **Kruspe** (2024): survey keynote on speech recognition for singing. https://arxiv.org/abs/2403.09298

**3. Singing note transcription**
- **ROSVOT, GAME, SOME:** see shortlist items 3 and 4.
- **SheetSage2** (Oct 2026): vocal-melody F1 on RWC-Pop 82.5; weights at https://huggingface.co/m-a-p/SheetSage2. Licence not stated. It does lead sheets, not RB-style notes. https://arxiv.org/abs/2610.05336
- **Kim et al.** (TASLP 2025): note-level singing transcription with note values; no code found. https://arxiv.org/abs/2502.12438
- **VOCANO:** https://github.com/B05901022/VOCANO. Licence not confirmed; last update about 2021 (snippet).
- **MusicYOLO:** repo itec-hust/MusicYOLO (unverified).
- **Omnizart** vocal mode: https://github.com/Music-and-Culture-Technology-Lab/omnizart. MIT per an aggregator only.
- **Pitch trackers we could use as checkers:**
  - SwiftF0 (UltraSinger's tracker): https://arxiv.org/abs/2508.18440
  - RMVPE (Interspeech 2023, works on full mixes): https://github.com/Dream-High/RMVPE. Licence secondhand: Apache-2.0.

**4. Separating multiple singers**
- MedleyVox (ICASSP 2023): evaluation set for duet, unison, main-vs-rest and N-singer separation; no weights. https://github.com/jeonchangbin49/MedleyVox
- UNMIXX (ICASSP 2026): SDRi more than 2.2 dB above prior work; no code confirmed. https://arxiv.org/abs/2601.12802
- Zero-shot duet separation with diffusion (SDX 2023, MIT, checkpoint on Google Drive): research grade; runtime not stated. https://github.com/iamycy/duet-svs-diffusion
- Sucial male/female chorus model and the MVSEP karaoke table: shortlist items 5 and 6.
- Choir (SATB) separation, Petermann et al. 2020 and Chandna et al. 2022: code not found.
  - https://arxiv.org/abs/2008.07645
  - https://www.frontiersin.org/articles/10.3389/frsip.2022.808594
- Target-speaker extraction: only speech work found (for example USEF-TSE, https://arxiv.org/pdf/2409.02615). No singing-specific, enrollment-based tool was found.

**5. Polyphonic and harmony vocal transcription**
- Cuesta multi-F0 (https://arxiv.org/abs/2009.04172) and voice assignment for vocal quartets (TISMIR 2022, https://doi.org/10.5334/tismir.121): shortlist item 7.
- Duan, Han & Pardo, multi-pitch streaming by constrained clustering (2014): shortlist item 7.
- YourMT3+ (GPL-3, MLSP 2024): claims direct vocal transcription without separation. Whether it handles more than one voice, and the weights' licence, could not be confirmed. https://github.com/mimbres/YourMT3

**6. Other auto-charters**
- **UltraSinger:** shortlist item 10.
- **AutoRB** (GPL-3, alpha v0.0.92), audio to RB3 CON:
  - WhisperX, pYIN and Basic-Pitch.
  - Phrases are fixed 2-bar windows; no harmonies.
  - It treats LRC files as timing hints.
  - https://github.com/free5ty1e/RockBandAutoSongLevelCreator
- **STRUM** (May 2026, MIT), Clone Hero/YARG:
  - Whisper words plus pYIN aligned by DTW.
  - Vocal onset F1 0.539 at ±100 ms, against our 0.77–0.87.
  - The author notes that chart notes do not match Whisper word boundaries.
  - https://arxiv.org/html/2605.12135, https://github.com/opria123/strum
- **karaoke-gen** (MIT):
  - Whisper or AudioShake for words.
  - Corrects them against online lyrics (which we must not fetch).
  - Its human review UI is the transferable idea.
  - https://github.com/nomadkaraoke/karaoke-gen
- **What they get right that we might not:** UltraSinger exposes voice-detection onset tuning for held notes and simulates the in-game score; karaoke-gen has a review UI. Otherwise our phrase, syllable and talky handling is ahead of all of them.

**7. Lyric sources (information only)**
- **Musixmatch:**
  - Its pages were blocked to the fetcher; per third parties only, the free API returns about 30 % of each lyric and commercial use needs a paid licence.
  - Wikipedia: crowd curators (photo ID required since May 2024), publisher deals, word-sync supplier to Apple Music (2016) and Spotify.
  - https://en.wikipedia.org/wiki/Musixmatch
- **LyricFind:**
  - Licenses lyrics to businesses only (over 50,000 publishers).
  - 1.3 M word-synced songs as of Jan 2025.
  - Free evaluation licence for development; no consumer API.
  - https://en.wikipedia.org/wiki/LyricFind
- **Genius:** per third-party libraries, the official API does not return lyrics, and scraping may breach its terms. docs.genius.com was blocked.
- **LRCLIB:**
  - Describes itself as "a free and open lyrics database".
  - Anonymous submissions use a proof-of-work token, and there is a flag endpoint for copyright complaints.
  - Its docs state no licence, terms or operator.
  - https://lrclib.net/docs.md
- **syncedlyrics** (MIT): aggregates Musixmatch, LRCLIB, NetEase, Megalobiz and Genius with no legal disclaimer. https://github.com/moehmeni/syncedlyrics
- **Conclusion:** no source grants a personal export right for synced lyrics. The owner-supplied `lyrics.txt` stays the clean path.
- The RBN Lyrics & Spelling page recommends, in order, official lyrics from the label, the band site, then the album booklet. Those are things the owner can transcribe themselves.

---

## (c) What the conventions say: implementer summary

Source: RBN/C3 docs. Items marked "✓" are already in VOCALS_NOTES.

**Grid and range**
- Snap vocals to 1/64, or 1/128 below about 90 BPM ✓.
- Pitched range is 36–83; avoid 84 ✓.
- Author in the singer's real octave.

**Note tubes**
- One tube per syllable. Start at the vowel, not the leading consonant. For a long "s" or "sh", include the end of the consonant.
- Note-on timing matters most. A tube may end early where the voice fades.
- Do not chart vibrato or tiny lead-ins.
- Always leave a gap between notes; slides (`+`) are drawn in that gap.

**Syllables and lyrics**
- Mark word continuation with `-` and a literal hyphen with `=` ✓.
- Split syllables as Merriam-Webster does, and split the same way every time a word recurs.
- Contractions split as "Should- n't" and "Could- 've".
- Capitalise only:
  - the first syllable of each phrase,
  - proper nouns,
  - the word after a mid-phrase `?` or `!`,
  - some acronyms.
- Never use commas, periods or quotation marks. `?` and `!` are allowed, sparingly.
- Spell numbers out. Use the standard spellings (for example "All right", "'Cause", "Whoa").

**Talkies**
- Mark with `#`. Use `^` for phrases of 1–3 short syllables, or for soft onsets such as w/y ✓.
- A word is either all pitched or all talky ✓.
- Avoid mixing pitched and talky syllables within a phrase, except at the first or last word.
- Leave a 16th gap when a pitched phrase is followed by a talky phrase ✓.
- Every talky phrase must be possible to score "Awesome" on.

**Phrases (note 105)**
- About one breath long; about 2 bars at mid tempo.
- A phrase must fit on screen in the static lyric view.
- Minimum length is a quarter note.
- Leave a 1/64–1/128 gap between the marker and the notes.
- End the marker on a strong beat (a quarter or eighth note) ✓.
- A gap of more than 600 ms between phrases creates an overdrive deploy point.

**Overdrive (note 116)**
- Copy the phrase marker exactly.
- About one OD phrase per 5 phrases, spread evenly.
- Put OD on the same melody in each verse.
- None in roughly the last 8 bars.
- No more than 4 OD phrases before the first activation gap.
- OD must be identical on PART VOCALS and HARM1.
- Vocals are never part of unison phrases.

**Which part to chart**
- PART VOCALS gets what you would sing along to on the radio.
- Be consistent across repeats.
- Alternating singers can both go in PART VOCALS.
- When overdubbed phrases overlap, usually drop the tail of the first phrase.
- Chart the most prominent part, not the hardest.

**Harmonies**
- HARM1 is the lead. HARM2 is usually the high harmony, HARM3 the middle or low harmony.
- Block harmonies use exactly the lead's timing ✓.
- HARM1 phrases must cover every HARM2/HARM3 note; extend them for call-and-response.
- HARM2 needs phrase markers, normally copied from HARM1. They control when lyrics shift in the static view and must cover all HARM3 notes. HARM3 has no phrase markers.
- `$` hides a harmony lyric when HARM2 and HARM3 sing different words at once. A part singing alone must show its lyric.
- No percussion in harmony parts.

**Display**
- Add `%` at the end of a phrase when the song spans more than 2–2.5 octaves, to split the display range.
- In harmonies, a range-shift note (0) handles big register moves.
- Lyric shift (note 1) is rarely needed.

**Percussion**
- Percussion goes only on PART VOCALS, one type per song.
- Percussion phrases are about 2 bars.
- Leave at least a bar between singing and percussion.

---

## (d) Not verified

- **Lyric providers:** the Musixmatch, Genius and LyricFind primary terms pages were blocked to the fetcher. LRCLIB publishes no terms.
- **Old mirrors and forums:** the pksage RBN mirror is down (HTTP 521). The RGW harmony threads now return 404.
- **Missing game docs:** RB3DX, Onyx and YARG have no vocal-charting docs that could be found.
- **Licences:** the licences for VOCANO, MusicYOLO or Omnizart (aggregator only), and for the YourMT3 weights, could not be confirmed.
- **GAME:** the weight licence and language list come from a community mirror only. There are no accuracy figures.
- **Qwen3-ASR:** VRAM, Windows support, and how the ForcedAligner performs on singing could not be confirmed.
- **Code not found:** UNMIXX, SongTrans, STARS, Wav2Karaoke, and the choir-separation papers.
- **MIREX:** the 2025 lyrics results pages are empty. The 2026 entrants' extended abstracts were not read, so the Qwen entry's exact configuration is unknown.
- **Ignored source:** a lyrics-transcription "benchmark" PDF on lyrics-bench.onrender.com, which a search snippet says is credited to "Claude (Anthropic)". It is not peer reviewed and was not assessed.
- **Unverified items from the brief:** no 2024–2026 "MIREX lyrics alignment" winner that beats the 2020 NUS baseline was found, and no singing-specific target-speaker extraction tool was found.
