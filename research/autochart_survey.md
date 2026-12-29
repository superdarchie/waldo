# Auto-charting survey: audio → Rock Band 3 custom (state of the art as of 2026-12-29)

Scope: (1) existing automatic chart generators for rhythm games, (2) the best current MIR model for each analysis stage, picked for a local Windows 10 / RTX 2070 (8 GB, Turing sm_75) / Python 3.12 pipeline, (3) prior art and text formats for having an LLM compose charts.

**Verification legend**
- **[V]**: verified in this session against the repo, the GitHub API (`pushed_at`, license field), PyPI JSON, the HF model card, or the arXiv abstract.
- **[P]**: taken from the paper or README text only. I did not run or download anything, as instructed, so "weights exist" means a checkpoint is linked or bundled. It does not mean the download was tested.
- **[U]**: unverified. This is prior knowledge, a third-party page, or an estimate. All VRAM and runtime figures are estimates for an RTX 2070 unless a source gives them.

GitHub "license: null" means the API detected no LICENSE file. Without one, the code is "all rights reserved" by default, even when the README says MIT.

---

## Part 1: Existing end-to-end auto-charters

### 1.1 Summary table

| Project | Game / output | Method | License | Last activity | Weights | Reusable for this pipeline |
|---|---|---|---|---|---|---|
| **STRUM + Octave** (Opria, arXiv 2605.12135, May 2026) [V] | Clone Hero/YARG `notes.mid` + `song.ini`: pro drums, guitar, bass, vocals with lyrics, keys (incl. a pro-keys pass), 4 difficulties | htdemucs_6s → per-instrument models. Drums: CRNN onsets + 6-model classifier ensemble + correctors. Guitar/bass: onset CRNN + pYIN + rule-based fret mapper. Vocals: Whisper words + pYIN + DTW. Keys: spectral peaks. Tempo: librosa + ±5 BPM grid search with phase-coherence scoring | README says MIT. GitHub API license = null (no LICENSE file detected) | pushed 2026-12-05, 69 commits, 34★ | Paper says weights are on HF `opria123/strum`. The README says "download from releases", but the GitHub releases list is empty. **Not verified downloadable** | Closest existing analogue to this project. Reuse the evaluator and benchmark methodology (±100 ms window + ±200 ms global offset search), the drum heuristics (crash/ride co-stack veto, drum-stem energy "arbiter", tom refinement) and the tempo grid-search idea. Its weakness, guitar/bass lane accuracy of about 0.20, is exactly the part the LLM charter replaces |
| **AutoChart.eu** (Taubert, Oct 2026) [P, press article] | YARG/CH full band: guitar, bass, pro drums incl. cymbals and 2x kick, pitched vocals in several languages, 4 difficulties, overdrive, solos, fills, per-instrument stems | Closed and cloud-only. 5–30 min per song. First song free, then from €1/track | Proprietary | Launched Oct 2026 | n/a | Only useful as a quality benchmark: chart the same song and compare. Not local, so it doesn't fit the constraints |
| **audio2chart** (Tripodi, arXiv 2511.03337, Nov 2025) [V] | Guitar Hero-style `.chart` (5 frets + open; no HOPO/tap/star power) | Encoder-decoder transformer. Frozen EnCodec audio codes, 63 "chord-combination" tokens, 40 ms grid. About 10k charts, mostly metal/rock, 70% Expert | No LICENSE file (API null). Paper CC BY 4.0 | pushed 2026-07-19, 22★ | Yes, HF `3podi/charter-v1.0-*` (25M and 225M; 20 and 40 ms) [V via README] | A "second-opinion" onset/chord-shape proposer for guitar. Token design idea: one token per simultaneous fret combination. No difficulty conditioning |
| **Tab Hero / ChartTransformer** (Groho, 2026) [V] | CH `.mid` + `song.ini`: lead, bass, rhythm, keys × 4 difficulties | 150M encoder-decoder, mel input (htdemucs stems recommended), RoPE, SwiGLU, **instrument + difficulty conditioning embeddings**. Each note is 4 tokens: time-delta, fret combo, modifier, duration | HF card says MIT. GitHub license null | pushed 2026-03-04, 3★ | Yes (HF `MattGroho/tab-hero`) | The only open model with difficulty conditioning, so it can serve as a density/shape prior per difficulty. Uses FlashAttention-2 via SDPA and bf16, which Turing (RTX 2070) lacks. Expect to need fp16/fp32 and the math SDPA kernel [U] |
| **TensorHero** (UC Berkeley MIMS capstone, 2022) [V page] | GH chart via a web front end | PyTorch transformer. The report also covers Expert→easier conversion | Code not linked publicly | 2022 | Not found | The capstone PDF covers difficulty simplification. Historical interest only |
| **CH Chart AI Generator** (itch.io) [U] | `.chart` from mp3, Windows app | Unknown | Proprietary | ? | n/a | None |
| **chsplicer** (bumpmann) [V] | Splices CH charts; generates H/M/E from Expert | Dictionary, or a NN trained on Expert→lower mappings mined from GH3, GHWT and RB3 | MIT | 14 commits, old | Not included (author offers on request) | The idea of learning reductions from official RB3 charts: an "Expert measure → reduced measure" dictionary. Useful as few-shot examples for the LLM |
| **Gold & Olivier 2010, "Using Machine Translation to Convert Between Difficulties in Rhythm Games"** (AIIDE) [V abstract] | GH difficulties | Treats difficulties as languages. Bigram LM + translation model trained on aligned GH1/GH2 charts | Paper | 2010 | n/a | The framing (reduction = translation conditioned on context) maps directly onto an LLM reduction step. Validates "reduce from Expert" rather than chart each level independently |
| **Onyx Music Game Toolkit** (mtolly) [V] | Converts and builds RB/GH/CH/PS songs, Xbox 360 CONs, REAPER projects. Docs: "automatic reduced difficulties for all instruments" and 2x→1x kick reduction. Works with Magma | Rule-based (Haskell) | README: GPL v3 (API null) | pushed 2026-11-12, 321★ | n/a | **Essential.** Use it as the final RB3 packager/validator and as a fallback reducer. Also gives a baseline to compare the LLM reductions against. A scriptable CLI is not documented on the pages I read [U] |
| **C3 CAT** (C3 Automation Tools, REAPER scripts) [P forum] | RB authoring in REAPER: BEAT track, animations, "semi-intelligent" GRYBO→Medium/Easy reductions | Rule-based | Freeware | Legacy (Python 2.7) | n/a | The reduction rules are a reference only. Forum reports say no pro keys, and drum reductions were unreliable in older builds. Needs REAPER + the C3 template, so it is not pipeline-friendly |
| **Dance Dance Convolution** (Donahue et al., ICML 2017) [V] | StepMania | Two stages: CNN-LSTM step *placement* (onsets), then LSTM step *selection* | MIT | pushed 2022-03 | Yes | The placement/selection split is the conceptual ancestor of "MIR analysis → charter" |
| **GenéLive!** (KLab, AAAI-23) [V] | Love Live! / StepMania | DDC + **beat guide** (beat-phase input) + multi-scale conv stack. Used in production at KLab, roughly halving chart cost and delivery time | MIT | pushed 2023-04 | Yes (StepMania-trained) | Strong evidence that **feeding beat phase explicitly** fixes onset placement, especially on easier difficulties |
| **Beat Sage** (Donahue & Agarwal) [P press] | Beat Saber | Two networks: timing, then block type. Reported to cope well with frequent tempo changes | Closed web service | ? | n/a | Same two-stage idea |
| **DeepSaber** (oxai) [P] | Beat Saber | DDC-based stage 1 + its own stage 2 | (repo) | old | Yes | Minor |
| **TaikoNation** (Halina & Guzdial, 2021) [V] | osu!taiko | One LSTM predicts the next 4 notes jointly, aiming at **patterning** | No license | 2021 | Yes | Its *metrics* are worth reusing: "pattern space" (unique 8-step patterns) and "human intersection pattern space". These quantify pattern consistency in a validator |
| **Mapperatorinator** (OliBomby; built on osuT5 + osu-diffusion) [V] | osu! all modes incl. mania; also **MaiMod** AI modding | 219M Whisper-derived seq2seq. Metadata conditioning (difficulty, mapper ID, year, descriptors) with CFG. A "Super Timing Generator" runs timing inference 20× and averages. 10 ms time quantization, resnapping post-process | MIT | **pushed 2026-12-26**, 690★ | Yes: HF `OliBomby/Mapperatorinator-v30` / v32 + community LoRAs [V via LoRA cards] | (1) MaiMod's **surprisal-ranked review** is a direct template for the reviewer agent: flag the least likely events. (2) Ensembling timing passes. (3) Descriptor/style conditioning. README recommends Python 3.10 |
| **Mug-Diffusion** (Keytoyze) [V] | osu!mania 4K | Latent diffusion modified for audio | MIT | 2023-11 | Yes | Diffusion works for dense key-mode charts. Not directly reusable |
| **Beat-Aligned Spectrogram-to-Sequence** (Yi et al., arXiv 2311.13687, 2023) [P] | osu!mania 4K | Transformer on **beat-aligned** spectrogram frames | – | – | – | Beat alignment of the input matters. Supports giving the LLM beat-indexed (not ms-indexed) data |
| **Transfer Learning for Rhythm Game Chart Generation…** (An, Pruyne, Donahue, Jeong, arXiv 2610.14955, Oct 2026) [V abstract] | osu! modes + Clone Hero | Frozen **MuScriptor** AMT encoder + linear projection + transformer decoder. Beats from-scratch encoders and MERT. Adding CH charts *hurt* osu transfer (F1 0.492→0.482) | – | – | No code listed | Evidence that **transcription features are the right input to a charter**, which supports this hybrid design. Charting *style* is game-specific, so RB conventions must be explicit |
| **ITGPT** (O'Malley, arXiv 2607.14148, Jul 2026) [V abstract] | DDR/ITG | Transformer | – | – | No code listed | Minor |
| **Dance Dance ConvLSTM** (arXiv 2507.01644, 2025) [P] | DDR | ConvLSTM, improves DDC | – | – | ? | Minor |
| **Time-based Chart Partitioning** (AIIDE 2025) [P search snippet; page blocked] | osu!mania | NN onset detection + **symbolic beat snapping** + **time-partition pattern matching** for local coherence. Beats AutoOsu on onset precision and local pattern coherence | – | Nov 2025 | ? | The "reuse patterns from matched partitions" idea is the same as riff-consistent charting |
| **AutoOsu** (SNU MARG) [P] | osu! | Audio-aware action generation | – | – | ? | Minor |
| **BeatLearning** (sedthh) [P] | osu! (simple hit objects only, WIP) | Foundation-model style | – | – | ? | Minor |
| Misc. converters: **midi-ch** (EFHIII), **auto-chart-engine** (PyPI, MIDI drums → `.chart`), **a2m** (Demucs + basic-pitch → MIDI), **EasyChartGenerator** [P] | MIDI→CH | Rule-based | various | – | – | Reference code for MIDI→chart conversion only |
| **"Edit On Fire" / Fortnite Festival auto-charters** | – | – | – | – | – | **Not found** in any search. I could not verify that a public tool by this name exists. Festival charts are authored by Harmonix/Epic, and I found no public auto-charter for that game [U] |

### 1.2 Reported quality (what players and authors actually report)

- **STRUM** gives the only numbers for a full-band, playable system. Its 29-song benchmark F1 scores are drums 0.838, bass 0.694, guitar 0.651 and vocals 0.539. Drum lane accuracy by class is kick 0.61, red 0.44, yellow 0.49, blue 0.19 and green 0.57. Blue is weak because high-tom and ride are conflated. Guitar/bass lane accuracy is about 0.20. The author states that onset F1 does not measure playability, and the paper includes **no player study**. Only 89% of community ground-truth drum notes lie within ±100 ms of an audio onset, so human charts are imprecise and "matching the human chart" has a ceiling. 24/65 candidate songs were rejected by an audio-quality screen, so expect weaker results on unusual material such as this song.
- **audio2chart / Tab Hero** report only token accuracy or validation loss. Neither reports a player evaluation.
- **Onyx/CAT reductions**: forum consensus is that generated Medium/Easy charts are usable but need hand-editing. "Don't expect CAT to create perfect medium charts."
- **Mapperatorinator** is the most mature and most used. The author still warns that it "can make mistakes", asks users to disclose AI use, and notes that providing existing timing "greatly improves speed and accuracy".
- I found no documented community verdict on AutoChart.eu quality [U].

### 1.3 Why auto-generated charts feel bad, and what the better systems do

1. **Note-by-note decisions destroy pattern identity.** Each note's lane is picked from that note's pitch alone, so a riff that repeats 8 times is charted 8 slightly different ways. Players memorize *patterns*, and inconsistency reads as randomness.
   *Fix:* detect repetition first, using beat-synchronous self-similarity of onsets + chroma + section labels. Chart each riff **once**, store it in a riff library, and instantiate it with deliberate variation, for example a different ending fill on the last repeat. TaikoNation (joint multi-note prediction), Time-based Chart Partitioning (pattern matching across partitions) and Mapperatorinator's in-context conditioning all move in this direction. Measure it with TaikoNation-style pattern-space metrics, plus edit distance between measures labeled as the same riff.
2. **Absolute pitch→lane mapping.** STRUM's tonic-relative mapper got about 20% lane agreement. Human charters map **relative contour within a phrase**. Up the neck means lanes to the right, a repeated pitch keeps the same lane, and a big leap means a big lane jump. The window **re-centres or wraps** at phrase boundaries, or when the line runs off either end. Chords map to *shapes*: power chords → adjacent 2-gem chords, open/full chords → 3-gem on Expert. Chord *changes* drive hand-position shifts. RB3 5-lane guitar has **no open notes**, unlike GH/CH [U, from RB3 knowledge]. Low roots must therefore become green-anchored patterns.
3. **Density ignores difficulty and ergonomics.** A literal transcription at Expert is fine (Harmonix's philosophy is that Expert guitar is "rhythmically, a literal transcription"). Lower difficulties need *musical* reduction: keep the strong beats and the hook rhythm, and drop ornaments. Rules found in sources:
   - Easy: no chords, 3 colours (G/R/Y). Medium: 4 colours. Source: Gold & Olivier summarising the RBN docs [P].
   - Hard: no green+orange chords, no three-finger chords, no jumps from those shapes (Game Informer on the RBN beta) [P].
   - Sustain-to-next-note gap: 8th note on Expert/Hard, quarter note on Medium/Easy [P forum].
   - Max hand stretch: Hard 11 semitones, Medium 9, Easy 7 (community guide, applies to pro keys) [P forum].
   - Easy drums: pick a section or two for kick+snare, remove cymbals there, and remove kicks elsewhere [P forum].

   **Re-verify these against the official RBN/C3 authoring docs before encoding them in the validator.**
4. **No phrase-level structure.** Good charts breathe at phrase ends, accent downbeats and section starts with chords or crashes, and put overdrive on memorable phrases. They also place drum **fills** before section changes (RB needs fills for overdrive activation) and keep difficulty roughly constant within a section. Auto-charters that work frame-by-frame have none of this.
   *Fix:* a hierarchical plan of song → sections → phrases → riffs → notes. This is exactly what an LLM planner is good at.
5. **Grid and timing errors.** Off-grid notes, mixed subdivisions in one phrase, and swing or triplet feels quantized to straight 16ths. GenéLive's beat guide and Yi et al.'s beat-aligned input both show that explicitly snapping to the beat grid fixes most of this. Always chart in **beat/tick space**, never ms.
6. **Drum kit physics.** Two hands plus a kick: no more than 2 pads + kick at once, no hi-hat + crash + snare triples. In RB3 pro drums, a yellow, blue or green gem is a cymbal by default and becomes a tom only when a tom marker is present. Crash/ride versus tom confusion (STRUM's blue lane) hurts the most.
7. **Evaluation is the hard part.** STRUM's per-component metrics and MaiMod's surprisal ranking are the two most practical review tools found.

---

## Part 2: Best current models per analysis stage

Hardware note for all stages: the RTX 2070 is Turing (sm_75). It has **no bf16 tensor cores** and **no FlashAttention-2**. Use fp16 or fp32 and the default SDPA kernel. Current PyTorch CUDA 12.x builds still target sm_75 [U: confirm against the PyTorch release matrix when installing].

### 2a. Source separation

| Option | What it is | Quality (MVSEP Multisong SDR unless noted) | License | Notes |
|---|---|---|---|---|
| **python-audio-separator 0.49.2** (nomadkaraoke) [V] | CLI/Python front end for MDX, VR, Demucs, MDXC/RoFormer checkpoints. Auto-downloads models. Has ensembles (`--extra_models`, `--ensemble_algorithm`) and presets incl. `karaoke` | – | MIT. Pushed 2026-12-24 | `pip install "audio-separator[gpu]==0.49.2"`. Python `>=3.10, !=3.14.1`. CUDA 11.8/12.2. Output FLAC (CLI) or WAV (API). Its model list includes **`BS-Roformer-SW.ckpt`**, **`MDX23C-DrumSep-aufr33-jarredou.ckpt`**, karaoke models (`bs_roformer_karaoke_frazer_becruily.ckpt`, `mel_band_roformer_karaoke_becruily.ckpt`, `…_aufr33_viperx_sdr_10.1956.ckpt`, `…gabox(_v2)`, `bs_roformer_karaoke_anvuew.ckpt`) and many de-reverb models [V models.json] |
| **BS-RoFormer SW (6-stem)** [V MVSEP news 2025-09-15] | vocals / bass / drums / guitar / piano / other | vocals 11.30, bass 14.62, drums 14.11, **guitar 9.05, piano 7.83**, other 8.71 | **Unclear.** HF re-host `enerjazzer/BS-ROFO-SW-Fixed` says "unknown". One third-party page claims CC-BY-NC-SA-4.0 [U]. The original author's account was deleted | The best single open 6-stem model found. ~700 MB checkpoint |
| **htdemucs_6s / htdemucs_ft** (Meta Demucs v4) | 6-stem / fine-tuned 4-stem | htdemucs_6s guitar 5.22 on MVSEP's guitar validation (vs 9.05 for SW). htdemucs_ft bass 11.96, drums 11.13 | MIT | Solid fallback with a clean license. STRUM and Tab Hero use it. The `demucs` PyPI package is old (4.0.1), so run it through audio-separator |
| **MVSep-only models** (MVSep Guitar 9.05, Piano 7.83, Bass 14.87, Drums 14.35, large ensembles, Acoustic-Guitar model 11.93 [P]) | – | – | Mostly **not downloadable** (web service) | Not local. Ignore except as a benchmark |
| **ZFTurbo Music-Source-Separation-Training (MSST)** [V] | Training/inference framework for BS/Mel-RoFormer, SCNet, MDX23C, BandIt, Apollo, etc. `docs/pretrained_models.md` lists SCNet XL IHF (MUSDB avg 10.08), DrumSep models, etc. | – | MIT (DeFormer weights NC) | Use it if a checkpoint isn't in audio-separator. `python inference.py --model_type … --config_path … --start_check_point …`. Needs PyTorch ≥2.6 |

**Lead vs backing vocals.** Best published open option is **`bs_roformer_karaoke_frazer_becruily`**: lead-vocal SDR 10.11, which MVSEP called its best karaoke model in Sept 2025 [V]. `mel_band_roformer_karaoke_becruily` scored 9.6–10.5 in two MVSEP tables [V]. Backing-vocal quality is much lower (about 5 SDR back-vocal for a vocals-first pipeline) [V]. HF model cards give **no license** [V].
- Workflow: vocals stem → karaoke model → lead + "instrumental-with-backing". Then subtract or re-separate to isolate backing.
- For a choir, the experimental **Sucial `Chorus_Male_Female_BS_Roformer`** splits male and female voices in a chorus. It does *not* separate alternating solo voices [P]. MVSEP also has male/female models (Mel-RoFormer, about 13.4/12.7 SDR, web only) [P].
- No open model separates "singer A vs singer B" in an ensemble number. Speaker diarization on the lead stem, e.g. pyannote, is an untested idea [U].

**Drum-kit-piece separation ("drumsep").**

| Model | Stems | SDR (DrumSep test) | Availability |
|---|---|---|---|
| **MDX23C DrumSep (aufr33 + jarredou)** | kick / snare / toms / hh / ride / crash | kick 14.54, snare 9.79, toms 10.63, hh 3.19, cym 6.08 | In audio-separator [V] |
| MDX23C DrumSep (jarredou) | kick / snare / toms / hh / cymbals | kick 16.66, snare 11.53, toms 12.33, hh 4.04, cym 6.36 | MSST list [V] |
| inagoy drumsep (htdemucs) | kick / snare / toms / cymbals | lower | [V] |
| **LarsNet** (Polimi, Pattern Recognition Letters 2024) | kick / snare / toms / hi-hat / cymbals, faster than real time | – | Weights CC BY-NC 4.0 per a third-party plug-in page [U] |

Riley & Dixon (arXiv 2509.24853) used the jarredou MDX23C DrumSep model in their transcription pipeline [V].

Hand percussion and log drums are **out of domain** for all of these, since they were trained on rendered kits. Expect log drums to land in toms/snare and shakers in hh. That is acceptable, because those are the lanes you would chart them on anyway.

**Recommendation (2a).** Primary: audio-separator with **BS-Roformer-SW** (6 stems) → **bs_roformer_karaoke_frazer_becruily** on vocals → **MDX23C-DrumSep-aufr33-jarredou** on drums. Optional: a de-reverb Mel-RoFormer (anvuew) on the lead vocal before pitch tracking.

Fallback: **htdemucs_6s + htdemucs_ft** (MIT) for a clean-license path.

For this song specifically, ukulele may split between "guitar" and "other", and the orchestra will be in "other" and "piano". Check stem RMS per section and let the LLM decide which instrument a part belongs to.

VRAM/time [U, estimates]: RoFormer inference with default chunking fits in 4–6 GB. Expect about 1–3 min per model pass for a 4-min song on a 2070, about 5–10 min for the full cascade. Outputs are WAV/FLAC stems.

### 2b. Beat / downbeat / tempo tracking

| Option | Notes |
|---|---|
| **beat_this** (CPJKU, ISMIR 2024) [V] | SOTA beats + downbeats **without DBN** post-processing. That matters for rubato and tempo changes, because a DBN assumes a near-constant tempo. MIT code and weights. Pushed 2026-05-28. `pip install beat-this` (+ `soxr einops rotary-embedding-torch`). No madmom needed unless `--dbn`. CLI `beat_this song.wav -o song.beats` (TSV of time + beat-in-bar). Python `File2Beats`. Checkpoints `final0–2` (~78 MB) and `small0–2`. `--float16` works on Turing. Runs in seconds on GPU [U] |
| **madmom** (CPJKU) [V] | Classic `DBNDownBeatTrackingProcessor`. **The PyPI release is 0.16.1 from 2018** and doesn't build on modern Python. Install from git (`pip install git+https://github.com/CPJKU/madmom`, pushed 2026-03). Needs Cython + MSVC Build Tools on Windows [U]. Use only for its DBN or onset utilities |
| **All-In-One (allin1)** [V] | Beats, downbeats, BPM **and** sections (labels: intro, verse, chorus, bridge, inst, solo, break, outro). MIT. **Last push 2024-05-09.** Needs NATTEN, which has to be **built from source on Windows**, and there is an open issue "Incompatibility with NATTEN v0.17.5". Also needs madmom from git. Throughput: 10 songs in 73 s on a 4090. Use it in WSL2 or a pinned old-NATTEN env, or skip it |
| BeatNet (2021) [U] | Causal/online particle filter. Older and below beat_this. Skip |
| librosa `beat_track` | Single global tempo, no downbeats. Sanity check only |

**Recommendation (2b).** Primary: **beat_this `final0`, no DBN**. Derive the tempo map from the inter-beat intervals, smooth it, and **snap the downbeats to bar lines**. For the RB tempo map, write one tempo event per beat in rubato passages, or per bar when stable. Fallback or cross-check: madmom DBN (git) or allin1 in WSL2. Where the two disagree, flag "uncertain meter" spans for the LLM and reviewer.

For tempo-flexible musical theatre, consider letting the human or LLM review the spoken/rubato passage manually. RB handles any tempo map, but charts in free-time passages should be sparse.

### 2c. Song structure / section labelling

| Option | Notes |
|---|---|
| **SongFormer** (ASLP-lab, arXiv 2510.02797, v3 Apr 2026) [V] | Labels: intro, verse, chorus, bridge, inst, outro, silence, pre-chorus. HarmonixSet ACC **0.807 vs All-In-One 0.740** (HR.5F 0.696 vs 0.596). 2–4 s per song on an L40. Code CC-BY-4.0 (repo license NOASSERTION; weights license not stated). Python 3.10, **tested on Ubuntu**. Needs MuQ + MusicFM submodules, and some users must patch `torch.load(weights_only=False)`. Pushed 2026-05-14. 24 kHz input |
| **All-In-One** | See 2b. Slightly worse labels, but adds `solo`/`break` and shares the beat grid |
| MSAF [U] | Classical boundary/label algorithms (unsupervised, no functional labels). Fallback for boundaries only |
| Gemini-class multimodal LLMs | SongFormer's table shows Gemini 2.5 Pro has good *labels* (HR3F) but coarse boundaries |

**Recommendation (2c).** Primary: **SongFormer** in WSL2 or a Python 3.10 env. Fallback: allin1. Then fuse with **lyric repetition** (identical lyric lines mean chorus/refrain; this is very strong for musical theatre), self-similarity, and beat_this downbeats. Snap the boundaries to bar lines, and let the LLM name the RB practice sections (`[prc_verse_1]` etc.; use the RB3 practice-section name list [U]).

### 2d. Chords / key

| Option | Notes |
|---|---|
| **ChordMini** (ptnghia-j, from arXiv 2602.19778, 2026) [V] | Ships `btc_model_best.pth`, `2e1d_model_best.pth` (2.3M-param student that nearly matches its BTC teacher; +2.7–3.8% over a supervised baseline) and the original `btc_model_large_voca.pt` (170 classes). MIT. Output `.lab`. `pip install -r requirements.txt` (pins setuptools 80.9.0). Inference via `src/evaluation/test.py` |
| **lv-chordia 1.1.0** (Jul 2026, ISMIR 2019 large-vocabulary model) [V] | `pip install lv-chordia` (or `uv add`). CLI `lv-chordia song.wav > chords.json`. JSON segments `{start_time,end_time,chord:"A:min7"}`. Dictionaries `submission/ismir2017/full`. MIT. Python ≥3.10. The easiest to script |
| BTC-ISMIR19 (original), autochord, crema, Chordino/NNLS via `chord-extractor` (Vamp) [U] | Older. Chordino needs Vamp plugins, which is painful on Windows. Not recommended |
| ChordFormer (2025), event-based seq2seq ACR (ICASSP 2026) [V abstracts] | No code or weights found |
| **Key: S-KEY** (Deezer, ICASSP 2025) [V] | `deezer/skey`. MIREX score 73.2%, on par with supervised SOTA. Code MIT, **weights non-commercial research only**. Fallback: Krumhansl-Schmuckler on a librosa chroma histogram, or key inferred from the chord histogram |

**Recommendation (2d).** Primary: **ChordMini (BTC continual checkpoint)**. Fallback: **lv-chordia**. Run both and vote at beat level. Run on the full mix *and* on the (mix − drums − vocals) stem. Key from S-KEY, cross-checked against the chord histogram. Chord changes feed the "hand-position" shifts in guitar/keys lane mapping.

### 2e. Drum transcription

| Option | Classes | Notes |
|---|---|---|
| **ADTOF** (Zehren et al.) [V] | **5: kick, snare, hi-hat, toms, cymbals** | Trained on about 359 h of **cleansed rhythm-game drum charts**, so its class semantics match RB pro drums almost exactly. TensorFlow original: Python 3.10, macOS-tested. **Repo CC BY-NC-SA 4.0.** Pushed 2025-09 |
| **ADTOF-pytorch** (xavriley) [V] | same 5 | PyTorch-only port, about −0.2% F vs the original. **Weights bundled.** CLI `adtof --audio in.wav --out out.mid --thresholds … --device cuda`. API `transcribe_to_midi()`. MIDI output. GitHub license null. Pushed 2025-11 |
| **Riley & Dixon 2025 "Enhanced ADT via Drum Stem Source Separation"** (arXiv 2509.24853) [V] | 5 → 7 + velocity | Demucs drums → ReplayGain → ADTOF. Then the **MDX23C DrumSep** stems split cymbals into crash/ride (louder stem wins, with a crash refractory window) and hi-hat into open/closed (sustain >75% of max). Velocity comes from stem RMS in a 50 ms window. F: MDB 0.89, ENST 0.85; 8-class MDB 0.84 vs 0.72. No code released, but the method is simple to re-implement |
| **MuScriptor** (drums are onset-only) [V] | GM-style drum events | See 2f. Drums score 49.6 vs YourMT3+ 41.4 on their test set |
| YourMT3+ (mimbres) [V] | GM drums | GPL-3. Pushed 2024-11. HF Space demo |
| Omnizart drum [V] | – | Repo alive (pushed 2026-05) but the models are dated (Python 3.8-era deps) [U]. Skip |
| Magenta OaF-Drums / E-GMD [U] | 9 classes | Trained on e-kit recordings, so it is weak on real mixes. Skip |
| Separate-and-Detect (ISMIR 2026, arXiv 2608.01093), Noise-to-Notes (diffusion ADT, 2509.21739) [V abstracts] | 5 | No released weights found |

Toms versus cymbals is the known weak spot of all SOTA ADT. A 2025 paper says SOTA "still struggle[s] … particularly toms and cymbals" [P].

**Recommendation (2e).** Primary:
1. Run **ADTOF-pytorch** on the BS-RoFormer-SW drums stem.
2. Apply the **Riley & Dixon stem-energy class expansion** with the MDX23C DrumSep stems. This gives crash/ride, open/closed hi-hat, velocities and a **tom-vs-cymbal arbitration**: if a "cymbal" onset has toms-stem energy ≫ cymbal-stem energy, call it a tom.
3. Map to RB: kick=orange pedal, snare=red, hh=yellow cymbal, ride=blue cymbal, crash=green cymbal (or blue for a second crash), toms by pitch → Y/B/G with tom markers.

Fallback: MuScriptor drum onsets as a second vote.

For log drums and hand percussion, chart them as **toms** (pitch-ranked hi→lo = Y/B/G) with shaker/clave on hats. Note in the analysis that "no kit is present" so the LLM charts a percussion-led, mostly tom-based part, like the RB customs community does for percussion-heavy songs [U].

VRAM: under 2 GB. Time: seconds [U].

### 2f. Pitched-instrument transcription

| Option | Notes |
|---|---|
| **MuScriptor** (Mirelo + Kyutai, arXiv 2607.08168, Jul 2026) [V] | Decoder-only AMT. Sizes small (100M), medium (300M) and large (1.3B). 36 instrument groups (MT3_FULL_PLUS), **optional instrument conditioning** (`--instruments acoustic_guitar,acoustic_bass,…`). 16 kHz mono, 5 s segments. MIDI out, **no velocity**. Large: onset F1 60.4 vs YourMT3+ 32.5. Weaker on choral music. **Code MIT, weights CC BY-NC 4.0 (gated; you must hold rights to the audio).** Install `pip install git+https://github.com/muscriptor/muscriptor.git`. CLI `muscriptor transcribe --model large audio.wav -o out.mid`. Python version not stated [U]. Large in fp16 is about 2.6 GB of weights, so it fits in 8 GB [U]. Repo pushed 2026-11-29, 2.4k★ |
| **basic-pitch 0.4.0** (Spotify, Aug 2024) [V] | Instrument-agnostic polyphonic note + pitch-bend estimation. Apache-2.0. **On Windows its dependency markers pull TensorFlow <2.15.1 for Python ≥3.11, and TF 2.15 has no 3.12 wheels, so use a Python 3.10 venv** (auto-selects onnxruntime) [V markers]. Useful on isolated stems (bass, backing vocals) |
| YourMT3+ [V] | GPL-3, superseded by MuScriptor on its benchmark |
| Piano: Kong `piano_transcription_inference` (MIT) [U], **aria-amt** (EleutherAI, robust seq2seq, needs Python 3.11) [P], hFT-Transformer [U] | Use on the piano stem only if keys get a dedicated part |
| Guitar: Riley/Edwards/Dixon "High-resolution guitar transcription" (2024; fine-tuned Kong model) [V] | **No code or weights released** (project page links only the dataset). FretNet / TabCNN (GuitarSet-trained, weak on mixes) [U]. Guitab (2026, solo fingerstyle steel-string, HF weights, license unverified) [P]. TART (2025) [P]. "trimplexx": **not found** in searches |
| Bass: no dedicated SOTA open model found | Use MuScriptor (bass is well represented) on the full mix with conditioning, and on the bass stem. Cross-check with a monophonic f0 tracker on the bass stem (pYIN, or torchcrepe with a low fmin) |
| Monophonic f0: **RMVPE** (90M, robust to accompaniment; RVC ecosystem), **FCPE** (`pip install torchfcpe`, 10.6M, RTF 0.006 on a 4090), **PESTO** (0.13M, self-supervised), CREPE/torchcrepe, pYIN [V/P] | FCPE and RMVPE are best for vocals. For bass, use pYIN or CREPE (RMVPE is vocal-trained) [U] |

**Recommendation (2f).** Primary: **MuScriptor-large**, run (a) on the full mix with instrument conditioning for the parts present, and (b) on each stem. Keep the notes where the two agree, and attach an onset-strength per note from the stem's onset envelope.

Fallback: **basic-pitch on stems** (py3.10 env). For a 5-lane guitar chart you mostly need rhythm, contour and chord changes, not exact voicings. Combine MuScriptor onsets with ChordMini chords and stem onset strength. For strummed ukulele, the strum rhythm from the guitar-stem onset envelope matters more than any note list.

### 2g. Vocals

**Separation.** See 2a: lead/backing via karaoke RoFormer. Optionally de-reverb the lead.

**Note transcription (pitched notes for RB vocals).**

| Option | Notes |
|---|---|
| **GAME** (openvpi "Generative Adaptive MIDI Extractor", successor of SOME; created 2026-01, pushed 2026-10-24) [V] | D3PM-based boundary extraction with adjustable boundary and note-presence thresholds. "Works on dirty or separated voice". Float-pitch MIDI/txt/csv output. **`align` mode** writes DiffSinger-style note_seq/note_dur/note_slur given word boundaries, which is exactly what syllable-level RB vocals need. **Tested on Python 3.12, PyTorch 2.8, CUDA 12.9.** `python infer.py extract song_vocals.wav -m model.ckpt`. Code MIT; the weights license is not stated in the repo (an HF mirror claims CC BY-NC-SA 4.0 [U]). Weights in GitHub Releases/Discussions |
| **ROSVOT** (ACL 2024) [V] | MIT. Weights via Google Drive (ROSVOT + RWBD word-boundary model + RMVPE). Trained on **M4Singer (Mandarin)**. Python 3.9. Accepts `word_durs` so notes align to words |
| SOME (openvpi, beta) [V] | MIT. Predecessor of GAME |
| f0 (RMVPE/FCPE) + syllable segmentation | DIY: median pitch per aligned syllable. Mark a `+` slide when the pitch moves more than about 1 semitone and holds inside a syllable |
| Omnizart vocal, MusicYOLO, JDC, VOCANO [U] | Older. Skip |

**Harmonies (HARM1–3).** No open model transcribes ensemble harmony into voices. The practical approach:
1. **HARM1** = the lead stem's melody, with lead singers alternating, so it is sung by whoever has the melody.
2. **HARM2/HARM3**: run MuScriptor (voice/choir groups; known weaker on choral) and basic-pitch on the backing stem, optionally after the Sucial male/female chorus split.
3. Per lyric syllable, pick the 1–2 most salient pitches above or below HARM1 with voice-leading smoothness.
4. Reuse the HARM1 syllable timing and lyrics. RB convention is hidden or duplicated lyrics on lower parts (the `$` marker [U]).

**Lyric alignment (known lyrics).**

| Option | Notes |
|---|---|
| **ctc-forced-aligner** (MahmoudAshraf97) [V] | wav2vec2/MMS CTC forced alignment. Word/char/sentence granularity, 1,100+ languages. `ctc-forced-aligner --audio_path lead.wav --text_path lyrics.txt --language eng --romanize`. JSON segments. Code BSD-2. **The default MMS-300m model is CC-BY-NC 4.0**, so swap in an English wav2vec2 model for clean licensing |
| **WhisperX** (m-bain) [V] | wav2vec2 alignment of transcript segments. `pip install whisperx`. BSD-2. Pushed 2026-12-24. Windows GPU needs CUDA toolkit 12.8. `whisperx.align()` takes segment dicts, and passing your own lyric lines as segments should work [U] |
| **stable-ts** [V] | Has a true `model.align(audio, text)` for known text, plus `refine()`, and outputs JSON/SRT/TSV with word timestamps. **Archived (read-only) since 2026-05-30**, but still usable. MIT |
| **LyricsAlignment-MTL** (Huang et al., DALI-trained, singing-specific) [V] | MIT. Checkpoints in the repo. Needs pre-separated vocals. Evaluated on Jamendo. Old deps [U] |
| SOFA (Singing-Oriented Forced Aligner) [V] | Phoneme-level TextGrid. Default dictionary is opencpop (Mandarin), so English needs community models/g2p. MIT. Pushed 2026-09. Not primary |
| Montreal Forced Aligner [U] | Speech-trained `english_mfa`. Conda on Windows. Weaker on singing |
| NVIDIA NeMo NFA [U] | Heavy NeMo install, Linux-centric. Skip |

**Syllabification for RB lyrics** (RB splits sung words into syllables joined with `-`).
- **pyphen 0.19.0** (2026-11-30; Hunspell hyphenation patterns; GPL/LGPL/MPL tri-license; Python ≥3.11) [V] gives orthographic split points. Set `left=1, right=1` so "a-way" and "ev-ery" split. Pattern-based hyphenation is typographic, not phonetic, so validate it.
- **CMUdict** via `pronouncing` gives the *syllable count* (vowel phones), not split points [U].
- `syllables` gives a heuristic count for out-of-vocabulary words [U].
- `g2p_en` handles OOV phonemes [U].

Recommended: pyphen splits, then reconcile with the CMUdict count, then let the LLM fix mismatches and melisma (one syllable over several notes uses `+`).

RB lyric markup to encode in the validator: `-` (join to next syllable), `+` (pitch-slide continuation), `#` (unpitched "talky", **use this for the spoken passage**), `^` (lenient talky), `$` (hidden harmony lyric), `=` (literal hyphen). This is from RBN/C3 convention knowledge [U]. Verify against the C3 documentation.

**Recommendation (2g).**
1. Get the lyrics text from LRCLIB (2h), or type it by hand.
2. Run **ctc-forced-aligner** (or the WhisperX aligner with an Apache-licensed English wav2vec2) on the **de-reverbed lead stem**, one LRC line window at a time. This gives word times.
3. Split words with pyphen + CMUdict.
4. Run **GAME `align` mode** with the syllable boundaries to get a pitch per syllable.
5. Group into RB phrases (phrase markers) at LRC line breaks and rests.

Fallbacks: stable-ts `align()`, ROSVOT, RMVPE f0 + rules.

Time: about 1–2 min total. VRAM: under 4 GB [U].

### 2h. Synced-lyric sources

- **LRCLIB** (`https://lrclib.net`) [V docs.md]:
  - No API key needed; CORS-enabled.
  - `GET /api/get?track_name=&artist_name=&album_name=&duration=` is a **±2 s duration match** that returns 404 if nothing matches. `GET /api/get/{id}`. `GET /api/search?q=` (up to 20 results). Beta `GET /api/v2/search` returns metadata only.
  - Fields: `plainLyrics`, `syncedLyrics` (line-level LRC), `instrumental`, **`hasWordSync`**, and **`lyricsfile`**. Lyricsfile is a raw YAML document. **When it contains `lines[].words` timings, the record is word-synced.** This is new, and few records will have it.
  - Rate limits: about 45 req/min anonymous, about 90 with a `User-Agent` (send a generic app name/version per the docs). On HTTP 429, honor `Retry-After`.
  - Publishing needs a proof-of-work token.
  - The data license is not stated in the docs.
- **Enhanced LRC ("A2"-style `<mm:ss.xx>` word tags)** is a player convention, not a standard [U]. LRCLIB's `syncedLyrics` is line-level, and its word-level data is in Lyricsfile instead.
- **Musixmatch**: word-level "richsync" exists only through the commercial or partner API, and the ToS forbid scraping [U].
- **Genius**: text only, no timing. The API returns song metadata and URLs, and lyrics require page scraping (a ToS grey zone) [U]. Musical-theatre lyrics on Genius are often well-annotated per singer, which helps assign HARM and singer parts.
- **Apple Music / Spotify** syllable-synced TTML: exists but needs a subscription and private APIs. Avoid [U].

**Recommendation (2h).** LRCLIB `get` (then `search` fallback). Use the line timings as anchors for forced alignment. Treat lyrics as user-supplied data. For an ensemble number, annotate singer per line (e.g. from Genius or the cast album booklet, done by hand) to drive the HARM assignment.

---

## Part 3: LLMs and symbolic models composing charts or parts

### 3.1 Prior art

- **No published LLM-agent rhythm-game charter was found.** Every 2024–2026 chart generator found is a trained audio→token model (Part 1). The closest evidence:
  - **"Language Models are Drummers"** (Zhang & Callison-Burch, arXiv 2301.01162): fine-tuned GPT-3 on a text "drumroll" grid (one row per 16th, one char per drum, `o`/`-`). Pre-trained LMs produced reasonable grooves, while from-scratch transformers just repeated.
  - **"Not that Groove: Zero-Shot Symbolic Music Editing"** (arXiv 2505.08203, 2025) [V]. Format: 6 rows per bar (K, S, H, T, C, R) × 16 chars per 16th, with `|` every beat and `O/o/X/x/-` articulations, wrapped in `@@@`. Best model **gpt-4.1 passed 68%** of edit unit tests. Malformed outputs (wrong row count, missing steps) happened, as did beat-position confusions such as mapping "last 8th note". Models had music theory but not style awareness. Unit tests agreed with humans about 89–94%. Code and data: `github.com/zharry29/drums-with-llm-2`. **This is the most directly relevant evidence: LLMs can read and edit fixed-width beat grids, but need a validator.**
  - **MIDI-LLM** (Wu, Kim, Huang; arXiv 2511.03942, NeurIPS-W 2025) [P]: Llama-3.2-1B with an Anticipatory-Music-Transformer MIDI vocabulary added. Text→MIDI, better FAD/CLAP than Text2midi. HF `slseanwu/MIDI-LLM_Llama-3.2-1B`. It *generates* music, so it is not a charting tool. Could produce fill or groove proposals.
  - **ChatMusician** (m-a-p, ACL Findings 2024, MIT) [V]: LLaMA2 on **ABC notation**. The authors chose ABC over MIDI tokens because MIDI performance timing causes quantization instability.
  - **NotaGen** (IJCAI 2025): ABC, classical [P].
  - **MIDI-GPT** (arXiv 2501.17011): controllable multitrack infilling [P].
  - **Anticipatory Music Transformer**: infilling [U].
  - **ABC-Eval** (arXiv 2509.23350) [P] found "notable limitations" in LLM symbolic processing. **Kumar et al. 2026** found long sequences hard to adapt for all variants [V].
  - **Mapperatorinator's** event vocabulary and **MaiMod** show the "model as reviewer" pattern.

### 3.2 What representation works best for an LLM to read and write charts measure by measure

Lessons from the sources:
- Fixed-width grids with beat separators (drumroll), compact text over raw MIDI (ChatMusician), and beat-aligned rather than ms-aligned input (Yi et al., GenéLive) all help.
- Long sequences and counting are where LLMs fail (Not that Groove, Kumar 2026).
- Clone Hero `.chart` (absolute ticks) and raw MIDI force the LLM to do arithmetic, so avoid them as the LLM interface.
- StepMania `.sm` (measures of N rows) is a natively LLM-friendly precedent [U].

**Recommended "measure grid" DSL** (one measure per block, the LLM never sees ms or ticks):

```
@M17 sec=chorus1 bar=4/4 grid=16 bpm=112.4 key=F chords=F . Bb C   riff=R3
 ana.gtr  x...x.x.|x...x.x.|x...x.x.|x.x.x.x.   str 9..5.7.|8..5.6.|...
 ana.pitch +0 . . +2 .|...
 G.X  [G]...[G].R.|[G]...[GR]...|[Y]...R.G.|[GY]-----.    # '-' = sustain, [..] = gem set
 G.H  [G]...[G]...|[G]...[GR]...|[Y]...[R]...|[G]-----.
 D.X  K.H.S.H.|K.H.S.HK|...     toms: t1 t2 t3  cym: hY rB cG
 V.1  "a-" "way" "+" ... (syllable@slot, pitch)
```

Design rules:
1. **Fixed slots per beat** (4 for 16ths). Switch per measure to `grid=12/24` for triplets or swing, and state it explicitly.
2. A `|` every beat, plus an explicit slot count, so the validator rejects malformed rows (the main LLM failure mode).
3. **Analysis rows aligned to the same grid** (onsets, strengths 0–9, relative pitch deltas, chords per beat), so the LLM "reads down the column".
4. **Riff references** (`riff=R3`, `=M17` with `var:` edits) so repeated material is copied, not re-generated. This enforces pattern consistency and also shortens the context.
5. **Expert first. Lower difficulties as explicit transformations** of Expert (Gold & Olivier framing), checked against encoded RB reduction rules.
6. **Section-level planning before notes:** density targets per difficulty, overdrive phrases, fills, where the "hook" is.
7. A deterministic compiler turns the DSL into RB MIDI ticks (480 PPQ), tracks (PART GUITAR/BASS/DRUMS/KEYS, PART VOCALS, HARM1–3, EVENTS, BEAT, VENUE stub) and markers (tom markers, overdrive, solo, drum fills, phrase markers).
8. **Validator** for hard rules (lane/chord/sustain-gap/limb limits per difficulty, vocal range and phrase markers, lyric markup, practice sections). **Reviewer agent** for soft rules: pattern-consistency score, density curve vs section energy, surprisal-style "unusual event" list, and agreement with onset strength. Then run Onyx as the final packaging check.

---

## Recommended stack

| Stage | Primary | Fallback | Env |
|---|---|---|---|
| Separation (6 stems) | audio-separator 0.49.2 + **BS-Roformer-SW.ckpt** | htdemucs_6s / htdemucs_ft (MIT) | `sep` (py3.12) |
| Lead vs backing vocals | **bs_roformer_karaoke_frazer_becruily.ckpt** | mel_band_roformer_karaoke_becruily.ckpt; Sucial male/female chorus split | `sep` |
| Drum pieces | **MDX23C-DrumSep-aufr33-jarredou.ckpt** | LarsNet (NC) | `sep` |
| Beats/downbeats/tempo | **beat_this final0 (no DBN)** | madmom DBN (git) / allin1 (WSL2) | `mir` (py3.12) |
| Sections | **SongFormer** + lyric-repetition fusion | allin1; MSAF boundaries | `songformer` (py3.10, WSL2 recommended) |
| Chords | **ChordMini (BTC continual)** | lv-chordia 1.1.0 (vote) | `mir` |
| Key | **S-KEY** (NC weights) | chord-histogram / Krumhansl | `mir` |
| Drum transcription | **ADTOF-pytorch** + Riley-Dixon DrumSep class expansion and velocities | MuScriptor drum onsets | `mir` |
| Pitched (gtr/bass/keys/other) | **MuScriptor-large** (mix with conditioning + stems) | basic-pitch 0.4.0 on stems; pYIN/torchcrepe for bass | `amt` (py3.12 [U]) + `bp` (py3.10) |
| Vocal notes | **GAME** (align mode with syllable boundaries) | ROSVOT; FCPE/RMVPE f0 + rules | `mir` (GAME tested on 3.12) |
| Harmony | backing stem → MuScriptor + basic-pitch → voice selection | manual | `amt`, `bp` |
| Lyrics text | **LRCLIB** API | user-supplied | `mir` |
| Lyric alignment | **ctc-forced-aligner** (on de-reverbed lead stem, per line) | WhisperX align / stable-ts `align()` | `align` (py3.12) |
| Syllabification | **pyphen 0.19** + CMUdict (`pronouncing`) | `syllables`, LLM fix-up | `mir` |
| Chart composition | LLM charter with measure-grid DSL + validator + reviewer | Tab Hero / audio2chart as proposal generators | `chart` (py3.12: mido/pretty_midi) |
| Packaging | **Onyx** (RB3 CON, its auto-reductions as a baseline) | Magma (C3) | Windows binary |

### Pinned install commands (one uv venv per env; install torch first in each)

Notes before running these:
- Versions marked `[V]` were verified on PyPI or in the repos. Git installs should be pinned to a commit hash once tested. Nothing here was executed.
- `--extra-index-url` is used so that non-torch packages still resolve from PyPI.
- `cu128` is a guess. Use a CUDA build that still targets sm_75.

```powershell
# common: uv  (https://docs.astral.sh/uv/)
# --- env: sep (separation) ---
uv venv envs\sep --python 3.12
envs\sep\Scripts\activate
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install "audio-separator[gpu]==0.49.2"                               # [V] 0.49.2
audio-separator song.wav --model_filename BS-Roformer-SW.ckpt --output_format WAV
audio-separator vocals.wav --model_filename bs_roformer_karaoke_frazer_becruily.ckpt
audio-separator drums.wav --model_filename MDX23C-DrumSep-aufr33-jarredou.ckpt

# --- env: mir (beats, chords, drums, vocals notes, syllables) ---
uv venv envs\mir --python 3.12
envs\mir\Scripts\activate
uv pip install "torch==2.8.*" torchaudio --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple  # GAME tested on 2.8
uv pip install beat-this soxr einops rotary-embedding-torch                 # [V]
uv pip install "lv-chordia==1.1.0"                                          # [V]
uv pip install git+https://github.com/xavriley/ADTOF-pytorch                # pin commit
uv pip install "pyphen==0.19.0" pronouncing syllables mido pretty_midi torchfcpe requests
git clone https://github.com/ptnghia-j/ChordMini; uv pip install -r ChordMini\requirements.txt
git clone https://github.com/openvpi/GAME;      uv pip install -r GAME\requirements.txt   # weights from Releases
git clone https://github.com/deezer/skey                                    # NC weights; install per README

# --- env: amt (MuScriptor) ---
uv venv envs\amt --python 3.12        # Python requirement not documented [U]; try 3.11 if it fails
envs\amt\Scripts\activate
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install git+https://github.com/muscriptor/muscriptor.git            # weights gated on HF, accept terms
muscriptor transcribe --model large mix.wav -o mix.mid

# --- env: bp (basic-pitch; Windows + py>=3.11 would pull TF<2.15.1) ---
uv venv envs\bp --python 3.10
envs\bp\Scripts\activate
uv pip install "basic-pitch[onnx]==0.4.0"                                   # [V] 0.4.0

# --- env: align (lyrics) ---
uv venv envs\align --python 3.12
envs\align\Scripts\activate
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install git+https://github.com/MahmoudAshraf97/ctc-forced-aligner    # pin commit; needs ffmpeg on PATH
uv pip install whisperx                                                     # fallback; needs CUDA toolkit 12.8 on Windows
```

```bash
# --- env: songformer (WSL2 Ubuntu 22.04, CUDA-on-WSL; Win10 22H2 supports it) ---
git clone https://github.com/ASLP-lab/SongFormer && cd SongFormer && git submodule update --init --recursive
uv venv --python 3.10 && source .venv/bin/activate
uv pip install -r requirements.txt   # may need to relax pins (README)
cd src/SongFormer && python utils/fetch_pretrained.py
# optional allin1 in the same WSL distro, separate venv:
#   pip install torch; build NATTEN < 0.17.5 (issue #30); pip install git+https://github.com/CPJKU/madmom; pip install allin1
```

### Dependency-conflict plan

- **Separate envs are required** for:
  - basic-pitch (Python 3.10/onnxruntime vs TF markers)
  - SongFormer (Python 3.10, MuQ/MusicFM pins, Ubuntu-tested, so use WSL2)
  - allin1 (NATTEN build, old madmom, so WSL2 only, or skip it)
  - MuScriptor (large torch model, unknown pins, so keep it isolated)
- Keep `sep` isolated too. audio-separator pins its own onnxruntime-gpu/torch ranges and is the most-updated package.
- `mir` and `align` *may* merge, since both are torch-only. Keep them apart until both install cleanly.
- **Orchestrate** with a top-level Python 3.12 driver that calls each env's executable via `subprocess` and exchanges data via files: WAV stems, `.beats` TSV, JSON, MIDI. Store a single `analysis.json` per song (beats, downbeats, tempo map, sections, chords/key, per-stem onsets + strengths, notes per instrument, drum hits by class + velocity, aligned syllables with pitch). That file is the LLM's input, and the DSL compiler writes RB MIDI, which Onyx packages.
- Do not use bf16 anywhere (Turing). Set `TORCH_CUDNN_V8_API_ENABLED` defaults; disable flash-attn paths. Run models sequentially to stay under 8 GB.

### Licensing summary (personal-use pipeline is fine; redistributing charts made with NC models is a grey area) [mixed V/U]

- NC or unclear weights: BS-Roformer-SW (unclear), karaoke RoFormers (unstated), ADTOF (CC BY-NC-SA), MuScriptor (CC BY-NC, gated), MMS aligner (CC BY-NC), S-KEY (non-commercial research), LarsNet (NC), GAME weights (unstated or NC per a mirror).
- Clean licenses: Demucs, beat_this, lv-chordia, ChordMini code+weights (MIT), basic-pitch (Apache), WhisperX (BSD), pyphen (tri-license).

### Main risks

1. **Domain shift:** Polynesian log drums, ukulele, orchestra and choir are all outside the training distributions of drumsep, ADT and guitar models. STRUM rejected 37% of candidate songs on audio quality.
2. **Ensemble vocals:** no open model separates alternating singers, and harmony transcription from a backing stem is low-SDR (about 5 dB). Expect manual HARM correction.
3. **Tempo flexibility and the spoken passage:** beat trackers may hallucinate beats in free time. Detect low-confidence spans and chart them sparsely, with `#` talkies.
4. **Windows build pain:** NATTEN, madmom and SongFormer's Linux pins point to WSL2. Turing has no bf16 or FlashAttention-2.
5. **Unverified weight availability:** STRUM's release assets, GAME's weight license and the BS-Roformer-SW origin need checking at install time.
6. **LLM grid errors:** miscounted slots, malformed rows (Not that Groove), and drift over long contexts. Mitigate with per-measure generation, riff references, a strict validator, and retry.
7. **Official RB rules:** the numbers here come mostly from community sources. Confirm them against the RBN/C3 docs before hard-coding them.

### Sources (primary)
STRUM https://arxiv.org/abs/2605.12135 · https://github.com/opria123/strum · audio2chart https://arxiv.org/abs/2511.03337 · https://github.com/3podi/audio2chart · Tab Hero https://huggingface.co/MattGroho/tab-hero · AutoChart https://aitoolly.com/ai-news/article/2026-10-20-autochart-launches-ai-tool-to-turn-any-song-into-full-band-rhythm-game-charts-for-yarg-and-clone-her · TensorHero https://www.ischool.berkeley.edu/projects/2022/tensorhero-ml · chsplicer https://github.com/bumpmann/chsplicer · Gold & Olivier https://ojs.aaai.org/index.php/AIIDE/article/view/12396 · Onyx https://github.com/mtolly/onyx (doc/onyx.md) · C3 CAT https://rhythmgamingworld.com/forums/topic/c3-automation-tools-2/page/3 · DDC https://github.com/chrisdonahue/ddc · GenéLive https://arxiv.org/abs/2202.12823 · https://github.com/klab/aaai-23.6040 · TaikoNation https://ar5iv.labs.arxiv.org/html/2107.12506 · Mapperatorinator https://github.com/OliBomby/Mapperatorinator · Mug-Diffusion https://github.com/Keytoyze/Mug-Diffusion · Yi et al. https://arxiv.org/abs/2311.13687 · Transfer learning https://arxiv.org/abs/2610.14955 · ITGPT https://arxiv.org/abs/2607.14148 · Time-based Chart Partitioning https://ojs.aaai.org/index.php/AIIDE/article/view/36808 · Beat Sage https://roadtovr.com/beat-saber-project-uses-ai-generate-custom-beat-maps-song/ · audio-separator https://github.com/nomadkaraoke/python-audio-separator · MSST https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/pretrained_models.md · MVSEP news https://mvsep.com/news/64?lang=en · LarsNet https://github.com/polimi-ispl/larsnet · Sucial chorus https://huggingface.co/Sucial/Chorus_Male_Female_BS_Roformer · beat_this https://github.com/CPJKU/beat_this · madmom https://github.com/CPJKU/madmom · allin1 https://github.com/mir-aidj/all-in-one · SongFormer https://github.com/aslp-lab/songformer · ChordMini https://github.com/ptnghia-j/ChordMini · lv-chordia https://pypi.org/project/lv-chordia/ · S-KEY https://github.com/deezer/skey · ADTOF https://github.com/MZehren/ADTOF · ADTOF-pytorch https://github.com/xavriley/ADTOF-pytorch · Riley & Dixon https://arxiv.org/abs/2509.24853 · Separate-and-Detect https://arxiv.org/abs/2608.01093 · MuScriptor https://huggingface.co/MuScriptor/muscriptor-large · https://github.com/muscriptor/muscriptor · YourMT3 https://github.com/mimbres/YourMT3 · basic-pitch https://pypi.org/project/basic-pitch/ · Riley guitar https://xavriley.github.io/HighResolutionGuitarTranscription · aria-amt https://github.com/EleutherAI/aria-amt · FCPE https://pypi.org/project/torchfcpe · GAME https://github.com/openvpi/GAME · ROSVOT https://github.com/RickyL-2000/ROSVOT · ctc-forced-aligner https://github.com/MahmoudAshraf97/ctc-forced-aligner · WhisperX https://github.com/m-bain/whisperX · stable-ts https://github.com/jianfch/stable-ts · SOFA https://github.com/qiuqiao/SOFA · LyricsAlignment-MTL https://github.com/jhuang448/LyricsAlignment-MTL · pyphen https://pypi.org/project/pyphen/ · LRCLIB https://lrclib.net/docs · Not that Groove https://arxiv.org/abs/2505.08203 · LMs are Drummers https://arxiv.org/abs/2301.01162 · MIDI-LLM https://arxiv.org/abs/2511.03942 · ChatMusician https://huggingface.co/m-a-p/ChatMusician · ABC-Eval https://arxiv.org/abs/2509.23350 · Kumar 2026 https://arxiv.org/abs/2601.22764
