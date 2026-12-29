"""Render corpus/profile.json as docs/CORPUS_FINDINGS.md (called by `rb3f corpus-profile`)."""
from __future__ import annotations

from rb3f.model import FIVE_LANES

DIFF_LABEL = {"X": "Expert", "H": "Hard", "M": "Medium", "E": "Easy"}
LEVELS = ("downbeat", "beat", "8th", "16th", "triplet", "32nd")


def f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def pc(x, nd=0):
    return "-" if x is None else f"{100 * x:.{nd}f}%"


def g(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def tri(d, nd=2, keys=("p25", "p50", "p75")):
    if not d:
        return "-"
    return " / ".join(f(d.get(k), nd) for k in keys)


def render_markdown(P: dict) -> str:
    S = P["subsets"]
    H = S["harmonix"]
    A = S["all"]
    NH = S.get("non_harmonix", {})
    L = []
    w = L.append
    w("# Corpus findings: what professionally authored RB3 charts look like")
    w("")
    w(f"Generated {P['generated']} by `rb3f corpus-profile` from `corpus/mid/*.mid` + `corpus/library.json` "
      f"({P['n_songs']} charts: {P['subset_sizes']['harmonix']} Harmonix-authored, "
      f"{P['subset_sizes']['non_harmonix']} other human customs, {P['subset_sizes']['strum']} STRUM auto-charts). "
      "Machine-readable numbers (every metric, every subset, per difficulty) are in `corpus/profile.json`; "
      "`recommendations` in that file holds the parameter block below. Unless stated otherwise numbers are for "
      "the **Harmonix subset** and are percentiles across songs (p25 / p50 / p75). No lyric text is used or shown.")
    w("")
    w("Definitions: **NPS** = gems per second (a chord is one gem) between the first and last Expert gem of the "
      "part; **peak** = densest 4-second window; **run** = consecutive identical gems (same lane set, a rest > 2 "
      "beats breaks it); **kept** = share of Expert gems whose tick also carries a gem on the lower difficulty; "
      "metric positions from the tempo map (downbeat, other beats, 8th off-beats, 16ths, triplets, 32nds).")
    w("")

    # ------------------------------------------------------------------ recommendations
    w("## 1. Parameters for the automatic charter and reducer (quotable)")
    w("")
    rows = []
    for part in ("guitar", "bass", "keys", "drums"):
        for d in "XHME":
            a = g(H, part, d)
            if not a:
                continue
            rows.append([part, DIFF_LABEL[d], tri(a.get("nps")), f(g(a, "nps_peak", "p90")),
                         tri(a.get("chord_ratio")) if part != "drums" else "-",
                         f(g(a, "sustain_ratio", "p50")) if part != "drums" else "-",
                         f"{f(g(a, 'runs_ge2', 'p90'), 0)} / {f(g(a, 'runs_ge2', 'p99'), 0)}",
                         f(g(a, "max_run", "p50"), 0) + " / " + f(g(a, "max_run", "p90"), 0),
                         f(g(a, "min_gap_ms", "p10"), 0) + " / " + f(g(a, "min_gap_ms", "p50"), 0),
                         f(g(a, "density_ratio", "p50")) if d != "X" else "1"])
    w(table(["part", "diff", "NPS p25/p50/p75", "peak NPS p90", "chord ratio p25/p50/p75", "sustain share p50",
             "identical run p90 / p99", "longest run per song p50 / p90", "min gap ms p10 / p50", "gems vs X (p50)"], rows))
    w("")
    gx, bx, dx, kx = (g(H, p, "X") for p in ("guitar", "bass", "drums", "keys"))
    w("Concrete rules derived from these numbers:")
    w("")
    w(f"- **Density targets.** Expert guitar NPS p50 {f(g(gx,'nps','p50'))} (p25-p75 {f(g(gx,'nps','p25'))}-{f(g(gx,'nps','p75'))}), "
      f"bass {f(g(bx,'nps','p50'))}, drums {f(g(dx,'nps','p50'))}, keys {f(g(kx,'nps','p50'))}. Hard keeps about "
      f"{pc(g(H,'guitar','H','density_ratio','p50'))} of the Expert guitar gems, Medium {pc(g(H,'guitar','M','density_ratio','p50'))}, "
      f"Easy {pc(g(H,'guitar','E','density_ratio','p50'))} (bass {pc(g(H,'bass','H','density_ratio','p50'))} / "
      f"{pc(g(H,'bass','M','density_ratio','p50'))} / {pc(g(H,'bass','E','density_ratio','p50'))}; drums "
      f"{pc(g(H,'drums','H','density_ratio','p50'))} / {pc(g(H,'drums','M','density_ratio','p50'))} / {pc(g(H,'drums','E','density_ratio','p50'))}).")
    w(f"- **Monotony threshold.** Among runs of >= 2 identical gems, Expert guitar p90 = {f(g(gx,'runs_ge2','p90'),0)}, "
      f"p99 = {f(g(gx,'runs_ge2','p99'),0)}; bass p90 = {f(g(bx,'runs_ge2','p90'),0)}, p99 = {f(g(bx,'runs_ge2','p99'),0)}. "
      f"Warn above the p90, flag above the p99. Even so, the longest run in a typical Harmonix song is "
      f"{f(g(gx,'max_run','p50'),0)} (guitar) / {f(g(bx,'max_run','p50'),0)} (bass): long repeated notes are allowed "
      "once or twice per song (pedal-tone 8ths), not as the default texture.")
    w(f"- **Lane movement.** On Expert guitar, consecutive single notes repeat the same lane "
      f"{pc(g(gx,'same_lane_repeat'))} of the time (bass {pc(g(bx,'same_lane_repeat'))}, keys {pc(g(kx,'same_lane_repeat'))}). "
      f"Shape entropy p50 = {f(g(gx,'lane_entropy','p50'))} bits (bass {f(g(bx,'lane_entropy','p50'))}).")
    w(f"- **Chords.** Expert guitar chord share p50 {pc(g(gx,'chord_ratio','p50'))}; Hard {pc(g(H,'guitar','H','chord_ratio','p50'))}, "
      f"Medium {pc(g(H,'guitar','M','chord_ratio','p50'))} (Medium keeps chords but moves them to legal 2-note shapes), Easy none. "
      f"Bass is single notes ({pc(g(bx,'chord_ratio','p75'))} chords at p75).")
    w(f"- **Sustains.** Expert guitar sustain share p50 {pc(g(gx,'sustain_ratio','p50'))}, length p50 "
      f"{f(g(gx,'sustain_beats','p50'))} beats (p25 {f(g(gx,'sustain_beats','p25'))}, p75 {f(g(gx,'sustain_beats','p75'))}). "
      f"Lower difficulties keep {pc(g(H,'guitar','H','sustain_kept'))} (H) / {pc(g(H,'guitar','M','sustain_kept'))} (M) / "
      f"{pc(g(H,'guitar','E','sustain_kept'))} (E) of the sustains on gems they keep, at "
      f"{pc(g(H,'guitar','M','sustain_dur_ratio','p50'))} / {pc(g(H,'guitar','E','sustain_dur_ratio','p50'))} of the Expert length (M / E).")
    w(f"- **Forcing markers.** Forced HOPOs are an Expert/Hard tool: Expert guitar p50 {pc(g(gx,'hopo_ratio','p50'),1)} of gems (p90 "
      f"{pc(g(gx,'hopo_ratio','p90'),1)}), Hard p50 {pc(g(H,'guitar','H','hopo_ratio','p50'),1)}, Medium/Easy ~0. Harmonix instead lays "
      f"long force-strum (HOPO-off) spans over most of the chart: they cover {pc(g(gx,'strum_ratio','p50'))} of Expert guitar gems (p50) "
      f"and {pc(g(H,'guitar','M','strum_ratio','p50'))} / {pc(g(H,'guitar','E','strum_ratio','p50'))} on Medium / Easy, so auto-HOPOs "
      "only appear where the charter leaves a gap in the strum span. Our writer emits flags per gem; the chart stage should "
      "set `s` on every Medium/Easy gem and on Expert/Hard gems outside intended HOPO passages.")
    w(f"- **Motifs.** Exact bar repetition is lower than expected: an Expert guitar bar equals the previous bar in "
      f"{pc(g(gx,'bar_repeat_prev','p50'))} of cases, the bar two earlier in {pc(g(gx,'bar_repeat_lag2','p50'))}, four earlier "
      f"in {pc(g(gx,'bar_repeat_lag4','p50'))}, but {pc(g(gx,'bar_repeat_any','p50'))} of bars recur somewhere in the song "
      f"(drums: prev {pc(g(dx,'bar_repeat_prev','p50'))}, anywhere {pc(g(dx,'bar_repeat_any','p50'))}). So: stamp motifs at the "
      "section level (verse 2 = verse 1), but vary bar-to-bar inside a section; 2- and 4-bar riffs are the norm.")
    od = {p: g(H, p, "od_per_40_beats", "p50") for p in ("guitar", "bass", "drums", "keys")}
    w(f"- **Overdrive** phrases per 40 beats of the part's span (p50): guitar {f(od['guitar'])}, bass {f(od['bass'])}, "
      f"drums {f(od['drums'])}, keys {f(od['keys'])}; length p50 {f(g(H,'guitar','od_len_beats','p50'))} beats "
      f"(p25-p75 {f(g(H,'guitar','od_len_beats','p25'))}-{f(g(H,'guitar','od_len_beats','p75'))}). Vocals: "
      f"{f(g(H,'vocals','od_per_phrase','p50'))} OD phrases per vocal phrase (about 1 in {f(1 / g(H,'vocals','od_per_phrase','p50') if g(H,'vocals','od_per_phrase','p50') else None, 1)}).")
    w(f"- **Drum fills** every {f(g(H,'drums','fill_spacing_bars','p50'),0)} bars (p25-p75 "
      f"{f(g(H,'drums','fill_spacing_bars','p25'),0)}-{f(g(H,'drums','fill_spacing_bars','p75'),0)}), length p50 "
      f"{f(g(H,'drums','fill_len_beats','p50'),0)} beats (p10 {f(g(H,'drums','fill_len_beats','p10'),0)}), "
      f"{f(g(H,'drums','fills_per_min','p50'),1)} per minute; {pc(g(H,'drums','fills_end_on_bar','p50'))} end within a 16th of a bar line.")
    w(f"- **Lead-in / ending.** First gem p50 {f(g(H,'structure','first_gem_sec','p50'))} s (p10 "
      f"{f(g(H,'structure','first_gem_sec','p10'))} s), in bar {f(g(H,'structure','first_gem_bar','p50'),0)}; "
      f"`[music_end]` -> `[end]` p50 {f(g(H,'structure','music_end_to_end_sec','p50'))} s = "
      f"{f(g(H,'structure','music_end_to_end_beats','p50'),1)} beats.")
    w("")

    # ------------------------------------------------------------------ five-lane detail
    w("## 2. Five-lane parts (guitar, bass, keys)")
    for part in ("guitar", "bass", "keys"):
        P5 = H.get(part) or {}
        w("")
        w(f"### {part} ({P5.get('songs', 0)} Harmonix songs)")
        w("")
        rows = []
        for d in "XHME":
            a = P5.get(d)
            if not a:
                continue
            rows.append([DIFF_LABEL[d], tri(a.get("nps")), tri(a.get("chord_ratio")), f(g(a, "sustain_ratio", "p50")),
                         tri(a.get("sustain_beats")), pc(a.get("same_lane_repeat")), f(g(a, "lane_entropy", "p50")),
                         f"{pc(g(a, 'hopo_ratio', 'p50'), 1)} / {pc(g(a, 'strum_ratio', 'p50'), 1)}",
                         f"{f(g(a, 'runs_ge2', 'p50'), 0)} / {f(g(a, 'runs_ge2', 'p90'), 0)} / {f(g(a, 'runs_ge2', 'p99'), 0)}",
                         f"{pc(g(a, 'bar_repeat_prev', 'p50'))} / {pc(g(a, 'bar_repeat_lag2', 'p50'))} / {pc(g(a, 'bar_repeat_any', 'p50'))}",
                         f(g(a, "max_lane", "p50"), 0)])
        w(table(["diff", "NPS", "chord share", "sustain share", "sustain beats", "same-lane repeat", "shape entropy",
                 "forced HOPO / strum", "runs>=2 p50/p90/p99", "bar = prev / = 2 earlier / recurs", "highest lane (0=G)"], rows))
        w("")
        rows = []
        for d in "XHME":
            a = P5.get(d)
            if not a:
                continue
            la = {k: v for k, _n, v in a.get("lane_all", [])}
            rows.append([DIFF_LABEL[d]] + [pc(la.get(c)) for c in FIVE_LANES] +
                        [", ".join(f"{k} {pc(v)}" for k, _n, v in a.get("chord_shapes", [])[:6]) or "-"])
        w("Lane usage (share of lane hits) and most common chord shapes (share of chords):")
        w("")
        w(table(["diff", "G", "R", "Y", "B", "O", "top chord shapes"], rows))
        a = P5.get("X")
        if a:
            w("")
            w("Expert single-note lane transitions P(next | previous):")
            w("")
            m = a["transitions"]["row_prob"]
            w(table(["from \\ to"] + list(FIVE_LANES), [[FIVE_LANES[i]] + [pc(v) for v in m[i]] for i in range(5)]))
            w("")
            steps = {int(k): v for k, _n, v in a.get("single_step_hist", [])}
            w("Expert step sizes between consecutive single notes: " +
              ", ".join(f"{k:+d}: {pc(steps.get(k, 0))}" for k in range(-4, 5)))
            w("")
            w("Expert inter-onset intervals (share): " + ", ".join(f"{k} {pc(v)}" for k, _n, v in a.get("ioi_bins", [])))
            w("")
            secs = a.get("nps_by_section", {})
            if secs:
                w("Expert NPS by practice-section type (sections where the part plays): " +
                  "; ".join(f"{k} {tri(v)}" for k, v in secs.items()))
    w("")

    # ------------------------------------------------------------------ reductions
    w("## 3. Reductions (what Hard / Medium / Easy keep of Expert)")
    w("")
    for part in ("guitar", "bass", "keys", "drums"):
        rows = []
        for d in "HME":
            a = g(H, part, d)
            if not a:
                continue
            kb = a.get("kept_by_level", {})
            rows.append([part, DIFF_LABEL[d]] + [pc(g(kb, lv, "ratio")) for lv in LEVELS] + [f(g(a, "density_ratio", "p50"))])
        w(table(["part", "diff"] + list(LEVELS) + ["gems vs X"], rows))
        w("")
    w("Read: Hard keeps nearly every downbeat/beat gem, about three quarters of 8th off-beats and a third of 16ths; "
      "Medium keeps downbeats and most beats and only a quarter of 8ths; Easy keeps downbeats and about a third/half of "
      "other beats. Drums keep almost all 8ths on Hard and ~60% on Medium (the hat pattern), but drop 16ths early.")
    w("")
    for part in ("guitar", "bass", "keys"):
        w(f"**{part}: lane remapping of single notes (Expert lane -> lower-difficulty lane, row share)**")
        w("")
        rows = []
        for d in "HME":
            lm = g(H, part, d, "lane_map", "row_prob")
            if not lm:
                continue
            for i in range(5):
                rows.append([DIFF_LABEL[d], FIVE_LANES[i]] + [pc(v) for v in lm[i]])
        w(table(["diff", "X lane"] + list(FIVE_LANES), rows))
        w("")
        rows = []
        for d in "HME":
            a = g(H, part, d)
            if not a or not a.get("chord_outcome"):
                continue
            oc = ", ".join(f"{k} {pc(v)}" for k, _n, v in a["chord_outcome"])
            top = "; ".join(f"{xs}: " + ", ".join(f"{k} {pc(v)}" for k, _n, v in c[:3])
                            for xs, c in list(a.get("chord_map_by_x", {}).items())[:6])
            rows.append([DIFF_LABEL[d], oc, top, pc(a.get("sustain_kept")), f(g(a, "sustain_dur_ratio", "p50"))])
        w(table(["diff", "Expert chords become", "most common X shape -> result", "sustains kept", "sustain length ratio p50"], rows))
        w("")

    # ------------------------------------------------------------------ drums
    D = H.get("drums", {})
    w("## 4. Drums")
    w("")
    rows = []
    for d in "XHME":
        a = D.get(d)
        if not a:
            continue
        la = {k: v for k, _n, v in a.get("lanes", [])}
        rows.append([DIFF_LABEL[d], tri(a.get("nps")), tri(a.get("kick_ps")), pc(g(a, "kick_share", "p50")),
                     pc(g(a, "tom_share", "p50")), f"{a.get('tom_songs')}/{a.get('songs')}"] +
                    [pc(la.get(c)) for c in "KRYyBbGg"])
    w(table(["diff", "gems/s", "kicks/s", "gems with kick", "tom share of Y/B/G", "songs with toms",
             "K", "R", "Y", "y", "B", "b", "G", "g"], rows))
    w("")
    rows = []
    for d in "XHME":
        a = D.get(d)
        if not a:
            continue
        rows.append([DIFF_LABEL[d], ", ".join(f"{k} {pc(v)}" for k, _n, v in a.get("combos", [])[:10]),
                     ", ".join(f"{k} {pc(v)}" for k, _n, v in a.get("limbs", []))])
    w("Simultaneous-hit patterns (share of gems) and number of limbs per gem:")
    w("")
    w(table(["diff", "top gem patterns", "limbs"], rows))
    w("")
    rows = []
    for d in "HME":
        a = D.get(d)
        if not a:
            continue
        lk = a.get("lane_kept", {})
        rows.append([DIFF_LABEL[d]] + [pc(g(lk, c, "ratio")) for c in "KRYyBbGg"] + [pc(g(a, "kick_with_pad", "p50"))])
    w("Share of Expert hits (per lane) that survive on the lower difficulty, and share of gems pairing kick with a pad:")
    w("")
    w(table(["diff", "K", "R", "Y", "y", "B", "b", "G", "g", "kick+pad gems"], rows))
    w("")
    w(f"Fills: {f(g(D,'fills_per_min','p50'),1)} per minute (p25-p75 {f(g(D,'fills_per_min','p25'),1)}-{f(g(D,'fills_per_min','p75'),1)}), "
      f"length p50 {f(g(D,'fill_len_beats','p50'),1)} beats (p10 {f(g(D,'fill_len_beats','p10'),1)}, p90 {f(g(D,'fill_len_beats','p90'),1)}), "
      f"spacing p50 {f(g(D,'fill_spacing_bars','p50'),0)} bars; fill end offset from the nearest bar line p5/p50/p95 = "
      f"{tri(g(D,'fill_end_offset_beats'), 2, ('p5','p50','p95'))} beats. Songs where an overdrive phrase overlaps a fill: "
      f"{g(D,'od_fill_conflict_songs')}. Mix: {', '.join(f'{k} {pc(v)}' for k, _n, v in D.get('mix', []))}; "
      f"disco-flip/mix changes mid-song in {g(D,'mix_change_songs')} songs; 2x kick (note 95) in {g(D,'kick2x_songs')}; "
      f"roll lanes in {g(D,'roll_songs')}.")
    w("")
    gt = g(D, "X", "grooves_top") or []
    w(f"Most common one-bar Expert grooves (4/4 bars outside fills, {g(D,'X','groove_bars')} bars; tab format of "
      "DESIGN §4; share of bars, number of songs):")
    w("")
    w("```")
    for k, n, sh, songs in gt[:20]:
        w(f"{k:<52} {100 * sh:4.1f}%  {songs:3d} songs")
    w("```")
    w("")
    w(f"Drum NPS by section type (Expert): " + "; ".join(f"{k} {tri(v)}" for k, v in (g(D, 'X', 'nps_by_section') or {}).items()))
    w("")

    # ------------------------------------------------------------------ OD / solos
    w("## 5. Overdrive, solos, unisons")
    w("")
    rows = []
    for part in ("guitar", "bass", "drums", "keys"):
        a = H.get(part, {})
        rows.append([part, tri(a.get("od_per_40_beats")), tri(a.get("od_per_min")), tri(a.get("od_len_beats")),
                     f"{a.get('od_in_last8_songs', '-')}", f"{a.get('solo_songs', 0)}/{a.get('songs', 0)}",
                     tri(a.get("solo_len_beats"), 0)])
    w(table(["part", "OD per 40 beats", "OD per minute", "OD length (beats)", "songs with OD in last 8 bars",
             "songs with solos", "solo length (beats)"], rows))
    w("")
    w(f"Share of guitar OD phrases that are full guitar+bass+drums unisons (p50 per song): {pc(g(H,'unison_share','p50'))}.")
    w("")

    # ------------------------------------------------------------------ vocals
    V = H.get("vocals", {})
    w("## 6. Vocals and harmonies")
    w("")
    w(table(["metric", "p10", "p50", "p90"], [
        [k, f(g(V, k, "p10")), f(g(V, k, "p50")), f(g(V, k, "p90"))] for k in
        ("phrase_beats", "phrase_sec", "notes_per_phrase", "phrase_gap_sec", "note_beats", "nps", "pitch_range",
         "pitch_min", "pitch_max", "talky_share", "slide_share", "od_per_phrase", "n_phrases")]))
    w("")
    w(f"Harmonies: HARM2 in {V.get('harm2_songs')} of {V.get('songs')} songs, covering p50 {pc(g(V,'harm2_coverage','p50'))} "
      f"(p10 {pc(g(V,'harm2_coverage','p10'))}, p90 {pc(g(V,'harm2_coverage','p90'))}) of lead notes; median HARM2 offset from the "
      f"lead's median pitch {f(g(V,'harm2_median_offset','p50'),1)} semitones. HARM3 in {V.get('harm3_songs')} songs, coverage p50 "
      f"{pc(g(V,'harm3_coverage','p50'))}. Gaps between phrases longer than 600 ms (OD deploy window): {pc(V.get('phrase_gap_over_600ms'))}. "
      f"Vocal percussion in {V.get('percussion_songs')} songs.")
    w("")

    # ------------------------------------------------------------------ structure
    T = H.get("structure", {})
    w("## 7. Structure, tempo map, practice sections")
    w("")
    w(table(["metric", "p10", "p50", "p90"], [
        [k, f(g(T, k, "p10")), f(g(T, k, "p50")), f(g(T, k, "p90"))] for k in
        ("first_gem_sec", "first_gem_bar", "music_start_sec", "music_start_to_first_gem_sec", "last_gem_to_music_end_sec",
         "music_end_to_end_sec", "music_end_to_end_beats", "n_tempo", "tempo_per_min", "tempo_delta_median",
         "bpm_median", "n_sections", "song_minutes")]))
    w("")
    w(f"First gem exactly on a bar line in {pc(T.get('first_gem_on_bar_line'))} of songs. Constant-tempo songs: "
      f"{T.get('constant_tempo_songs')} of {T.get('songs')}; Harmonix maps follow the band (p50 {f(g(T,'n_tempo','p50'),0)} tempo events, "
      f"{f(g(T,'tempo_per_min','p50'),1)} per minute). Time-signature changes in {T.get('ts_change_songs')} songs; meters used: "
      + ", ".join(f"{k} {pc(v)}" for k, _n, v in T.get("ts_used", [])) + ".")
    w("")
    w("Practice-section base names (suffixes like `_1a` removed), share of all sections: " +
      ", ".join(f"`{k}` {pc(v, 1)}" for k, _n, v in T.get("section_bases_top", [])[:20]))
    w("")
    w("Section length in bars by type (p25 / p50 / p75): " + "; ".join(f"{k} {tri(v, 1)}" for k, v in T.get("section_len_bars", {}).items()))
    w("")
    w("Share of songs containing each section type: " + ", ".join(f"{k} {pc(v)}" for k, v in T.get("section_coverage", {}).items()))
    w("")

    # ------------------------------------------------------------------ ranks
    w("## 8. Difficulty ranks (songs.dta) vs chart complexity")
    w("")
    w("Rank values in this library are not continuous: every chart uses one of seven values per instrument, i.e. the "
      "lower bound of a difficulty tier (1 = no dots/Warmup ... 7 = devils/Impossible). Inferred cutoffs:")
    w("")
    tiers = P.get("tiers", {})
    w(table(["instrument", "tier lower bounds (rank)", "values seen (count)"],
            [[k, ", ".join(str(v) for v in t["values"]), ", ".join(f"{a}:{b}" for a, b in t["counts"].items())]
             for k, t in tiers.items()]))
    w("")
    rh = P.get("ranks", {}).get("harmonix") or {}
    ones = ", ".join(f"{k} {v.get('rank1_parts')} (NPS p50 {f(v.get('rank1_nps_p50'))})" for k, v in rh.items() if v.get("rank1_parts"))
    w("Cutoffs are read from the Harmonix entries (one value per tier); other customs add a few off-scale values "
      "(e.g. guitar 179/504, drums 73/154/252); how the game bins those is not verified. "
      f"Rank 1 is used as a placeholder for parts that exist but were not rated (Harmonix subset: {ones}), so it is "
      "excluded from the fits. Fits use Expert features; `tier` is 1..7.")
    w("")
    rows = []
    for inst, r in (P.get("ranks", {}).get("harmonix") or {}).items():
        t1 = r["tier_from_nps"]
        tm = r["tier_multi"]
        multi = " ".join(f"{'+' if v >= 0 else '-'} {abs(v):.3g}*{k}" for k, v in tm.items() if k not in ("intercept", "r2", "mae"))
        nbt = ", ".join(f"T{t}: {f(v.get('p50'))}" for t, v in r["nps_by_tier"].items() if v)
        rows.append([inst, r["n"], f"tier = {t1['a']} + {t1['b']}*NPS (R2 {t1['r2']}, MAE {t1['mae']})",
                     f"tier = {tm['intercept']} {multi} (R2 {tm['r2']}, MAE {tm['mae']})", nbt,
                     ", ".join(f"{k} {v}" for k, v in r["corr_with_tier"].items())])
    w(table(["part", "n", "one-variable fit", "multi-variable fit", "Expert NPS p50 by tier", "correlation with tier"], rows))
    w("")
    w("Use: compute the tier from the multi-variable formula, round, clamp to 1-7, and write the tier's lower-bound rank "
      "from the cutoff table. The fits are weak for guitar and vocals (rank also reflects technique: HOPO runs, "
      "chord changes, range), so treat the predicted tier as +/-1.")
    w("")

    # ------------------------------------------------------------------ subsets
    w("## 9. Harmonix vs other human customs vs all")
    w("")
    rows = []
    for label, path in [("guitar X NPS p50", ("guitar", "X", "nps", "p50")), ("guitar X chord share p50", ("guitar", "X", "chord_ratio", "p50")),
                        ("guitar X same-lane repeat", ("guitar", "X", "same_lane_repeat")),
                        ("guitar X runs>=2 p90", ("guitar", "X", "runs_ge2", "p90")),
                        ("guitar E gems vs X p50", ("guitar", "E", "density_ratio", "p50")),
                        ("bass X NPS p50", ("bass", "X", "nps", "p50")), ("drums X NPS p50", ("drums", "X", "nps", "p50")),
                        ("drums X kicks/s p50", ("drums", "X", "kick_ps", "p50")), ("drums X tom share p50", ("drums", "X", "tom_share", "p50")),
                        ("keys X NPS p50", ("keys", "X", "nps", "p50")),
                        ("vocal phrase beats p50", ("vocals", "phrase_beats", "p50")), ("first gem sec p50", ("structure", "first_gem_sec", "p50")),
                        ("tempo events p50", ("structure", "n_tempo", "p50"))]:
        rows.append([label, f(g(H, *path)), f(g(NH, *path)), f(g(A, *path))])
    w(table(["metric", "Harmonix", "other customs", "all"], rows))
    w("")

    # ------------------------------------------------------------------ exemplars
    w("## 10. Style exemplars for ensemble musical-theatre / Polynesian pop")
    w("")
    w("Three human-charted customs of film-musical numbers. The author field is empty, but the shared `dp` shortname "
      "prefix and identical section template suggest one charter. They had to map orchestral / choral arrangements "
      "onto a rock band; the numbers below show how.")
    for title, c in P.get("exemplars", {}).items():
        w("")
        w(f"### {title} ({c.get('artist')})")
        w("")
        w(f"Parts present: {', '.join(c['parts_present'])}; ranks {', '.join(f'{k} {v}' for k, v in c['rank'].items() if v)}; "
          f"vocal parts {c['vocal_parts']}; BPM ~{c['bpm_median']} ({c['n_tempo']} tempo events), meter {', '.join(c['ts'])}, "
          f"{c['minutes']} min of charted music, first gem at {c['first_gem_sec']} s.")
        w("")
        w(f"Sections: {' / '.join(c['sections'])}")
        w("")
        rows = []
        for part in ("guitar", "bass", "drums", "keys"):
            pp = c.get(part)
            if not pp:
                rows.append([part, "absent (no gems)", "", "", "", "", "", ""])
                continue
            for d in "XE":
                e = pp.get(d)
                if not e:
                    continue
                lanes = e.get("lanes", {})
                if part == "drums":
                    lane_s = " ".join(f"{k}{v}" for k, v in lanes.items())
                    extra = f"toms {pc(e.get('tom_share'))}, kicks/s {f(e.get('kick_ps'))}"
                else:
                    lane_s = " ".join(f"{k}{round(100 * v)}" for k, v in lanes.items())
                    extra = f"chords {pc(e.get('chord'))}, sustains {pc(e.get('sustain'))}, top {', '.join(e.get('top_chords', [])[:3])}"
                rows.append([part, DIFF_LABEL[d], f(e["nps"]), f(e["peak"]), lane_s, extra, e.get("max_run"),
                             f"{pc(e.get('bar_rep_prev'))} / {pc(e.get('bar_rep_any'))}"])
            rows.append([part, "OD/solo/fills", f"{pp.get('overdrive')} OD", f"{pp.get('solos')} solos",
                         f"fills {pp.get('fills', '-')}", "", "", ""])
        w(table(["part", "diff", "NPS", "peak", "lane use (%)", "texture", "longest run", "bar = prev / recurs"], rows))
        gr = g(c, "drums", "X", "top_grooves") or []
        if gr:
            w("")
            w("Most used drum bars: " + "; ".join(f"`{k}` x{n}" for k, n in gr))
        v = c.get("vocals")
        if v:
            w("")
            w(f"Vocals: {v['notes']} notes in {v['phrases']} phrases (p50 {v['phrase_beats_p50']} beats), {v['nps']} notes/s, "
              f"range {v['pitch_range']} semitones, talky {pc(v['talky_share'])}; HARM2 {v['harm2_notes']} notes "
              f"(covers {pc(v['harm2_coverage'])} of lead notes), HARM3 {v['harm3_notes']} notes ({pc(v['harm3_coverage'])}); "
              f"vocal OD phrases {v['od']}.")
    w("")
    w(exemplar_summary(P))
    w("")

    # ------------------------------------------------------------------ STRUM
    w("## 11. The previous automatic system (rbchart STRUM auto-chart) vs Harmonix")
    w("")
    miss = P.get("strum_missing") or []
    w(f"Two of the three STRUM charts could be decrypted and are analysed ({', '.join(P.get('strum_songs', {}))}); "
      f"{', '.join(miss) or 'none'} has no readable MIDI (its `.mid.edat` failed to decode). Harmonix p50 [p10-p90] in brackets.")
    w("")
    w(strum_table(P))
    w("")
    w(strum_summary(P))
    w("")
    w("## 12. Caveats")
    w("")
    w("- Percentiles are across songs; gem-level distributions (IOIs, run lengths, sustain lengths) pool all gems of the subset.")
    w("- \"kept\" matches exact ticks; a lower difficulty that moves a gem by a few ticks counts as dropped+added "
      "(the `not_in_x` share in profile.json is the added part, typically small).")
    w("- Ranks: the library's rank numbers are tier lower bounds, so only the tier (1-7) carries information.")
    w("- Exemplar and STRUM sections describe single songs; treat them as style references, not targets.")
    return "\n".join(L) + "\n"


def exemplar_summary(P) -> str:
    ex = P.get("exemplars", {})
    if not ex:
        return ""
    yw, aw, lg = ex.get("You're Welcome"), ex.get("A Whole New World"), ex.get("Let it Go")
    lines = ["**What the three exemplars have in common (charting a non-rock arrangement):**", ""]
    secs = {tuple(c["sections"]) for c in ex.values()}
    if len(secs) == 1:
        lines.append(f"- All three use the identical 13-section list ({' / '.join(next(iter(secs)))}) regardless of "
                     "the song's form: a template, not an analysis. Our charter should name sections from "
                     "`sections.json` (verse/chorus/bridge/...) rather than copy this.")
    if yw:
        lines.append(f"- You're Welcome (closest to the target): bass carries the song ({f(g(yw,'bass','X','nps'))} NPS, "
                     f"{pc(g(yw,'bass','X','sustain'))} sustains, forced HOPO {pc(g(yw,'bass','X','hopo'))}), guitar is sparse "
                     f"({f(g(yw,'guitar','X','nps'))} NPS, {pc(g(yw,'guitar','X','sustain'))} sustains, almost no chords), drums are "
                     f"tom-heavy hand percussion ({pc(g(yw,'drums','X','tom_share'))} of pad hits on toms, kick {f(g(yw,'drums','X','kick_ps'))}/s) "
                     f"in a recurring log-drum pattern, keys play block chords ({pc(g(yw,'keys','X','chord'))} chords, mostly 3-note). "
                     f"Easy drums drop the kick entirely (hands only). Vocals use 3 parts but harmonies only cover "
                     f"{pc(g(yw,'vocals','harm2_coverage'))} of lead notes (gang/choir answers), and {pc(g(yw,'vocals','talky_share'))} "
                     "of lead notes are talky (rap verse).")
    if aw:
        lines.append(f"- A Whole New World: no guitar part at all; bass plays held roots ({pc(g(aw,'bass','X','sustain'))} sustains, "
                     f"{f(g(aw,'bass','X','nps'))} NPS); drums are only {g(aw,'drums','X','n')} cymbal swells (rank 1); keys carry "
                     f"the arrangement ({f(g(aw,'keys','X','nps'))} NPS, {pc(g(aw,'keys','X','chord'))} chords). Duet = HARM2 covering "
                     f"{pc(g(aw,'vocals','harm2_coverage'))} of lead notes.")
    if lg:
        lines.append(f"- Let it Go: piano-led ballad-to-anthem: keys densest ({f(g(lg,'keys','X','nps'))} NPS, peak "
                     f"{f(g(lg,'keys','X','peak'))}), guitar plays 3-note chord pads ({pc(g(lg,'guitar','X','chord'))} chords), drums "
                     f"{f(g(lg,'drums','X','nps'))} NPS with {pc(g(lg,'drums','X','tom_share'))} toms; solo vocal, long phrases "
                     f"(p50 {g(lg,'vocals','phrase_beats_p50')} beats).")
    lines.append("- Common pattern: when an instrument is absent from the arrangement the charter either leaves it out "
                 "(guitar in AWNW) or gives it a sparse sustained role; the instrument that carries the orchestra "
                 "(keys/bass) gets Harmonix-like density. Drums follow the actual percussion (toms for hand drums, "
                 "swells for orchestral cymbals) instead of inventing a rock beat.")
    return "\n".join(lines)


STRUM_ROWS = [
    ("guitar X NPS", ("guitar", "X", "nps"), ("guitar", "X", "nps")),
    ("guitar X chord share", ("guitar", "X", "chord"), ("guitar", "X", "chord_ratio")),
    ("guitar X same-lane repeat", ("guitar", "X", "same_lane"), None),
    ("guitar X longest identical run", ("guitar", "X", "max_run"), ("guitar", "X", "max_run")),
    ("guitar X runs>=2 p90", ("guitar", "X", "runs_ge2_p90"), None),
    ("guitar X shape entropy (bits)", ("guitar", "X", "entropy"), ("guitar", "X", "lane_entropy")),
    ("guitar X bars recurring", ("guitar", "X", "bar_rep_any"), ("guitar", "X", "bar_repeat_any")),
    ("guitar X forced HOPO share", ("guitar", "X", "hopo"), ("guitar", "X", "hopo_ratio")),
    ("guitar H gems vs X", ("guitar", "H", "density_vs_x"), ("guitar", "H", "density_ratio")),
    ("guitar M gems vs X", ("guitar", "M", "density_vs_x"), ("guitar", "M", "density_ratio")),
    ("guitar E gems vs X", ("guitar", "E", "density_vs_x"), ("guitar", "E", "density_ratio")),
    ("guitar E NPS", ("guitar", "E", "nps"), ("guitar", "E", "nps")),
    ("guitar overdrive phrases", ("guitar", "overdrive"), None),
    ("bass X NPS", ("bass", "X", "nps"), ("bass", "X", "nps")),
    ("bass X same-lane repeat", ("bass", "X", "same_lane"), None),
    ("bass X longest identical run", ("bass", "X", "max_run"), ("bass", "X", "max_run")),
    ("bass X min gap ms", ("bass", "X", "min_gap_ms"), ("bass", "X", "min_gap_ms")),
    ("bass E gems vs X", ("bass", "E", "density_vs_x"), ("bass", "E", "density_ratio")),
    ("drums X NPS", ("drums", "X", "nps"), ("drums", "X", "nps")),
    ("drums X min gap ms", ("drums", "X", "min_gap_ms"), ("drums", "X", "min_gap_ms")),
    ("drums X bar = previous bar", ("drums", "X", "bar_rep_prev"), ("drums", "X", "bar_repeat_prev")),
    ("drums X bars recurring", ("drums", "X", "bar_rep_any"), ("drums", "X", "bar_repeat_any")),
    ("drums H gems vs X", ("drums", "H", "density_vs_x"), ("drums", "H", "density_ratio")),
    ("drums E kicks/s", ("drums", "E", "kick_ps"), ("drums", "E", "kick_ps")),
    ("drum fills", ("drums", "fills"), None),
    ("vocal talky share", ("vocals", "talky_share"), ("vocals", "talky_share")),
    ("vocal phrase beats p50", ("vocals", "phrase_beats_p50"), ("vocals", "phrase_beats")),
]
SAME_LANE_REF = {"guitar": "same_lane_repeat", "bass": "same_lane_repeat"}


def strum_table(P) -> str:
    H = P["subsets"]["harmonix"]
    songs = P.get("strum_songs", {})
    head = ["metric"] + list(songs) + ["Harmonix p50 [p10-p90]"]
    rows = []
    for label, sp, hp in STRUM_ROWS:
        vals = []
        for c in songs.values():
            v = g(c, *sp)
            if sp[-1] == "density_vs_x" and sp[1] == "X":
                v = 1
            vals.append(f(v) if not isinstance(v, int) else str(v))
        if hp is None:
            if sp[-1] == "same_lane":
                ref = f(g(H, sp[0], "X", "same_lane_repeat"))
            elif "runs>=2" in label:
                ref = f(g(H, sp[0], "X", "runs_ge2", "p90"), 0)
            elif label == "guitar overdrive phrases" or label == "drum fills":
                ref = "~1 per 40 beats" if "overdrive" in label else f"every {f(g(H,'drums','fill_spacing_bars','p50'),0)} bars"
            else:
                ref = "-"
        else:
            d = g(H, *hp)
            ref = f"{f(d.get('p50'))} [{f(d.get('p10'))}-{f(d.get('p90'))}]" if isinstance(d, dict) else f(d)
        rows.append([label] + vals + [ref])
    return table(head, rows)


def strum_summary(P) -> str:
    H = P["subsets"]["harmonix"]
    songs = P.get("strum_songs", {})
    mess, nok = songs.get("Mess"), songs.get("NOKIA")
    out = ["**Where the STRUM charts differ from professional ones (what the new charter must fix):**", ""]
    if mess:
        out.append(f"- **Lane stasis.** Mess Expert guitar repeats the previous lane {pc(g(mess,'guitar','X','same_lane'))} of the time "
                   f"(Harmonix {pc(g(H,'guitar','X','same_lane_repeat'))}); its longest identical run is {g(mess,'guitar','X','max_run')} gems "
                   f"(Harmonix p90 of per-song longest runs {f(g(H,'guitar','X','max_run','p90'),0)}); bass {pc(g(mess,'bass','X','same_lane'))} "
                   f"same-lane vs {pc(g(H,'bass','X','same_lane_repeat'))}. This is the 'mechanical' feel.")
        out.append(f"- **Skewed lanes.** Mess guitar puts {pc(g(mess,'guitar','X','lanes','B'))} of hits on Blue and "
                   f"{pc(g(mess,'guitar','X','lanes','O'))} on Orange (Harmonix Expert guitar: "
                   + ", ".join(f"{k} {pc(v)}" for k, _n, v in g(H, 'guitar', 'X', 'lane_all') or []) + "); "
                   f"NOKIA guitar uses only Blue/Orange. Absolute pitch was mapped to lanes instead of relative contour.")
        out.append(f"- **No motif reuse.** Only {pc(g(mess,'guitar','X','bar_rep_any'))} of Mess guitar bars recur anywhere "
                   f"(bass {pc(g(mess,'bass','X','bar_rep_any'))}, drums {pc(g(mess,'drums','X','bar_rep_any'))}) vs Harmonix p50 "
                   f"{pc(g(H,'guitar','X','bar_repeat_any','p50'))} / {pc(g(H,'bass','X','bar_repeat_any','p50'))} / "
                   f"{pc(g(H,'drums','X','bar_repeat_any','p50'))}: every repeat of a riff was transcribed slightly differently.")
        out.append(f"- **Broken reductions.** Mess Easy guitar has {g(mess,'guitar','E','n')} gems ({f(g(mess,'guitar','E','nps'))} NPS; "
                   f"Harmonix Easy p50 {f(g(H,'guitar','E','nps','p50'))}), Hard drums are {pc(g(mess,'drums','H','density_vs_x'))} of Expert "
                   f"(Harmonix {pc(g(H,'drums','H','density_ratio','p50'))}) and Easy drums keep {f(g(mess,'drums','E','kick_ps'))} kicks/s "
                   f"(Harmonix Easy {f(g(H,'drums','E','kick_ps','p50'))}). The reducer must follow the metric-position keep rates in section 3.")
        out.append(f"- **Drums without grooves.** Mess drums: bar = previous bar {pc(g(mess,'drums','X','bar_rep_prev'))} "
                   f"(Harmonix {pc(g(H,'drums','X','bar_repeat_prev','p50'))}), Expert NPS {f(g(mess,'drums','X','nps'))} vs "
                   f"{f(g(H,'drums','X','nps','p50'))}; the top 'grooves' are sparse kick/ride hits, not a hat/snare backbeat.")
        odl = sorted({g(c, p, "od_len_beats_p50") for c in songs.values() for p in ("guitar", "bass", "drums") if g(c, p, "od_len_beats_p50")})
        out.append(f"- **Overdrive by formula.** Mess guitar has {g(mess,'guitar','overdrive')} OD phrases; every STRUM OD phrase "
                   f"is {' / '.join(f(x, 0) for x in odl)} beats long (Harmonix p50 {f(g(H,'guitar','od_len_beats','p50'))} beats, "
                   "one bar, placed on a musical phrase).")
    if nok:
        out.append(f"- **Detector noise passes through.** NOKIA drums have a {f(g(nok,'drums','X','min_gap_ms'),0)} ms minimum gap "
                   f"(Harmonix p10 {f(g(H,'drums','X','min_gap_ms','p10'),0)} ms) and {f(g(nok,'drums','X','nps'))} NPS (Harmonix p90 "
                   f"{f(g(H,'drums','X','nps','p90'))}); NOKIA guitar has only {g(nok,'guitar','X','n')} Expert gems "
                   f"({f(g(nok,'guitar','X','nps'))} NPS) because the stem routing found little guitar; "
                   f"{pc(g(nok,'vocals','talky_share'))} of its vocal notes are talky (Harmonix p90 {pc(g(H,'vocals','talky_share','p90'))}).")
    nt = ", ".join(f"{t} {c['n_tempo']}" for t, c in songs.items())
    secs = ", ".join(f"{t}: {sum(1 for s in c['sections'] if s.startswith('verse'))} of {len(c['sections'])} sections named verse*"
                     for t, c in songs.items())
    out.append(f"- **Practice sections** are mostly numbered verses ({secs}) instead of musical labels, and the tempo "
               f"map is (near-)constant (tempo events: {nt}; Harmonix p50 {f(g(H,'structure','n_tempo','p50'),0)}).")
    return "\n".join(out)
