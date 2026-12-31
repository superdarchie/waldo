"""Subcommands of the vocals area: `vocals <slug>` and `vocals-eval <slug>`."""
from __future__ import annotations

import time


def cmd_vocals(a):
    from rb3f.vocals.pipeline import analyse

    t0 = time.time()
    analyse(a.slug, reuse_asr=not a.fresh_asr, language=a.language, harmonies=not a.no_harmony,
            asr_model=a.asr_model, ensemble={"on": True, "off": False, "auto": None}[a.voices],
            update_song=not a.analysis_only, pitch_fill=not a.no_pitch_fill,
            language_search=not a.no_language_search, out_path=a.out,
            duet={"on": True, "off": False, "auto": None}[a.duet], lyrics_check=a.lyrics_check, redecode=a.redecode,
            asr2=not a.no_asr2, ignore_lyrics=a.ignore_lyrics, pitch_tracker=a.pitch_tracker,
            octaves=a.octaves, talkies=a.talkies, note_model=a.note_model, harmony_routing=a.harmony_routing)
    if a.out:
        print(f"vocals done in {time.time() - t0:.1f} s (written to {a.out} only)")
        return
    from rb3f import config
    from rb3f.timing import TempoMap

    bgp = config.song_dir(a.slug) / "analysis" / "beatgrid.json"
    if a.chart and not a.analysis_only:
        from rb3f.vocals.tochart import write_into_chart

        write_into_chart(a.slug)
    elif bgp.exists():
        # dry conversion: reports chart-level counts and writes the vocal_parts / vocal_gender
        # suggestions to song.json (chart.json is left to `rb3f chart`)
        from rb3f.vocals.tochart import vocals_to_chart

        parts = vocals_to_chart(a.slug, TempoMap.from_beatgrid(config.load_json(bgp)), update_song=not a.analysis_only)
        v = parts["vocals"]
        print(f"[vocals] chart preview: {len(v['notes'])} lead notes in {len(v['phrases'])} phrases "
              f"({sum(1 for n in v['notes'] if n[2] is None)} talky, {sum(1 for n in v['notes'] if n[4] == '+')} '+'), "
              f"harm2 {len(parts['harm2']['notes']) if parts['harm2'] else 0}, "
              f"harm3 {len(parts['harm3']['notes']) if parts['harm3'] else 0}")
    print(f"vocals done in {time.time() - t0:.1f} s")


def cmd_lyrics(a):
    """`rb3f lyrics new|status <slug>`: the owner's exact words (never printed here)."""
    from rb3f import config
    from rb3f.vocals import lyrics as L

    sd = config.song_dir(a.slug)
    if not sd.exists():
        raise SystemExit(f"no song folder {sd}")
    f = sd / "lyrics.txt"
    if a.action == "new":
        if f.exists():
            print(f"[lyrics] {f} already exists - not touched")
        else:
            f.write_text(L.LYRICS_TEMPLATE.format(slug=a.slug), encoding="utf-8")
            print(f"[lyrics] created {f} (template only): paste the sung lines below the comment header")
    if f.exists():
        song = config.load_json(sd / "song.json", default={}) if (sd / "song.json").exists() else {}
        rep: dict = {}
        lines = L.read_lyrics_txt(f, song.get("artist"), song.get("title"), rep)
        tags = {}
        for ln in lines:
            tags[ln.get("singer") or "-"] = tags.get(ln.get("singer") or "-", 0) + 1
        print(f"[lyrics] {f}: {len(lines)} sung lines, {sum(len(ln['words']) for ln in lines)} words, "
              f"{sum(1 for ln in lines if ln['spoken'])} spoken lines, singer tags {tags}, "
              f"{sum(ln.get('dropped_tokens', 0) for ln in lines)} words without a Latin form; skipped "
              f"{rep['section_labels']} section labels, {rep['name_lines']} artist/title lines"
              + (f"; WARNING {rep['repeat_marks']} repeat marks (x2 ...) - write the repeats out in full"
                 if rep["repeat_marks"] else ""))
    else:
        print(f"[lyrics] no lyrics.txt for {a.slug} (words come from speech recognition); "
              f"`rb3f lyrics new {a.slug}` creates a template")


def cmd_check(a):
    from rb3f import config
    from rb3f.vocals.check import review_solo, run

    if a.solo_gaps:
        if a.candidate or a.out:
            print("--solo-gaps reads the saved chart and prints times only. Omit --candidate and --out.")
            return 1
        try:
            folder = config.song_dir(a.slug)
            if not (folder / "chart/chart.json").is_file():
                from rb3f.vocals.ab import resolve
                folder = resolve(a.slug)
            review_solo(folder)
            return 0
        except (OSError, RuntimeError, ValueError, ImportError, KeyError) as exc:
            print(f"Solo check stopped. {exc}")
            return 1
    run(config.song_dir(a.slug), a.out, png=not a.no_png, candidate=a.candidate)


def cmd_eval(a):
    from rb3f.vocals.evaluate import evaluate_song

    evaluate_song(a.slug, a.reference, align_test=a.align_test, out=a.out, candidate=a.candidate)


def cmd_compare(a):
    from rb3f.vocals.compare import compare_song

    if a.reference and len(a.slugs) != 1:
        raise SystemExit("A reference MIDI applies to one song at a time.")
    for slug in a.slugs:
        compare_song(slug, swift=a.swift, include=a.include, reference_midi=a.reference)


def cmd_ab(a):
    from rb3f.vocals.ab import run

    return run(a)


def cmd_models(a):
    from rb3f.vocals.model_files import install

    for model in a.models:
        install(model)


def register(sub):
    p = sub.add_parser("vocals-ab", help="make isolated A/B/C, D Playtest or E Handoffs vocal comparisons")
    p.add_argument("slugs", nargs="*", help="existing projects (default two for A/B/C or four for D/E)")
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--revision", action="store_true", help="build only D Playtest for the four feedback projects")
    variants.add_argument("--handoffs", action="store_true", help="score D vs E Handoffs and package changed E songs only")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="check source projects without building")
    mode.add_argument("--project-only", action="store_true", help="validate and write Onyx projects without packaging")
    mode.add_argument("--guided", action="store_true", help="set up models, build, then offer PS3 installation")
    mode.add_argument("--install-only", action="store_true", help="resume verified comparison installs without rebuilding")
    mode.add_argument("--results", action="store_true", help="list synced Songbook feedback by version")
    p.set_defaults(func=cmd_ab)

    p = sub.add_parser("vocals-models", help="install optional pinned inference models in models/vocal_lab")
    p.add_argument("models", nargs="+", choices=["rmvpe", "game", "some"],
                   help="GAME and SOME weights use CC BY-NC-SA 4.0")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("vocals", help="lyrics (lyrics.txt or ASR) -> alignment -> syllables -> pitch -> analysis/vocals.json")
    p.add_argument("slug")
    p.add_argument("--fresh-asr", action="store_true", help="re-run ASR even if vocals.json holds a transcript")
    p.add_argument("--pitch-tracker", choices=["fcpe", "swift", "rmvpe", "consensus"], help="vocal pitch model (default fcpe)")
    p.add_argument("--note-model", choices=["contour", "game", "some", "rosvot"],
                   help="optional source of note boundaries inside sung syllables")
    p.add_argument("--harmony-routing", choices=["auto", "joint"], help="assign simultaneous backing notes together")
    p.add_argument("--octaves", choices=["auto", "range"],
                   help="range keeps the detected register except for folding into RB3's playable range")
    p.add_argument("--talkies", choices=["auto", "conservative", "off"],
                   help="automatic spoken phrases. Explicit spoken tags still apply")
    p.add_argument("--asr-model", default="large-v3")
    p.add_argument("--language", default=None, help="ASR language code (default: song.json 'language' or en)")
    p.add_argument("--no-harmony", action="store_true", help="skip backing-vocal analysis")
    p.add_argument("--voices", choices=["auto", "on", "off"], default="auto",
                   help="ensemble mode (several lead voices): split the lead into voice streams and keep ONE "
                        "coherent solo line; auto = song.json 'ensemble' flag")
    p.add_argument("--analysis-only", action="store_true",
                   help="write analysis/vocals.json only (no song.json hints / stage mark, no chart.json)")
    p.add_argument("--duet", choices=["auto", "on", "off"], default="auto",
                   help="two singers trading lines (second singer in the backing stem): PART VOCALS alternates, "
                        "the simultaneous line goes to HARM2; auto = song.json 'duet' flag, else detected from the audio")
    p.add_argument("--lyrics-check", action="store_true",
                   help="with a lyrics.txt: also run speech recognition and report how much of the supplied text "
                        "it heard (a low share means another version of the text or missing repeats)")
    p.add_argument("--redecode", action="store_true",
                   help="re-decode low-confidence recognised segments (lead + full vocal stem, song-vocabulary "
                        "prompt) and keep a clearly more confident reading (experimental; see VOCALS_NOTES §12)")
    p.add_argument("--no-pitch-fill", action="store_true",
                   help="do not chart confident sung passages that have no words (pitch-only placeholder route)")
    p.add_argument("--no-language-search", action="store_true",
                   help="do not re-run ASR in detected languages on sung passages the first pass left without words")
    p.add_argument("--no-asr2", action="store_true",
                   help="speech recognition with Whisper alone (no second recogniser, Qwen3-ASR on the full vocal stem)")
    p.add_argument("--ignore-lyrics", action="store_true",
                   help="use speech recognition even when lyrics.txt exists (measuring the recognition path)")
    p.add_argument("--out", help="write the analysis to this file only (nothing in the song folder but caches)")
    p.add_argument("--chart", action="store_true",
                   help="also write vocals/harm2/harm3 into chart/chart.json (if it exists) and song.json hints")
    p.set_defaults(func=cmd_vocals)

    p = sub.add_parser("lyrics", help="the owner's exact lyrics: `new` creates songs/<slug>/lyrics.txt with a format "
                                      "header, `status` reports whether one exists (counts only)")
    p.add_argument("action", choices=["new", "status"])
    p.add_argument("slug")
    p.set_defaults(func=cmd_lyrics)

    p = sub.add_parser("vocals-check", help="reference-free check of chart.json vocals against the lead stem "
                                            "(independent pitch tracker): per-note verdicts, flagged windows as PNGs")
    p.add_argument("slug")
    p.add_argument("--candidate", help="check a scratch vocals.json in memory, writing to qa/vocals_candidate by default")
    p.add_argument("--out", help="output folder (default songs/<slug>/qa/vocals for the current chart)")
    p.add_argument("--no-png", action="store_true")
    p.add_argument("--solo-gaps", action="store_true", help="print Solo notes over quiet passages without writing files")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("vocals-compare", help="check the current chart and fresh one-change vocal variants side by side")
    p.add_argument("slugs", nargs="+", help="local song folders with stems and chart.json")
    p.add_argument("--swift", action="store_true", help="include the optional SwiftF0 tracker")
    p.add_argument("--include", nargs="+", default=[], choices=["rmvpe", "consensus", "game", "some", "rosvot", "joint"],
                   help="also compare individual experiments on the same stems")
    p.add_argument("--reference", help="also score generated variants against one local MIDI at a shared offset")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("vocals-eval", help="compare vocals.json / tochart output with a reference RB3 MIDI (numbers only)")
    p.add_argument("slug")
    p.add_argument("reference", help="path to a reference .mid with PART VOCALS / HARM tracks")
    p.add_argument("--candidate", help="also score a scratch vocals.json at the main chart's reference offset")
    p.add_argument("--align-test", action="store_true",
                   help="also test forced alignment using the reference's own lyric syllables (in memory only)")
    p.add_argument("--out", help="write the numeric results to this JSON file")
    p.set_defaults(func=cmd_eval)
