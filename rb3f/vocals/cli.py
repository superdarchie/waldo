"""Subcommands of the vocals area: `vocals <slug>` and `vocals-eval <slug>`."""
from __future__ import annotations

import time


def cmd_vocals(a):
    from rb3f.vocals.pipeline import analyse

    t0 = time.time()
    analyse(a.slug, reuse_asr=not a.fresh_asr, language=a.language, harmonies=not a.no_harmony,
            asr_model=a.asr_model, ensemble={"on": True, "off": False, "auto": None}[a.voices],
            update_song=not a.analysis_only)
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


def cmd_eval(a):
    from rb3f.vocals.evaluate import evaluate_song

    evaluate_song(a.slug, a.reference, align_test=a.align_test, out=a.out)


def register(sub):
    p = sub.add_parser("vocals", help="lyrics (lyrics.txt or ASR) -> alignment -> syllables -> pitch -> analysis/vocals.json")
    p.add_argument("slug")
    p.add_argument("--fresh-asr", action="store_true", help="re-run ASR even if vocals.json holds a transcript")
    p.add_argument("--asr-model", default="large-v3")
    p.add_argument("--language", default=None, help="ASR language code (default: song.json 'language' or en)")
    p.add_argument("--no-harmony", action="store_true", help="skip backing-vocal analysis")
    p.add_argument("--voices", choices=["auto", "on", "off"], default="auto",
                   help="ensemble mode (several lead voices): split the lead into voice streams and keep ONE "
                        "coherent solo line; auto = song.json 'ensemble' flag")
    p.add_argument("--analysis-only", action="store_true",
                   help="write analysis/vocals.json only (no song.json hints / stage mark, no chart.json)")
    p.add_argument("--chart", action="store_true",
                   help="also write vocals/harm2/harm3 into chart/chart.json (if it exists) and song.json hints")
    p.set_defaults(func=cmd_vocals)

    p = sub.add_parser("vocals-eval", help="compare vocals.json / tochart output with a reference RB3 MIDI (numbers only)")
    p.add_argument("slug")
    p.add_argument("reference", help="path to a reference .mid with PART VOCALS / HARM tracks")
    p.add_argument("--align-test", action="store_true",
                   help="also test forced alignment using the reference's own lyric syllables (in memory only)")
    p.add_argument("--out", help="write the numeric results to this JSON file")
    p.set_defaults(func=cmd_eval)
