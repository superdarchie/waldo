"""Subcommands of the audio area: new, separate, beats, analyze."""
from __future__ import annotations

import time


def cmd_new(a):
    from rb3f.audio.ingest import new_song

    new_song(a.media, a.title, a.artist, album=a.album, year=a.year, genre=a.genre, cover=a.cover,
             lyrics=a.lyrics, slug=a.slug, force=a.force, vocal_gender=a.vocal_gender)


def cmd_separate(a):
    from rb3f.audio.separate import separate

    separate(a.slug, model=a.model, karaoke=not a.no_karaoke, drumsep=not a.no_drumsep, autocast=a.fp16)


def cmd_beats(a):
    from rb3f.audio.beats import beats

    def amount(v, keep):
        if keep or v in (None, "keep"):
            return None
        return "auto" if v == "auto" else float(v)

    beats(a.slug, checkpoint=a.checkpoint, reuse=a.reuse, trim_head=amount(a.trim_head, a.keep_intro),
          trim_tail=amount(a.trim_tail, a.keep_outro), force_arranged=a.force_arranged)


def run_sections(p, bg: dict, act: dict) -> dict:
    """analysis/sections.json from rb3f.audio.sections (with the lyrics of analysis/vocals.json
    when it exists: re-run after `rb3f vocals`, see `rb3f sections`)."""
    from rb3f import config
    from rb3f.audio import stage
    from rb3f.audio.sections import segment

    with stage(p, "analyze.sections") as rec:
        res = segment(p, bg["beats"], bg["music_start"], bg["music_end"],
                      act.get("vocals", {}).get("active_spans", []), return_all=True)
        rec.update({"sections": len(res["sections"]), "confidence": res.get("confidence"),
                    "fallback": res.get("fallback")})
    secs = res["sections"]
    with_lyrics = (p.analysis / "vocals.json").exists()
    config.save_json(p.analysis / "sections.json",
                     {"sections": secs, "confidence": res.get("confidence"), "fallback": bool(res.get("fallback")),
                      "phrases": res.get("phrases", []), "lyrics_used": with_lyrics,
                      "method": "bar features -> boundary evidence -> phrase DP -> roles (rb3f.audio.sections)"})
    print(f"  sections ({'with' if with_lyrics else 'without'} lyrics, confidence {res.get('confidence')}"
          + (", FALLBACK grid" if res.get("fallback") else "") + "): "
          + " ".join(f"{s.get('prc') or s['label']}({s['bars']})" for s in secs))
    return res


def sections_only(slug: str) -> None:
    """`rb3f sections <slug>`: re-run section detection alone (after `rb3f vocals`, so verse and
    chorus over the same chords are told apart by lyric repetition)."""
    from rb3f import config
    from rb3f.audio import Paths, require

    p = Paths(slug)
    require(p.beatgrid, "beats")
    sj = p.analysis / "stems.json"
    require(sj, "analyze")
    res = run_sections(p, config.load_json(p.beatgrid), config.load_json(sj).get("stems", {}))
    config.mark_stage(slug, "sections", f"{len(res['sections'])} sections, confidence {res.get('confidence')}"
                      + (" (fallback grid)" if res.get("fallback") else "")
                      + ("" if (p.analysis / "vocals.json").exists() else " (no vocals.json: without lyrics)"))


def cmd_sections(a):
    t0 = time.time()
    sections_only(a.slug)
    print(f"sections done in {time.time() - t0:.1f} s")


def analyze(slug: str, only: list[str] | None = None, drum_mode: str = "auto") -> None:
    from rb3f import config
    from rb3f.audio import Paths, require, stage
    from rb3f.audio import separate as sep

    p = Paths(slug)
    require(p.beatgrid, "beats")
    require(p.raw / "drums.wav", "separate")
    bg = config.load_json(p.beatgrid)
    want = lambda k: not only or k in only
    sj = p.analysis / "stems.json"
    if want("stems") or not sj.exists():
        with stage(p, "analyze.stems"):
            # materialize with default routing first so activity is measured on model stems
            if not (p.stems / "stems_audio.json").exists():
                sep.materialize(slug, routing={})
            act = sep.stem_activity(p, bg)
            routing = sep.route(act)
            info = sep.materialize(slug, routing)
            config.save_json(sj, {"stems": act, "routing": routing, "audio_assignment": info.get("assignment")})
        for k, v in routing.items():
            print(f"  route {k:6s} <- {v['stem']:7s} {'(fallback) ' if v['fallback'] else ''}{v['why']}")
    stems = config.load_json(sj)
    routing, act = stems["routing"], stems["stems"]

    for part in ("guitar", "bass", "keys"):
        if not want(part) and not want("notes"):
            continue
        from rb3f.audio.transcribe import transcribe_part

        r = routing[part]
        src = r["stem"]
        mode = r.get("mode", "normal")
        if part == "bass" and src != "bass":
            mode = "low_roots"
        f = sep.model_stem_file(p, src)
        with stage(p, f"analyze.notes_{part}") as rec:
            res = transcribe_part(part, f, mode=mode)
            rec.update({"notes": len(res["notes"]), "onsets": len(res["onsets"]), "stem": src, "mode": mode})
        config.save_json(p.analysis / f"notes_{part}.json",
                         {"stem": src, "stem_file": str(f.relative_to(p.root)).replace("\\", "/"), "mode": mode,
                          **res, "method": "pYIN mono" if res["polyphony_hint"] == "mono" and mode == "normal"
                          else "basic-pitch 0.4.0 (ONNX)"}, indent=None)
        print(f"  notes_{part}: {len(res['notes'])} notes, {len(res['onsets'])} onsets from {src} ({mode})")

    if want("drums"):
        from rb3f.audio.drums import transcribe_drums

        with stage(p, "analyze.drums") as rec:
            dj = transcribe_drums(p, bg["beats"], routing["drums"], act, mode=drum_mode)
            rec.update({"hits": len(dj["hits"]), "kit": dj["kit"]})
        config.save_json(p.analysis / "drums.json", dj, indent=None)
        counts = {}
        for h in dj["hits"]:
            counts[h["cls"]] = counts.get(h["cls"], 0) + 1
        print(f"  drums: {dj['kit']}, {len(dj['hits'])} hits {counts}")

    if want("sections"):
        run_sections(p, bg, act)

    if want("chords"):
        from rb3f.audio.chords import chords

        with stage(p, "analyze.chords"):
            cj = chords(p, bg["beats"], bg["music_start"], bg["music_end"])
        config.save_json(p.analysis / "chords.json", cj)
        print(f"  chords: key {cj['key']}, {len(cj['chords'])} segments")
    config.mark_stage(slug, "analyze", f"routing: " + ", ".join(f"{k}<-{v['stem']}" for k, v in routing.items()))


def cmd_analyze(a):
    t0 = time.time()
    analyze(a.slug, only=a.only.split(",") if a.only else None, drum_mode=a.drum_mode)
    print(f"analyze done in {time.time() - t0:.1f} s")


def register(sub):
    p = sub.add_parser("new", help="create songs/<slug>/ from a local audio/video file")
    p.add_argument("media")
    p.add_argument("--title", required=True)
    p.add_argument("--artist", required=True)
    p.add_argument("--album")
    p.add_argument("--year", type=int)
    p.add_argument("--genre")
    p.add_argument("--cover")
    p.add_argument("--lyrics")
    p.add_argument("--slug", help="override the slug derived from title/artist")
    p.add_argument("--force", action="store_true", help="re-ingest into an existing folder")
    p.add_argument("--vocal-gender", choices=["male", "female"],
                   help="lead singer for the game's singer model; a stated value is never replaced by the "
                        "pitch-based guess of `rb3f vocals`")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("separate", help="stem separation (6 stems + lead/backing vocals + drum pieces)")
    p.add_argument("slug")
    p.add_argument("--model", choices=["roformer", "demucs"], default="roformer",
                   help="roformer = BS-Roformer-SW (default), demucs = htdemucs_6s fallback")
    p.add_argument("--no-karaoke", action="store_true")
    p.add_argument("--no-drumsep", action="store_true")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 (less VRAM, slightly lower quality)")
    p.set_defaults(func=cmd_separate)

    p = sub.add_parser("beats", help="beat/downbeat tracking, padding, beatgrid.json, padded mix + stems")
    p.add_argument("slug")
    p.add_argument("--checkpoint", default="final0")
    p.add_argument("--reuse", action="store_true", help="reuse cached beat_this activations (re-run grid logic only)")
    p.add_argument("--keep-intro", action="store_true",
                   help="keep any non-silent lead-in (default; dead air is always trimmed)")
    p.add_argument("--trim-head", metavar="auto|SECONDS",
                   help="cut the lead-in: 'auto' = to 1 s before the first musical event, or an exact source time")
    p.add_argument("--keep-outro", action="store_true", help="keep any non-silent lead-out (default)")
    p.add_argument("--force-arranged", action="store_true",
                   help="rebuild the grid even though chart/notes_*.md or chart/review.md show the song was hand-arranged")
    p.add_argument("--trim-tail", metavar="auto|SECONDS",
                   help="cut the lead-out: 'auto' = 1.5 s after the last musical event, or SECONDS from the end")
    p.set_defaults(func=cmd_beats)

    p = sub.add_parser("analyze", help="stems.json routing, notes_*.json, drums.json, sections.json, chords.json")
    p.add_argument("slug")
    p.add_argument("--only", help="comma list of: stems,guitar,bass,keys,notes,drums,sections,chords")
    p.add_argument("--drum-mode", choices=["auto", "kit", "percussion"], default="auto")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("sections", help="re-run section detection alone (pipeline step after `vocals`: uses the "
                                        "lyrics of analysis/vocals.json); same as `analyze --only sections`")
    p.add_argument("slug")
    p.set_defaults(func=cmd_sections)
