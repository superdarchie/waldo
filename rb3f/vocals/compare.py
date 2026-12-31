"""One-factor vocal comparisons on local stems. Active charts and the validator report stay untouched."""
from __future__ import annotations

import csv
from importlib.util import find_spec

from rb3f import config, playtests
from rb3f.vocals import check, model_files, pipeline
from rb3f.vocals.common import log


def compare_song(slug: str, swift: bool = False, include=(), reference_midi=None) -> list[dict]:
    song = config.song_dir(slug)
    if not (song / "chart" / "chart.json").exists():
        raise SystemExit(f"{slug}: vocals-compare needs an existing chart/chart.json")
    if (swift or "consensus" in include) and find_spec("swift_f0") is None:
        raise SystemExit("--swift needs swift-f0==0.3.0. Install the vocal-comparison extra or omit --swift.")
    defaults = {"pitch_tracker": "fcpe", "octaves": "auto", "talkies": "auto"}
    # A locally saved experiment must not silently change the baseline or other variants.
    song_options = config.load_json(song / "song.json", default={})
    for key, value in (("note_model", "contour"), ("harmony_routing", "auto")):
        if key in song_options:
            defaults[key] = value
    variants = {"default": defaults, "range": dict(defaults, octaves="range"),
                "conservative": dict(defaults, talkies="conservative")}
    if swift:
        variants["swift"] = dict(defaults, pitch_tracker="swift")
    for name in include:
        if name in ("rmvpe", "consensus"):
            model_files.require("rmvpe")
            variants[name] = dict(defaults, pitch_tracker=name)
        elif name == "joint":
            variants[name] = dict(defaults, harmony_routing=name)
        else:
            if name in ("game", "some"):
                model_files.require(name)
            if name == "some":
                from rb3f.vocals.note_models import some_python
                some_python()
            variants[name] = dict(defaults, note_model=name)

    output = song / "qa" / "vocals_compare"
    candidates = song / "analysis" / "vocal_candidates"
    rows = []
    flags = playtests.for_song(song)
    passages = []

    def record(name, candidate=None):
        report = check.run(song, output / name, png=False, candidate=candidate, reference=reference, flags=flags)
        for result in report.get("playtests", []):
            passages.append({"variant": name, **result, "matches_flag_revision":
                             result["revision"] == report["chart_vocals_hash"] if result["revision"] else None})
        counts = report["notes"]
        row = {"variant": name, **report["playability"], **counts, "outside_phrases_s": report["uncovered_s"]}
        row["backing_missed_s"] = report.get("harmony", {}).get("backing_without_harmony_note_s")
        for part in ("harm2", "harm3"):
            row[part + "_notes"] = report["harmony_counts"][part]
        row["three_part_s"] = report["harmony_counts"]["three_part_s"]
        profile = report.get("authoring", {}).get("metrics", {})
        for metric in ("phrase_sec", "notes_per_phrase", "pitch_range", "talky_share", "slide_share", "nps"):
            row["chart_" + metric] = profile.get(metric, {}).get("value")
        row["model_splits"] = analysis["summary"].get("model_splits") if candidate else None
        if reference_midi and candidate:
            from rb3f.vocals.evaluate import evaluate_song

            scores = evaluate_song(slug, reference_midi, candidate=candidate,
                                   baseline=candidates / "default" / "vocals.json",
                                   out=output / name / "reference.json")["candidate"]
            row["pitch_time_f1"] = scores["pitch_time"]["within1_octave_folded"]["f1"]
            row["onset_50ms_f1"] = scores["onset_50ms_f1"]
            row["onset_100ms_f1"] = scores["onset_100ms"]["f1"]
            row["harmonies_onset_f1"] = scores["harmony"]["onset_100ms"]["f1"]
        for part in ("harm1", "harm2"):
            own = report.get("duet", {}).get(part, {})
            row[part + "_solo_folded_share"] = own.get("solo_octave_folded_share")
            row[part + "_silent_notes"] = own.get("notes", {}).get("silent")
            row[part + "_missed_s"] = own.get("playability", {}).get("voiced_without_note_s")
        rows.append(row)

    for name, settings in variants.items():
        path = candidates / name / "vocals.json"
        log(f"{slug} / {name}")
        if name == "joint":
            # Routing happens entirely at chart time. Keep the exact same detected
            # backing notes and words, and skip a redundant separation/ASR pass.
            analysis = config.load_json(candidates / "default" / "vocals.json")
            analysis["summary"]["harmony_routing"] = name
            config.save_json(path, analysis, indent=None)
        else:
            analysis = pipeline.analyse(slug, out_path=path, update_song=False, **settings)
        if name == "default":
            # Freeze the checker audio, including any backing promotion or duet
            # mix. A tracker change must not change the target used to judge it.
            reference = check.ReferenceTracks(song, analysis)
            record("current")
        record(name, path)

    summary = output / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    if passages:
        with (output / "playtests.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(passages[0]))
            writer.writeheader()
            writer.writerows(sorted(passages, key=lambda r: (r["at_s"], r["part"], r["issue"])))
        log(f"Reviewed {len(flags)} Songbook moments in {output / 'playtests.csv'}")
    log(f"{slug}   folded recall   missed seconds   talky seconds   syllables   continuations")
    for row in rows:
        recall = row["octave_folded_voiced_recall"]
        pct = "n/a" if recall is None else f"{recall:.1%}"
        log(f"{row['variant']:<15} {pct:>7} {row['voiced_without_note_s']:>13.2f} {row['talky_s']:>15.2f} "
            f"{row['syllables']:>11} {row['continuations']:>13}")
    log(f"Comparison saved to {summary}")
    return rows
