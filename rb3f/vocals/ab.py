"""Build isolated, labelled vocal comparisons from local Waldo projects."""
from __future__ import annotations

from collections import Counter
import contextlib
import csv
import ftplib
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import tempfile

from rb3f import build, config, consolelock, installcheck, playtests, ps3, validate
from rb3f.chart.overdrive import place_vocal_overdrive
from rb3f.model import Chart
from rb3f.vocals import check, handoffs, model_files, pipeline, tochart
from rb3f.vocals.ab_report import listening_sheet

DEFAULTS = ("little_talks", "where_you_are")
LABELS = ("A Original", "B Experimental", "C Consensus")
REVISION = "D Playtest"
CANDIDATE = "E Handoffs"
TRIALS = ("twist_and_shout", "where_you_are", "little_talks", "jersey_giant")
EXPERIMENT = dict(note_model="game", octaves="range", talkies="conservative", harmony_routing="joint")
CHART = "chart/chart.json"
ANALYSIS = "analysis/vocals.json"


class ComparisonError(RuntimeError):
    pass


def title_key(name):
    return config.slugify(name.replace("&", " and "))


def resolve(name, *, optional=False):
    """Prefer a precise project folder. Otherwise allow a unique normalized title."""
    if not name or any(c in name for c in "/\\:") or name in (".", ".."):
        raise ComparisonError("Use song folder names, without paths.")
    direct = config.song_dir(name)
    if (direct / "song.json").is_file():
        matches = [direct]
    else:
        matches = []
        for path in config.SONGS.glob("*/song.json"):
            song = config.load_json(path)
            if not song.get("vocal_test") and title_key(song.get("title", "")) == title_key(name):
                matches.append(path.parent)
    if not matches:
        if optional:
            print(f"Skipping {name} (no local project in {config.SONGS}).")
            return None
        raise ComparisonError(f"{name}: no local project under {config.SONGS}. A PS3 inventory entry alone has no stems.")
    if len(matches) > 1:
        raise ComparisonError(f"{name}: specify a folder from {', '.join(p.name for p in matches)}.")
    root = matches[0].resolve()
    if root.parent != config.SONGS.resolve():
        raise ComparisonError("Project must be inside songs.")
    song = config.load_song(root.name)
    if song.get("vocal_test") or not song.get("title") or not song.get("artist"):
        raise ComparisonError(f"{root.name}: choose an original project with a title and artist.")
    missing = [p for p in (CHART, "stems/vocals.wav", "analysis/beatgrid.json") if not (root / p).is_file()]
    if missing:
        raise ComparisonError(f"{root.name}: missing {', '.join(missing)}")
    chart = Chart.load(root / CHART)
    if "vocals" not in chart.parts or not chart.parts["vocals"].notes:
        raise ComparisonError(f"{root.name}: no playable original vocals.")
    return config.song_dir(root.name)


def inputs(root, *, revision=False):
    song = config.load_song(root.name)
    song.pop("stages", None)
    cover = song.pop("cover", None)
    names = [CHART, "lyrics.txt", "audio/mix.wav", "onyx/cover.png"]
    names.extend(f"stems/{stem}.wav" for stem in (*build.STEMS, "vocals_lead", "vocals_backing"))
    files = {name: root / name for name in names if (root / name).is_file()}
    for path in (root / "analysis").glob("*.json"):
        files["analysis/" + path.name] = path
    if "onyx/cover.png" not in files and cover and (root / cover).is_file():
        files["art/source" + Path(cover).suffix] = root / cover
        song["cover"] = "art/source" + Path(cover).suffix
    # Re-running the same comparison resumes it. Changed inputs get a new identity.
    options = EXPERIMENT.copy()
    if revision:
        options["playtest"] = True
        cue_file = config.SONGS / "Waldo-Cues.json"
        if cue_file.is_file():
            sheet = json.loads(cue_file.read_text(encoding="utf-8-sig"))
            if not isinstance(sheet, dict):
                raise ComparisonError("Waldo-Cues.json must be a JSON object keyed by song title.")
            cues = sheet.get(title_key(song["title"]), [])
            if not isinstance(cues, list) or any(not isinstance(cue, dict) or not isinstance(cue.get("match"), str)
                                                for cue in cues):
                raise ComparisonError("Invalid playtest cues. Each song needs a list of objects with a match field.")
            if cues:
                options["playtest_cues"] = cues
                print(f"{root.name}  |  {len(cues)} private playtest cues")
    # The measured ensemble pass lost words in this arrangement (VOCALS_NOTES §16.5).
    if root.name == "where_you_are" or config.slugify(song["title"]) == "whereyouare":
        options["ensemble"] = False
    hashes = {k: build.sha256_file(p) for k, p in files.items()}
    data = [1, root.name, song, hashes, options]
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return song, files, hashes, key, options


def layout(chart):
    return {k: v.to_json() for k, v in chart.parts.items() if k in playtests.PARTS}


def from_baseline(snapshot, folder):
    """Freeze the D transcript and timing decisions. Only E gets a new identity."""
    song, files, hashes, original_key, options = snapshot
    source = folder / ANALYSIS
    sha = build.sha256_file(source)
    key = hashlib.sha256(f"handoffs-v2:{original_key}:{sha}".encode()).hexdigest()
    return song, {**files, ANALYSIS: source}, {**hashes, ANALYSIS: sha}, key, options


def listen_times(charts, *, count=1):
    """Find passages with changed targets on a common 50 ms grid. Prefer B/C for a close comparison."""
    tracks = []
    for chart in charts:
        tm = chart.tempo()
        frames = {}
        for part in playtests.PARTS:
            lane = chart.parts.get(part)
            if lane is None and part == "harm1" and any(
                    k in chart.parts and chart.parts[k].notes for k in ("harm2", "harm3")):
                lane = chart.parts["vocals"]  # standard harmony layouts mirror the lead
            for n in lane.notes if lane else []:
                start = round(tm.tick_to_sec(n.tick) * 20)
                end = round(tm.tick_to_sec(n.tick + n.dur) * 20)
                target = "speech" if n.pitch is None or set(n.flags or "") & set("#^") else n.pitch
                for t in range(start, max(start + 1, end)):
                    frames[part, t] = (target, t == start)
        tracks.append(frames)
    moments = {"solo": [], "harmonies": []}
    for a, b in reversed(list(zip(tracks, tracks[1:]))):
        counts = {k: Counter() for k in moments}
        for key in a.keys() | b.keys():
            if a.get(key) != b.get(key):
                part, frame = key
                counts["solo" if part == "vocals" else "harmonies"][frame // 200] += 1
        for mode, bins in counts.items():
            chosen = 0
            for window in sorted(bins, key=lambda w: (-bins[w], w)):
                if window * 10 not in moments[mode]:
                    moments[mode].append(window * 10)
                    chosen += 1
                    if chosen == count:
                        break
    return moments


def prepare(root, snapshot, label, reference, *, install_only=False, baseline_chart=None, guided=False):
    song, files, hashes, key, experiment = snapshot
    slug = f"vab{key[:12]}{label[0].lower()}"
    dest = config.song_dir(slug)
    title = f"{song['title']} ({label} {key[:4].upper()})"
    if dest.exists():
        saved = config.load_song(slug)
        test = saved.get("vocal_test", {})
        if (dest.is_symlink() or test.get("key") != key or saved.get("title") != title
                or test.get("chart") != build.sha256_file(dest / CHART)):
            raise ComparisonError(f"{slug}: existing folder conflicts with this comparison. Nothing overwritten.")
        print(f"Reusing {title}")
        return dest

    if install_only:
        raise ComparisonError(f"{title}: no saved comparison for these inputs. Run the build launcher first.")
    # An existing D already contains the model output. Reopening its comparison
    # or generating only the second opinion must not require new GAME weights.
    if label == REVISION:
        if guided:
            model_files.install("game")
        model_files.require("game")
    if label == CANDIDATE and find_spec("swift_f0") is None:
        raise ComparisonError("Install Waldo's vocal-comparison extra first.")
    print(f"Preparing {title}", flush=True)
    # Stage privately and publish only complete copies. No links to editable source files.
    with tempfile.TemporaryDirectory(dir=config.SONGS, prefix="vtmp") as temp:
        folder = Path(temp)
        for name, src in files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            if build.sha256_file(target) != hashes[name]:
                raise ComparisonError(f"{root.name}: an input changed while preparing the comparison.")
        metadata = dict(song, slug=slug, song_id=ps3.allocate_song_id(), stages={})
        # Keep the original title during lyric alignment so header stripping still works.
        config.save_song(folder.name, metadata)
        if label != LABELS[0]:
            options = dict(experiment, pitch_tracker="consensus" if label == LABELS[2] else "fcpe")
            if label == CANDIDATE:
                vj = config.load_json(folder / ANALYSIS)
                counts = handoffs.refine(vj, *handoffs.tracks(folder))
                print(f"E adjustments  |  {counts}")
                config.save_json(folder / ANALYSIS, vj)
            else:
                pipeline.analyse(folder.name, out_path=folder / ANALYSIS, update_song=False, **options)
            tochart.write_into_chart(folder.name)
            metadata = config.load_song(folder.name)
            metadata.update({k: v for k, v in options.items() if k != "playtest_cues"})
            # A pitch experiment must not change the singer or backing mix.
            if "vocal_gender" not in song:
                metadata.pop("vocal_gender", None)
        chart = Chart.load(folder / CHART)
        if label != LABELS[0]:
            # Re-evaluate OD at the new phrase boundaries, including HARM1.
            place_vocal_overdrive(chart, chart.tempo())
            chart.save(folder / CHART)
        original = Chart.load(root / CHART).to_json()
        candidate = chart.to_json()
        for ch in (candidate, original):
            for k in playtests.PARTS:
                ch["parts"].pop(k, None)
        if candidate != original:
            raise ComparisonError(f"{title}: non-vocal chart data changed.")
        if label in (REVISION, CANDIDATE):
            from rb3f.chart.fivelane import trim_trial_guitar

            removed = trim_trial_guitar(chart, folder)
            if removed is not None:
                print(f"Removed an unsupported final guitar tap at {removed:.2f} s in the {label[0]} copy.")
                metadata["guitar_tail_removed_s"] = removed
                chart.save(folder / CHART)
        metadata.update(title=title, vocal_test={"key": key, "label": label, "source": root.name,
                                                "chart": build.sha256_file(folder / CHART)})
        config.save_song(folder.name, metadata)
        check.run(folder, png=False, reference=reference)
        if label == CANDIDATE:
            audit = handoffs.retention(baseline_chart, chart, reference.lead)
            config.save_json(folder / "qa/vocals/paired.json", audit)
        if dest.exists():
            raise ComparisonError(f"{slug}: another process created the destination.")
        folder.rename(dest)
    return dest


def require_qa(folder):
    report = validate.validate(folder.name)
    if report.get("ok") is not True or report.get("errors") != [] or build.qa_hard_errors(report):
        raise ComparisonError(f"{folder.name}: {validate.qa_summary(report)}. See {folder / 'qa/report.json'}.")


def package(folder, project_only, *, install_only=False):
    slug = folder.name
    song = config.load_song(slug)
    receipt = folder / "dist/build.json"
    if not receipt.exists():
        if install_only:
            raise ComparisonError(f"{slug}: missing build. Run the build launcher first.")
        require_qa(folder)
        build.build(slug, magma="require", project_only=project_only, copy_to_dist=False)
        if project_only:
            return {}
    info = config.load_json(receipt)
    qa = config.load_json(folder / "qa/report.json")
    if (qa.get("ok") is not True or qa.get("errors") != [] or build.qa_hard_errors(qa)
            or info.get("magma") != "require" or info.get("pkg_file") != f"{slug}.pkg"
            or info.get("slug") != slug or str(info["song_id"]) != str(song["song_id"])
            or info["dta"].get("name") != song["title"] or not info.get("shortname") or not info.get("folder")
            or info["sha256"] != build.sha256_file(folder / "dist" / info["pkg_file"])):
        raise ComparisonError(f"{slug}: validation, label, identity or package changed. Installation blocked.")
    chart = Chart.load(folder / CHART)
    wanted = {"PART VOCALS"} | {k.upper() for k in ("harm1", "harm2", "harm3")
                                if k in chart.parts and chart.parts[k].notes}
    if wanted & {"HARM2", "HARM3"}:
        wanted.add("HARM1")  # midi_io mirrors PART VOCALS when no explicit HARM1 is present
    if not wanted.issubset(info.get("roundtrip_tracks", ())):
        raise ComparisonError(f"{slug}: a vocal track is missing from the packaged MIDI.")
    return info


def check_collisions(packages, inventory):
    """Never treat one matching field as proof a package is ours."""
    for index, info in enumerate(packages):
        for other in [*inventory, *packages[:index]]:
            for field in ("song_id", "shortname", "folder"):
                if str(info[field]).casefold() == str(other.get(field)).casefold():
                    raise ComparisonError(f"{info['slug']}: {field} {info[field]} already used. Nothing overwritten.")


def playtest_metrics(root, folder, charts, report, song, *, paired=False):
    authoring = report.get("authoring", {})
    fields = authoring.get("metrics", {})
    profile = fields.get("phrase_sec", {})
    result = dict(phrases_s=profile.get("value"), reference_songs=authoring.get("reference_songs"),
                  reference_phrases_s=profile.get("reference", {}).get("p50"),
                  guitar_tail_s=song.get("guitar_tail_removed_s"), chart_scores="")
    for k in ("harm1", "harm2", "harm3"):
        result[k] = report["harmony_counts"].get(k, 0)
    analysis = config.load_json(folder / ANALYSIS)
    if paired:
        for metric in ("onsets", "releases", "turns", "octaves", "complete_words", "parallel"):
            result["edits_" + metric] = analysis["summary"].get("handoffs", {}).get(metric, 0)
    seconds = sorted({max(0, int(w["t0"]) - 2) for ph in analysis["lead"]["phrases"]
                      for w in ph["words"] if w.get("cue")})
    result["cue_times"] = seconds
    path = root / "reference.mid"
    if path.is_file() and len(charts) == 2:
        from rb3f.midi_io import read_midi
        from rb3f.vocals.evaluate import compare_charts

        try:
            scores = compare_charts(read_midi(path), *charts)
            config.save_json(folder / "qa/vocals/reference.json", scores)
            def metrics(r):
                return (f"{r['onset_100ms']['f1']:.0%} / {r['pitch_time']['within1_octave_folded']['f1']:.0%} / "
                        f"{r['lyric_token_match_on_matched']:.0%}")
            before, after = ("D", "E") if paired else ("Original", "D")
            result["chart_scores"] = f"{before} {metrics(scores['original'])} · {after} {metrics(scores['playtest'])}"
        except (ImportError, ValueError, OSError, EOFError, KeyError) as exc:
            print(f"Skipped optional reference.mid ({type(exc).__name__}). Check the MIDI and evaluation dependencies.")
    return result


def paired_metrics(chart, baseline, cues, report):
    matches, total = handoffs.replies(chart, baseline)
    harmony = report.get("harmony", {})
    harm_silent = sum(harmony.get(k, {}).get("silent", 0) for k in ("harm1", "harm2", "harm3"))
    pm = report["playability"]
    return matches, dict(answers=len(matches), answer_total=total, cues=handoffs.cue_audit(chart, cues),
                         silent=report["notes"]["silent"] + report["notes"]["talky_silent"],
                         harm_silent=harm_silent if harmony else None, octave=report["notes"]["octave"],
                         unvoiced_s=pm["unvoiced_under_note_s"], lead_syllables=pm["syllables"],
                         strong_hit_s=None, review="", status="Reference")


def assess_candidate(root, charts, audit, before, after, missing_replies):
    """Keep a comparison report even when a candidate needs manual review."""
    def tokens(ch):
        return [handoffs.token(n.lyric) for n in ch.parts["vocals"].notes if "+" not in n.flags]

    if tokens(charts[0]) != tokens(charts[1]):
        raise ComparisonError(f"{root.name}: E changed the Solo lyric sequence. Stopped.")
    before["strong_hit_s"], after["strong_hit_s"] = audit["d_s"], audit["e_s"]
    reasons = []
    if missing_replies:
        reasons.append("lost a complete reply")
    if any(e["passed"] < d["passed"] for d, e in zip(before["cues"], after["cues"], strict=True)):
        reasons.append("lost a feedback cue")
    if any((after[k] or 0) > (before[k] or 0) for k in ("silent", "harm_silent")):
        reasons.append("more silent notes")
    if audit["longest_loss_s"] >= .15 or audit["d_s"] - audit["e_s"] > max(.1, .01*audit["d_s"]):
        reasons.append("lost strong Solo coverage")
    after.update(status="Review" if reasons else "Candidate", review=", ".join(reasons))


def compare(roots, project_only=False, *, install_only=False, revision=False, paired=False, guided=False):
    rows, packages = [], []
    revision = revision or paired
    labels = (REVISION, CANDIDATE) if paired else ((REVISION,) if revision else LABELS)
    for root in roots:
        snapshot = inputs(root, revision=revision)
        cues = snapshot[-1].get("playtest_cues", [])
        original = config.load_json(root / ANALYSIS, default={})
        if snapshot[0].get("duet") is True:
            original.setdefault("summary", {})["duet"] = {"detected": True}
        reference = check.ReferenceTracks(root, original)
        charts = [Chart.load(root / CHART)] if revision and not paired else []
        seen = {}
        for label in labels:
            folder = prepare(root, snapshot, label, reference, install_only=install_only, guided=guided,
                             baseline_chart=charts[0] if label == CANDIDATE else None)
            chart = Chart.load(folder / CHART)
            charts.append(chart)
            report = config.load_json(folder / "qa/vocals/check.json")
            if report["chart_vocals_hash"] != check.vocals_hash(chart):
                raise ComparisonError(f"{folder.name}: stale vocal check.")
            pm = report["playability"]
            song = config.load_song(folder.name)
            metrics = {}
            if paired:
                if label == REVISION:
                    snapshot = from_baseline(snapshot, folder)
                    baseline = config.load_json(folder / ANALYSIS)
                    original_matches, metrics = paired_metrics(chart, baseline, cues, report)
                else:
                    matches, metrics = paired_metrics(chart, baseline, cues, report)
                    audit = config.load_json(folder / "qa/vocals/paired.json")
                    assess_candidate(root, charts, audit, rows[-1], metrics, original_matches - matches)
            signature = json.dumps(layout(chart), sort_keys=True)
            same = seen.get(signature)
            info = {}
            if same:
                print(f"{label} matches {same}. Skipping duplicate package.")
                if paired:
                    metrics["status"] = "Unchanged"
            elif paired and metrics["status"] in ("Reference", "Review"):
                seen[signature] = label
                if metrics["review"]:
                    print(f"{root.name}: E held for review ({metrics['review']}).")
            else:
                seen[signature] = label
                info = package(folder, project_only, install_only=install_only)
                if info:
                    packages.append(info)
            rows.append(dict(source=root.name, song=snapshot[0]["title"], artist=song["artist"],
                             version=label, title=song["title"], slug=folder.name,
                             song_id=song["song_id"], same_as=same,
                             package=f"songs/{folder.name}/dist/{info['pkg_file']}" if info else None,
                             parts=sum(bool(getattr(chart.parts.get(k), "notes", []))
                                       for k in ("vocals", "harm2", "harm3")),
                             missed_s=pm["voiced_without_note_s"], recall=pm["octave_folded_voiced_recall"],
                             three_part_s=report["harmony_counts"]["three_part_s"]))
            if revision and not install_only:
                rows[-1].update(playtest_metrics(root, folder, charts, report, song, paired=paired))
            rows[-1].update(metrics)
        if install_only:
            continue
        moments = listen_times(charts, count=3 if paired else 1)
        for row in rows[-len(labels):]:
            for mode, times in moments.items():
                row[mode + "_at"] = " / ".join(f"{t // 60}:{t % 60:02d}" for t in times)
            if paired and row["version"] == REVISION:
                row["cue_times"] = " / ".join(f"{s // 60}:{s % 60:02d}" for s in row["cue_times"])
                continue  # D reports are read-only during the paired run
            path = config.song_dir(row["slug"]) / "qa/vocals/check.json"
            saved = config.load_json(path)
            saved["comparison_times"] = sorted(set(moments["solo"] + moments["harmonies"]))
            if "cue_times" in row:
                saved["comparison_times"] = list(dict.fromkeys(row["cue_times"] + saved["comparison_times"]))
                row["cue_times"] = " / ".join(f"{s // 60}:{s % 60:02d}" for s in row["cue_times"])
            config.save_json(path, saved)
    # Include builds that have never been installed, even if the SONG ID changed since packaging.
    batch = {p["slug"] for p in packages}
    others = [config.load_json(p) for p in config.SONGS.glob("*/dist/build.json") if p.parents[1].name not in batch]
    check_collisions(packages, others)
    other_ids = [{"song_id": config.load_json(p).get("song_id")} for p in config.SONGS.glob("*/song.json")
                 if p.parent.name not in batch]
    check_collisions(packages, other_ids)
    cached = config.load_json(config.CORPUS / "library.json", default=[])
    check_collisions(packages, [r for r in cached if not any(same_identity(p, r) for p in packages)])
    return rows, packages


def same_identity(info, row):
    return all(str(info[field]) == str(row.get(field)) for field in ("folder", "shortname", "song_id"))


LOCK_WAIT = 120.0      # seconds to wait for another console job (a polite reader gives way at once)
READERS_QUIET = 20.0   # seconds the console readers' download folder must stay quiet first


def checked(info, stack):
    """Run the installer checks on one comparison package; return (copy, actual) to install.

    The A/B packages are ordinary factory builds (validate, then build with magma=require: a
    dist/build.json with the package and chart hashes, onyx/notes.mid), so they get the checks of
    `rb3f deploy`: rb3f.installcheck.checked_package copies the package and its chart and requires
    validation without hard errors, an unchanged package and chart, and a passing end-of-song
    check on the packaged audio. The copy stays open on `stack` and is what goes on the console."""
    slug = info["slug"]
    folder = config.song_dir(slug)
    song = config.load_song(slug)
    if (not (folder / "dist/build.json").exists() or package(folder, False) != info
            or build.sha256_file(folder / CHART) != song["vocal_test"]["chart"]):
        raise ComparisonError(f"{slug}: comparison changed after preparation.")
    try:
        copy, sha = stack.enter_context(installcheck.checked_package(slug))
    except installcheck.Refused as e:
        raise ComparisonError(f"{slug}: not installed, {e}.") from None
    actual = build.inspect_pkg(copy)
    if (sha != info["sha256"] or not same_identity(info, actual) or actual["dta"]["name"] != song["title"]
            or actual["sha256"] != info["sha256"] or actual["pkg_size"] != info["pkg_size"]):
        raise ComparisonError(f"{slug}: package metadata differs from the comparison.")
    return copy, actual


def install(packages, open_console, after=None):
    """Install the batch under the console lock (rb3f.consolelock.console_link), held from the
    package checks through the PS3 scan to the last transfer.

    Every package is checked (`checked`) before `open_console()` is called; the console is closed
    in any case. ConsoleBusy when another job holds the link, or when ours is lost (the batch
    then stops between whole files)."""
    if consolelock.install_locked() or consolelock.ftp_paused():
        print(f"Another job is using the PS3 link ({consolelock.describe()}); waiting up to {LOCK_WAIT:.0f}s.",
              flush=True)
    with consolelock.console_link(wait=LOCK_WAIT, quiet_seconds=READERS_QUIET) as held:
        with contextlib.ExitStack() as stack:
            copies = {info["slug"]: checked(info, stack) for info in packages}
            held.check()
            con = open_console()
            try:
                _install(packages, copies, con, held.check)
                if after:               # a read-only follow-up on the same connection, lock still held
                    held.check()
                    after(con)
            finally:
                con.close()


def _install(packages, copies, con, step):
    """Preflight the entire batch, then serialize normal, verified, non-replacing installs.
    `step` runs before every console operation."""
    settings = config.load_config()["ps3"]
    usrdir = settings["game_dir"] + "/USRDIR"
    step()
    running = ps3.check_install_target(con, allow_rb3=True)["running"]
    if running:
        print("Rock Band 3 detected. Keep Deluxe at the main menu until all transfers finish.", flush=True)
    else:
        print("XMB detected. Using the webMAN package installer.", flush=True)
    step()
    inventory, errors = ps3.scan_library(con, usrdir, guard=step)
    if errors or not inventory:
        raise ComparisonError("Cannot verify the PS3 library. Check webMAN FTP and sync Songbook first.")
    pending = []
    for info in packages:
        slug = info["slug"]
        song = config.load_song(slug)
        if any(same_identity(info, row) for row in inventory):
            if not song.get("stages", {}).get("deploy", {}).get("done"):
                raise ComparisonError(f"{slug}: existing PS3 entry. Verify the previous install before retrying.")
            print(f"Already installed, leaving {song['title']} alone.")
            continue
        copy, actual = copies[slug]
        if running:
            if ps3.rb3_song_files(actual) != ps3.rb3_song_files(info):
                raise ComparisonError(f"{slug}: package contents differ from the build.")
        path = settings["packages_dir"] + "/" + copy.name
        step()
        if (con.exists_dir(usrdir + "/" + info["folder"]) or con.size(path) is not None
                or con.size(path + ".part") is not None):
            raise ComparisonError(f"{slug}: an existing folder or pending upload would be overwritten.")
        pending.append(info)
    check_collisions(pending, inventory)
    if pending:
        need_mb = sum(p["pkg_size"] for p in pending) * (1 if running else 3) / 1e6 + 50
        step()
        if ps3.check_install_target(con, need_mb, allow_rb3=True)["running"] != running:
            raise ComparisonError("PS3 changed state during the scan. Retry the installation.")
    for info in pending:
        copy = copies[info["slug"]][0]
        if running:
            result = ps3.deploy_rb3_folder(info, con, pkg=copy, guard=step)
        else:
            result = ps3.deploy(info["slug"], con=con, pkg=copy, expect_sha256=info["sha256"], guard=step)
        if not result.get("installed"):
            raise ComparisonError(f"{info['slug']}: installation could not be confirmed.")
        print(f"Verified {info['dta']['name']}")
    if running:
        print("Transfers complete. Use Refresh Library in Rock Band 3 Deluxe now.")


def beatles_locations(con):
    """List candidate names only. The installed game may no longer have a .pkg."""
    paths = []
    for directory in ("/dev_hdd0/packages", "/dev_hdd0/game", "/dev_hdd0/GAMES", "/dev_hdd0/PS3ISO"):
        try:
            for is_dir, _, name in con.listdir(directory):
                if not (is_dir or name.lower().endswith((".pkg", ".iso"))):
                    continue
                if any(tag in name.lower() for tag in ("beatles", "blus30282", "bles00626")):
                    paths.append(f"{directory}/{name}")
        except (OSError, ftplib.Error, EOFError, ps3.DeployError):
            print(f"Could not list {directory}.")
    return paths


def report_beatles_locations(con):
    locations = beatles_locations(con)
    print("Possible Beatles game or package locations found by name" if locations else
          "No recognizable Beatles game or package name in the standard HDD folders.")
    for location in locations:
        print("  " + location)


def report(rows):
    revision = rows[0]["version"] == REVISION
    paired = any(r["version"] == CANDIDATE for r in rows)
    path = config.DIST / "vocal-tests" / ("handoffs.csv" if paired else "playtest.csv" if revision else "comparison.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})
            result = f"same as {row['same_as']}" if row["same_as"] else row["package"] or row.get("status") or "project only"
            print(f"{row['title']}  |  Vocal parts {row['parts']}  |  {row['missed_s']}s missed  |  {result}")
            if row["version"] in (LABELS[-1], CANDIDATE if paired else REVISION):
                print(f"  Solo  {row['solo_at'] or 'no target changes'}"
                      f"  |  Harmonies  {row['harmonies_at'] or 'no target changes'}")
                if row.get("cue_times"):
                    print(f"  Feedback passages  {row['cue_times']}")
    html = path.with_suffix(".html")
    html.write_text(listening_sheet(rows, revision=revision, paired=paired), encoding="utf-8")
    print(f"Open {html} for listening times and results. Data saved in {path}.")
    if paired:
        # A deliberately small allowlist for sharing QA without audio, transcripts,
        # source folders, console details, song IDs or private cue contents.
        keys = ("song", "version", "status", "review", "cues", "strong_hit_s", "lead_syllables", "silent", "harm_silent",
                "missed_s", "unvoiced_s", "recall", "octave", "answers", "answer_total",
                "harm1", "harm2", "harm3", "three_part_s", "chart_scores",
                "solo_at", "harmonies_at", "cue_times", "edits_onsets", "edits_releases",
                "edits_turns", "edits_octaves", "edits_complete_words", "edits_parallel")
        summary = path.with_name("handoffs-summary.json")
        config.save_json(summary, [{k: row[k] for k in keys} for row in rows])
        print(f"Share results without audio or lyrics using {summary}")


def results(roots):
    for root in roots:
        print(config.load_song(root.name)["title"])
        for path in sorted(config.SONGS.glob("vab*/dist/build.json")):
            folder = path.parents[1]
            song = config.load_song(folder.name)
            if (song.get("vocal_test") or {}).get("source") != root.name:
                continue
            flags = playtests.for_song(folder)
            print(f"  {song['title']}  |  {len(flags)} saved moments")
            revision = check.vocals_hash(Chart.load(folder / CHART))
            for flag in sorted(flags, key=lambda r: r["at_s"]):
                minutes, seconds = divmod(flag["at_s"], 60)
                note = "" if flag["revision"] == revision else " (different or unknown chart)"
                print(f"    {minutes}:{seconds:02d}  {flag['part']}  {flag['issue']}{note}")


def run(args):
    from filelock import FileLock, Timeout

    try:
        paired = args.handoffs
        revision = args.revision or paired
        names = args.slugs or (TRIALS if revision else DEFAULTS)
        roots = [root for name in names if (root := resolve(name, optional=revision and not args.slugs))]
        if not roots:
            raise ComparisonError("No matching local projects. Specify the original song folder names.")
        if len(set(roots)) != len(roots):
            raise ComparisonError("Select each project only once.")
        if args.results:
            results(roots)
            return 0
        for root in roots:
            song = config.load_song(root.name)
            label = f"{REVISION} vs {CANDIDATE}" if paired else REVISION if revision else ", ".join(LABELS)
            print(f"{root.name}  |  {song['title']} by {song['artist']}  |  {label}")
        if args.plan:
            return 0
        with FileLock(str(config.ROOT / "queue.worker.lock"), timeout=0):
            if args.install_only:
                print("Checking saved builds only. No new analysis or builds.", flush=True)
                _, packages = compare(roots, install_only=True, revision=revision, paired=paired)
            else:
                if not args.project_only and not config.ONYX.is_file():
                    raise ComparisonError(f"Use the Windows factory checkout with Onyx and Magma at {config.ONYX}.")
                if not revision:
                    if find_spec("swift_f0") is None:
                        raise ComparisonError("Install Waldo's vocal-comparison extra first.")
                    for model in ("game", "rmvpe"):
                        if args.guided:
                            model_files.install(model)
                        model_files.require(model)
                rows, packages = compare(roots, args.project_only, revision=revision, paired=paired, guided=args.guided)
                report(rows)
            if not packages or not (args.guided or args.install_only):
                return 0
            print("Leave RB3 Deluxe idle at its main menu for FTP, or stay at the XMB for package installation.")
            print("Only new song folders will be added. Wait until transfers finish to refresh the library.")
            ip = config.load_config()["ps3"]["ip"]
            confirm = input(f"Type INSTALL to install up to {len(packages)} test packages on {ip}, or press Enter to stop: ")
            if confirm.strip() == "INSTALL":
                try:
                    install(packages, lambda: ps3.open_console(args),
                            after=report_beatles_locations if revision else None)
                except consolelock.ConsoleBusy as exc:
                    print(f"Installation stopped. {exc}. Nothing more was sent; "
                          "run the same launcher again to resume.")
                    return 1
            else:
                print("Saved locally. No console connection made.")
        return 0
    except Timeout:
        print("Close the running Songbook factory window before building comparisons. Restart it afterward.")
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, EOFError, ftplib.Error) as exc:
        print(f"Comparison stopped. {exc}")
    return 1
