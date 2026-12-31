"""`rb3f run <slug> [--from STAGE] [--through STAGE]` and the Sheets request callback.

Stages run in order through the *registered* command functions (the same argparse handlers
`python -m rb3f <stage> <slug>` uses, with their defaults): separate -> beats -> analyze ->
vocals -> sections -> chart -> validate -> build. `sections` re-runs section detection once
`analysis/vocals.json` exists (lyric repetition tells verse from chorus over the same chords;
`analyze` ran it without lyrics). Each stage's outcome is recorded in song.json
(`stages.<name>` = {done, at, notes}); the run stops at the first failure. A stage whose
module is not installed yet (e.g. vocals) is recorded as skipped and the run continues.

Hand-arranged songs (`chart/notes_*.md` or `chart/review.md`, `rb3f.audio.beats.arranged_markers`):
`beats` would move bar lines under the arrangement and a full `chart` would replace it, so both
are skipped (recorded as skipped, the run continues) unless `force_arranged` is given
(`rb3f run --force-arranged`, which also passes `--force-arranged` to `beats`).

Deployment to the console is never part of a run: `rb3f deploy <slug>` is a separate,
explicit step.
"""
from __future__ import annotations

import argparse
import contextlib
import filecmp
import importlib
import io
import sys
import time
import traceback
from pathlib import Path

STAGES = ["separate", "beats", "analyze", "vocals", "sections", "chart", "validate", "build"]
OPTIONAL = {"vocals"}            # skipped (not failed) when its module is missing
ARRANGED_GUARD = {"beats", "chart"}   # stages that would rebuild under a hand arrangement


def arranged(slug: str) -> list:
    """Marker files showing the song was hand-arranged on its current grid ([] if none)."""
    from rb3f import config

    try:
        from rb3f.audio.beats import arranged_markers
    except ImportError:                      # pragma: no cover - audio deps missing
        return []
    return list(arranged_markers(config.song_dir(slug)))


def _parser() -> argparse.ArgumentParser:
    from rb3f.cli import MODULES

    ap = argparse.ArgumentParser(prog="rb3f")
    sub = ap.add_subparsers(dest="cmd")
    for name in MODULES:
        if name == "rb3f.runner":
            continue
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name and e.name.startswith("rb3f"):
                continue
            raise
        if hasattr(mod, "register"):
            mod.register(sub)
    return ap


def _mark(slug: str, stage: str, done: bool, notes: str) -> None:
    from rb3f import config

    try:
        song = config.load_song(slug)
    except FileNotFoundError:
        return
    st = song.setdefault("stages", {})
    prev = st.get(stage, {})
    # keep the stage's own notes when it recorded success itself
    if done and prev.get("done") and prev.get("notes") and time.time() - _parse(prev.get("at")) < 120:
        notes = prev["notes"]
    st[stage] = {"done": done, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "notes": notes[:500]}
    config.save_song(slug, song)


def _parse(at) -> float:
    try:
        return time.mktime(time.strptime(at, "%Y-%m-%d %H:%M:%S"))
    except Exception:
        return 0.0


def run_stage(slug: str, stage: str, extra: list[str] | None = None, quiet: bool = False) -> tuple[bool, str]:
    """Run one stage through its registered handler. -> (ok, note)."""
    ap = _parser()
    choices = ap._subparsers._group_actions[0].choices if ap._subparsers else {}
    if stage not in choices:
        if stage in OPTIONAL:
            return True, "skipped: stage not implemented yet"
        return False, f"stage {stage!r} is not registered"
    args = ap.parse_args([stage, slug, *(extra or [])])
    buf = io.StringIO()
    t0 = time.time()
    try:
        with (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()):
            rc = args.func(args)
        rc = int(rc or 0)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int) and e.code:
            print(f"[{stage}] {e.code}", file=sys.stderr)
    except Exception as e:
        tb = traceback.format_exc(limit=6)
        print(tb, file=sys.stderr)
        return False, f"{type(e).__name__}: {e}"[:400]
    dt = time.time() - t0
    if rc != 0:
        return False, f"exit {rc} after {dt:.0f}s"
    return True, f"ok in {dt:.0f}s"


def run(slug: str, start: str | None = None, through: str | None = None, quiet: bool = False,
        progress=None, force_arranged: bool = False) -> dict:
    i0 = STAGES.index(start) if start else 0
    i1 = STAGES.index(through) if through else len(STAGES) - 1
    if i1 < i0:
        raise ValueError("--through comes before --from")
    out = {"slug": slug, "stages": {}, "ok": True}
    marks = arranged(slug)
    for stage in STAGES[i0:i1 + 1]:
        if progress:
            progress(stage)
        print(f"[run] {slug}: {stage}")
        if stage in ARRANGED_GUARD and marks and not force_arranged:
            note = (f"skipped: hand-arranged ({', '.join(marks)}); a new {stage} would replace the "
                    "arrangement (use the partial chart runs, or --force-arranged)")
            print(f"[run] {slug}: {stage} {note}")
            out["stages"][stage] = {"ok": True, "note": note}     # the stage's own record is kept
            continue
        extra = ["--force-arranged"] if stage == "beats" and marks and force_arranged else None
        ok, note = run_stage(slug, stage, extra=extra, quiet=quiet)
        out["stages"][stage] = {"ok": ok, "note": note}
        _mark(slug, stage, ok, note if not ok or note.startswith("skipped") else note)
        if not ok:
            out["ok"] = False
            out["failed"] = stage
            print(f"[run] {slug}: {stage} FAILED ({note}); stopping")
            break
    _mark(slug, "run", out["ok"], ("stopped at " + out["failed"]) if not out["ok"] else
          f"{STAGES[i0]}..{STAGES[i1]} ok")
    return out


# ============================================================================ Sheets callback
STATUS_FOR = {"separate": "Separating", "beats": "Analyzing", "analyze": "Analyzing", "vocals": "Analyzing",
              "sections": "Analyzing", "chart": "Charting", "validate": "Charting", "build": "Building"}


def run_request(title, artist: str | None = None, audio_path: str | None = None, target_vocals=None,
                progress=None, vocal_gender: str | None = None, **kw) -> dict:
    """Pipeline callback for rb3f.sheets (see the protocol at the top of sheets.py).

    Called either as `run_request(title, artist, audio_path, target_vocals, progress)` or, as
    `sheets.default_process_request` does, with the whole row dict as the only argument.
    Ingests the file into a new song folder, or continues an unfinished folder that an earlier
    queue request created (`slug` in the row, or the one songs/ project with this title and
    artist), runs separate .. build and stops: deployment to the console is a separate explicit
    step. Never touches a project the queue did not create or a hand-arranged one.
    """
    from rb3f import catalog, config, intake
    from rb3f.validate import qa_summary

    genre = kw.get("genre")
    given = kw.get("slug")
    if isinstance(title, dict):
        genre = title.get("genre")
        row = title
        title, artist = row.get("title"), row.get("artist")
        audio_path = row.get("audio_path")
        target_vocals = row.get("target_vocals")
        progress = row.get("progress")
        vocal_gender = row.get("vocal_gender")
        given = row.get("slug")

    def prog(status, note=""):
        if progress:
            try:
                progress(status, note)
            except Exception:
                pass

    res = {"ok": False, "slug": given or "", "shortname": "", "qa_summary": ""}
    try:
        if not given:
            found = catalog.factory_songs(title, artist)
            if len(found) > 1:
                raise ValueError("Several songs/ projects match this request; nothing was changed.")
            given = found[0] if found else None
        existing = bool(given)
        slug = given or catalog.unique_slug(title, artist)
        res["slug"] = slug
        sd = config.song_dir(slug)
        if existing:
            if not (sd / "song.json").is_file():
                raise ValueError(f"songs/{slug} not found")
            song = config.load_song(slug)
            # Only the queue's own unfinished projects are continued; the owner's songs (and every
            # hand-arranged one) are left exactly as they are.
            if song.get("request_origin") != "queue" or catalog.arranged(slug):
                raise ValueError(f"songs/{slug} already exists and was left unchanged.")
        else:
            from rb3f.audio.ingest import new_song
            from rb3f.sheets import inferred_artist

            credit = artist or inferred_artist(Path(audio_path), title)
            slug = new_song(audio_path, title, credit, slug=slug, genre=genre or None,
                            vocal_gender=vocal_gender or None, cover=intake.uploaded_cover(Path(audio_path))) or slug
            res["slug"] = slug
            song = config.load_song(slug)
            song["request_origin"] = "queue"
            config.save_song(slug, song)
        song = config.load_song(slug)
        if any(catalog._key(song.get(k)) != catalog._key(v) for k, v in (("title", title), ("artist", artist)) if v):
            raise ValueError(f"Name collision with another project in songs/{slug}. Choose a distinct title.")
        if existing and song.get("source_file") and audio_path and Path(audio_path).is_file():
            previous = sd / song["source_file"]
            if previous.is_file() and not filecmp.cmp(previous, audio_path, shallow=False):
                raise ValueError(f"songs/{slug} uses another recording. Choose a distinct title for a new version.")
        changed = False
        if genre and not song.get("genre"):
            song["genre"] = genre
            changed = True
        if target_vocals:
            song["target_vocals"] = int(target_vocals)
            changed = True
        if vocal_gender:
            from rb3f.audio.ingest import set_vocal_gender

            changed = set_vocal_gender(song, vocal_gender) or changed
        if changed:
            config.save_song(slug, song)
        done = song.get("stages", {})
        start = None
        for st in STAGES:
            if st == "sections" and done.get("chart", {}).get("done"):
                continue          # charted before the sections step existed: not a reason to re-chart
            if not done.get(st, {}).get("done"):
                start = st
                break
        start = start or "validate"  # never regenerate a finished chart on a duplicate request
        prog(STATUS_FOR.get(start, "Separating"), f"starting at {start}")
        out = run(slug, start=start, through="build", quiet=True,
                  progress=lambda st: prog(STATUS_FOR.get(st, "Charting"), st))
        rep = None
        rp = config.song_dir(slug) / "qa" / "report.json"
        if rp.exists():
            rep = config.load_json(rp)
            res["qa_summary"] = qa_summary(rep)
        if not out["ok"]:
            failed = out.get("failed")
            if failed == "validate":
                res["status"] = "QA Failed"
                prog("QA Failed", res["qa_summary"])
            else:
                res["status"] = "Error"
                note = out["stages"].get(failed, {}).get("note", "")
                res["qa_summary"] = (res["qa_summary"] + "; " if res["qa_summary"] else "") + f"{failed}: {note}"
                prog("Error", res["qa_summary"])
            return res
        from rb3f.catalog import built_record

        build = config.load_json(sd / "dist" / "build.json")
        if not (sd / "dist" / build["pkg_file"]).is_file():
            raise ValueError("Build did not produce a package")
        res.update(built_record(slug, config.load_song(slug), build))
        res.update(ok=True, status="Built")
        prog("Built", res["qa_summary"] + " (deploy is a separate step)")
        return res
    except SystemExit as e:
        res["status"] = "Error"
        res["qa_summary"] = str(e.code)[:300]
        prog("Error", res["qa_summary"])
        return res
    except Exception as e:
        res["status"] = "Error"
        res["qa_summary"] = f"{type(e).__name__}: {e}"[:300]
        prog("Error", res["qa_summary"])
        return res


def _cmd(a) -> int:
    out = run(a.slug, start=a.from_stage, through=a.through, force_arranged=a.force_arranged)
    print("[run] " + " ".join(f"{k}:{'ok' if v['ok'] else 'FAIL'}"
                              + (" (skipped)" if v.get("note", "").startswith("skipped") else "")
                              for k, v in out["stages"].items()))
    return 0 if out["ok"] else 1


def register(sub) -> None:
    p = sub.add_parser("run", help="run the pipeline stages " + " -> ".join(STAGES) + " in order (never deploys)")
    p.add_argument("slug")
    p.add_argument("--from", dest="from_stage", choices=STAGES)
    p.add_argument("--through", choices=STAGES)
    p.add_argument("--force-arranged", action="store_true",
                   help="also rebuild the beat grid and the whole chart of a hand-arranged song (replaces the "
                        "arrangement)")
    p.set_defaults(func=_cmd)
