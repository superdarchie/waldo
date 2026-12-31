"""Checks every install runs first (Songbook approvals and scripts/batch_songs.py --install).

Never install a failed build: qa/report.json must exist without hard errors, the package must be
the one build.json describes, and the end-of-song check must pass. Songs whose audio stops
before the chart's [end] event hang the game at the end of the song, so that check is not
optional: the .mogg is read out of the very package that will be installed and
scripts/fix_mogg_end.py's ``inspect`` runs on it against songs/<slug>/onyx/notes.mid; only the
verdict "OK" passes.
"""
from __future__ import annotations

import importlib.util
import shutil
import tempfile
from pathlib import Path

from rb3f import config


def qa_problems(slug: str) -> list[str]:
    from rb3f.build import qa_hard_errors

    path = config.song_dir(slug) / "qa" / "report.json"
    if not path.is_file():
        return ["validation has not run (no qa/report.json)"]
    try:
        report = config.load_json(path)
    except ValueError:
        return ["qa/report.json is unreadable"]
    hard = qa_hard_errors(report)
    if report.get("ok") is not True or report.get("errors") != [] or hard:
        return [f"validation has {len(hard) or 'some'} hard error(s)"]
    return []


def package_problems(slug: str, verify_hash: bool = True) -> list[str]:
    """The package build.json describes exists (and, with verify_hash, is unchanged)."""
    sd = config.song_dir(slug)
    try:
        song = config.load_song(slug)
        info = config.load_json(sd / "dist" / "build.json")
    except (OSError, ValueError):
        return ["no build record (dist/build.json)"]
    stages = song.get("stages", {})
    if not all(stages.get(k, {}).get("done") for k in ("validate", "build")):
        return ["validate and build have not both finished"]
    if info.get("slug") != slug or not info.get("pkg_file"):
        return ["build record does not belong to this song"]
    pkg = sd / "dist" / info["pkg_file"]
    if not pkg.is_file():
        return ["package file missing"]
    if verify_hash:
        from rb3f.build import sha256_file

        if sha256_file(pkg) != info.get("sha256"):
            return ["package changed since the build; rebuild it"]
    return []


def _fix_mogg_end():
    path = config.ROOT / "scripts" / "fix_mogg_end.py"
    spec = importlib.util.spec_from_file_location("rb3f_fix_mogg_end", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def inspect_mogg(mogg: Path, mid: Path, work: Path) -> dict:
    """scripts/fix_mogg_end.py inspect (needs Onyx)."""
    return _fix_mogg_end().inspect(mogg, mid, work)


def extract_mogg(pkg: Path, dest: Path) -> Path:
    from rb3f.build import load_pkg_module

    p = load_pkg_module().Pkg(pkg)
    try:
        moggs = [it for it in p.items()
                 if not it["is_dir"] and it["name"].startswith("USRDIR/") and it["name"].endswith(".mogg")]
        if len(moggs) != 1:
            raise ValueError(f"expected one .mogg in the package, found {len(moggs)}")
        out = dest / "song.mogg"
        out.write_bytes(p.read_data(moggs[0]["offset"], moggs[0]["size"]))
        return out
    finally:
        p.f.close()


def end_of_song(slug: str, pkg: Path | None = None) -> tuple[bool, str]:
    """(passed, verdict) for the package that will be installed."""
    sd = config.song_dir(slug)
    if pkg is None:
        try:
            pkg = sd / "dist" / config.load_json(sd / "dist" / "build.json")["pkg_file"]
        except (OSError, ValueError, KeyError):
            return False, "no build record"
    mid = sd / "onyx" / "notes.mid"
    if not Path(pkg).is_file():
        return False, "package file missing"
    if not mid.is_file():
        return False, "onyx/notes.mid missing"
    work = config.ROOT / "tmp"
    work.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="endcheck_", dir=str(work)))
    try:
        info = inspect_mogg(extract_mogg(Path(pkg), tmp), mid, tmp)
    except Exception as e:  # noqa: BLE001 - a check that cannot run is a failed check
        return False, f"could not run ({type(e).__name__})"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    verdict = str(info.get("verdict"))
    return verdict == "OK", verdict


def problems(slug: str, pkg: Path | None = None) -> list[str]:
    """Everything that blocks an install; empty means the song may go to the console."""
    out = qa_problems(slug) + package_problems(slug)
    if out:
        return out
    ok, verdict = end_of_song(slug, pkg)
    return [] if ok else [f"end-of-song check failed ({verdict})"]
