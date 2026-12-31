"""Checks the song installers run first (`rb3f deploy`, Songbook approvals, batch_songs --install).

Never install a failed build: qa/report.json must exist without hard errors, the package must be
the one build.json describes, and the end-of-song check must pass. Songs whose audio stops
before the chart's [end] event hang the game at the end of the song, so that check is not
optional: the .mogg is read out of a copy of the very package that will be installed and
scripts/fix_mogg_end.py's ``inspect`` runs on it against a copy of the chart the package was built
from (songs/<slug>/onyx/notes.mid); only the verdict "OK" passes.
"""
from __future__ import annotations

import contextlib
import importlib.util
import shutil
import tempfile
import time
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
    # this checkout's script, not the data root's (they differ in a worktree)
    path = Path(__file__).resolve().parent.parent / "scripts" / "fix_mogg_end.py"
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


SWEEP_AFTER = 86400         # temp copies older than a day were left by a crash


def _work_dir() -> Path:
    """tmp/ under the project root, with leftovers of crashed checks (package-sized copies) swept."""
    work = config.ROOT / "tmp"
    work.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old in list(work.glob("checked_*")) + list(work.glob("endcheck_*")):
        try:
            if old.is_dir() and now - old.stat().st_mtime > SWEEP_AFTER:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass
    return work


def end_of_song(slug: str, pkg: Path | None = None, mid: Path | None = None) -> tuple[bool, str]:
    """(passed, verdict) for the package that will be installed, against the chart `mid`
    (default songs/<slug>/onyx/notes.mid). A verdict starting "DEFECT" is a property of the
    package; anything else ("could not run", a missing file) may pass another time."""
    sd = config.song_dir(slug)
    if pkg is None:
        try:
            pkg = sd / "dist" / config.load_json(sd / "dist" / "build.json")["pkg_file"]
        except (OSError, ValueError, KeyError):
            return False, "no build record"
    mid = Path(mid) if mid is not None else sd / "onyx" / "notes.mid"
    if not Path(pkg).is_file():
        return False, "package file missing"
    if not mid.is_file():
        return False, "onyx/notes.mid missing"
    tmp = Path(tempfile.mkdtemp(prefix="endcheck_", dir=str(_work_dir())))
    try:
        info = inspect_mogg(extract_mogg(Path(pkg), tmp), mid, tmp)
    except Exception as e:  # noqa: BLE001 - a check that cannot run is a failed check
        return False, f"could not run ({type(e).__name__})"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    verdict = str(info.get("verdict"))
    return verdict == "OK", verdict


class Refused(Exception):
    """The package must not be installed; `problems` says why.

    `sha256`: the package that was checked (None when the check stopped before that).
    `deterministic`: the same package would fail again (an end-of-song DEFECT); otherwise the
    failure may be temporary (Onyx missing, a locked file, a rebuild racing the check)."""

    def __init__(self, problems: list[str], sha256: str | None = None, deterministic: bool = False):
        super().__init__("; ".join(problems))
        self.problems, self.sha256, self.deterministic = problems, sha256, deterministic


@contextlib.contextmanager
def checked_package(slug: str, pkg: Path | None = None):
    """Yield (copy, sha256): a private copy of the package, checked, to install exactly as it is.

    The package and its chart (onyx/notes.mid) are copied first and every check runs on the
    copies, so a rebuild or a chart edit during a lock wait or the upload can never put an
    unchecked file on the console. The chart must be the one the package was built from
    (build.json `notes_mid_sha256`; builds made before that field existed: notes.mid must not be
    newer than the package). Raises Refused. Run it while holding the console lock, right before
    the install."""
    from rb3f.build import sha256_file

    out = qa_problems(slug) + package_problems(slug, verify_hash=False)
    if out:
        raise Refused(out)
    sd = config.song_dir(slug)
    info = config.load_json(sd / "dist" / "build.json")
    src = Path(pkg) if pkg is not None else sd / "dist" / info["pkg_file"]
    mid = sd / "onyx" / "notes.mid"
    tmp = Path(tempfile.mkdtemp(prefix="checked_", dir=str(_work_dir())))
    try:
        copy = tmp / src.name
        shutil.copyfile(src, copy)
        sha = sha256_file(copy)
        if sha != info.get("sha256"):
            raise Refused(["package changed since the build; rebuild it"], sha)
        if not mid.is_file():
            raise Refused(["onyx/notes.mid missing"], sha)
        mid_copy = tmp / "notes.mid"
        shutil.copyfile(mid, mid_copy)
        if info.get("notes_mid_sha256"):
            if sha256_file(mid_copy) != info["notes_mid_sha256"]:
                raise Refused(["the chart (onyx/notes.mid) changed since the build; rebuild it"], sha)
        elif mid.stat().st_mtime > src.stat().st_mtime:
            raise Refused(["onyx/notes.mid is newer than the package; rebuild it"], sha)
        ok, verdict = end_of_song(slug, copy, mid_copy)
        if not ok:
            raise Refused([f"end-of-song check failed ({verdict})"], sha, deterministic=verdict.startswith("DEFECT"))
        yield copy, sha
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def problems(slug: str, pkg: Path | None = None) -> list[str]:
    """Everything that blocks an install; empty means the song may go to the console."""
    try:
        with checked_package(slug, pkg):
            return []
    except Refused as e:
        return e.problems
