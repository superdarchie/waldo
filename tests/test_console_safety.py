"""The shared console lock, the pre-install checks and the commands that use them. No PS3."""
import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rb3f import build, config, consolelock, installcheck, ps3

DEV = Path(__file__).resolve().parent.parent


@pytest.fixture
def root(tmp_path, monkeypatch):
    for key in ("ROOT", "SONGS", "CORPUS", "INPUT", "DIST", "CONFIG_FILE"):
        monkeypatch.setattr(config, key, tmp_path if key == "ROOT" else tmp_path / key.lower())
    return tmp_path


def load_batch():
    import sys

    path = list(sys.path)
    spec = importlib.util.spec_from_file_location("batch_songs_under_test", DEV / "scripts" / "batch_songs.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = path
    return mod


@pytest.fixture
def fast_claim(monkeypatch):
    real = consolelock.claim_ftp
    monkeypatch.setattr(consolelock, "claim_ftp", lambda **kw: real(quiet_seconds=0, give_up_after=0, poll=0.01))


def test_batch_script_and_package_share_one_lock():
    """scripts/batch_songs.py takes its lock, flag and helpers from rb3f.consolelock, and its
    own ROOT is the same folder as the package's (R:/ on the factory PC)."""
    bs = load_batch()
    assert bs.INSTALL_LOCK == consolelock.install_lock_path() == config.ROOT / "tmp" / "ps3_install.lock"
    assert bs.FTP_PAUSE_FLAG == consolelock.pause_flag_path() == config.ROOT / "tmp" / "ps3_ftp_pause.flag"
    assert bs.SCAN_TMP == consolelock.scan_tmp_path() == config.ROOT / "tmp" / "scan_moggs"
    assert bs.take_install_lock is consolelock.take_install_lock and bs.claim_ftp is consolelock.claim_ftp
    assert Path(bs.ROOT).resolve() == Path(config.ROOT).resolve()
    assert bs.installcheck is installcheck


def test_lock_semantics(root):
    lock = consolelock.install_lock_path()
    assert consolelock.take_install_lock(give_up_after=0)
    assert lock.is_dir() and consolelock.install_locked()
    t0 = time.time()
    assert not consolelock.take_install_lock(give_up_after=0)             # no wait
    assert not consolelock.take_install_lock(give_up_after=0.2, poll=0.05)
    assert time.time() - t0 < 2
    old = time.time() - consolelock.STALE_AFTER - 5                        # left over from a crash
    os.utime(lock, (old, old))
    assert not consolelock.install_locked()
    assert consolelock.take_install_lock(give_up_after=0)
    consolelock.touch_install_lock()
    assert consolelock.install_locked()
    consolelock.release_install_lock()
    assert not lock.exists()


def test_claim_ftp_waits_for_readers_and_reports_who_made_the_flag(root):
    scan = consolelock.scan_tmp_path()
    scan.mkdir(parents=True)
    (scan / "busy.mogg").touch()
    t0 = time.time()
    assert consolelock.claim_ftp(quiet_seconds=0, give_up_after=0.3, poll=0.05) is True
    assert time.time() - t0 >= 0.3 and consolelock.ftp_paused()              # waited for the reader
    assert consolelock.claim_ftp(quiet_seconds=0, give_up_after=0, poll=0.05) is False   # someone else's flag
    (scan / "busy.mogg").unlink()
    consolelock.pause_flag_path().unlink()


def test_console_link_and_polite_read(root):
    with consolelock.console_link(wait=0, quiet_seconds=0):
        assert consolelock.install_locked() and consolelock.ftp_paused()
        with pytest.raises(consolelock.ConsoleBusy):
            with consolelock.console_link(wait=0, quiet_seconds=0):
                pass
        with pytest.raises(consolelock.ConsoleBusy):
            with consolelock.polite_read():
                pass
    assert not consolelock.install_locked() and not consolelock.ftp_paused()
    # a flag raised by a long job (ps3_upload_repairs.py) stays up after an install inside it
    consolelock.pause_flag_path().touch()
    with consolelock.console_link(wait=0, quiet_seconds=0):
        pass
    assert consolelock.ftp_paused()
    with pytest.raises(consolelock.ConsoleBusy):
        with consolelock.polite_read():
            pass
    assert not consolelock.install_locked()


class Recorder:
    """A console that records use; it must only ever be used under the lock."""
    def __init__(self):
        self.ops = []

    def __getattr__(self, name):
        def op(*a, **kw):
            self.ops.append((name, consolelock.install_locked()))
            return [] if name == "listdir" else None
        return op


def cli(*args):
    from rb3f.runner import _parser

    return _parser().parse_args(list(args))


def test_rb3f_deploy_and_library_take_the_lock(root, monkeypatch, fast_claim):
    con = Recorder()
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    seen = []
    monkeypatch.setattr(ps3, "deploy", lambda slug, con=None, **kw: seen.append(consolelock.install_locked()) or {})
    assert ps3.cmd_deploy(cli("deploy", "x", "--wait", "0")) == 0 and seen == [True]
    assert not consolelock.install_locked() and not consolelock.ftp_paused()
    assert ps3.cmd_library(cli("library", "--dry-run", "--wait", "0")) == 0
    assert con.ops and all(locked for _, locked in con.ops)
    # another job holds the console: nothing is opened, the command reports it
    consolelock.install_lock_path().mkdir(parents=True)
    con.ops.clear()
    seen.clear()
    assert ps3.cmd_deploy(cli("deploy", "x", "--wait", "0")) == 1
    assert ps3.cmd_library(cli("library", "--wait", "0")) == 1
    assert not seen and not con.ops and not (config.CORPUS / "library.json").exists()
    # --dry-run deploy and --fake rehearsals never touch the real console, so they need no lock
    monkeypatch.setattr(ps3, "deploy", lambda slug, con=None, **kw: seen.append(con) or {})
    assert ps3.cmd_deploy(cli("deploy", "x", "--dry-run", "--wait", "0")) == 0 and seen == [None]


def test_sync_library_never_opens_the_console(root, monkeypatch):
    from rb3f import sheets

    monkeypatch.setattr(ps3, "FtpConsole", lambda *a, **kw: pytest.fail("no console access"))
    monkeypatch.setattr(ps3, "open_console", lambda *a, **kw: pytest.fail("no console access"))
    client = sheets.make_client(force_local=True, quiet=True)
    client.ensure_layout()
    assert client.sync_library()["added"] == 0


# ----------------------------------------------------------------------------- pre-install checks
def finished(slug="tune", qa=None):
    sd = config.song_dir(slug)
    stages = {k: {"done": True} for k in ("validate", "build")}
    config.save_song(slug, {"slug": slug, "title": "Tune", "artist": "Band", "stages": stages})
    config.save_json(sd / "qa/report.json", qa if qa is not None else {"ok": True, "errors": []})
    pkg = sd / "dist" / f"{slug}.pkg"
    pkg.parent.mkdir(parents=True)
    pkg.write_bytes(b"package")
    config.save_json(sd / "dist/build.json", {"slug": slug, "pkg_file": pkg.name, "sha256": build.sha256_file(pkg),
                                              "magma": "require", "shortname": slug})
    (sd / "onyx").mkdir()
    (sd / "onyx/notes.mid").write_bytes(b"MThd")
    return sd


class FakePkg:
    def __init__(self, path):
        self.f = open(path, "rb")

    def items(self):
        return [{"name": "USRDIR/OTUNE/songs/tune/tune.mogg", "offset": 0, "size": 7, "is_dir": False}]

    def read_data(self, offset, size):
        return b"mogg123"


@pytest.mark.parametrize("verdict", ["OK", "DEFECT: audio stops 2.00s before [end]", "crash"])
def test_end_of_song_check_reads_the_mogg_inside_the_package(root, monkeypatch, verdict):
    finished()
    monkeypatch.setattr(build, "load_pkg_module", lambda: SimpleNamespace(Pkg=FakePkg))
    seen = []

    def inspect(mogg, mid, work):
        seen.append((mogg.read_bytes(), mid.name))
        if verdict == "crash":
            raise RuntimeError("onyx missing")
        return {"verdict": verdict}

    monkeypatch.setattr(installcheck, "inspect_mogg", inspect)
    ok, why = installcheck.end_of_song("tune")
    assert seen == [(b"mogg123", "notes.mid")] and ok is (verdict == "OK")
    assert installcheck.problems("tune") == ([] if ok else [f"end-of-song check failed ({why})"])
    assert not list((config.ROOT / "tmp").glob("endcheck_*"))              # temp copy removed


@pytest.mark.parametrize("qa", [{"ok": False, "errors": [{"rule": "x"}]}, {"ok": True, "errors": [], "hard_errors": ["y"]},
                                None])
def test_failed_validation_blocks_install_before_the_end_check(root, monkeypatch, qa):
    sd = finished(qa=qa or {"ok": True, "errors": []})
    if qa is None:
        (sd / "qa/report.json").unlink()
    monkeypatch.setattr(installcheck, "end_of_song", lambda *a, **kw: pytest.fail("not reached"))
    assert installcheck.problems("tune")


def test_batch_install_refuses_a_failed_check_and_never_takes_the_console(root, monkeypatch):
    bs = load_batch()
    monkeypatch.setattr(bs, "ROOT", root)
    finished()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None: (False, "DEFECT: no end-of-stream page"))
    monkeypatch.setattr(bs.subprocess, "run", lambda *a, **kw: pytest.fail("no install"))
    out = bs.install("tune")
    assert out.startswith("built, NOT installed (end-of-song check failed") and not consolelock.install_locked()
    config.save_json(config.song_dir("tune") / "qa/report.json", {"ok": False, "errors": [{"rule": "x"}]})
    assert "validation" in bs.install("tune")


def test_real_package_end_check(monkeypatch, tmp_path):
    """On the factory PC: the check on a real built package (read-only; temp files in tmp_path)."""
    real = config.SONGS / "_buildtest_song1"
    if not ((real / "dist/build.json").is_file() and (real / "onyx/notes.mid").is_file() and config.ONYX.is_file()):
        pytest.skip("no built test song / Onyx on this machine")
    monkeypatch.setattr(config, "ROOT", DEV)                   # this checkout's scripts/ps3_pkg.py + fix_mogg_end.py
    info = json.loads((real / "dist/build.json").read_text(encoding="utf-8"))
    mogg = installcheck.extract_mogg(real / "dist" / info["pkg_file"], tmp_path)
    assert mogg.stat().st_size > 1000
    result = installcheck.inspect_mogg(mogg, real / "onyx/notes.mid", tmp_path)
    assert result["verdict"] == "OK" or result["verdict"].startswith("DEFECT")
