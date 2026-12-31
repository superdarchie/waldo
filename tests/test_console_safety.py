"""The shared console lock, the pre-install checks and the commands that use them. No PS3."""
import importlib.util
import json
import os
import subprocess
import sys
import threading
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


@pytest.fixture
def fast(monkeypatch):
    """Short heartbeat and no 20-second reader wait, for tests."""
    monkeypatch.setattr(consolelock, "HEARTBEAT", 0.05)
    real = consolelock.console_link
    monkeypatch.setattr(consolelock, "console_link",
                        lambda wait=0, quiet_seconds=0, claim_wait=1, poll=0.01: real(wait, 0, claim_wait, poll))


def load_batch():
    path = list(sys.path)
    spec = importlib.util.spec_from_file_location("batch_songs_under_test", DEV / "scripts" / "batch_songs.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = path
    return mod


def run_py(code, cwd, *args, env=None):
    return subprocess.run([sys.executable, "-I", "-c", code, *args], cwd=str(cwd), capture_output=True, text=True,
                          timeout=120, env=env)


# ----------------------------------------------------------------------------- the scripts load this checkout
def test_scripts_load_their_own_checkout_from_any_folder(tmp_path):
    """Run from elsewhere, scripts/batch_songs.py and the PS3 scripts import THIS checkout's rb3f,
    not the data root's (R:\\rb3f), even though their data ROOT is R:/."""
    r = subprocess.run([sys.executable, "-I", str(DEV / "scripts" / "batch_songs.py"), "--help"],
                       cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "--install" in r.stdout, r.stderr
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import ps3_upload_repairs, ps3_fetch_friend, ps3_scan_endings, ps3_install_folder, ps3_replace_file, "
            "ps3_mirror, ps3_rb3dx, batch_songs, rb3f; print(rb3f.__file__)")
    r = run_py(code, tmp_path, str(DEV / "scripts"))
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip()).resolve().parent.parent == DEV.resolve()


def test_batch_script_uses_the_package_lock():
    bs = load_batch()
    assert bs.consolelock is consolelock and bs.installcheck is installcheck
    assert Path(bs.CODE).resolve() == DEV.resolve()
    assert not hasattr(bs, "INSTALL_LOCK") and not hasattr(bs, "take_install_lock")   # no second implementation


# ----------------------------------------------------------------------------- the lock
def test_owner_token_and_release_only_by_the_owner(root):
    held = consolelock.take(wait=0)
    assert held and consolelock.install_locked()
    owner = consolelock.owner()
    assert owner["pid"] == os.getpid() and owner["token"] == held.token
    assert consolelock.take(wait=0) is None                            # no wait when busy
    stranger = consolelock.Held("0" * 16)
    assert stranger.release() is False and consolelock.install_lock_path().is_dir()
    assert held.release() is True and not consolelock.install_lock_path().exists()
    assert held.release() is False                                     # twice is harmless


def test_heartbeat_keeps_a_live_holder_from_looking_stale(root, monkeypatch):
    monkeypatch.setattr(consolelock, "HEARTBEAT", 0.05)
    with consolelock.install_lock(wait=0) as held:
        old = time.time() - consolelock.STALE_AFTER - 60
        os.utime(consolelock.install_lock_path(), (old, old))
        for _ in range(100):
            if consolelock.install_locked():
                break
            time.sleep(0.02)
        assert consolelock.install_locked()
        assert consolelock.take(wait=0) is None and held.ours()           # so nobody takes it over


def test_a_dead_holders_lock_is_taken_over_by_exactly_one_waiter(root):
    lock = consolelock.install_lock_path()
    lock.mkdir(parents=True)
    (lock / consolelock.OWNER).write_text(json.dumps({"pid": 1, "token": "dead"}), encoding="utf-8")
    old = time.time() - consolelock.STALE_AFTER - 60
    os.utime(lock, (old, old))
    got, start = [], threading.Barrier(6)

    def waiter():
        start.wait()
        got.append(consolelock.take(wait=0.5, poll=0.01))

    threads = [threading.Thread(target=waiter) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    winners = [h for h in got if h is not None]
    assert len(winners) == 1 and consolelock.owner()["token"] == winners[0].token
    winners[0].release()
    assert not list(lock.parent.glob("ps3_install.lock*"))             # no leftovers


def test_child_process_reuses_the_parents_lock(root, fast):
    child = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
             "from rb3f import config, consolelock; config.ROOT = Path(sys.argv[2]); "
             "exec('try:\\n with consolelock.console_link(wait=0, quiet_seconds=0):\\n  print(\"child in\")\\n"
             "except consolelock.ConsoleBusy:\\n print(\"busy\")')")
    with consolelock.console_link():
        token = consolelock.owner()["token"]
        assert os.environ[consolelock.ENV] == token
        r = run_py(child, root, str(DEV), str(root))
        assert r.stdout.strip() == "child in", r.stderr
        assert consolelock.owner()["token"] == token and consolelock.ftp_paused()   # the child left them alone
        env = {k: v for k, v in os.environ.items() if k != consolelock.ENV}
        r = run_py(child, root, str(DEV), str(root), env=env)
        assert r.stdout.strip() == "busy"                               # without the token it must wait
    assert consolelock.ENV not in os.environ and not consolelock.install_locked()


# ----------------------------------------------------------------------------- pause flags
def test_flag_is_removed_when_the_reader_wait_is_interrupted(root, monkeypatch):
    def interrupted(*a):
        assert consolelock.ftp_paused()
        raise KeyboardInterrupt

    monkeypatch.setattr(consolelock, "_readers_quiet", interrupted)
    with pytest.raises(KeyboardInterrupt):
        with consolelock.console_link(wait=0):
            pytest.fail("not reached")
    assert not consolelock.ftp_paused() and not consolelock.install_lock_path().exists()
    assert not list((root / "tmp").glob("ps3_ftp_pause*"))


def test_an_install_does_not_proceed_when_readers_stay_busy(root):
    scan = consolelock.scan_tmp_path()
    scan.mkdir(parents=True)
    (scan / "busy.mogg").touch()
    with pytest.raises(consolelock.ConsoleBusy):
        with consolelock.console_link(wait=0, quiet_seconds=0, claim_wait=0.2, poll=0.02):
            pytest.fail("installed while a reader was transferring")
    assert not consolelock.ftp_paused() and not consolelock.install_locked()


def test_flags_have_owners_heartbeats_and_go_stale(root, monkeypatch):
    monkeypatch.setattr(consolelock, "HEARTBEAT", 0.05)
    with consolelock.pause_readers(quiet_seconds=0) as a:
        with consolelock.pause_readers(quiet_seconds=0):
            pass
        assert consolelock.ftp_paused()                                 # B leaving does not drop A's flag
        mine = root / "tmp" / f"ps3_ftp_pause.{a}.flag"
        old = time.time() - consolelock.STALE_AFTER - 60
        os.utime(mine, (old, old))
        for _ in range(100):
            if consolelock.ftp_paused(ignore=None) and time.time() - mine.stat().st_mtime < 5:
                break
            time.sleep(0.02)
        assert time.time() - mine.stat().st_mtime < 5                    # refreshed while held
    assert not consolelock.ftp_paused() and not consolelock.pause_flag_path().exists()
    # a flag whose holder died stops counting once it is no longer refreshed
    dead = root / "tmp" / "ps3_ftp_pause.dead.flag"
    dead.write_text('{"pid": 1}', encoding="utf-8")
    assert consolelock.ftp_paused()
    old = time.time() - consolelock.STALE_AFTER - 60
    os.utime(dead, (old, old))
    assert not consolelock.ftp_paused()
    # an older tool's own flag (shared name, no mark) counts while it is fresh
    consolelock.pause_flag_path().touch()
    assert consolelock.ftp_paused()
    with consolelock.pause_readers(quiet_seconds=0):
        pass
    assert consolelock.pause_flag_path().exists()                       # not ours to remove


def test_polite_read_skips_busy_rounds_and_takes_over_only_dead_locks(root):
    with consolelock.pause_readers(quiet_seconds=0):
        with pytest.raises(consolelock.ConsoleBusy):
            with consolelock.polite_read(quiet_seconds=0):
                pass
    with consolelock.install_lock(wait=0):
        with pytest.raises(consolelock.ConsoleBusy):
            with consolelock.polite_read(quiet_seconds=0):
                pass
    lock = consolelock.install_lock_path()
    lock.mkdir()
    old = time.time() - consolelock.STALE_AFTER - 60
    os.utime(lock, (old, old))                                          # a crashed run's lock
    with consolelock.polite_read(quiet_seconds=0):
        assert consolelock.owner()["pid"] == os.getpid()
    assert not lock.exists()


def test_readers_give_way_to_a_waiting_installer(root):
    closed = []
    session = consolelock.ReaderSession(on_release=lambda: closed.append(1), poll=0.01, say=lambda *a: None)
    session.ensure()
    assert consolelock.owner()["pid"] == os.getpid()
    con = consolelock.PoliteConsole(SimpleNamespace(listdir=lambda p: [], close=lambda: None))
    got = []
    waiter = threading.Thread(target=lambda: got.append(consolelock.take(wait=5, poll=0.01)))
    waiter.start()
    for _ in range(300):
        if consolelock.waiters():
            break
        time.sleep(0.01)
    assert consolelock.waiters()
    with pytest.raises(consolelock.ConsoleBusy):                        # the Songbook scan stops too
        con.listdir("/")
    back = threading.Thread(target=session.ensure)                      # the reader yields, then waits
    back.start()
    waiter.join(5)
    assert got and got[0] is not None and closed == [1]
    got[0].release()
    back.join(5)
    assert session.held is not None and session.held.ours()
    session.release()
    assert not consolelock.install_lock_path().exists()


# ----------------------------------------------------------------------------- commands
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


def finished(slug="tune", qa=None):
    sd = config.song_dir(slug)
    stages = {k: {"done": True} for k in ("validate", "build")}
    config.save_song(slug, {"slug": slug, "title": "Tune", "artist": "Band", "stages": stages})
    config.save_json(sd / "qa/report.json", qa if qa is not None else {"ok": True, "errors": []})
    pkg = sd / "dist" / f"{slug}.pkg"
    pkg.parent.mkdir(parents=True, exist_ok=True)
    pkg.write_bytes(b"package")
    config.save_json(sd / "dist/build.json", {"slug": slug, "pkg_file": pkg.name, "sha256": build.sha256_file(pkg),
                                              "magma": "require", "shortname": slug})
    (sd / "onyx").mkdir(exist_ok=True)
    (sd / "onyx/notes.mid").write_bytes(b"MThd")
    return sd


def test_rb3f_deploy_and_library_take_the_lock_and_run_the_checks(root, monkeypatch, fast):
    finished()
    con = Recorder()
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None: (True, "OK"))
    seen = []

    def deploy(slug, con=None, pkg=None, expect_sha256=None, **kw):
        seen.append((consolelock.install_locked(), Path(pkg).read_bytes(), expect_sha256))
        return {}

    monkeypatch.setattr(ps3, "deploy", deploy)
    sha = build.sha256_file(config.song_dir("tune") / "dist/tune.pkg")
    assert ps3.cmd_deploy(cli("deploy", "tune", "--wait", "0")) == 0
    assert seen == [(True, b"package", sha)]                         # the checked copy, under the lock
    assert not consolelock.install_locked() and not consolelock.ftp_paused()
    assert ps3.cmd_library(cli("library", "--dry-run", "--wait", "0")) == 0
    assert con.ops and all(locked for _, locked in con.ops)
    # failed checks: nothing is opened
    seen.clear()
    con.ops.clear()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None: (False, "DEFECT: audio stops early"))
    assert ps3.cmd_deploy(cli("deploy", "tune", "--wait", "0")) == 1 and not seen and not con.ops
    config.save_json(config.song_dir("tune") / "qa/report.json", {"ok": False, "errors": [{"rule": "x"}]})
    assert ps3.cmd_deploy(cli("deploy", "tune", "--wait", "0")) == 1 and not seen
    # another job holds the console: nothing is opened, the command reports it
    with consolelock.install_lock(wait=0, export=False):
        assert ps3.cmd_deploy(cli("deploy", "tune", "--wait", "0")) == 1
        assert ps3.cmd_library(cli("library", "--wait", "0")) == 1
    assert not seen and not con.ops and not (config.CORPUS / "library.json").exists()
    # --dry-run deploy never touches the console, so it needs no lock
    monkeypatch.setattr(ps3, "deploy", lambda slug, con=None, **kw: seen.append(con) or {})
    assert ps3.cmd_deploy(cli("deploy", "tune", "--dry-run", "--wait", "0")) == 0 and seen == [None]


def test_deploy_installs_only_the_checked_package(root, monkeypatch):
    sd = finished()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None: (True, "OK"))
    with installcheck.checked_package("tune") as (copy, sha):
        (sd / "dist/tune.pkg").write_bytes(b"rebuilt meanwhile")       # a rebuild during the lock wait
        assert copy.read_bytes() == b"package"
        with pytest.raises(ps3.DeployError, match="changed since it was checked"):
            ps3.deploy("tune", con=Recorder(), pkg=copy, expect_sha256="0" * 64)
        config.save_json(sd / "dist/build.json", dict(config.load_json(sd / "dist/build.json"), sha256="1" * 64))
        with pytest.raises(ps3.DeployError, match="does not match build.json"):
            ps3.deploy("tune", con=Recorder(), pkg=copy, expect_sha256=sha)


def test_sync_library_never_opens_the_console(root, monkeypatch):
    from rb3f import sheets

    monkeypatch.setattr(ps3, "FtpConsole", lambda *a, **kw: pytest.fail("no console access"))
    monkeypatch.setattr(ps3, "open_console", lambda *a, **kw: pytest.fail("no console access"))
    client = sheets.make_client(force_local=True, quiet=True)
    client.ensure_layout()
    assert client.sync_library()["added"] == 0


# ----------------------------------------------------------------------------- pre-install checks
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
    assert not list((config.ROOT / "tmp").glob("endcheck_*")) and not list((config.ROOT / "tmp").glob("checked_*"))


@pytest.mark.parametrize("qa", [{"ok": False, "errors": [{"rule": "x"}]}, {"ok": True, "errors": [], "hard_errors": ["y"]},
                                None])
def test_failed_validation_blocks_install_before_the_end_check(root, monkeypatch, qa):
    sd = finished(qa=qa or {"ok": True, "errors": []})
    if qa is None:
        (sd / "qa/report.json").unlink()
    monkeypatch.setattr(installcheck, "end_of_song", lambda *a, **kw: pytest.fail("not reached"))
    assert installcheck.problems("tune")


def test_batch_install_checks_under_the_lock_and_installs_the_checked_copy(root, monkeypatch, fast):
    bs = load_batch()
    monkeypatch.setattr(bs, "ROOT", root)
    sd = finished()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None: (False, "DEFECT: no end-of-stream page"))
    monkeypatch.setattr(bs.subprocess, "run", lambda *a, **kw: pytest.fail("no install"))
    out = bs.install("tune")
    assert out.startswith("built, NOT installed (end-of-song check failed") and not consolelock.install_locked()
    assert not consolelock.ftp_paused()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None: (True, "OK"))
    calls = []

    def run(cmd, **kw):
        calls.append((consolelock.install_locked(), os.environ.get(consolelock.ENV), Path(cmd[cmd.index("--pkg") + 1])))
        return SimpleNamespace(returncode=0, stdout="song folder OTUNE is on the console", stderr="")

    monkeypatch.setattr(bs.subprocess, "run", run)
    assert bs.install("tune") == "ok, installed tune_v1.pkg"
    (locked, token, pkg), = calls
    assert locked and token and pkg.read_bytes() == (sd / "dist/tune.pkg").read_bytes()
    assert not consolelock.install_locked()
    config.save_json(sd / "qa/report.json", {"ok": False, "errors": [{"rule": "x"}]})
    assert "validation" in bs.install("tune")


def test_windows_device_names_never_become_folders(root):
    from rb3f import catalog

    for title in ("CON", "nul", "Aux", "com1", "LPT9", "prn"):
        assert catalog.unique_slug(title) == title.lower() + "_song"
    assert catalog.unique_slug("Console") == "console" and catalog.safe_slug("con") == "con_song"
    src = root / "take.wav"
    import wave
    with wave.open(str(src), "wb") as fp:
        fp.setparams((1, 2, 8000, 0, "NONE", ""))
        fp.writeframes(bytes(16000))
    from rb3f.audio.ingest import new_song
    assert new_song(str(src), "Nul", "") == "nul_song" and (config.SONGS / "nul_song" / "song.json").is_file()


REAL_ROOT = Path("R:/") if (os.path.exists("R:/rb3f") and os.path.exists("R:/docs")) else DEV


def test_every_test_gets_a_private_root():
    assert Path(config.ROOT) != REAL_ROOT and not consolelock.tmp_dir().is_relative_to(REAL_ROOT)
    assert not config.SONGS.is_relative_to(REAL_ROOT) and not config.CONFIG_FILE.is_relative_to(REAL_ROOT)


@pytest.mark.real_data
def test_real_package_end_check(monkeypatch, tmp_path):
    """On the factory PC: the check on a real built package (read-only; temp files in tmp_path)."""
    assert not consolelock.tmp_dir().is_relative_to(REAL_ROOT)       # console markers stay private here too
    real = config.SONGS / "_buildtest_song1"
    if not ((real / "dist/build.json").is_file() and (real / "onyx/notes.mid").is_file() and config.ONYX.is_file()):
        pytest.skip("no built test song / Onyx on this machine")
    info = json.loads((real / "dist/build.json").read_text(encoding="utf-8"))
    mogg = installcheck.extract_mogg(real / "dist" / info["pkg_file"], tmp_path)
    assert mogg.stat().st_size > 1000
    result = installcheck.inspect_mogg(mogg, real / "onyx/notes.mid", tmp_path)
    assert result["verdict"] == "OK" or result["verdict"].startswith("DEFECT")
