"""The shared console lock, the pre-install checks and the commands that use them. No PS3."""
import importlib.util
import json
import os
import shutil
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
    # PID 1 is alive on Linux. Use a real exited child on all platforms.
    with subprocess.Popen([sys.executable, "-I", "-c", "pass"]) as child:
        assert child.wait(timeout=10) == 0
    (lock / consolelock.OWNER).write_text(json.dumps({"pid": child.pid, "token": "dead"}), encoding="utf-8")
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


# ----------------------------------------------------------------------------- live owners, real processes
HOLDER = ("import sys, time; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
          "from rb3f import config, consolelock; config.ROOT = Path(sys.argv[2]); "
          "h = consolelock.take(wait=0); print(os.getpid() if h else 'busy', flush=True); "
          "time.sleep(float(sys.argv[3]))").replace("import sys, time", "import os, sys, time")


def start_holder(root, seconds=60):
    """A real second process holding the lock. Returns (process, the interpreter's pid): the venv's
    python.exe is a launcher, so the interpreter is a child of the process we start."""
    p = subprocess.Popen([sys.executable, "-I", "-c", HOLDER, str(DEV), str(root), str(seconds)],
                         stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline().strip()
    assert line.isdigit(), line
    return p, int(line)


def test_a_live_owner_is_never_taken_over_however_old_its_lock_looks(root):
    import signal

    p, pid = start_holder(root)
    try:
        lock = consolelock.install_lock_path()
        ancient = time.time() - consolelock.STALE_AFTER * 10      # a 3-hour laptop sleep or a clock step
        os.utime(lock, (ancient, ancient))
        assert consolelock.take(wait=0.3, poll=0.05) is None and consolelock.install_locked()
        with pytest.raises(consolelock.ConsoleBusy, match=f"pid {pid} "):
            with consolelock.install_lock(wait=0):
                pass
        assert consolelock.owner()["pid"] == pid
    finally:
        os.kill(pid, signal.SIGTERM)                              # TerminateProcess: no cleanup runs
        p.wait(30)
    # now the owner is gone: the next waiter takes over at once, without the 20-minute wait
    old = time.time() - 600
    os.utime(consolelock.install_lock_path(), (old, old))
    held = consolelock.take(wait=0)
    assert held is not None and consolelock.owner()["pid"] == os.getpid()
    assert held.release() and not list((root / "tmp").glob("ps3_install.lock*"))


def test_a_reused_pid_does_not_keep_a_dead_owners_lock(root):
    lock = consolelock.install_lock_path()
    lock.mkdir(parents=True)
    me = consolelock._me()
    # our own pid is alive, but with another creation time it is not the process that wrote this
    (lock / consolelock.OWNER).write_text(json.dumps(dict(me, token="old", created=me["created"] - 10_000_000)))
    (lock / "holder-old").touch()
    old = time.time() - 600
    os.utime(lock, (old, old))
    held = consolelock.take(wait=0)
    assert held is not None
    held.release()


@pytest.mark.parametrize("state, created, age, dead", [
    (consolelock.DENIED, 123, consolelock.STALE_AFTER + 60, True),     # pid reused by another user's process
    (consolelock.DENIED, 123, 600, False),                             # recent heartbeat: wait
    (consolelock.DENIED, None, consolelock.STALE_AFTER + 60, False),   # record cannot tell: stay cautious
    (None, 123, consolelock.STALE_AFTER * 10, False),                  # any other unknown: alive
    (False, 123, 600, True),
])
def test_owner_liveness_rules(root, monkeypatch, state, created, age, dead):
    monkeypatch.setattr(consolelock, "_process", lambda pid: (state, None, None))
    lock = consolelock.install_lock_path()
    lock.mkdir(parents=True)
    (lock / consolelock.OWNER).write_text(json.dumps({"pid": 4242, "token": "x", "created": created}))
    then = time.time() - age
    os.utime(lock, (then, then))
    assert consolelock._dead(lock) is dead
    assert (consolelock.take(wait=0) is not None) is dead


def test_an_owner_record_being_written_is_read_again(root, monkeypatch):
    lock = consolelock.install_lock_path()
    lock.mkdir(parents=True)
    (lock / consolelock.OWNER).write_bytes(b'{"pid": 4')            # half-written
    timer = threading.Timer(0.2, lambda: (lock / consolelock.OWNER).write_text(json.dumps({"pid": 4, "token": "t"})))
    timer.start()
    assert consolelock.owner(lock, retry=2.0)["token"] == "t"
    timer.join()


def test_lock_tags_cannot_break_file_names(root, monkeypatch):
    monkeypatch.setenv(consolelock.TAG_ENV, r"a/b\c:d*e?<>|" + "x" * 40)
    held = consolelock.take(wait=0)
    assert held is not None and held.token.startswith("abcdexxxxxxxxxxx") and held.release()


def test_a_child_stops_once_the_parent_holding_the_lock_is_gone(root):
    import signal

    parent, pid = start_holder(root)                                 # a real process holding the lock
    token = consolelock.owner()["token"]
    try:
        os.environ[consolelock.ENV] = token                          # what its children inherit
        assert consolelock._inherited() == token
        child = consolelock.Held(token, inherited=True)
        child.check()                                                # parent alive: carry on
    finally:
        os.kill(pid, signal.SIGTERM)
        parent.wait(30)
    try:
        assert consolelock._inherited() is None                      # a dead parent's token is not a lock
        with pytest.raises(consolelock.ConsoleBusy, match="has stopped"):
            child.check()                                            # no further transfer
        # a real child started now does not slip in under the dead parent's token
        r = run_py("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
                   "from rb3f import config, consolelock; config.ROOT = Path(sys.argv[2]); "
                   "print(consolelock._inherited())", root, str(DEV), str(root))
        assert r.stdout.strip() == "None", r.stderr
    finally:
        os.environ.pop(consolelock.ENV, None)


def test_a_holder_notices_when_its_lock_is_lost(root, monkeypatch):
    monkeypatch.setattr(consolelock, "HEARTBEAT", 0.02)
    held = consolelock.take(wait=0)
    held.check()
    (consolelock.install_lock_path() / f"holder-{held.token}").unlink()       # as if taken over
    for _ in range(200):
        if held.lost.is_set():
            break
        time.sleep(0.01)
    assert held.lost.is_set()                                                  # the heartbeat saw it
    with pytest.raises(consolelock.ConsoleBusy, match="taken over"):
        held.check()
    con = consolelock.PoliteConsole(SimpleNamespace(read=lambda p: b"x", close=lambda: None), held)
    with pytest.raises(consolelock.ConsoleBusy):
        con.read("/x")
    assert held.release() is False and consolelock.install_lock_path().is_dir()   # never removes another's
    shutil.rmtree(consolelock.install_lock_path())


def test_deploy_and_folder_install_stop_between_files_when_the_lock_is_lost(root, monkeypatch):
    sd = finished()
    lost = SimpleNamespace(check=lambda: (_ for _ in ()).throw(consolelock.ConsoleBusy("taken over")))
    monkeypatch.setattr(ps3, "_pkg_module", lambda: SimpleNamespace(Pkg=lambda p: SimpleNamespace(
        items=lambda: [{"name": "USRDIR/OTUNE/songs/songs.dta", "offset": 0, "size": 1, "is_dir": False}],
        read_data=lambda o, s: b"x", f=SimpleNamespace(close=lambda: None))))
    config.save_json(sd / "dist/build.json", dict(config.load_json(sd / "dist/build.json"), folder="OTUNE",
                                                   song_id=1950000001, pkg_size=7))
    con = ps3.LocalConsole(root / "fake")
    with pytest.raises(consolelock.ConsoleBusy):
        ps3.deploy("tune", con=con, guard=lost.check, skip_xmb_check=True)
    assert not list((root / "fake" / "dev_hdd0" / "packages").iterdir())       # nothing was sent
    path = list(sys.path)
    sys.path.insert(0, str(DEV / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("install_folder_under_test", DEV / "scripts" / "ps3_install_folder.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = path
    ftp = SimpleNamespace(calls=[])
    ftp.size = lambda p: ftp.calls.append("size") or None
    ftp.quit = lambda: ftp.calls.append("quit")
    items = [{"name": "USRDIR/OTUNE/songs/songs.dta", "size": 1}]
    with pytest.raises(SystemExit, match="stopped after 0 of 1 files"):
        mod.copy_folder(SimpleNamespace(reinstall=False), items, "OTUNE", root, held=lost, f=ftp)
    assert ftp.calls == ["size", "quit"]                                       # closed, nothing uploaded


def test_release_succeeds_while_another_process_keeps_reading_owner_json(root):
    reader = ("import sys, time; from pathlib import Path; p = Path(sys.argv[1]) / 'owner.json'\n"
              "end = time.time() + 6\n"
              "while time.time() < end:\n"
              "    try:\n        p.read_bytes()\n    except OSError:\n        pass\n")
    p = subprocess.Popen([sys.executable, "-I", "-c", reader, str(consolelock.install_lock_path())])
    try:
        for _ in range(40):
            held = consolelock.take(wait=2, poll=0.01)
            assert held is not None
            assert held.release() is True                                   # retried until the reader let go
            assert not consolelock.install_lock_path().exists()
    finally:
        p.kill()
        p.wait()


def test_a_shared_flag_in_another_encoding_is_respected_and_never_crashes(root, monkeypatch):
    monkeypatch.setattr(consolelock, "HEARTBEAT", 0.02)
    consolelock.tmp_dir().mkdir(parents=True)
    flag = consolelock.pause_flag_path()
    flag.write_bytes("pause\r\n".encode("utf-16"))                     # PowerShell 5.1: "pause" > flag
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda a: errors.append(a.exc_type))
    assert consolelock.ftp_paused()                                     # raised by another tool
    with consolelock.pause_readers(quiet_seconds=0, poll=0.01):
        time.sleep(0.2)
    assert not errors and flag.read_bytes() == "pause\r\n".encode("utf-16")   # still up: not ours
    with pytest.raises(consolelock.ConsoleBusy):
        with consolelock.polite_read(quiet_seconds=0):
            pass


def test_files_left_by_a_crashed_scan_never_block_an_install(root):
    scan = consolelock.scan_tmp_path()
    scan.mkdir(parents=True)
    left = scan / "SONG__song.mogg.part"
    left.write_bytes(b"half a file")
    old = time.time() - 3600
    os.utime(left, (old, old))
    t0 = time.time()
    with consolelock.console_link(wait=0, quiet_seconds=0.2, claim_wait=3, poll=0.05):
        pass
    assert time.time() - t0 < 2
    left.touch()                                                        # a transfer in progress does
    with pytest.raises(consolelock.ConsoleBusy):
        with consolelock.console_link(wait=0, quiet_seconds=0.2, claim_wait=0.5, poll=0.05):
            pass


def load_script(name):
    path = list(sys.path)
    sys.path.insert(0, str(DEV / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(f"{name}_under_test", DEV / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = path
    return mod


def test_the_scanner_clears_only_downloads_no_running_scan_owns(root, monkeypatch):
    mod = load_script("ps3_scan_endings")
    private = Path(os.environ["RB3F_TEST_ROOT"])                         # the test guard's root
    assert mod.ROOT == private and mod.TMP == private / "tmp" / "scan_moggs"
    assert mod.RUN == mod.TMP / f"run-{os.getpid()}"
    p = subprocess.Popen([sys.executable, "-I", "-c", "import os; print(os.getpid(), flush=True)"],
                         stdout=subprocess.PIPE, text=True)
    dead_pid = int(p.stdout.readline())
    p.wait()
    for folder in (mod.TMP / f"run-{dead_pid}", mod.RUN):                # an interrupted scan, a running one
        folder.mkdir(parents=True)
        (folder / "SONG__x.mogg").touch()
    loose_old, loose_new = mod.TMP / "old.mogg", mod.TMP / "new.mogg"    # from an older scanner version
    loose_old.touch()
    loose_new.touch()
    old = time.time() - 3600
    os.utime(loose_old, (old, old))
    mod.clear_downloads()
    assert sorted(f.name for f in mod.TMP.iterdir()) == sorted(["new.mogg", mod.RUN.name])
    assert (mod.RUN / "SONG__x.mogg").exists()                           # never another live scan's file
    link = mod.Link()
    monkeypatch.setattr(link.session, "ensure", lambda: (_ for _ in ()).throw(consolelock.ConsoleBusy("busy")))
    monkeypatch.setattr(mod.time, "sleep", lambda s: pytest.fail("no retry after ConsoleBusy"))
    with pytest.raises(consolelock.ConsoleBusy):
        link.call("LIST /", lambda f: None)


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
    (sd / "onyx").mkdir(exist_ok=True)
    (sd / "onyx/notes.mid").write_bytes(b"MThd")
    config.save_json(sd / "dist/build.json", {"slug": slug, "pkg_file": pkg.name, "sha256": build.sha256_file(pkg),
                                              "magma": "require", "shortname": slug,
                                              "notes_mid_sha256": build.sha256_file(sd / "onyx/notes.mid")})
    return sd


def test_rb3f_deploy_and_library_take_the_lock_and_run_the_checks(root, monkeypatch, fast):
    finished()
    con = Recorder()
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (True, "OK"))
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
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (False, "DEFECT: audio stops early"))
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
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (True, "OK"))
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
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (False, "DEFECT: no end-of-stream page"))
    monkeypatch.setattr(bs.subprocess, "run", lambda *a, **kw: pytest.fail("no install"))
    out = bs.install("tune")
    assert out.startswith("built, NOT installed (end-of-song check failed") and not consolelock.install_locked()
    assert not consolelock.ftp_paused()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (True, "OK"))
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


def test_the_check_uses_the_chart_the_package_was_built_from(root, monkeypatch):
    sd = finished()
    seen = []
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: seen.append(
        Path(mid).read_bytes()) or (True, "OK"))
    assert installcheck.problems("tune") == [] and seen == [b"MThd"]
    (sd / "onyx/notes.mid").write_bytes(b"MThd edited after the build")
    problems = installcheck.problems("tune")
    assert problems and "changed since the build" in problems[0] and len(seen) == 1
    # a build from before build.json recorded the chart: accepted while notes.mid is not newer
    info = config.load_json(sd / "dist/build.json")
    info.pop("notes_mid_sha256")
    config.save_json(sd / "dist/build.json", info)
    pkg = sd / "dist/tune.pkg"
    older, newer = time.time() - 100, time.time()
    os.utime(sd / "onyx/notes.mid", (older, older))
    os.utime(pkg, (newer, newer))
    assert installcheck.problems("tune") == []
    os.utime(sd / "onyx/notes.mid", (newer + 50, newer + 50))
    assert "newer than the package" in installcheck.problems("tune")[0]


def test_refusals_say_whether_they_would_repeat(root, monkeypatch):
    finished()
    sha = build.sha256_file(config.song_dir("tune") / "dist/tune.pkg")
    for verdict, repeats in (("DEFECT: no end-of-stream page", True), ("could not run (OSError)", False)):
        monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None, v=verdict: (False, v))
        with pytest.raises(installcheck.Refused) as e:
            with installcheck.checked_package("tune"):
                pass
        assert e.value.sha256 == sha and e.value.deterministic is repeats


def test_copies_left_by_crashed_checks_are_swept(root, monkeypatch):
    finished()
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (True, "OK"))
    work = root / "tmp"
    stale, fresh = work / "checked_dead1", work / "endcheck_live1"
    for d in (stale, fresh):
        d.mkdir(parents=True)
        (d / "tune.pkg").write_bytes(b"x" * 10)
    old = time.time() - 2 * 86400
    os.utime(stale, (old, old))
    assert installcheck.problems("tune") == []
    assert not stale.exists() and fresh.exists()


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
UNPATCHED_LOCK_DIR = consolelock.lock_dir          # taken at import, before the test guard patches it
REAL_LOCK_DIR = consolelock.lock_dir()            # the factory's real console markers


def test_every_test_gets_a_private_root():
    assert Path(config.ROOT) != REAL_ROOT and not consolelock.tmp_dir().is_relative_to(REAL_ROOT)
    for real in (REAL_ROOT, REAL_LOCK_DIR.parent):                   # the main checkout's lock, too
        assert not consolelock.lock_dir().is_relative_to(real) and not consolelock.install_lock_path().is_relative_to(real)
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


# ----------------------------------------------------------------------------- one lock for every checkout


def test_a_worktree_shares_the_main_checkouts_console_lock(tmp_path, monkeypatch):
    """A git worktree has its own data root (config._project_root) but the same console: its
    lock, flags and waiting marks are the main checkout's."""
    main, wt = tmp_path / "factory", tmp_path / "review"
    (main / ".git" / "worktrees" / "review").mkdir(parents=True)
    (main / "rb3f").mkdir()
    (main / ".git" / "worktrees" / "review" / "commondir").write_text("../..\n")
    wt.mkdir()
    (wt / ".git").write_text(f"gitdir: {(main / '.git' / 'worktrees' / 'review').as_posix()}\n")
    monkeypatch.setattr(config, "ROOT", wt)
    assert UNPATCHED_LOCK_DIR() == main.resolve() / "tmp"
    monkeypatch.setattr(config, "ROOT", main)
    assert UNPATCHED_LOCK_DIR() == main / "tmp"                     # the main checkout itself
    (wt / ".git").write_text("not a git file")
    consolelock._main_checkout.cache_clear()
    monkeypatch.setattr(config, "ROOT", wt)
    assert UNPATCHED_LOCK_DIR() == wt / "tmp"                       # anything unexpected: its own folder
    other = tmp_path / "other"
    (other / ".git").mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {(other / '.git').as_posix()}\n")
    (other / ".git" / "commondir").write_text(".\n")
    consolelock._main_checkout.cache_clear()
    assert UNPATCHED_LOCK_DIR() == wt / "tmp"                       # not a factory checkout
    consolelock._main_checkout.cache_clear()
    if (DEV / ".git").is_file():                                    # these tests run in a worktree
        assert (consolelock._main_checkout(str(DEV)) / "rb3f").is_dir()
        assert consolelock._main_checkout(str(DEV)) != DEV
