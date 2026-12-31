"""One user of the PS3's FTP link at a time, across every process on this PC.

webMAN's FTP server serves one transfer at a time and breaks when two clients overlap, so a
collision in the middle of an install corrupts a song. Every tool that opens an FTP connection
to the console goes through this module (``rb3f deploy``/``library``, Songbook, and
scripts/batch_songs.py, ps3_install_folder.py, ps3_upload_repairs.py, ps3_fetch_friend.py,
ps3_scan_endings.py, ps3_replace_file.py, ps3_mirror.py, ps3_rb3dx.py). All markers live in
``tmp/`` under the project root:

* install lock - the directory ``tmp/ps3_install.lock``. Creating a directory is atomic, so
  whoever created it holds the link. The holder writes ``owner.json`` (pid + random token)
  inside it, refreshes the directory's time every ``HEARTBEAT`` seconds from a background thread,
  and removes it only while the token is still its own. A lock not refreshed for ``STALE_AFTER``
  (20 min) belongs to a dead process; one waiter at a time (``ps3_install.lock.takeover``) moves
  it aside and deletes it.
* waiting marks - ``tmp/ps3_install.lock.wait-<token>``, refreshed by a process while it waits
  for the lock. Long-running readers give the link up between files while one exists.
* pause flags - ``tmp/ps3_ftp_pause.<token>.flag``, one per holder, refreshed by its heartbeat and
  removed by its owner. While a fresh one exists, readers stay off the link. The shared name
  ``tmp/ps3_ftp_pause.flag`` is kept up as well while any holder exists (for tools that only know
  that name) and removed by the last holder. A flag not refreshed for ``STALE_AFTER`` counts as
  absent.

Child processes: ``console_link()`` puts its token in ``RB3F_CONSOLE_LOCK``; a subprocess that
calls ``console_link()`` itself (ps3_install_folder.py run by batch_songs.py) recognises its
parent's lock, uses it and leaves it to the parent.

Writers (installs, explicit owner commands) use ``console_link()``, which may wait. The
background Songbook library scan uses ``polite_read()`` + ``PoliteConsole``: it never waits for
another job and stops when one asks for the link. Long-running readers use ``ReaderSession``.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import secrets
import shutil
import threading
import time
from pathlib import Path

from rb3f import config

STALE_AFTER = 1200.0        # seconds without a heartbeat before a lock or flag counts as dead
HEARTBEAT = 60.0            # how often a holder refreshes its lock and flag
WAIT_MARK_FRESH = 60.0      # a waiting mark older than this is ignored
POLL = 5.0
READER_QUIET = 20.0         # seconds the scanners' download folder must stay empty
READER_WAIT = 300.0         # the Songbook scan gives up (and tries another round) after this long
ENV = "RB3F_CONSOLE_LOCK"
OWNER = "owner.json"
FLAG_MARK = "rb3f-consolelock"


class ConsoleBusy(RuntimeError):
    """Another job holds the console link (or asked readers to stay off it)."""


# --------------------------------------------------------------------------- paths
def tmp_dir() -> Path:
    return config.ROOT / "tmp"


def install_lock_path() -> Path:
    return tmp_dir() / "ps3_install.lock"


def pause_flag_path() -> Path:
    """The shared flag name older tools check."""
    return tmp_dir() / "ps3_ftp_pause.flag"


def scan_tmp_path() -> Path:
    return tmp_dir() / "scan_moggs"


def _holder_flags() -> list[Path]:
    return sorted(tmp_dir().glob("ps3_ftp_pause.*.flag"))


def _wait_marks() -> list[Path]:
    return sorted(tmp_dir().glob("ps3_install.lock.wait-*"))


def _age(path: Path) -> float | None:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return None


def _fresh(path: Path, within: float = STALE_AFTER) -> bool:
    age = _age(path)
    return age is not None and age <= within


def _touch(path: Path) -> None:
    try:
        os.utime(path)
    except OSError:
        pass


# --------------------------------------------------------------------------- state
def owner(lock: Path | None = None) -> dict:
    """owner.json of the current lock ({} when there is none or it is not readable)."""
    try:
        data = json.loads(((lock or install_lock_path()) / OWNER).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def install_locked(stale_after: float = STALE_AFTER) -> bool:
    return _fresh(install_lock_path(), stale_after)


def ftp_paused(stale_after: float = STALE_AFTER, ignore: str | None = None) -> bool:
    """True while a live holder asks readers to stay off the link (`ignore`: one's own token)."""
    flags = [f for f in _holder_flags() if not (ignore and f.name == f"ps3_ftp_pause.{ignore}.flag")]
    shared = pause_flag_path()
    if shared.is_file() and _fresh(shared, stale_after):
        try:
            mine = shared.read_text(encoding="utf-8").strip() == FLAG_MARK
        except OSError:
            mine = False
        if not mine or (ignore is None and not flags):
            flags.append(shared)        # a tool that only knows the shared name raised it
    return any(_fresh(f, stale_after) for f in flags)


def waiters(within: float = WAIT_MARK_FRESH) -> bool:
    """Someone is waiting for the install lock right now."""
    return any(_fresh(m, within) for m in _wait_marks())


# --------------------------------------------------------------------------- heartbeat
_held_here: dict = {}        # cleanups for what this process holds, run at interpreter exit too


@atexit.register
def _release_all() -> None:
    for cleanup in list(_held_here.values()):
        with contextlib.suppress(Exception):
            cleanup()


class _Heartbeat:
    def __init__(self, touch, interval: float | None = None):
        self._touch, self._stop = touch, threading.Event()
        self._interval = HEARTBEAT if interval is None else interval
        self._thread = threading.Thread(target=self._run, name="ps3-lock-heartbeat", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self._interval):
            self._touch()

    def stop(self):
        self._stop.set()


# --------------------------------------------------------------------------- the install lock
class Held:
    """A lock taken by this process (see `take`). `inherited`: the parent process's lock."""

    def __init__(self, token: str, inherited: bool = False):
        self.token, self.inherited, self.path = token, inherited, install_lock_path()
        self._beat = None if inherited else _Heartbeat(self.refresh)
        if not inherited:
            _held_here[("lock", token)] = self.release

    def ours(self) -> bool:
        return owner(self.path).get("token") == self.token

    def refresh(self) -> None:
        if self.ours():
            _touch(self.path)

    def release(self) -> bool:
        if self._beat:
            self._beat.stop()
            self._beat = None
        if self.inherited:
            return False
        _held_here.pop(("lock", self.token), None)
        return _release(self.token, self.path)


def _try_create(token: str) -> bool:
    lock = install_lock_path()
    try:
        lock.mkdir()
    except (FileExistsError, PermissionError):
        return False
    except FileNotFoundError:
        lock.parent.mkdir(parents=True, exist_ok=True)
        return False
    try:
        (lock / OWNER).write_text(json.dumps({"pid": os.getpid(), "token": token,
                                              "since": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    except OSError:
        shutil.rmtree(lock, ignore_errors=True)
        return False
    return True


def _take_over_stale(stale_after: float) -> None:
    """Remove a lock whose holder is dead. One process at a time does this, under its own
    short-lived guard, and re-checks the age inside it, so two waiters never both take over."""
    lock = install_lock_path()
    guard = lock.with_name(lock.name + ".takeover")
    try:
        guard.mkdir()
    except (FileExistsError, PermissionError):
        age = _age(guard)
        if age is not None and age > 60:            # a takeover that crashed half-way
            with contextlib.suppress(OSError):
                guard.rmdir()
        return
    except FileNotFoundError:
        return
    try:
        age = _age(lock)
        if age is not None and age > stale_after:
            dead = lock.with_name(f"{lock.name}.dead-{secrets.token_hex(4)}")
            try:
                lock.rename(dead)
            except OSError:
                return
            shutil.rmtree(dead, ignore_errors=True)
    finally:
        with contextlib.suppress(OSError):
            guard.rmdir()


def _release(token: str, lock: Path | None = None) -> bool:
    lock = lock or install_lock_path()
    try:
        data = json.loads((lock / OWNER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("token") != token:
        return False                                 # not ours (taken over, or never was)
    gone = lock.with_name(f"{lock.name}.released-{token}")
    try:
        lock.rename(gone)
    except OSError:
        return False
    shutil.rmtree(gone, ignore_errors=True)
    return True


def _inherited() -> str | None:
    """The parent process's token when it holds the lock and passed it down."""
    token = os.environ.get(ENV)
    if not token:
        return None
    held = owner()
    if held.get("token") == token and held.get("pid") != os.getpid() and install_locked():
        return token
    return None


def take(wait: float = 1800, stale_after: float = STALE_AFTER, poll: float = POLL,
         mark_waiting: bool = True) -> Held | None:
    """Take the install lock, waiting up to `wait` seconds (0 = do not wait). None when busy.

    A lock left by a dead process (no heartbeat for `stale_after`) is taken over. While waiting,
    a waiting mark asks long-running readers to give the link up."""
    token = secrets.token_hex(8)
    tmp_dir().mkdir(parents=True, exist_ok=True)
    mark = tmp_dir() / f"ps3_install.lock.wait-{token}"
    t0 = time.time()
    try:
        while True:
            if _try_create(token):
                return Held(token)
            _take_over_stale(stale_after)
            if _try_create(token):
                return Held(token)
            if time.time() - t0 >= wait:
                return None
            if mark_waiting:
                mark.touch()
            time.sleep(poll)
    finally:
        mark.unlink(missing_ok=True)


@contextlib.contextmanager
def install_lock(wait: float = 1800, poll: float = POLL, export: bool = True, mark_waiting: bool = True):
    """Hold the install lock (no pause flag) for the block; ConsoleBusy when it cannot be had.

    With `export`, the token goes to child processes in RB3F_CONSOLE_LOCK. Inside a child of a
    holder the parent's lock is used as it is."""
    if _inherited():
        yield Held(os.environ[ENV], inherited=True)
        return
    held = take(wait=wait, poll=poll, mark_waiting=mark_waiting)
    if held is None:
        raise ConsoleBusy("another job is using the PS3 link")
    previous = os.environ.get(ENV)
    if export:
        os.environ[ENV] = held.token
    try:
        yield held
    finally:
        if export:
            if previous is None:
                os.environ.pop(ENV, None)
            else:
                os.environ[ENV] = previous
        held.release()


# --------------------------------------------------------------------------- pause flags
def _readers_quiet(quiet_seconds: float, give_up_after: float, poll: float) -> bool:
    """Wait until the readers' download folder has been empty for `quiet_seconds`."""
    scan_tmp = scan_tmp_path()
    t0 = quiet_since = time.time()
    while True:
        busy = scan_tmp.exists() and any(scan_tmp.iterdir())
        if busy:
            quiet_since = time.time()
        elif time.time() - quiet_since >= quiet_seconds:
            return True
        if time.time() - t0 >= give_up_after:
            return False
        time.sleep(poll)


@contextlib.contextmanager
def pause_readers(quiet_seconds: float = 20, give_up_after: float = 600, poll: float = POLL):
    """Ask long-running readers (scripts/ps3_scan_endings.py, ps3_fetch_friend.py, ps3_mirror.py)
    to let go of the link, for the whole block, and wait until they have (their download folder
    stays empty for `quiet_seconds`). ConsoleBusy when they do not within `give_up_after`.

    The flag is raised inside the protected block, so an interruption at any point removes it,
    and it is refreshed while held, so one left by a dead process stops counting."""
    token = secrets.token_hex(8)
    mine = tmp_dir() / f"ps3_ftp_pause.{token}.flag"
    shared = pause_flag_path()
    beat = None

    def lower():
        _held_here.pop(("flag", token), None)
        mine.unlink(missing_ok=True)
        if not any(_fresh(f) for f in _holder_flags()):
            with contextlib.suppress(OSError):
                if shared.read_text(encoding="utf-8").strip() == FLAG_MARK:
                    shared.unlink()
    _held_here[("flag", token)] = lower
    try:
        mine.parent.mkdir(parents=True, exist_ok=True)
        mine.write_text(json.dumps({"pid": os.getpid(), "token": token}), encoding="utf-8")
        if not shared.exists():
            with contextlib.suppress(OSError):
                shared.write_text(FLAG_MARK, encoding="utf-8")

        def refresh():
            _touch(mine)
            with contextlib.suppress(OSError):
                if shared.read_text(encoding="utf-8").strip() == FLAG_MARK:
                    _touch(shared)
        beat = _Heartbeat(refresh)
        if not _readers_quiet(quiet_seconds, give_up_after, poll):
            raise ConsoleBusy("a console reader did not pause in time")
        yield token
    finally:
        if beat:
            beat.stop()
        lower()


# --------------------------------------------------------------------------- the three ways in
@contextlib.contextmanager
def console_link(wait: float = 1800, quiet_seconds: float = 20, claim_wait: float = 600, poll: float = POLL):
    """Exclusive use of the console for an install or an explicit owner command.

    Waits up to `wait` seconds for the install lock, then raises the pause flag and waits for the
    readers to go quiet (the order scripts/batch_songs.py has always used). ConsoleBusy when the
    lock cannot be had in time or the readers do not pause. In a child process of a holder, the
    parent's lock and flag are used."""
    if _inherited():
        yield
        return
    with install_lock(wait=wait, poll=poll):
        with pause_readers(quiet_seconds=quiet_seconds, give_up_after=claim_wait, poll=poll):
            yield


@contextlib.contextmanager
def polite_read(quiet_seconds: float | None = None, give_up_after: float | None = None, poll: float = POLL):
    """Console use for a background job (the Songbook library scan) that gives way to all others.

    Never waits for another job: ConsoleBusy at once when a pause flag is up or the install lock
    is held (a lock whose holder is dead is taken over). Otherwise it holds the lock and, like an
    installer, raises a pause flag and waits (in the background) for readers to finish their
    current file; ConsoleBusy if they do not within `give_up_after`. Wrap the console in
    PoliteConsole so the job also stops when someone starts waiting for the link."""
    quiet = READER_QUIET if quiet_seconds is None else quiet_seconds
    wait = READER_WAIT if give_up_after is None else give_up_after
    if ftp_paused():
        raise ConsoleBusy("pause flag is up")
    with install_lock(wait=0, poll=poll, export=False, mark_waiting=False):
        if ftp_paused():           # raised between the first check and taking the lock
            raise ConsoleBusy("pause flag is up")
        with pause_readers(quiet_seconds=quiet, give_up_after=wait, poll=poll):
            yield


class PoliteConsole:
    """A console proxy for a job inside polite_read(): before every operation it stops
    (ConsoleBusy) when another job is waiting for the link or the lock is gone. Operations are
    whole-file, so stopping between them never aborts a transfer."""

    def __init__(self, con):
        self._con = con

    def __getattr__(self, name):
        attr = getattr(self._con, name)
        if name == "close" or not callable(attr):
            return attr

        def call(*args, **kwargs):
            if waiters():
                raise ConsoleBusy("another job is waiting for the PS3 link; stopping")
            if not install_lock_path().is_dir():
                raise ConsoleBusy("the console lock was lost; stopping")
            return attr(*args, **kwargs)
        return call


class ReaderSession:
    """The lock for a long-running reader (a scan or mirror that runs for hours).

    Call `ensure()` before every whole-file operation: it holds the lock while the reader works,
    and gives the link up (calling `on_release`, which must close the FTP connection) as soon as
    another job raises a pause flag or waits for the lock, then takes it back once they are done.
    `release()` at the end."""

    def __init__(self, on_release=lambda: None, poll: float = 15.0, wait: float = 1800, say=print):
        self.on_release, self.poll, self.wait, self.say = on_release, poll, wait, say
        self.held: Held | None = None

    def ensure(self) -> None:
        while True:
            if self.held is not None and (ftp_paused() or waiters() or not self.held.ours()):
                self.say("another console job asked for the PS3 link: closing FTP and waiting")
                self.release()
            if self.held is not None:
                return
            while ftp_paused() or waiters():
                time.sleep(self.poll)
            held = take(wait=self.wait, poll=min(self.poll, POLL), mark_waiting=False)
            if held is None:
                raise ConsoleBusy("the PS3 link stayed busy")
            self.held = held
            if not (ftp_paused() or waiters()):
                return

    def release(self) -> None:
        try:
            self.on_release()
        finally:
            if self.held is not None:
                self.held.release()
                self.held = None
