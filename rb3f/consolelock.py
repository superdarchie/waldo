"""One user of the PS3's FTP link at a time, across every process on this PC.

webMAN's FTP server serves one transfer at a time and breaks when two clients overlap, so a
collision in the middle of an install corrupts a song. Every tool that opens an FTP connection
to the console goes through this module (``rb3f deploy``/``library``, ``rb3f vocals-ab`` installs,
Songbook, and scripts/batch_songs.py, ps3_install_folder.py, ps3_upload_repairs.py,
ps3_fetch_friend.py, ps3_scan_endings.py, ps3_replace_file.py, ps3_mirror.py, ps3_rb3dx.py). All
markers live in ``tmp/`` under the project root (``lock_dir()``: from a git worktree of the
factory, the main checkout's ``tmp/``, so every checkout on this PC shares one lock):

* install lock - the directory ``tmp/ps3_install.lock``. Creating a directory is atomic, so
  whoever created it holds the link. Inside it the holder writes ``owner.json`` (pid, the
  process's creation time, its command, since when) and an empty ``holder-<token>`` file, and
  refreshes the directory's time every ``HEARTBEAT`` seconds from a background thread. It removes
  the lock only while ``holder-<token>`` is its own. **A lock is taken over only when its owner
  process is gone** (its pid no longer runs, or runs a different process: another creation
  time); a live holder is never displaced, however late its heartbeat (a sleeping laptop, a
  debugger, a clock step). A lock without ``owner.json`` (written by older tools) counts as dead
  after ``STALE_AFTER`` (20 min) without a refresh. One waiter at a time takes over, under its
  own short-lived ``ps3_install.lock.takeover`` guard.
* waiting marks - ``tmp/ps3_install.lock.wait-<token>``, refreshed by a process while it waits
  for the lock. Long-running readers give the link up between files while one exists.
* pause flags - ``tmp/ps3_ftp_pause.<token>.flag``, one per holder, refreshed by its heartbeat and
  removed by its owner. While a fresh one exists, readers stay off the link. The shared name
  ``tmp/ps3_ftp_pause.flag`` is kept up as well while any holder exists (for tools that only know
  that name) and removed by the last holder; one with other content was raised by another tool
  and is never removed here. A flag not refreshed for ``STALE_AFTER`` counts as absent.

A holder that finds its lock is no longer its own (``Held.check()``, the heartbeat's ``lost``
event) stops between whole files: ``rb3f.ps3.deploy`` and ps3_install_folder.py check before
every file, ``PoliteConsole`` and ``ReaderSession`` before every operation.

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
import functools
import json
import os
import secrets
import shutil
import sys
import threading
import time
from pathlib import Path

from rb3f import config

STALE_AFTER = 1200.0        # an owner-less (older tool's) lock or a flag without refresh is dead after this
HEARTBEAT = 60.0            # how often a holder refreshes its lock and flag
WAIT_MARK_FRESH = 60.0      # a waiting mark older than this is ignored
READER_FILE_FRESH = 60.0    # a file in tmp/scan_moggs written within this long is a transfer in progress
RELEASE_RETRY = 5.0         # seconds a release keeps retrying (Windows: the lock is in use)
POLL = 5.0
READER_QUIET = 20.0         # seconds the scanners' download folder must stay quiet
READER_WAIT = 300.0         # the Songbook scan gives up (and tries another round) after this long
ENV = "RB3F_CONSOLE_LOCK"
TAG_ENV = "RB3F_LOCK_TAG"   # optional prefix for tokens (the test guard uses it to spot its own markers)
OWNER = "owner.json"
FLAG_MARK = b"rb3f-consolelock"


class ConsoleBusy(RuntimeError):
    """Another job holds the console link (or asked readers to stay off it), or ours was lost."""


# --------------------------------------------------------------------------- paths
def tmp_dir() -> Path:
    """tmp/ under this checkout's data root (Songbook state lives here too)."""
    return config.ROOT / "tmp"


@functools.lru_cache(maxsize=8)
def _main_checkout(root: str) -> Path:
    path = Path(root)
    try:
        text = (path / ".git").read_text(encoding="utf-8").strip()      # a worktree's .git is a file
    except OSError:                                                      # a directory, or no git at all
        return path
    if not text.startswith("gitdir:"):
        return path
    gitdir = Path(text[len("gitdir:"):].strip())
    gitdir = gitdir if gitdir.is_absolute() else path / gitdir
    try:
        common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except OSError:
        return path
    main = common.parent
    return main if common.name == ".git" and (main / "rb3f").is_dir() else path


def lock_dir() -> Path:
    """Where the console markers live: tmp/ of the factory's main checkout. A git worktree of the
    factory has its own data root (rb3f.config._project_root) but the same console, so it uses
    the main checkout's lock, pause flags and waiting marks."""
    return _main_checkout(str(config.ROOT)) / "tmp"


def install_lock_path() -> Path:
    return lock_dir() / "ps3_install.lock"


def pause_flag_path() -> Path:
    """The shared flag name older tools check."""
    return lock_dir() / "ps3_ftp_pause.flag"


def scan_tmp_path() -> Path:
    return lock_dir() / "scan_moggs"


def _holder_flags() -> list[Path]:
    return sorted(lock_dir().glob("ps3_ftp_pause.*.flag"))


def _wait_marks() -> list[Path]:
    return sorted(lock_dir().glob("ps3_install.lock.wait-*"))


def _token() -> str:
    tag = "".join(c for c in os.environ.get(TAG_ENV, "") if c.isascii() and (c.isalnum() or c in "-_"))[:16]
    return tag + secrets.token_hex(8)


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


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


# --------------------------------------------------------------------------- processes
DENIED = "denied"           # the pid runs, but as another user: not one of our tools


def _process(pid) -> tuple[bool | str | None, int | None, str | None]:
    """(running, creation time, executable name) of a process; None where it cannot be told.
    `running` is DENIED when a process with that pid exists but may not be inspected.

    The creation time tells a reused pid from the original process."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None, None, None
    if pid <= 0:
        return False, None, None
    if sys.platform == "win32":
        return _process_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, None, None
    except PermissionError:
        return DENIED, None, None
    except OSError:
        return None, None, None
    created = name = None
    with contextlib.suppress(OSError, ValueError, IndexError):
        stat = Path(f"/proc/{pid}/stat").read_text()
        created = int(stat.rsplit(")", 1)[1].split()[19])     # field 22: start time in clock ticks
        name = stat.split("(", 1)[1].rsplit(")", 1)[0]
    return True, created, name


_K32 = None


def _kernel32():
    global _K32
    if _K32 is None:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        _K32 = k32
    return _K32


def _process_windows(pid: int) -> tuple[bool | None, int | None, str | None]:
    import ctypes
    from ctypes import wintypes

    k32 = _kernel32()
    handle = k32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        err = ctypes.get_last_error()
        if err == 87:                                        # ERROR_INVALID_PARAMETER: no such process
            return False, None, None
        return (DENIED if err == 5 else None), None, None    # 5: exists, belongs to someone else
    try:
        code = wintypes.DWORD()
        if k32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != 259:   # STILL_ACTIVE
            return False, None, None
        times = [wintypes.FILETIME() for _ in range(4)]
        created = None
        if k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        name = None
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            name = Path(buf.value).name
        return True, created, name
    finally:
        k32.CloseHandle(handle)


def _me() -> dict:
    _, created, _ = _process(os.getpid())
    argv = [Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "python"] + sys.argv[1:4]
    return {"pid": os.getpid(), "created": created, "cmd": " ".join(argv)[:120],
            "since": time.strftime("%Y-%m-%d %H:%M:%S")}


def _alive(info: dict, age: float | None = None) -> bool:
    """Is the process an owner record names still running? Unknown counts as running.

    Access denied means the pid runs as another user, which our tools never do: the pid has been
    reused. That counts as dead once the lock (`age`: seconds since its last refresh) has gone
    STALE_AFTER without a heartbeat, and only when the record has a creation time (it was written
    by a tool that can tell; older records keep the cautious answer)."""
    running, created, _ = _process(info.get("pid"))
    if running is False:
        return False
    if running == DENIED:
        return not (info.get("created") is not None and age is not None and age > STALE_AFTER)
    if running and created is not None and info.get("created") is not None and created != info.get("created"):
        return False                                         # the pid now belongs to another process
    return True


# --------------------------------------------------------------------------- owned directories
def _make_owned(path: Path, token: str) -> bool:
    """Create `path` atomically and mark it as ours; False when it exists."""
    try:
        path.mkdir()
    except (FileExistsError, PermissionError):
        return False
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        return False
    try:
        (path / OWNER).write_text(json.dumps(dict(_me(), token=token)), encoding="utf-8")
        (path / f"holder-{token}").touch()
    except OSError:
        shutil.rmtree(path, ignore_errors=True)
        return False
    return True


def _owns(path: Path, token: str) -> bool:
    """Ours? (a file-name check only: never opens anything inside the lock)"""
    return (path / f"holder-{token}").exists()


def _remove_owned(path: Path, token: str, retry: float | None = None) -> bool:
    """Remove `path` if it is ours. On Windows a rename fails while anyone has a file inside open
    (a reader of owner.json, an antivirus scan), so it is retried for a few seconds."""
    if not _owns(path, token):
        return False
    gone = path.with_name(f"{path.name}.gone-{token}")
    deadline = time.time() + (RELEASE_RETRY if retry is None else retry)
    while True:
        try:
            path.rename(gone)
            break
        except FileNotFoundError:
            return False
        except OSError as e:
            if time.time() >= deadline:
                print(f"[consolelock] WARNING: could not remove {path} ({e}); retrying in the background",
                      file=sys.stderr, flush=True)
                return False
            time.sleep(0.05)
    shutil.rmtree(gone, ignore_errors=True)
    return True


def owner(lock: Path | None = None, retry: float = 0.0) -> dict:
    """owner.json of a lock ({} when there is none or it cannot be read). With `retry`, a file that
    exists but cannot be read right now (being written, held open) is tried again for that long."""
    path = (lock or install_lock_path()) / OWNER
    deadline = time.time() + retry
    while True:
        try:
            data = json.loads(path.read_bytes())
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            if time.time() >= deadline:
                return {}
            time.sleep(0.05)


def describe(lock: Path | None = None) -> str:
    """Who holds the lock, for messages: what the owner should stop."""
    info = owner(lock)
    if not info:
        return "a job with no owner record (an older tool)"
    return f"pid {info.get('pid')} ({info.get('cmd') or '?'}) since {info.get('since') or '?'}"


def _dead(path: Path, stale_after: float = STALE_AFTER) -> bool:
    """A lock (or guard) whose holder is gone. Only then may it be taken over."""
    age = _age(path)
    if age is None:
        return False
    if age <= min(stale_after, 3 * HEARTBEAT):               # refreshed lately: a live holder
        return False
    info = owner(path, retry=1.0)
    if not info:                                             # an older tool's lock, or half-written
        return age > stale_after
    return not _alive(info, age)


# --------------------------------------------------------------------------- state
def install_locked(stale_after: float = STALE_AFTER) -> bool:
    lock = install_lock_path()
    return lock.is_dir() and not _dead(lock, stale_after)


def _shared_flag_is_ours(data: bytes | None) -> bool:
    return data is not None and data.strip() == FLAG_MARK


def ftp_paused(stale_after: float = STALE_AFTER, ignore: str | None = None) -> bool:
    """True while a live holder asks readers to stay off the link (`ignore`: one's own token).
    A shared flag with any other content (or unreadable) was raised by another tool."""
    flags = [f for f in _holder_flags() if not (ignore and f.name == f"ps3_ftp_pause.{ignore}.flag")]
    shared = pause_flag_path()
    if shared.is_file() and _fresh(shared, stale_after):
        if not _shared_flag_is_ours(_read_bytes(shared)) or (ignore is None and not flags):
            flags.append(shared)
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
            with contextlib.suppress(Exception):            # a heartbeat never dies of a bad file
                self._touch()

    def stop(self):
        self._stop.set()


def _release_later(path: Path, token: str) -> None:
    """A release that kept failing: keep trying in the background (and at exit) so the lock never
    outlives its holder's use of it."""
    def run():
        for _ in range(900):
            if not _owns(path, token) or _remove_owned(path, token, retry=1.0):
                _held_here.pop(("late", token), None)
                return
            time.sleep(2)
    _held_here[("late", token)] = lambda: _remove_owned(path, token)
    threading.Thread(target=run, name="ps3-lock-release", daemon=True).start()


# --------------------------------------------------------------------------- the install lock
class Held:
    """A lock taken by this process (see `take`). `inherited`: the parent process's lock."""

    def __init__(self, token: str, inherited: bool = False):
        self.token, self.inherited, self.path = token, inherited, install_lock_path()
        self.lost = threading.Event()
        self._beat = None if inherited else _Heartbeat(self.refresh)
        if not inherited:
            _held_here[("lock", token)] = self.release

    def ours(self) -> bool:
        return _owns(self.path, self.token)

    def refresh(self) -> None:
        if self.ours():
            _touch(self.path)
        else:
            self.lost.set()

    def check(self) -> None:
        """Call between whole files: ConsoleBusy once the lock is no longer ours (for an inherited
        lock: also once the parent process that holds it has gone)."""
        if self.inherited and self.ours() and not _parent_alive(self.path, self.token):
            self.lost.set()
            raise ConsoleBusy("the process that holds the PS3 link for this one has stopped; stopped between files")
        if self.lost.is_set() or not self.ours():
            self.lost.set()
            raise ConsoleBusy(f"the PS3 link was taken over ({describe(self.path)}); stopped between files")

    def release(self) -> bool:
        if self._beat:
            self._beat.stop()
            self._beat = None
        if self.inherited:
            return False
        _held_here.pop(("lock", self.token), None)
        if _remove_owned(self.path, self.token):
            return True
        if self.ours():
            _release_later(self.path, self.token)
        return False


def _take_over_dead(stale_after: float) -> None:
    """Remove a lock whose owner process is gone, one waiter at a time (under an owned guard that
    is re-checked inside), so two waiters never both take over and a live holder never loses it."""
    lock = install_lock_path()
    if not _dead(lock, stale_after):
        return
    guard = lock.with_name(lock.name + ".takeover")
    token = _token()
    if not _make_owned(guard, token):
        if _dead(guard, stale_after=60):                     # a takeover whose process died half-way
            info = owner(guard)
            if info.get("token"):
                _remove_owned(guard, info["token"], retry=0.5)
            else:
                shutil.rmtree(guard, ignore_errors=True)
        return
    try:
        if _dead(lock, stale_after):
            dead = lock.with_name(f"{lock.name}.dead-{token}")
            try:
                lock.rename(dead)
            except OSError:
                return
            shutil.rmtree(dead, ignore_errors=True)
    finally:
        _remove_owned(guard, token, retry=1.0)


def _parent_alive(lock: Path, token: str) -> bool:
    """The process named in the lock's owner record holds `token` and still runs."""
    info = owner(lock, retry=1.0)
    return info.get("token") == token and _alive(info, _age(lock))


def _inherited() -> str | None:
    """The parent process's token when it holds the lock, passed it down and still runs."""
    token = os.environ.get(ENV)
    lock = install_lock_path()
    if token and ("lock", token) not in _held_here and _owns(lock, token) and _parent_alive(lock, token):
        return token
    return None


def take(wait: float = 1800, stale_after: float = STALE_AFTER, poll: float = POLL,
         mark_waiting: bool = True) -> Held | None:
    """Take the install lock, waiting up to `wait` seconds (0 = do not wait). None when busy.

    A lock whose owner process is gone is taken over. While waiting, a waiting mark asks
    long-running readers to give the link up."""
    token = _token()
    lock_dir().mkdir(parents=True, exist_ok=True)
    mark = lock_dir() / f"ps3_install.lock.wait-{token}"
    t0 = time.time()
    try:
        while True:
            if _make_owned(install_lock_path(), token):
                return Held(token)
            _take_over_dead(stale_after)
            if _make_owned(install_lock_path(), token):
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
    """Hold the install lock (no pause flag) for the block and yield the Held; ConsoleBusy when it
    cannot be had (the message names the holder).

    With `export`, the token goes to child processes in RB3F_CONSOLE_LOCK. Inside a child of a
    holder the parent's lock is used as it is."""
    inherited = _inherited()
    if inherited:
        yield Held(inherited, inherited=True)
        return
    held = take(wait=wait, poll=poll, mark_waiting=mark_waiting)
    if held is None:
        raise ConsoleBusy(f"another job is using the PS3 link: {describe()}")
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
    """Wait until no file in the readers' download folder has been written for `quiet_seconds`.

    Only recently written files count: current readers hold the lock while they transfer, so this
    wait is for older tools, and a file left behind by a crashed scan never blocks anyone."""
    scan_tmp = scan_tmp_path()

    def busy() -> bool:
        try:            # each scan run downloads into its own subfolder
            return any(f.is_file() and _fresh(f, READER_FILE_FRESH) for f in scan_tmp.rglob("*"))
        except OSError:
            return False

    t0 = quiet_since = time.time()
    while True:
        if busy():
            quiet_since = time.time()
        elif time.time() - quiet_since >= quiet_seconds:
            return True
        if time.time() - t0 >= give_up_after:
            return False
        time.sleep(poll)


@contextlib.contextmanager
def pause_readers(quiet_seconds: float = 20, give_up_after: float = 600, poll: float = POLL):
    """Ask long-running readers (scripts/ps3_scan_endings.py, ps3_fetch_friend.py, ps3_mirror.py)
    to let go of the link, for the whole block, and wait until they have (nothing written in their
    download folder for `quiet_seconds`). ConsoleBusy when they do not within `give_up_after`.

    The flag is raised inside the protected block, so an interruption at any point removes it,
    and it is refreshed while held, so one left by a dead process stops counting."""
    token = _token()
    mine = lock_dir() / f"ps3_ftp_pause.{token}.flag"
    shared = pause_flag_path()
    beat = None

    def lower():
        _held_here.pop(("flag", token), None)
        with contextlib.suppress(OSError):
            mine.unlink(missing_ok=True)
        if not any(_fresh(f) for f in _holder_flags()) and _shared_flag_is_ours(_read_bytes(shared)):
            with contextlib.suppress(OSError):
                shared.unlink()
    _held_here[("flag", token)] = lower
    try:
        mine.parent.mkdir(parents=True, exist_ok=True)
        mine.write_text(json.dumps({"pid": os.getpid(), "token": token}), encoding="utf-8")
        if not shared.exists():
            with contextlib.suppress(OSError):
                shared.write_bytes(FLAG_MARK)

        def refresh():
            _touch(mine)
            if _shared_flag_is_ours(_read_bytes(shared)):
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
    """Exclusive use of the console for an install or an explicit owner command; yields the Held
    (call `.check()` between whole files).

    Waits up to `wait` seconds for the install lock, then raises the pause flag and waits for the
    readers to go quiet (the order scripts/batch_songs.py has always used). ConsoleBusy when the
    lock cannot be had in time or the readers do not pause. In a child process of a holder, the
    parent's lock and flag are used."""
    inherited = _inherited()
    if inherited:
        yield Held(inherited, inherited=True)
        return
    with install_lock(wait=wait, poll=poll) as held:
        with pause_readers(quiet_seconds=quiet_seconds, give_up_after=claim_wait, poll=poll):
            yield held


@contextlib.contextmanager
def polite_read(quiet_seconds: float | None = None, give_up_after: float | None = None, poll: float = POLL):
    """Console use for a background job (the Songbook library scan) that gives way to all others;
    yields the Held, to pass to PoliteConsole.

    Never waits for another job: ConsoleBusy at once when a pause flag is up or the install lock
    is held (a lock whose owner process is gone is taken over). Otherwise it holds the lock and,
    like an installer, raises a pause flag and waits (in the background) for readers to finish
    their current file; ConsoleBusy if they do not within `give_up_after`."""
    quiet = READER_QUIET if quiet_seconds is None else quiet_seconds
    wait = READER_WAIT if give_up_after is None else give_up_after
    if ftp_paused():
        raise ConsoleBusy("pause flag is up")
    with install_lock(wait=0, poll=poll, export=False, mark_waiting=False) as held:
        if ftp_paused():           # raised between the first check and taking the lock
            raise ConsoleBusy("pause flag is up")
        with pause_readers(quiet_seconds=quiet, give_up_after=wait, poll=poll):
            yield held


class PoliteConsole:
    """A console proxy for a job inside polite_read(): before every operation it stops
    (ConsoleBusy) when another job is waiting for the link or the lock is no longer `held`'s.
    Operations are whole-file, so stopping between them never aborts a transfer."""

    def __init__(self, con, held: Held | None = None):
        self._con, self._held = con, held

    def __getattr__(self, name):
        attr = getattr(self._con, name)
        if name == "close" or not callable(attr):
            return attr

        def call(*args, **kwargs):
            if waiters():
                raise ConsoleBusy("another job is waiting for the PS3 link; stopping")
            if self._held is not None:
                self._held.check()
            elif not install_lock_path().is_dir():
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
                raise ConsoleBusy(f"the PS3 link stayed busy: {describe()}")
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
