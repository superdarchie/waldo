"""One user of the PS3's FTP link at a time, across every process on this PC.

webMAN's FTP server serves one transfer at a time and breaks when two clients overlap, so a
collision in the middle of an install corrupts a song. Everything that opens an FTP connection
to the console uses the two shared markers below. They are the ones scripts/batch_songs.py,
scripts/ps3_upload_repairs.py, scripts/ps3_fetch_friend.py and scripts/ps3_scan_endings.py use
(batch_songs.py takes its names from this module):

* install lock - the directory ``tmp/ps3_install.lock`` under the project root. Creating a
  directory is atomic, so whoever created it owns the link. A lock whose modification time is
  older than ``STALE_AFTER`` (20 min) is left over from a crashed run and may be taken over,
  so a long holder refreshes it with ``touch_install_lock()``.
* pause flag - the file ``tmp/ps3_ftp_pause.flag``. While it exists, long-running readers stay
  off the link. An installer raises it after taking the lock, waits until the scanners' download
  folder ``tmp/scan_moggs`` has been empty for a while, and removes it afterwards when it was the
  one that created it.

Writers (installs, explicit owner commands) use ``console_link()``, which may wait for the
lock. The background Songbook library scan uses ``polite_read()`` plus ``PoliteConsole``: it
never waits for another job - it skips the round when the lock is held or the flag is up - and
otherwise excludes everyone the way an installer does (lock, then flag, then wait for the
flag-only readers to finish their current file).
"""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

from rb3f import config

STALE_AFTER = 1200          # seconds; same as scripts/batch_songs.py
POLL = 5.0


class ConsoleBusy(RuntimeError):
    """Another job holds the console link (or asked readers to stay off it)."""


def install_lock_path() -> Path:
    return config.ROOT / "tmp" / "ps3_install.lock"


def pause_flag_path() -> Path:
    return config.ROOT / "tmp" / "ps3_ftp_pause.flag"


def scan_tmp_path() -> Path:
    return config.ROOT / "tmp" / "scan_moggs"


def take_install_lock(give_up_after: float = 1800, stale_after: float = STALE_AFTER, poll: float = POLL) -> bool:
    """Create the lock directory, waiting up to `give_up_after` seconds (0 = do not wait).

    A lock older than `stale_after` seconds is taken to be left over from a crashed run and is
    taken over."""
    lock = install_lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            lock.mkdir()
            return True
        except (FileExistsError, PermissionError):
            try:
                if time.time() - lock.stat().st_mtime > stale_after:
                    lock.rmdir()
                    continue
            except OSError:
                pass
            if time.time() - t0 >= give_up_after:
                return False
            time.sleep(poll)


def release_install_lock() -> None:
    try:
        install_lock_path().rmdir()
    except OSError:
        pass


def touch_install_lock() -> None:
    """Keep a held lock fresh so a long holder is never mistaken for a crashed one."""
    try:
        os.utime(install_lock_path())
    except OSError:
        pass


def install_locked(stale_after: float = STALE_AFTER) -> bool:
    try:
        return time.time() - install_lock_path().stat().st_mtime <= stale_after
    except OSError:
        return False


def ftp_paused() -> bool:
    return pause_flag_path().exists()


def _readers_quiet(quiet_seconds: float, give_up_after: float, poll: float) -> bool:
    """Wait until the readers' download folder has been empty for `quiet_seconds`."""
    scan_tmp = scan_tmp_path()
    t0 = quiet_since = time.time()
    while time.time() - t0 < give_up_after:
        busy = scan_tmp.exists() and any(scan_tmp.iterdir())
        if busy:
            quiet_since = time.time()
        elif time.time() - quiet_since >= quiet_seconds:
            return True
        time.sleep(poll)
    return False


def _raise_flag() -> bool:
    flag = pause_flag_path()
    made = not flag.exists()
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.touch()
    return made


def claim_ftp(quiet_seconds: float = 20, give_up_after: float = 600, poll: float = POLL) -> bool:
    """Ask long-running console readers (scripts/ps3_scan_endings.py) to let go of the FTP link.

    Readers finish their current file, then stay off the link while the flag file exists; their
    download folder staying empty for a while means they have. Returns True when this call
    created the flag (and so should remove it afterwards)."""
    made = _raise_flag()
    _readers_quiet(quiet_seconds, give_up_after, poll)
    return made


@contextlib.contextmanager
def console_link(wait: float = 1800, quiet_seconds: float = 20, claim_wait: float = 600, poll: float = POLL):
    """Exclusive use of the console for an install or an explicit owner command.

    Waits up to `wait` seconds for the install lock, then raises the pause flag and waits for the
    readers to go quiet (the same order as scripts/batch_songs.py). Raises ConsoleBusy when the
    lock cannot be had in time."""
    if not take_install_lock(give_up_after=wait, poll=poll):
        raise ConsoleBusy("another job is using the PS3 link")
    made = False
    try:
        made = claim_ftp(quiet_seconds=quiet_seconds, give_up_after=claim_wait, poll=poll)
        yield
    finally:
        if made:
            pause_flag_path().unlink(missing_ok=True)
        release_install_lock()


READER_QUIET = 20.0         # seconds the scanners' download folder must stay empty
READER_WAIT = 300.0         # give up (and try another round) after this long


@contextlib.contextmanager
def polite_read(quiet_seconds: float | None = None, give_up_after: float | None = None, poll: float = POLL):
    """Console use for a background job (the Songbook library scan) that gives way to all others.

    Never waits for another job: ConsoleBusy at once when the pause flag is up or the install
    lock is held (even a lock old enough to count as stale: only installers take those over).
    Otherwise it holds the lock and, like an installer, raises the pause flag and waits (in the
    background) for flag-only readers such as scripts/ps3_scan_endings.py to finish their
    current file; ConsoleBusy if they do not within `give_up_after`. Wrap the console in
    PoliteConsole so a long scan keeps its lock fresh."""
    quiet = READER_QUIET if quiet_seconds is None else quiet_seconds
    wait = READER_WAIT if give_up_after is None else give_up_after
    if ftp_paused():
        raise ConsoleBusy("pause flag is up")
    if not take_install_lock(give_up_after=0, stale_after=float("inf")):
        raise ConsoleBusy("another job is using the PS3 link")
    made = False
    try:
        if ftp_paused():           # raised between the first check and taking the lock
            raise ConsoleBusy("pause flag is up")
        made = _raise_flag()
        if not _readers_quiet(quiet, wait, poll):
            raise ConsoleBusy("a console reader is still transferring")
        yield
    finally:
        if made:
            pause_flag_path().unlink(missing_ok=True)
        release_install_lock()


class PoliteConsole:
    """A console proxy for a job inside polite_read(): refreshes the held lock before every
    operation, so a long scan is never mistaken for a crashed one, and stops (ConsoleBusy)
    if the lock was lost. Operations are whole-file, so stopping between them never aborts a
    transfer."""

    def __init__(self, con):
        self._con = con

    def __getattr__(self, name):
        attr = getattr(self._con, name)
        if name == "close" or not callable(attr):
            return attr

        def call(*args, **kwargs):
            if not install_lock_path().is_dir():
                raise ConsoleBusy("the console lock was lost; stopping")
            touch_install_lock()
            return attr(*args, **kwargs)
        return call
