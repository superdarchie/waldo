"""Every test runs against a private project root, so no test can touch the factory's real data.

`rb3f.config.ROOT` is the real project root (R:/) whenever R:/rb3f exists, also when the tests run
from a worktree. This guard points ROOT, SONGS, CORPUS, INPUT, DIST and CONFIG_FILE at a fresh
temporary folder for each test, and the console lock, pause flags and Songbook state
(`rb3f.consolelock.tmp_dir()`) always. A test that needs to *read* the real songs/ or corpus/
folders says so with `@pytest.mark.real_data` (its config paths then stay real, read-only by
convention; the console markers are still private). After every test the guard fails loudly if
this process left a console lock, a pause flag or Songbook state under the real root.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rb3f import config, consolelock

REAL_ROOT = Path(config.ROOT)
REAL_TMP = REAL_ROOT / "tmp"
SONGBOOK_STATE = ("installs.json", "rejected.json")


def pytest_configure(config):
    config.addinivalue_line("markers", "real_data: reads (never writes) the factory's real songs/ and corpus/")


def _mine_under_real_root() -> list[str]:
    """Console markers or Songbook state under the real root that belong to this process."""
    found = []
    if consolelock.owner(REAL_TMP / "ps3_install.lock").get("pid") == os.getpid():
        found.append("tmp/ps3_install.lock")
    for flag in REAL_TMP.glob("ps3_ftp_pause.*.flag"):
        try:
            if json.loads(flag.read_text(encoding="utf-8")).get("pid") == os.getpid():
                found.append(f"tmp/{flag.name}")
        except (OSError, ValueError):
            pass
    return found


def _state_times() -> dict:
    out = {}
    for name in SONGBOOK_STATE:
        try:
            out[name] = (REAL_TMP / "songbook" / name).stat().st_mtime_ns
        except OSError:
            out[name] = None
    return out


@pytest.fixture(autouse=True)
def private_project_root(request, tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("project")
    if request.node.get_closest_marker("real_data") is None:
        monkeypatch.setattr(config, "ROOT", root)
        for key in ("SONGS", "CORPUS", "INPUT", "DIST"):
            monkeypatch.setattr(config, key, root / key.lower())
        monkeypatch.setattr(config, "CONFIG_FILE", root / "config.yaml")
    private_tmp = root / "tmp"
    monkeypatch.setattr(consolelock, "tmp_dir", lambda: private_tmp if config.ROOT == REAL_ROOT
                        else Path(config.ROOT) / "tmp")
    state = _state_times()
    yield root
    leaked = _mine_under_real_root()
    if _state_times() != state:
        leaked.append("tmp/songbook state")
    if leaked:
        pytest.fail(f"test touched console safety markers of the real project: {leaked}")
