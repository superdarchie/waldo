"""Every test runs against a private project root, so no test can touch the factory's real data.

`rb3f.config.ROOT` is the real project root (R:/) whenever R:/rb3f exists, also when the tests run
from a worktree. This guard, for each test:

* points ROOT, SONGS, CORPUS, INPUT, DIST and CONFIG_FILE at a fresh temporary folder, and sets
  RB3F_TEST_ROOT (tests only; the scripts print a line when they see it) so the scripts in
  scripts/ (batch_songs.py, ps3_*.py, ...) take it as their data root when a test (or a child
  process it starts) loads them. It does not redirect the rb3f package: the guard patches that;
* keeps the console lock, pause flags and Songbook state (`rb3f.consolelock.tmp_dir()`) private,
  always, and fails the test if anything asked for that folder under the real root;
* tags every lock token with RB3F_LOCK_TAG, also in child processes, and fails the test if a
  tagged marker shows up under the real root. That check only lists names: it never opens a file
  there, so it cannot get in the way of a real install that releases its lock meanwhile.

A test that needs to *read* the real songs/ or corpus/ folders says so with
`@pytest.mark.real_data` (its config paths and RB3F_TEST_ROOT then stay real, read-only by convention;
the console markers stay private).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from rb3f import config, consolelock

REAL_ROOT = Path(config.ROOT)
REAL_TMP = REAL_ROOT / "tmp"
SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SCRIPT_PREFIXES = tuple({str(SCRIPTS).lower(), str(Path(__file__).parent.parent / "scripts").lower()})
TAG = "pytest-"


def pytest_configure(config):
    config.addinivalue_line("markers", "real_data: reads (never writes) the factory's real songs/ and corpus/")


def _tagged_under_real_root() -> list[str]:
    found = []
    for folder in (REAL_TMP, REAL_TMP / "ps3_install.lock"):
        try:
            names = [p.name for p in folder.iterdir()]
        except OSError:
            continue
        found += [f"{folder.name}/{n}" for n in names if TAG in n]
    return found


REAL_PREFIXES = tuple({str(REAL_ROOT).lower().rstrip("\\/") + "\\", str(REAL_ROOT.resolve()).lower().rstrip("\\/") + "\\"})


def _under(path, root: Path = REAL_ROOT) -> bool:
    """Is `path` inside the real project root (by its R: name or its long real name)?"""
    text = str(Path(path)).lower().replace("/", "\\").rstrip("\\") + "\\"
    return text.startswith(REAL_PREFIXES)


@pytest.fixture(autouse=True)
def private_project_root(request, tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("project")
    real_data = request.node.get_closest_marker("real_data") is not None
    if not real_data:
        monkeypatch.setattr(config, "ROOT", root)
        for key in ("SONGS", "CORPUS", "INPUT", "DIST"):
            monkeypatch.setattr(config, key, root / key.lower())
        monkeypatch.setattr(config, "CONFIG_FILE", root / "config.yaml")
        monkeypatch.setenv("RB3F_TEST_ROOT", str(root))
    monkeypatch.setenv(consolelock.TAG_ENV, TAG)
    private_tmp, asked = root / "tmp", []

    def tmp_dir():
        path = private_tmp if config.ROOT == REAL_ROOT else Path(config.ROOT) / "tmp"
        if _under(path, REAL_ROOT):
            asked.append(path)
            return private_tmp
        return path

    monkeypatch.setattr(consolelock, "tmp_dir", tmp_dir)
    before = set(_tagged_under_real_root())
    yield root
    leaked = sorted(set(_tagged_under_real_root()) - before)
    if asked:
        leaked.append(f"console state asked for under the real root: {asked[0]}")
    if not real_data:
        for name, module in list(sys.modules.items()):
            file = str(getattr(module, "__file__", None) or "").lower()
            if file.startswith(SCRIPT_PREFIXES):
                for attr in ("ROOT", "TMP", "BACKUP", "SCAN", "OUT", "WORK"):
                    value = getattr(module, attr, None)
                    if isinstance(value, Path) and _under(value, REAL_ROOT):
                        leaked.append(f"{name}.{attr} points at the real project")
    if leaked:
        pytest.fail(f"test touched console safety markers or data of the real project: {leaked}")
