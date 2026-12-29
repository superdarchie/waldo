"""read -> write -> read over every corpus chart (about 1.5 min). Prints no lyric text."""
import glob
import os

import pytest

from rb3f import midi_io

CORPUS = sorted(glob.glob("R:/corpus/mid/*.mid"))


@pytest.mark.skipif(not CORPUS, reason="corpus not present")
@pytest.mark.parametrize("path", CORPUS, ids=[os.path.basename(p)[:28] for p in CORPUS])
def test_roundtrip(path, tmp_path):
    out = tmp_path / "rt.mid"
    _a, _b, diffs = midi_io.roundtrip(path, out)
    assert diffs == []
    assert midi_io.check_written(out) == []
