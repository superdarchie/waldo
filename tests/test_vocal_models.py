"""Opt-in vocal experiments. No music files or downloads required."""
from hashlib import sha256
import json
from zipfile import ZipFile

import mido
import numpy as np
import pytest

from rb3f.model import Chart, Span, VocalNote, VocalPart
from rb3f.timing import TempoMap
from rb3f.vocals import check, model_files, note_models, pitch, streams


def test_consensus_needs_independent_agreement_in_register():
    f, stats = pitch.consensus(np.array([220., 440., 0., 0., 220.]),
                               np.array([221., 220., 220., 220., 440.]),
                               np.array([224., 220., 220., 440., 0.]))
    np.testing.assert_allclose(f, [220, 220, 220, 0, 220])
    assert stats == {"changed_s": 0.01, "recovered_s": 0.01}
    with pytest.raises(ValueError, match="10 ms"):
        pitch.consensus(f, f[1:], f)


def test_model_install_checks_all_assets_before_installing(tmp_path, monkeypatch):
    monkeypatch.setattr(model_files, "ROOT", tmp_path / "models")
    src = tmp_path / "test.zip"
    with ZipFile(src, "w") as z:
        z.writestr("safe", b"weights")
        z.writestr("../unexpected", b"ignored")
    entry = (src.as_uri(), sha256(src.read_bytes()).hexdigest(), {"safe": "data/model"})
    monkeypatch.setitem(model_files.ASSETS, "demo", [entry, (src.as_uri(), "broken", {})])
    with pytest.raises(ValueError, match="digest"):
        model_files.install("demo")
    assert not (model_files.ROOT / "demo").exists()
    monkeypatch.setitem(model_files.ASSETS, "demo", [entry])
    model_files.install("demo")
    path = model_files.require("demo")
    assert (path / "data/model").read_bytes() == b"weights"
    assert not list(tmp_path.rglob("unexpected"))


def test_model_input_keeps_gaps_without_words():
    durs = note_models._word_lengths([{"t0": 0, "t1": 2, "text": "private"},
                                     {"t0": 2.01, "t1": 3}, {"t0": 4, "t1": 8}], 1, 5)
    assert durs == [1, 1, 1, 1]


def test_midi_exchange_respects_tempo_changes(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mid.add_track()
    track.append(mido.Message("note_on", note=57, time=480))
    track.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=480))
    track.append(mido.Message("note_on", note=57, time=480, velocity=0))
    path = tmp_path / "test.mid"
    mid.save(path)
    assert note_models._midi_spans(path, 19) == [(19.5, 21, 57)]


def _syllable():
    return dict(t0=.6, t1=2.4, voiced=True, notes=[dict(t0=.6, t1=2.4, pitch=57)])


@pytest.mark.parametrize("mode", ["flat", "short", "breath", "octave", "talky", "valid"])
def test_proposal_requires_a_voiced_change(mode):
    syl = _syllable()
    midi = np.r_[np.full(150, 57.), np.full(150, {"flat": 57., "octave": 69.}.get(mode, 60.7))]
    if mode == "breath":
        midi[145:155] = np.nan
    if mode == "talky":
        syl["voiced"] = False
    note_models.refine(syl, dict(midi=midi, boundaries=np.array([.65 if mode == "short" else 1.5])))
    if mode == "valid":
        assert syl["extra_boundaries"] == 1
        assert syl["notes"][0]["t1"] == syl["notes"][1]["t0"] == 1.5
        assert syl["notes"][1]["pitch"] == 60.7
    else:
        assert syl["notes"] == _syllable()["notes"]


def test_chord_assignment_avoids_greedy_swap_and_reserves_held_singers():
    def event(t, p, end=None, conf=.8):
        return dict(t0=t, t1=end or t+.8, pitch=p, conf=conf)

    lines, stats = streams.form_streams_joint([
        event(1, 64), event(1.01, 60), event(2, 61), event(2.02, 57)])
    assert [[e["pitch"] for e in line] for line in lines] == [[64, 61], [60, 57]]
    assert stats["joint_attacks"] == 2
    lines, stats = streams.form_streams_joint(
        [event(1, 60, 4), event(2, 61, conf=.1), event(2, 67), event(2, 52)], max_voices=3)
    assert sorted(e["pitch"] for line in lines for e in line) == [52, 60, 67]
    assert stats["dropped_4th_voice"] == 1


def test_aggregate_profile_uses_numeric_values_only():
    chart = Chart(parts={"vocals": VocalPart(phrases=[Span(0, 1920)],
                  notes=[VocalNote(0, 960, 57, "private"), VocalNote(960, 480, 58, "+", "+")])})
    profile = check.authoring_profile(chart, TempoMap([(0, 120.)]))
    assert profile["reference_songs"] == 115
    assert profile["metrics"]["notes_per_phrase"]["value"] == 2
    assert profile["metrics"]["pitch_range"]["value"] == 1
    assert "private" not in json.dumps(profile)


@pytest.mark.parametrize("model", ["game", "some"])
def test_installed_models_find_a_real_change_in_a_synthetic_signal(model):
    if not all(model_files.installed(k) for k in ("rmvpe", model)):
        pytest.skip("optional model files are absent")
    pytest.importorskip("onnxruntime")
    if model == "some":
        pytest.importorskip("torch", minversion="2.6")
    t = np.arange(48000) / 16000
    phase = np.cumsum(np.where(t < 1.5, 220, 272) * 2 * np.pi / 16000)
    envelope = np.clip(20 * np.minimum(t - .6, 2.4 - t), 0, 1)
    signal = (envelope * sum(.38/k * np.sin(phase*k) for k in range(1, 8))).astype(np.float32)
    trk = pitch.track(signal, tracker="rmvpe")
    trk["boundaries"] = note_models.boundaries(signal, [], model, "en")
    syl = _syllable()
    note_models.refine(syl, trk)
    assert len(syl["notes"]) == 2
    assert abs(syl["notes"][1]["t0"] - 1.5) < .05
    assert abs(syl["notes"][0]["pitch"] - 57) < .2
