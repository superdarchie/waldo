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


def _stacked_chart(backing, routing="joint"):
    from rb3f.vocals.tochart import parts_from_vocals
    from rb3f.model import part_from_json
    syl = dict(text="la", t0=.5, t1=3.5, pitch=60, voiced=True)
    word = dict(text="la", t0=.5, t1=3.5, syllables=[syl])
    phrase = dict(t0=.5, t1=3.5, words=[word], spoken=False)
    vj = dict(lead={"phrases": [phrase]}, backing={"notes": backing}, summary={"harmony_routing": routing})
    tm = TempoMap([(0, 120.)])
    parts, info = parts_from_vocals(vj, tm)
    chart = Chart(parts={key: part_from_json(part) for key, part in parts.items() if part})
    return chart, info, check.harmony_counts(chart, tm)


def test_short_chord_requires_sustained_distinct_polyphonic_evidence():
    one = dict(t=.5, dur=3., pitch=57, conf=.87)
    two = dict(t=.72, dur=2.78, pitch=64, conf=.77)
    blip = dict(t=3.4, dur=.1, pitch=67, conf=.9)
    old, _, before = _stacked_chart([one, two], "auto")
    assert before["three_part_s"] == 0
    chart, info, counts = _stacked_chart([one, two, blip])
    assert info["held_stack_notes"] == 2 and counts["three_part_s"] > 2.6
    assert counts["harm2"] == counts["harm3"] == 1
    assert chart.parts["vocals"].notes == old.parts["vocals"].notes
    for bad in (dict(conf=.4), dict(pitch=69), dict(pitch=72), dict(src="f0"), dict(dur=.9)):
        _, _, counts = _stacked_chart([one, {**two, **bad}])
        assert counts["harm2"] == counts["harm3"] == 0


def test_detect_short_chord_from_audio_without_inventing_an_extra_singer(tmp_path):
    pytest.importorskip("basic_pitch")
    pytest.importorskip("torchfcpe")
    import soundfile as sf
    from rb3f.vocals import harmony
    from rb3f.vocals.common import frame_db

    t = np.arange(4 * 16000) / 16000

    def tone(key, rate, start):
        freq = 440 * np.exp2((key - 69 + .29 * np.sin(2*np.pi*rate*t)) / 12)
        phase = np.cumsum(freq * 2*np.pi/16000)
        env = np.clip(10 * np.minimum(t - start, 3.5 - t), 0, 1)
        return env * sum(np.sin(i * phase) / i for i in range(1, 9))

    first, quiet = .2 * tone(57, 5.1, .5), .025 * tone(64, 5.6, .72)
    for second in (False, True):
        wave = (first + second * quiet).astype(np.float32)
        path = tmp_path / "test.wav"
        sf.write(path, wave, 16000)
        back = harmony.backing_notes(path, wave, frame_db(wave), -17)
        chart, _, counts = _stacked_chart(back)
        if second:
            assert counts["three_part_s"] > 2.4
            assert {chart.parts[k].notes[0].pitch for k in ("harm2", "harm3")} == {57, 64}
        else:
            assert counts["harm2"] == counts["harm3"] == 0


def test_rosvot_protocol_only_passes_local_audio_and_durations(tmp_path, monkeypatch):
    from pathlib import Path
    root = tmp_path / "backend"
    (root / "inference").mkdir(parents=True)
    (root / "inference/rosvot.py").touch()
    monkeypatch.setenv("RB3F_ROSVOT_HOME", str(root))

    def stub(cmd, **kwargs):
        data = json.loads(Path(cmd[cmd.index("--metadata")+1]).read_text())
        assert len(data) == 1 and "private" not in json.dumps(data)
        assert sum(data[0]["word_durs"]) == 2
        result = Path(cmd[cmd.index("--save_dir")+1]) / "midi"
        result.mkdir(parents=True)
        mid = mido.MidiFile(ticks_per_beat=480)
        track = mid.add_track()
        track.append(mido.Message("note_on", note=57))
        track.append(mido.Message("note_off", note=57, time=960))
        mid.save(result / (data[0]["item_name"] + ".mid"))

    monkeypatch.setattr(note_models.subprocess, "run", stub)
    spans = note_models._rosvot(np.zeros(88200), [dict(t0=.5, t1=1.5, text="private")], tmp_path)
    assert spans == [(0, 1, 57)]
