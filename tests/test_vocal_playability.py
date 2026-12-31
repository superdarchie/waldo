"""Synthetic signals, placeholders and local scratch charts only."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rb3f import config, midi_io
from rb3f.model import Chart, Span, VocalNote, VocalPart
from rb3f.timing import TempoMap
from rb3f.vocals import check, duet, evaluate, notes, pitch, tochart

TM = TempoMap([(0, 120.0)])


def _track(values):
    midi = np.asarray(values, float)
    return {"midi": midi, "voiced": np.isfinite(midi), "f0": np.where(np.isfinite(midi), 220., 0.)}


def _chart(ns, duration=4):
    part = VocalPart(phrases=[Span(0, TM.sec_to_tick(duration))], notes=ns)
    return Chart(parts={"vocals": part})


def _word(t, end, p, **kwargs):
    syl = {"t0": t, "t1": end, "pitch": p, "text": "la", "voiced": True, "stable_frac": 0.9}
    return {"t0": t, "t1": end, "text": "la", "syllables": [syl], **kwargs}


def _analysis(ws):
    ph = {"words": ws, "t0": ws[0]["t0"], "t1": ws[-1]["t1"]}
    return {"lead": {"phrases": [ph]}, "summary": {}, "backing": {"notes": []}}


def test_phrase_padding_does_not_get_credit_and_octave_is_separate():
    ch = _chart([VocalNote(0, 960, 60, "la")])
    r = check.check(ch, TM, _track(np.full(400, 72.)))
    assert r["uncovered_s"] == 0.0
    p = r["playability"]
    assert p["voiced_without_note_s"] == p["inside_phrase_without_note_s"] == p["longest_inside_gap_s"] == 3
    assert p["same_register_share"] == 0 and p["octave_folded_share"] == 1
    assert p["octave_folded_voiced_recall"] == 0.25
    assert "1.00-4.00" in r["windows"][0]["flags"][0]


def test_melisma_and_talky_time_are_counted_once():
    ch = _chart([VocalNote(0, 480, 60, "la"), VocalNote(480, 480, 60, "+", "+"),
                 VocalNote(960, 960, 60, "la", "#")])
    r = check.check(ch, TM, _track(np.r_[np.full(25, np.nan), np.full(175, 60.)]))
    p = r["playability"]
    assert p["syllables"] == 2 and p["continuations"] == 1
    assert p["talky_s"] == 1 and p["voiced_under_pitch_s"] == 0.75
    assert p["unvoiced_under_note_s"] == 0.25 and p["voiced_under_note_s"] == 1.75
    assert p["octave_folded_voiced_recall"] == 0.429
    silent = check.check(ch, TM, _track(np.full(200, np.nan)))["playability"]
    assert silent["octave_folded_share"] is None and silent["octave_folded_voiced_recall"] is None
    json.dumps(r, allow_nan=False)


def test_duet_never_chooses_the_more_favourable_pitch():
    a, b, shared, extra = [VocalNote(i * 960, 960, 60, "la") for i in range(4)]
    ch = _chart([a, b, shared, extra])
    ch.parts["harm1"] = VocalPart(notes=[a, shared])
    ch.parts["harm2"] = VocalPart(notes=[b, shared])
    r = check.check_duet(ch, TM, _track(np.full(400, 64.)), _track(np.full(400, 60.)))
    assert r["ambiguous_solo_notes"] == r["unmatched_solo_notes"] == 1
    assert r["harm1"]["solo_notes"]["wrong"] == r["harm2"]["solo_notes"]["ok"] == 1
    assert r["harm1"]["solo_octave_folded_share"] == 0
    h = check.vocals_hash(ch)
    ch.parts["harm1"].notes[0] = a._replace(flags="#")
    assert check.vocals_hash(ch) != h


@pytest.mark.parametrize("end,spoken,expected", [(90, False, 1), (113, False, 0), (90, True, 0)])
def test_duet_handoff_recovers_only_unvoiced_tail_overlap(end, spoken, expected):
    a = _word(0., 1.20, 60, singer="A", spoken_hint=spoken)
    b = _word(1., 1.60, 67, singer="B")
    tracks = {"A": _track(np.r_[np.full(end, 60.), np.full(200 - end, np.nan)]),
              "B": _track(np.r_[np.full(100, np.nan), np.full(60, 67.), np.full(40, np.nan)])}
    m = {"lead_active": tracks["A"]["voiced"], "back_active": tracks["B"]["voiced"]}
    assert duet.trim_handoffs([a], [b], tracks, m) == expected
    solo, other = duet.solo_line(duet.segments([a], "A"), duet.segments([b], "B"))
    if expected:
        assert solo == [a, b] and not other
        assert a["t1"] == a["syllables"][-1]["t1"] == pytest.approx(0.92)
        assert a["syllables"][-1]["pitch"] == 60
        assert a["t1"] < b["t0"]
    else:
        assert a["t1"] == 1.20 and solo == [a] and other[0]["words"] == [b]


def test_duet_solo_time_measures_actual_notes_without_padding():
    mask = np.arange(400) < 200
    m = {"n": 400, "a_solo": mask, "b_solo": ~mask, "overlap": np.zeros(400, bool)}
    result = duet.coverage_report(m, [(0, 4)], [(0, 1), (2, 2.5)], [])
    assert result["a_solo_charted_s"] == result["b_solo_charted_s"] == 2
    assert result["a_solo_without_note_s"] == 1
    assert result["b_solo_without_note_s"] == 1.5


def test_range_only_keeps_a_real_register_change_and_stays_legal():
    vj = _analysis([_word(i, i + 0.8, p) for i, p in enumerate((60, 60, 72, 60, 96), start=1)])
    normal, _, _ = tochart.build_lead(vj, TM)
    vj["summary"]["octaves"] = "range"
    direct, _, info = tochart.build_lead(vj, TM)
    assert normal["notes"][2][2] == normal["notes"][0][2]
    assert [n[2] for n in direct["notes"]] == [60, 60, 72, 60, 72]
    assert not info["octave_shifts"]


def test_conservative_protects_stable_fast_words_and_respects_speech():
    words = [_word(k / 8, (k + 1) / 8, 60) for k in range(8)]
    ph = _analysis(words)["lead"]["phrases"][0]
    trk = {"midi_s": np.tile([60., 60., 60.25, 60.25], 25)}
    notes.decide_spoken([ph], trk)
    assert ph["spoken"]
    notes.decide_spoken([ph], trk, "conservative")
    assert not ph["spoken"] and not any(w["unpitched"] for w in words)
    for w in words:
        w["syllables"][0]["stable_frac"] = 0
    notes.decide_spoken([ph], trk, "conservative")
    assert ph["spoken"]
    notes.decide_spoken([ph], trk, "off")
    assert not ph["spoken"]
    words[0]["spoken_hint"] = True
    notes.decide_spoken([ph], trk, "off")
    assert ph["spoken"]


def test_swift_resampling_keeps_unvoiced_intervals_and_does_not_extrapolate():
    r = SimpleNamespace(timestamps=np.arange(4) * 0.016, confidence=np.array([1., 0.1, 1., 1.]),
                        pitch_hz=np.array([220., 220., 440., np.nan]))
    assert pitch._swift_frames(r, 8).tolist() == [220, 0, 0, 440, 440, 0, 0, 0]


def test_swift_real_cpu_model_on_isolated_tone():
    pytest.importorskip("swift_f0")
    x = np.zeros(64000, np.float32)
    x[16000:48000] = 0.5 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)
    track = pitch.track(x, tracker="swift")
    assert len(track["f0"]) == 400
    assert not track["f0"][:90].any() and not track["f0"][310:].any()
    assert np.median(track["f0"][120:280]) == pytest.approx(220., abs=2.)


def test_reference_time_score_penalises_omissions_extras_and_talkies():
    ref = [{"t0": 0., "t1": 2., "pitch": 60}]
    est = [{"t0": -0.5, "t1": 0., "pitch": 60}, {"t0": 0., "t1": 1., "pitch": 72},
           {"t0": 1., "t1": 1.5, "pitch": None}]
    r = evaluate.pitch_time_score(ref, est)
    assert r["within1_same_register"]["f1"] == 0
    assert r["within1_octave_folded"] == {"n_ref": 200, "n_est": 150, "precision": 0.667, "recall": 0.5, "f1": 0.571}


def test_scratch_candidate_uses_baseline_alignment_for_real_midi(tmp_path, monkeypatch):
    pytest.importorskip("mir_eval")
    monkeypatch.setattr(config, "SONGS", tmp_path)
    p = tmp_path / "fixture" / "analysis"
    config.save_json(p / "beatgrid.json",
                     {"beats": [{"bar": 1 + k // 4, "beat": 1 + k % 4, "t": k / 2} for k in range(16)]})
    ref = tmp_path / "reference.mid"
    midi_io.write_midi(_chart([VocalNote(960, 480, 60, "la")]), ref)
    config.save_json(p / "vocals.json", _analysis([_word(1., 1.5, 60)]))
    candidate = tmp_path / "later.json"
    config.save_json(candidate, _analysis([_word(1.25, 1.75, 72)]))
    r = evaluate.evaluate_song("fixture", str(ref), candidate=str(candidate), out=tmp_path / "comparison.json")
    assert r["main"]["offset_s"] == r["candidate"]["offset_s"] == 0
    assert r["main"]["pitch_time"]["within1_octave_folded"]["f1"] == 1
    assert r["candidate"]["pitch_time"]["within1_octave_folded"]["f1"] == 0.5
    assert r["candidate"]["onset_100ms"]["f1"] == 0
    assert '"la"' not in (tmp_path / "comparison.json").read_text()


def test_candidate_check_does_not_touch_active_chart_or_report(tmp_path, monkeypatch):
    ch = _chart([VocalNote(0, 960, 60, "la")])
    cp = tmp_path / "chart" / "chart.json"
    cp.parent.mkdir()
    ch.save(cp)
    before = cp.read_bytes()
    active = tmp_path / "qa" / "vocals" / "check.json"
    config.save_json(active, {"current": True})
    candidate = tmp_path / "candidate.json"
    vj = _analysis([_word(1., 2., 72)])
    vj["summary"] = {"octaves": "range"}
    config.save_json(candidate, vj)
    monkeypatch.setattr(check, "read_mono", lambda _: np.zeros(32000))
    monkeypatch.setattr(check, "crepe_track", lambda _: _track(np.full(200, 72.)))
    rep = check.run(tmp_path, candidate=str(candidate), png=False)
    assert rep["source"] == "candidate" and rep["analysis_settings"]["octaves"] == "range"
    assert rep["notes"]["ok"] == 1 and rep["notes"]["octave"] == 0
    assert (tmp_path / "qa" / "vocals_candidate" / "check.json").exists()
    assert cp.read_bytes() == before and config.load_json(active) == {"current": True}


def test_tracker_chunk_endpoint_is_not_duplicated(monkeypatch):
    torch = pytest.importorskip("torch")
    torchcrepe = pytest.importorskip("torchcrepe")

    def padded(seg, sr, hop, *args, **kwargs):
        n = seg.shape[1] // hop + 1
        hz = torch.full((1, n), 220.)
        hz[0, -1] = 880.
        return hz, torch.ones_like(hz)

    monkeypatch.setattr(torchcrepe, "predict", padded)
    result = check.crepe_track(np.ones(31 * 16000, np.float32), device="cpu")
    assert len(result["midi"]) == 3100
    assert np.allclose(result["midi"], 57.0)


def test_promotion_cannot_turn_a_solo_reply_into_a_unison(monkeypatch):
    from rb3f.vocals import pipeline

    t = np.arange(7 * 16000) / 16000
    a = (t >= 1) & (t < 2.25)
    b = (t >= 3) & (t < 5.5)
    samples = {"vocals_lead": 0.5 * a, "vocals_backing": 0.5 * b}
    p = SimpleNamespace(stem=lambda _: SimpleNamespace(exists=lambda: True))
    monkeypatch.setattr(pipeline, "cached_mono16", lambda _, name: samples[name])
    signal, promoted = pipeline.lead_signal(p, "vocals_lead")
    assert len(promoted) == 1

    def trk(x):
        active = x[::160] > 0.01
        return dict(_track(np.where(active, 57., np.nan)), db=np.where(active, -6., -110.), ref_db=-6.)

    # The ordinary solo track still gets the loud backing passage.
    mix, back = trk(signal), trk(samples["vocals_backing"])
    clean = pipeline._duet_lead(mix, samples["vocals_lead"], promoted)
    assert duet.stats(mix, back)["b_solo_s"] == 0.
    stats = duet.stats(clean, back)
    assert stats["b_solo_s"] == 2.5 and stats["overlap_s"] == 0 and stats["turns"] == 1


def test_compare_changes_one_factor_at_a_time_and_shares_the_judge(tmp_path, monkeypatch):
    import csv
    from rb3f import playtests
    from rb3f.cli import main
    from rb3f.vocals import pipeline

    monkeypatch.setattr(config, "SONGS", tmp_path)
    song = tmp_path / "fixture"
    monkeypatch.setattr(config, "CORPUS", tmp_path / "private")
    key = playtests.identity(dict(shortname="fixture", folder=None))
    playtests.add([dict(song=key, revision="", at_s=1, issue="late", part=p) for p in ("vocals", "harm3")])
    cp = song / "chart" / "chart.json"
    cp.parent.mkdir(parents=True)
    _chart([VocalNote(960, 960, 60, "la")]).save(cp)
    chart_before = cp.read_bytes()
    seen, judged = [], []

    def analyse(slug, out_path, update_song, **options):
        assert slug == "fixture" and not update_song
        seen.append(options)
        vj = _analysis([_word(1., 2., 60)])
        vj["summary"] = options
        config.save_json(out_path, vj)
        return vj

    def track(audio):
        judged.append(True)
        return _track(np.full(200, 60.))

    monkeypatch.setattr(pipeline, "analyse", analyse)
    monkeypatch.setattr(check, "read_mono", lambda _: np.zeros(32000))
    monkeypatch.setattr(check, "crepe_track", track)
    assert main(["vocals-compare", "fixture", "--include", "joint"]) == 0
    assert len(judged) == 1
    assert seen == [{"pitch_tracker": "fcpe", "octaves": "auto", "talkies": "auto"},
                    {"pitch_tracker": "fcpe", "octaves": "range", "talkies": "auto"},
                    {"pitch_tracker": "fcpe", "octaves": "auto", "talkies": "conservative"}]
    assert cp.read_bytes() == chart_before
    assert not (song / "analysis" / "vocals.json").exists() and not (song / "qa" / "vocals").exists()
    lines = (song / "qa" / "vocals_compare" / "summary.csv").read_text().splitlines()
    assert "harm1_silent_notes" in lines[0] and "harm2_missed_s" in lines[0]
    assert [line.split(",")[0] for line in lines[1:]] == ["current", "default", "range", "conservative", "joint"]
    baseline = config.load_json(song / "analysis/vocal_candidates/default/vocals.json")
    joint = config.load_json(song / "analysis/vocal_candidates/joint/vocals.json")
    assert joint["summary"].pop("harmony_routing") == "joint"
    assert joint == baseline
    with (song / "qa/vocals_compare/playtests.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    current = next(r for r in rows if r["part"] == "vocals" and r["variant"] == "current")
    assert float(current["voiced_without_note_s"]) == 1 and float(current["target_s"]) == 1
    assert all(r["voiced_s"] == "" for r in rows if r["part"] == "harm3")


def test_solo_gap_review_finds_tail_inside_otherwise_good_note_and_ignores_rests():
    chart = _chart([VocalNote(0, 1920, 60, "la"), VocalNote(2880, 960, None, "la", "#")])
    track = _track(np.r_[np.full(140, 60.), np.full(260, np.nan)])
    track.update(db=np.r_[np.full(140, -15.), np.full(160, -90.), np.full(100, -18.)], ref_db=-15.)
    assert check.check(chart, chart.tempo(), track)["notes"]["ok"] == 1
    assert check.solo_gaps(chart, track, track["db"]) == [
        dict(start=1.4, end=2., bar=1, quiet_s=.6, unvoiced_s=.6)]
    # A voice still audible on the full vocal stem weakens the evidence of silence.
    assert check.solo_gaps(chart, track, np.full(400, -18.))[0]["quiet_s"] == 0


def test_solo_gap_review_ignores_breath_and_detects_silent_speech():
    chart = _chart([VocalNote(0, 960, 60, "la"), VocalNote(2880, 960, None, "la", "#")])
    track = _track(np.r_[np.full(90, 60.), np.full(310, np.nan)])
    track.update(db=np.r_[np.full(90, -15.), np.full(310, -90.)], ref_db=-15.)
    assert check.solo_gaps(chart, track, track["db"]) == [
        dict(start=3., end=4., bar=2, quiet_s=1., unvoiced_s=1.)]


def test_solo_gap_cli_reads_only_chart_and_stems(tmp_path, monkeypatch, capsys):
    from rb3f.cli import main
    monkeypatch.setattr(config, "SONGS", tmp_path)
    path = tmp_path / "we_know_the_way" / "chart/chart.json"
    path.parent.mkdir(parents=True)
    _chart([VocalNote(0, 960, 60, "private")]).save(path)
    before = path.read_bytes()
    track = _track(np.full(100, np.nan))
    track.update(db=np.full(100, -90.), ref_db=-15.)
    monkeypatch.setattr(check, "read_mono", lambda path: np.zeros(16000))
    monkeypatch.setattr(check, "crepe_track", lambda x: track)
    assert main(["vocals-check", "we_know_the_way", "--solo-gaps"]) == 0
    out = capsys.readouterr().out
    assert "0:00.00 - 0:01.00" in out and "private" not in out
    assert path.read_bytes() == before
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]
