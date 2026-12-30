"""Beat-grid repairs in rb3f.audio.beats on synthetic beat sequences (no audio, no model)."""
import numpy as np
import pytest

from rb3f.audio import beats as bm

T = 0.5          # 120 BPM


def steady(n, t0=1.0, ibi=T):
    return t0 + ibi * np.arange(n)


# ----------------------------------------------------------------------------- drop_close
def test_drop_close_keeps_the_regular_beat_of_an_eighth_pair():
    b = steady(40)
    # an 8th-note beat between beats 20 and 21, with a *higher* activation than beat 21
    extra = b[20] + 0.26
    bb = np.sort(np.concatenate([b, [extra]]))
    bp = np.full(int(30 * 50), 0.5)
    bp[int(round(extra * 50))] = 1.0
    out, _, nd = bm.drop_close(bb, bp)
    assert nd == 1
    assert np.allclose(out, b)                      # the regular beat survives, no 1.5-beat interval
    assert np.max(np.diff(out)) < 1.2 * T


def test_drop_close_prefers_dropping_an_inferred_beat_on_a_tie():
    b = steady(40)
    gen = b[20] + 0.25                               # generated beat exactly between two tracked ones
    bb = np.sort(np.concatenate([b, [gen]]))
    inf = np.isclose(bb, gen)
    out, oinf, nd = bm.drop_close(bb, np.ones(1), inf)
    assert nd == 1 and not oinf.any()
    assert np.allclose(out, b)


# ----------------------------------------------------------------------------- halve_local
def test_halve_local_follows_the_downbeats_after_a_parity_flip():
    true = steady(120)                               # the pulse
    fast = np.sort(np.concatenate([true, true[:-1] + T / 2]))   # tracked at double time
    # one missed off-beat in the middle flips the parity of a global every-other pick
    k = int(np.argmin(np.abs(fast - (true[60] + T / 2))))
    fast = np.delete(fast, k)
    for ph in (0, 1):                                # a global every-other pick is wrong somewhere
        pick = fast[ph::2]
        assert max(np.min(np.abs(pick - t)) for t in true[2:-2]) > 0.2
    d = true[::4]
    low = []
    out, _ = bm.halve_local(fast, np.zeros(len(fast), bool), d, low)
    err = np.array([np.min(np.abs(out - t)) for t in true[2:-2]])
    assert np.max(err) < 0.03
    assert any("double-time tracking halved" in s[2] for s in low)


def test_halve_local_keeps_a_stretch_already_at_the_pulse():
    slow = steady(40)                                # first 40 beats tracked at the pulse
    rest = slow[-1] + T * np.arange(1, 81)
    fast = np.sort(np.concatenate([rest, rest[:-1] + T / 2]))
    b = np.concatenate([slow, fast])
    d = np.concatenate([slow, rest])[::4]
    out, _ = bm.halve_local(b, np.zeros(len(b), bool), d, [])
    want = np.concatenate([slow, rest])
    err = np.array([np.min(np.abs(out - t)) for t in want[2:-2]])
    assert np.max(err) < 0.03
    assert np.all(np.diff(out) > 0.8 * T)


# ----------------------------------------------------------------------------- fix_metric_level
def test_half_rate_span_is_subdivided_from_the_trackers_own_beats():
    a = steady(60)
    mid = a[-1] + 2 * 0.47 * np.arange(1, 21)        # tracker at half the pulse, at a different tempo
    c = mid[-1] + T * np.arange(1, 61)
    b = np.concatenate([a, mid, c])
    env = np.zeros(int((b[-1] + 2) * 100))
    low = []
    out, inf, _ = bm.fix_metric_level(b, np.zeros(len(b), bool), np.array([]), env, low)
    assert any("subdivided x2" in s[2] for s in low)
    for t in mid:                                    # tracker beats are kept...
        assert np.min(np.abs(out - t)) < 1e-9
    seg = out[(out >= mid[0]) & (out <= mid[-1])]
    assert np.allclose(np.diff(seg), 0.47, atol=1e-6)  # ...and the span follows its own tempo


# ----------------------------------------------------------------------------- phase slips
def test_short_off_beat_stretch_between_two_slips_is_rephased():
    true = steady(80)
    b = np.concatenate([true[:30], true[30:35] + T / 2, true[36:]])   # 5 beats half a beat late, one lost
    low = []
    out, inf, opt = bm.repair_phase_slips(b, np.zeros(len(b), bool), low, cand=true)
    assert np.allclose(out, true)
    assert not opt.any()
    assert any("beat phase slip repaired" in s[2] for s in low)


def test_slip_between_two_long_stretches_gets_an_optional_beat():
    b = np.concatenate([steady(60), steady(60, t0=1.0 + 60 * T + T / 2)])   # 1.5-beat interval once
    low = []
    out, inf, opt = bm.repair_phase_slips(b, np.zeros(len(b), bool), low)
    assert len(out) == len(b) + 1 and opt.sum() == 1
    assert any("beat phase jump" in s[2] for s in low)


def test_pitched_onsets_on_the_current_beats_block_a_rephase():
    true = steady(80)
    late = true[30:35] + T / 2
    b = np.concatenate([true[:30], late, true[36:]])
    env = np.zeros(int((true[-1] + 2) * 100))
    for t in late:                                   # the pitched stems agree with the late stretch
        env[int(round(t * 100))] = 1.0
    out, _, _ = bm.repair_phase_slips(b, np.zeros(len(b), bool), [], cand=true, phase_env=env)
    for t in late:
        assert np.min(np.abs(out - t)) < 1e-9


# ----------------------------------------------------------------------------- bars
def _feats(b, downs):
    dp = np.full(len(b), 0.05)
    dp[downs] = 0.95
    return {"dp": dp}


def test_optional_beat_is_used_only_when_the_bar_evidence_needs_it():
    b = steady(81)
    # downbeats every 4 beats; beat 40 is optional and the downbeats after it continue the count
    # only if it is kept
    f = _feats(b, np.arange(0, 81, 4))
    opt = np.zeros(81, bool)
    opt[40] = True
    *_, keep = bm.assign_bars(b, f, [], optional=opt)
    assert keep.all()
    # now the downbeats after beat 40 come one beat later (41, 45, ...): without beat 40 they are
    # exactly 4 beats apart, so the optional beat must go
    downs = np.concatenate([np.arange(0, 40, 4), np.arange(41, 81, 4)])
    *_, keep = bm.assign_bars(b, _feats(b, downs), [], optional=opt)
    assert not keep[40] and keep.sum() == 80


def _cycle_chroma(n, period=8, shift_at=None, shift=0):
    """Half-beat chroma of a repeating chord cycle (one chord per 2 beats)."""
    rng = np.random.default_rng(0)
    chords = rng.normal(size=(period // 2, 24))
    X = np.array([chords[((i + (shift if shift_at is not None and i >= shift_at else 0)) % period) // 2] for i in range(n)])
    X = X - X.mean(1, keepdims=True)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _pos_with_pair(n, a, z, M=4):
    """Regular 4/4 labels, but beats [a, z) shifted by 2 (two cancelling 2/4 bars)."""
    pos = np.arange(n) % M
    pos[a:z] = (np.arange(a, z) + 2) % M
    return pos + 1


def test_cancelling_pair_reverted_when_the_harmony_keeps_the_prevailing_phase():
    n = 400
    X = _cycle_chroma(n)
    pos = _pos_with_pair(n, 202, 226)   # downbeat flips by 2 beats for 6 bars and back
    out, notes = bm.verify_irregular_bars(pos, X, 4)
    assert np.array_equal(out, np.arange(n) % 4 + 1)
    assert any(k[0] == "reverted" for k in notes)


def test_odd_bar_kept_when_the_repeated_material_really_moves():
    n = 400
    # the music itself shifts by 2 beats at beat 202 (a real 2/4 bar), and the labels follow it
    X = _cycle_chroma(n, shift_at=202, shift=2)
    pos = np.arange(n) % 4
    pos[202:] = (np.arange(202, n) + 2) % 4
    out, notes = bm.verify_irregular_bars(pos + 1, X, 4)
    assert np.array_equal(out, pos + 1)
    assert any("confirmed" in v for v in notes.values())


def test_cancelling_pair_without_any_evidence_is_reverted():
    n = 200
    pos = _pos_with_pair(n, 100, 112)
    out, _ = bm.verify_irregular_bars(pos, None, 4)
    assert np.array_equal(out, np.arange(n) % 4 + 1)


# ----------------------------------------------------------------------------- confidence
def test_flagged_fraction_counts_overlaps_once_and_weights_by_severity():
    spans = [[0.0, 50.0, "meter uncertain (weak)"], [0.0, 50.0, "rubato / unsteady tempo"],
             [0.0, 100.0, "half/double-time ambiguous (off-beat activation 0.4)"]]
    assert bm.flagged_fraction(spans, 0.0, 100.0) == pytest.approx(0.15, abs=0.01)
    assert bm.flagged_fraction([], 0.0, 100.0) == 0.0


# ----------------------------------------------------------------------------- end to end
def test_build_grid_steady_song_with_a_downbeat_flip_has_no_odd_bars():
    n = 240
    b = steady(n, t0=1.0)
    fps = bm.FPS
    L = int((b[-1] + 5) * fps)
    bp = np.zeros(L)
    dp = np.zeros(L)
    for t in b:
        bp[int(round(t * fps))] = 1.0
    downs = list(range(0, n, 4))
    downs = [i for i in downs if not 100 <= i < 124] + list(range(102, 124, 4))   # 2-beat flip for 6 bars
    for i in downs:
        dp[int(round(b[i] * fps))] = 1.0
    g = bm.build_grid(b, b[downs], bp, dp, b[-1] + 2, 0.9, b[-1] + 0.5)
    assert bm.check_grid(g) == []
    assert [t["num"] for t in g["time_signatures"]] == [4]
    assert any("bar phase flip reverted" in s[2] for s in g["confidence"]["low_spans"])


def test_build_grid_keeps_a_previous_padding_when_possible():
    b = steady(120, t0=1.0)
    fps = bm.FPS
    L = int((b[-1] + 5) * fps)
    bp, dp = np.zeros(L), np.zeros(L)
    for i, t in enumerate(b):
        bp[int(round(t * fps))] = 1.0
        if i % 4 == 0:
            dp[int(round(t * fps))] = 1.0
    g0 = bm.build_grid(b, b[::4], bp, dp, b[-1] + 2, 0.9, b[-1] + 0.5)
    hint = g0["pad_samples"] + int(0.05 * bm.SR)
    g1 = bm.build_grid(b, b[::4], bp, dp, b[-1] + 2, 0.9, b[-1] + 0.5, pad_hint_samples=hint)
    assert g1["pad_samples"] == hint and g1["time_base"].startswith("kept")
    assert bm.check_grid(g1) == []


# ----------------------------------------------------------------------------- smoothing
def _quantised(t, step=0.02):
    return np.round(np.asarray(t) / step) * step


def test_smoothing_removes_frame_jitter_and_keeps_the_beat_count():
    true = steady(200, t0=1.003, ibi=0.4667)
    b = _quantised(true)
    out, info = bm.smooth_beat_times(b, [])
    assert len(out) == len(b) and np.all(np.diff(out) > 0)
    assert np.abs(out - true).mean() < 0.5 * np.abs(b - true).mean()
    assert info["applied"] and info["beats_moved"] > 100 and info["max_shift_ms"] < 30


def test_smoothing_does_not_cross_a_tempo_change():
    a = steady(60, t0=1.0, ibi=0.42)
    c = a[-1] + 0.58 * np.arange(1, 61)
    b = _quantised(np.concatenate([a, c]))
    out, _ = bm.smooth_beat_times(b, [])
    near = np.arange(60 - bm.SMOOTH_K, 60 + bm.SMOOTH_K)      # windows that would straddle the change
    assert np.array_equal(out[near], b[near])


def test_smoothing_leaves_flagged_spans_and_real_pushes_alone():
    true = steady(120, t0=1.0, ibi=0.5)
    b = _quantised(true)
    b[30] += 0.04                                          # a real 40 ms push, not jitter
    low = [[float(b[70]), float(b[80]), "beat gap filled (9 inferred beats)"],
           [float(b[90]), float(b[95]), "rubato / unsteady tempo"]]
    out, _ = bm.smooth_beat_times(b, low)
    assert out[30] == b[30]
    blocked = np.arange(70 - bm.SMOOTH_K, 81 + bm.SMOOTH_K)
    assert np.array_equal(out[blocked], b[blocked])
    assert np.array_equal(out[86:100], b[86:100])


def test_build_grid_smoothing_keeps_bars_and_records_itself():
    true = steady(160, t0=1.003, ibi=0.4667)
    b = _quantised(true)
    fps = bm.FPS
    L = int((b[-1] + 5) * fps)
    bp, dp = np.zeros(L), np.zeros(L)
    for i, t in enumerate(b):
        bp[int(round(t * fps))] = 1.0
        if i % 4 == 0:
            dp[int(round(t * fps))] = 1.0
    args = (b, b[::4], bp, dp, b[-1] + 2, 0.9, b[-1] + 0.5)
    g0 = bm.build_grid(*args, smooth=False)
    g1 = bm.build_grid(*args, pad_hint_samples=g0["pad_samples"])    # as on a re-run
    assert bm.check_grid(g1) == []
    assert [(e["bar"], e["beat"], e["synthetic"]) for e in g0["beats"]] == [(e["bar"], e["beat"], e["synthetic"]) for e in g1["beats"]]
    assert g0["time_signatures"] == g1["time_signatures"] and g0["pad_samples"] == g1["pad_samples"]
    assert g1["smoothing"]["applied"] and not g0["smoothing"]["applied"]


# ----------------------------------------------------------------------------- arranged guard
def test_beats_stage_refuses_a_hand_arranged_song(tmp_path, monkeypatch):
    from rb3f import config

    monkeypatch.setattr(config, "SONGS", tmp_path)
    song = tmp_path / "some_song"
    (song / "chart").mkdir(parents=True)
    with pytest.raises(SystemExit, match="missing"):          # not arranged: passes the guard
        bm.beats("some_song")
    (song / "chart" / "notes_guitar.md").write_text("x")
    with pytest.raises(SystemExit, match="hand-arranged") as e:
        bm.beats("some_song")
    assert "chart/notes_guitar.md" in str(e.value) and "--force-arranged" in str(e.value)
    (song / "chart" / "notes_guitar.md").unlink()
    (song / "chart" / "review.md").write_text("x")
    with pytest.raises(SystemExit, match="hand-arranged"):
        bm.beats("some_song")
    with pytest.raises(SystemExit, match="missing"):          # forced: guard skipped
        bm.beats("some_song", force_arranged=True)
    assert bm.arranged_markers(song) == ["chart/review.md"]
