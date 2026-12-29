import random

import pytest

from rb3f.timing import TempoMap, beat_offsets


def make_grid(jitter=0.0, seed=1):
    """bars 1-8 4/4 @120, bars 9-10 4/4 @ 90, bar 11 3/4 @ 90, bars 12-16 4/4 @ 90."""
    rnd = random.Random(seed)
    beats = []
    t = 0.0
    sigs = [{"bar": 1, "num": 4, "den": 4}, {"bar": 11, "num": 3, "den": 4}, {"bar": 12, "num": 4, "den": 4}]
    for bar in range(1, 17):
        n = 3 if bar == 11 else 4
        spb = 0.5 if bar <= 8 else 60 / 90
        for b in range(1, n + 1):
            j = 0.0 if (bar, b) == (1, 1) else rnd.uniform(-jitter, jitter)
            beats.append({"t": t + j, "bar": bar, "beat": b, "synthetic": bar < 3})
            t += spb
    return {"duration": t, "beats": beats, "time_signatures": sigs}


def beat_tick(bar, beat):
    # 480 per beat: 10 bars of 4/4 = 40 beats, then a 3/4 bar
    if bar <= 10:
        return ((bar - 1) * 4 + beat - 1) * 480
    if bar == 11:
        return (40 + beat - 1) * 480
    return (43 + (bar - 12) * 4 + beat - 1) * 480


def test_exact_grid_two_tempos():
    bg = make_grid()
    tm = TempoMap.from_beatgrid(bg)
    assert [round(b, 3) for _t, b in tm.tempos] == [120.0, 90.0]   # integer-usec tempo
    assert tm.tempos[1][0] == 32 * 480
    for b in bg["beats"]:
        tick = beat_tick(b["bar"], b["beat"])
        assert abs(tm.tick_to_sec(tick) - b["t"]) < 1e-4
        assert tm.sec_to_tick(b["t"]) == tick
    assert tm.max_error(bg["beats"]) < 1e-4


def test_jittered_grid_within_10ms_and_merged():
    bg = make_grid(jitter=0.004)
    tm = TempoMap.from_beatgrid(bg)
    assert tm.max_error(bg["beats"]) <= 0.010
    # 63 beats; jitter below tolerance must not produce one tempo per beat
    assert len(tm.tempos) <= 12
    ticks = [t for t, _ in tm.tempos]
    assert len(set(ticks)) == len(ticks)
    assert all(t % 480 == 0 for t in ticks)       # at most one event per beat, on beats


def test_large_jitter_still_within_10ms():
    bg = make_grid(jitter=0.02, seed=7)
    tm = TempoMap.from_beatgrid(bg)
    assert tm.max_error(bg["beats"]) <= 0.010


def test_three_four_bar():
    tm = TempoMap.from_beatgrid(make_grid())
    assert tm.bar_start_tick(11) == 40 * 480
    assert tm.bar_start_tick(12) == 43 * 480
    assert tm.bar_beat(40 * 480 + 2 * 480 + 240) == (11, 3, 0.5)
    assert tm.bar_beat(43 * 480) == (12, 1, 0.0)
    bars = list(tm.bars(47 * 480))
    assert bars[10] == (11, 40 * 480, 3, 4)
    assert bars[11] == (12, 43 * 480, 4, 4)
    assert len(bars) == 12
    assert tm.beat_ticks_in_bar(11) == [19200, 19680, 20160]
    downs = [t for t, d in tm.beats(47 * 480) if d]
    assert downs[10:12] == [19200, 20640]


def test_snap_and_metric_level():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)])
    assert tm.snap(130, 4) == 120
    assert tm.snap(170, 3) == 160
    assert tm.metric_level(0) == "downbeat"
    assert tm.metric_level(480) == "beat"
    assert tm.metric_level(240) == "8th"
    assert tm.metric_level(120) == "16th"
    assert tm.metric_level(160) == "triplet"
    assert tm.grid(2, 2)[:3] == [1920, 2160, 2400]


def test_compound_and_odd_meters():
    assert beat_offsets(6, 8) == [0, 720]
    assert beat_offsets(7, 8) == [0, 480, 960]
    assert beat_offsets(3, 4) == [0, 480, 960]
    tm = TempoMap([(0, 100.0)], [(0, 6, 8)])
    assert tm.bar_start_tick(2) == 1440
    assert tm.bar_beat(1440 + 720 + 360) == (2, 2, 0.5)


def test_beatgrid_six_eight_counted_in_dotted_quarters():
    beats, t = [], 0.0
    for bar in range(1, 5):
        for b in (1, 2):
            beats.append({"t": t, "bar": bar, "beat": b})
            t += 0.6
    bg = {"beats": beats, "time_signatures": [{"bar": 1, "num": 6, "den": 8}]}
    tm = TempoMap.from_beatgrid(bg)
    assert tm.bar_start_tick(2) == 1440
    assert abs(tm.tick_to_sec(720) - 0.6) < 1e-4
    assert abs(tm.bpm_at(0) - 150.0) < 0.01   # quarter = 0.4 s


def test_bad_grid_rejected():
    with pytest.raises(ValueError):
        TempoMap.from_beatgrid({"beats": [{"t": 0, "bar": 1, "beat": 1}, {"t": 0, "bar": 1, "beat": 2}]})
