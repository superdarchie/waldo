"""Opt-in CPU evaluation on original synthetic vowels, with known attack clocks.
Run via python -m pytest tests/vocal_signal_bench.py -q -s. No downloads.
"""
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from rb3f.vocals import pitch
from test_vocal_handoffs import TM, phrase_source, render, roundtrip, word

SR = 16000


def test_signal(tmp_path):
    pytest.importorskip("torchfcpe")
    pytest.importorskip("swift_f0")
    results = run(91, tmp_path)
    print(json.dumps(results))
    assert results["candidate"]["within_50_ms"] > results["baseline"]["within_50_ms"]
    assert results["candidate"]["control_misses"] <= results["baseline"]["control_misses"]
    assert results["candidate"]["dropped"] == 0
    assert results["candidate"]["unsupported"] <= results["baseline"]["unsupported"]
    assert results["candidate"]["outside_s"] < results["baseline"]["outside_s"]
    assert results["candidate"]["missed_s"] <= results["baseline"]["missed_s"]


def signal(seed, n=18):
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=.0001, size=SR*(n*3+5))
    cases = []
    for i in range(n):
        start = 3.5 + i * 3
        times = start + np.cumsum(rng.uniform(.50, .65, size=3))
        freq = rng.uniform(150., 295.)
        tremolo = rng.uniform(.1, .3)
        t = np.arange(3*SR)/SR + start
        angle = np.cumsum(2*np.pi*freq*(1+.014*np.sin(2*np.pi*5.5*t))/SR)
        wave = sum(scale*np.sin((k+1)*angle) for k, scale in enumerate([.6, .45, .38, .19, .15, .06]))
        wave *= 1+tremolo*np.sin(2*np.pi*4.9*t)
        # Harmonic spill is deliberately still trackable by a pitch model.
        bleed = rng.uniform(.015, .083)
        env = np.full_like(t, bleed)
        anchors, ends = [], []
        for a in times:
            hold = rng.uniform(.26, .36)
            length = rng.uniform(.012, .05)
            core = np.clip(np.minimum((t-a)/length, (a+hold-t)/.035), 0, 1)
            env += core * rng.uniform(.66, 1.)
            delta = 0. if i%3 == 0 else rng.choice([1., -1.])*rng.uniform(.055,.14)
            anchors.append(word(a+delta, a+hold-.04))
            ends.append(a + hold)
        clip = wave*env
        clip[640:] += clip[:-640] * .09
        pos = round(start*SR)
        x[pos:pos+len(t)] += clip * .28
        cases.append((anchors, times, i%3 == 0, ends))
    return x.astype(np.float32), cases


def run(seed, folder):
    x, cases = signal(seed)
    base = pitch.track(x, device="cpu", tracker="fcpe")
    base["midi_s"] = pitch.smooth_midi(base["midi"], 5)
    other = pitch.track(x, device="cpu", tracker="swift")
    vj = phrase_source([ws for ws, *_ in cases], base)
    intervals = [(a, b) for _, times, _, ends in cases for a, b in zip(times, ends, strict=True)]
    expected = [(t, control) for _, times, control, _ in cases for t in times]
    report = {}
    for candidate, name in [(False, "baseline"), (True, "candidate")]:
        errors, controls, at = [], [], []
        outside = 0.
        missed = sum(b-a for a, b in intervals)
        unsupported = 0
        _, parts = render(vj, other, None, candidate)
        ch = roundtrip(parts, Path(folder)/"trial.mid")
        for n in ch.parts["vocals"].notes:
            a, b = TM.tick_to_sec(n.tick), TM.tick_to_sec(n.tick+n.dur)
            if "+" not in n.flags:
                at.append(a)
            overlap = sum(max(0., min(b, v)-max(a, u)) for u, v in intervals)
            outside += b - a - overlap
            missed -= overlap
            unsupported += int(overlap == 0)
        dropped = abs(len(expected)-len(at))
        for (time, control), tick in zip(expected, at, strict=True):
            (controls if control else errors).append(abs(time-tick))
        report[name] = dict(attacks=len(errors), within_50_ms=int(sum(e <= .05 for e in errors)),
                            median_ms=round(float(np.median(errors))*1000, 2),
                            p90_ms=round(float(np.percentile(errors, 90))*1000, 2),
                            controls=len(controls), control_misses=int(sum(e > .05 for e in controls)), dropped=dropped,
                            outside_s=round(outside, 3), missed_s=round(missed, 3), unsupported=unsupported)
    return report


def batches(seeds):
    """Sum the counts and durations, and take the median of each batch's error statistics."""
    with tempfile.TemporaryDirectory() as directory:
        results = [run(s, Path(directory)) for s in seeds]
    for label in ("baseline", "candidate"):
        rows = [r[label] for r in results]
        stats = {}
        for k in rows[0]:
            values = [r[k] for r in rows]
            if k in ("median_ms", "p90_ms"):
                stats[k] = round(float(np.median(values)), 2)
            else:
                stats[k] = round(sum(values), 3)
        print(label, json.dumps(stats))


if __name__ == "__main__":
    import sys
    batches([int(s) for s in sys.argv[1:]] or [123, 405, 716, 991, 1211, 1412, 1765, 2049])
