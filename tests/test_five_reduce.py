"""Five-lane reducer: hard rules at every difficulty, nesting, determinism, motif consistency."""
import random

import pytest

from rb3f.chart.five_common import LANES, as_lists, check_rules, chord_legal
from rb3f.chart.reduce_five import reduce_all
from rb3f.timing import TempoMap


def _random_expert(seed: int, bars: int = 48, bpm: float = 140.0):
    rnd = random.Random(seed)
    tm = TempoMap([(0, bpm)], [(0, 4, 4)], end_tick=(bars + 4) * 1920)
    shapes = ["G", "R", "Y", "B", "O", "GY", "RB", "YO", "GR", "BO", "GO", "RO", "GB", "GRY", "RYB", "YBO", "GYB"]
    riff = []
    t = 0
    while t < 1920:
        step = rnd.choice([120, 120, 240, 240, 480, 160])
        riff.append((t, rnd.choice(shapes), rnd.random() < 0.15))
        t += step
    gems = []
    for b in range(2, bars):
        b0 = b * 1920
        figure = riff if b % 4 != 3 else [(rel, rnd.choice(shapes), False) for rel, _s, _x in riff[::2]]
        for rel, sh, sus in figure:
            if rel >= 1920:
                continue
            gems.append([b0 + rel, 360 if sus else 0, sh, rnd.choice(["", "", "h", "s"])])
    # make it legal on Expert (3-note chords may not hold G and O; sustains must leave air)
    gems.sort()
    out = []
    for i, g in enumerate(gems):
        if not chord_legal(g[2], "X"):
            g[2] = g[2][:2]
        if i + 1 < len(gems) and g[1] and g[0] + g[1] > gems[i + 1][0] - 120:
            g[1] = 0
        out.append(g)
    return out, tm


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("part", ["guitar", "bass", "keys"])
def test_hard_rules_every_difficulty(seed, part):
    X, tm = _random_expert(seed)
    assert check_rules(X, "X", part) == []
    red = reduce_all(X, tm, part)
    for d in "HME":
        assert check_rules(red[d], d, part) == [], (d, check_rules(red[d], d, part)[:5])
        assert red[d], d
    # chord limits explicitly
    assert all(len(g[2]) == 1 for g in red["E"])
    assert all(len(g[2]) <= 2 for g in red["M"] + red["H"])
    assert not any("h" in g[3] for g in red["M"] + red["E"])
    assert not any(c in g[2] for g in red["M"] for c in ("GB", "GO", "RO") if all(x in g[2] for x in c))


@pytest.mark.parametrize("part", ["guitar", "bass"])
def test_nested_and_thinner(part):
    X, tm = _random_expert(7)
    red = reduce_all(X, tm, part)
    tx = {g[0] for g in X}
    th, tmid, te = ({g[0] for g in red[d]} for d in "HME")
    assert th <= tx and tmid <= th and te <= tmid
    assert len(X) > len(red["H"]) > len(red["M"]) > len(red["E"])


def test_colours_kept_on_lower_difficulties():
    X, tm = _random_expert(11)
    used = set("".join(g[2] for g in X))
    red = reduce_all(X, tm, "guitar")
    for d in "H":
        assert used <= set("".join(g[2] for g in red[d]))


def test_deterministic():
    X, tm = _random_expert(5)
    a = reduce_all(X, tm, "guitar")
    b = reduce_all([list(g) for g in X], tm, "guitar")
    assert a == b


def test_identical_bars_reduce_identically():
    X, tm = _random_expert(9)
    red = reduce_all(X, tm, "guitar")
    for d in "HME":
        by_bar = {}
        for g in red[d]:
            b = tm.bar_of(g[0])
            by_bar.setdefault(b, []).append((g[0] - tm.bar_start_tick(b), g[2]))
        xbar = {}
        for g in X:
            b = tm.bar_of(g[0])
            xbar.setdefault(b, []).append((g[0] - tm.bar_start_tick(b), g[2], g[1]))
        # bars 4..6 share the riff (b % 4 != 3) and are preceded/followed by riff-like bars
        groups = {}
        for b, v in xbar.items():
            if 4 <= b < 40:
                groups.setdefault(tuple(v), []).append(b)
        big = max(groups.values(), key=len)
        pats = {tuple(by_bar.get(b, [])) for b in big}
        assert len(pats) <= 3, (d, len(pats))


def test_empty_and_tiny_inputs():
    tm = TempoMap([(0, 120.0)], [(0, 4, 4)], end_tick=20 * 1920)
    assert reduce_all([], tm, "guitar") == {"H": [], "M": [], "E": []}
    red = reduce_all([[3840, 0, "GO", ""]], tm, "guitar")
    for d in "HME":
        assert len(red[d]) == 1 and check_rules(red[d], d) == []


def test_real_corpus_chart_if_available():
    from rb3f.chart.five_eval import corpus_parts

    it = corpus_parts(("guitar",))
    try:
        name, part, ch, P = next(it)
    except (StopIteration, FileNotFoundError):
        pytest.skip("corpus not available")
    tm = TempoMap.from_chart(ch)
    red = reduce_all(as_lists(P.diffs["X"]), tm, part)
    for d in "HME":
        assert check_rules(red[d], d, part) == []


# ----------------------------------------------------------------------------- contour / accents / phrases
from rb3f.chart import reduce_five as R  # noqa: E402

L5 = "GRYBO"


def _melody(bars=32, bpm=120.0):
    tm = TempoMap([(0, bpm)], [(0, 4, 4)], end_tick=(bars + 4) * 1920)
    fig = ["G", "R", "Y", "B", "O", "B", "Y", "R"]               # up and down through all five
    gems = []
    for b in range(2, bars):
        for k, ln in enumerate(fig):
            gems.append([b * 1920 + k * 240, 0, ln, ""])
    return gems, tm


def test_reduction_never_inverts_the_melody():
    X, tm = _melody()
    red = reduce_all(X, tm, "guitar")
    xm = {g[0]: L5.index(g[2][0]) for g in X}
    for d in "HME":
        c = red[d]
        for a, b in zip(c, c[1:]):
            dx, dc = xm[b[0]] - xm[a[0]], L5.index(b[2][0]) - L5.index(a[2][0])
            assert not (dx and dc and (dc > 0) != (dx > 0)), (d, a, b)


def test_same_expert_lane_same_child_lane_in_a_region():
    X, tm = _melody()
    red = reduce_all(X, tm, "guitar")
    xm = {g[0]: g[2] for g in X}
    for d in "ME":
        c = red[d]
        for reg in R._regions(c, tm):
            seen = {}
            for i in reg:
                seen.setdefault(xm[c[i][0]], set()).add(c[i][2])
            assert all(len(v) == 1 for v in seen.values()), (d, seen)


def test_offbeat_accents_survive_on_easy():
    tm = TempoMap([(0, 130.0)], [(0, 4, 4)], end_tick=40 * 1920)
    X = []
    for b in range(2, 34):
        b0 = b * 1920
        X += [[b0, 0, "G", ""], [b0 + 720, 0, "YB", ""], [b0 + 960, 0, "G", ""], [b0 + 1680, 0, "YB", ""]]
    red = reduce_all(X, tm, "guitar")
    acc = {g[0] for g in X if len(g[2]) > 1}
    for d in "ME":
        bars = {}
        for g in red[d]:
            bars.setdefault(tm.bar_of(g[0]), []).append(g[0])
        hit = sum(1 for ts in bars.values() if any(t in acc for t in ts))
        assert hit >= 0.9 * len(bars), d


def test_fill_phrases_makes_thin_phrases_playable():
    X, tm = _melody()
    red = reduce_all(X, tm, "guitar")
    span = (10 * 1920, 1920)
    thin = {"X": X, "H": red["H"], "M": red["M"],
            "E": [g for g in red["E"] if not (span[0] <= g[0] < span[0] + span[1])][:] + [[span[0], 0, "G", "s"]]}
    thin["E"].sort()
    out = R.fill_phrases(thin, [span], tm, "guitar")
    n = sum(1 for g in out["E"] if span[0] <= g[0] < span[0] + span[1])
    assert n >= R.PHRASE_MIN_GEMS["E"]
    assert check_rules(out["E"], "E", "guitar") == []


def test_child_runs_broken_only_where_expert_moves():
    lanes = ["R"] * 14
    xl = ["R", "Y"] * 7
    out = R._break_child_runs(lanes, xl, "E", 2)
    assert len(set(out)) == 2 and all((o == "Y") == (x == "Y") for o, x in zip(out, xl))
    assert R._break_child_runs(["R"] * 14, ["B"] * 14, "E", 2) == ["R"] * 14
