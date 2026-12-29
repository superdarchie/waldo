"""Shared helpers for five-lane charting (guitar, bass, keys): lane arithmetic, the hard
rules per difficulty, and corpus-norm lookup.

Gems are handled as plain lists/tuples `[tick, dur, lanes, flags]` (the chart.json form,
DESIGN §3); `rb3f.model.FiveGem` instances are accepted everywhere because they index the
same way.
"""
from __future__ import annotations

import json
from pathlib import Path

LANES = "GRYBO"
LIDX = {c: i for i, c in enumerate(LANES)}
TPQ = 480
SIXTEENTH = TPQ // 4
THIRTYSECOND = TPQ // 8
HOPO_TICKS = 170          # RB auto-HOPO threshold at 480 TPQ (authoring reference §2.2)

# Forbidden two-lane pairs per difficulty (any chord containing both letters is illegal).
# DESIGN §7: Medium no G+B / G+O / R+O; Hard no G+O; Expert 3-note chords never G and O.
FORBIDDEN_PAIRS = {"X3": ("GO",), "H": ("GO",), "M": ("GB", "GO", "RO"), "E": ()}
MAX_CHORD = {"X": 3, "H": 2, "M": 2, "E": 1}


def canon(lanes: str) -> str:
    return "".join(c for c in LANES if c in lanes)


def lane_list(lanes: str) -> list[int]:
    return [LIDX[c] for c in canon(lanes)]


def lanes_str(idx) -> str:
    return "".join(LANES[i] for i in sorted(set(idx)))


def root(lanes: str) -> int:
    return LIDX[canon(lanes)[0]]


def top(lanes: str) -> int:
    return LIDX[canon(lanes)[-1]]


def chord_legal(lanes: str, diff: str) -> bool:
    s = canon(lanes)
    if not s or len(s) > MAX_CHORD[diff]:
        return False
    if diff == "X":
        return not (len(s) == 3 and "G" in s and "O" in s)
    for a, b in FORBIDDEN_PAIRS[diff]:
        if a in s and b in s:
            return False
    return True


def g_tick(g) -> int:
    return int(g[0])


def g_dur(g) -> int:
    return int(g[1])


def g_lanes(g) -> str:
    return str(g[2])


def g_flags(g) -> str:
    return str(g[3]) if len(g) > 3 and g[3] else ""


def as_lists(gems) -> list[list]:
    return [[int(g[0]), int(g[1]), canon(str(g[2])), g_flags(g)] for g in sorted(gems, key=lambda x: int(x[0]))]


def is_natural_hopo(prev, cur) -> bool:
    """RB auto-HOPO: single note, different colour, start within HOPO_TICKS of the previous gem."""
    if prev is None:
        return False
    if len(canon(g_lanes(cur))) > 1:
        return False
    if g_tick(cur) - g_tick(prev) > HOPO_TICKS:
        return False
    return canon(g_lanes(cur)) not in canon(g_lanes(prev)) or len(canon(g_lanes(prev))) > 1


# ----------------------------------------------------------------------------- rule check
def check_rules(gems, diff: str, part: str = "guitar", tempo_map=None, soft: bool = False) -> list[str]:
    """Hard-rule violations of one difficulty (DESIGN §7 five-lane rules + reference §2.3/2.4).

    Returns human-readable strings, empty when the chart is legal. With soft=True also report
    the style rules (Medium/Easy sustain air, orange/colour coverage are checked elsewhere).
    """
    out = []
    gl = as_lists(gems)
    prev = None
    for g in gl:
        t, d, ln, fl = g
        if not ln or any(c not in LANES for c in ln):
            out.append(f"{t}: bad lanes {ln!r}")
            continue
        if not chord_legal(ln, diff):
            out.append(f"{t}: chord {ln} illegal on {diff}")
        if diff in "ME" and "h" in fl:
            out.append(f"{t}: forced HOPO on {diff}")
        if d < 0:
            out.append(f"{t}: negative duration")
        if prev is not None:
            if t == prev[0]:
                out.append(f"{t}: two gems on one tick")
            elif prev[0] + prev[1] > t:
                out.append(f"{prev[0]}: sustain overlaps next gem at {t}")
            elif prev[1] > 0 and t - (prev[0] + prev[1]) < THIRTYSECOND:
                out.append(f"{prev[0]}: sustain gap {t - (prev[0] + prev[1])} < 1/32 before {t}")
            elif soft and prev[1] > 0:
                need = {"X": SIXTEENTH, "H": SIXTEENTH, "M": TPQ // 2, "E": TPQ // 2}[diff]
                if t - (prev[0] + prev[1]) < need:
                    out.append(f"{prev[0]}: soft: sustain air {t - (prev[0] + prev[1])} < {need} on {diff}")
        prev = g
    return out


# ----------------------------------------------------------------------------- corpus norms
_PROFILE = None
ROOT = Path(__file__).resolve().parents[2]


def corpus_profile() -> dict:
    """corpus/profile.json if present (written by the corpus agent), else {}."""
    global _PROFILE
    if _PROFILE is None:
        p = ROOT / "corpus" / "profile.json"
        try:
            _PROFILE = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            _PROFILE = {}
    return _PROFILE
