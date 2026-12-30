"""Who last wrote each difficulty of each part: the generator, the reducer, or an arranger.

Recorded in `chart.json` under `extra["provenance"][part][diff] = {"by", "at", "sig"}`:

* `by`  "generator" (baseline Expert), "reducer" (H/M/E from the reducer), "tab" (`rb3f tab apply`);
* `sig` a short hash of the difficulty's gems when the record was written. A record whose `sig`
  no longer matches means something else (a hand-written script, a merge) changed the gems later.

`status()` answers "may the reducer overwrite this difficulty?". Charts written before records
existed are classified from `chart/history/` snapshots: the last operation that changed the
difficulty decides (a `pre_tab` snapshot = `tab apply`, `before_chart*` = a chart run, anything
else = a script or merge).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from rb3f.model import DIFFS, Chart, DrumPart, FivePart

KEY = "provenance"
HAND = ("tab", "edited")            # statuses the reducer must not overwrite unless forced


def gem_sig(part, diff: str) -> str:
    gems = sorted((list(g) for g in part.diffs.get(diff, [])), key=lambda g: g[0])
    return hashlib.sha1(json.dumps(gems, separators=(",", ":")).encode()).hexdigest()[:12]


def record(chart: Chart, part: str, diffs, by: str) -> None:
    p = chart.parts.get(part)
    if not isinstance(p, (FivePart, DrumPart)):
        return
    rec = chart.extra.setdefault(KEY, {}).setdefault(part, {})
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    for d in diffs:
        rec[d] = {"by": by, "at": now, "sig": gem_sig(p, d)}


def get(chart: Chart, part: str, diff: str) -> dict | None:
    return ((chart.extra.get(KEY) or {}).get(part) or {}).get(diff)


# ---------------------------------------------------------------------- history fallback
_TOOL_SNAP = re.compile(r"^chart_\d{8}_\d{6}_(.+?)(?:_\d+)?\.json$")


def _op_of(name: str) -> str:
    m = _TOOL_SNAP.match(name)
    tag = m.group(1) if m else name
    if tag == "pre_tab":
        return "tab"
    if tag.startswith("before_chart_overdrive") or tag.startswith("before_chart_events") or tag == "pre_marks":
        return "markers"                 # these never change gems
    if tag.startswith("before_chart"):
        return "chart"
    return "script"


def _diff_json(chart_json: dict, part: str, diff: str):
    gems = ((chart_json.get("parts") or {}).get(part) or {}).get("diffs", {}).get(diff)
    if gems is None:
        return None
    out = []
    for g in gems:
        g = list(g)
        if len(g) >= 3:                       # five-lane: [tick, dur, lanes, flags]
            g = [int(g[0]), int(g[1]), str(g[2]), str(g[3]) if len(g) > 3 and g[3] else ""]
        else:
            g = [int(g[0]), str(g[1])]
        out.append(g)
    return sorted(out, key=lambda g: g[0])


_STATE_CACHE: dict = {}


def _history_states(chart_file: Path) -> list[tuple[str, dict]]:
    hist = chart_file.parent / "history"
    snaps = sorted(hist.glob("*.json"), key=lambda f: (f.stat().st_mtime, f.name)) if hist.is_dir() else []
    key = (str(hist), tuple((f.name, f.stat().st_mtime) for f in snaps))
    if key in _STATE_CACHE:
        return _STATE_CACHE[key]
    states = []
    for f in snaps:
        try:
            states.append((_op_of(f.name), json.loads(f.read_text(encoding="utf-8"))))
        except Exception:
            states.append(("script", {}))
    _STATE_CACHE.clear()
    _STATE_CACHE[key] = states
    return states


def from_history(chart_file: Path, part: str, diff: str, current: Chart) -> str:
    """'reducer' | 'tab' | 'edited' | 'unknown': the last snapshot-delimited operation that
    changed this difficulty (`chart/history/` sorted by time, then the current chart)."""
    states = _history_states(chart_file)
    if not states:
        return "unknown"
    cur = _diff_json({"parts": {part: current.parts[part].to_json()}}, part, diff)
    seq = [_diff_json(s, part, diff) for _op, s in states] + [cur]
    last = "unknown"
    for i, (op, _s) in enumerate(states):
        before, after = seq[i], seq[i + 1]
        if before is not None and after is not None and before != after:
            last = {"tab": "tab", "chart": "reducer", "markers": "edited", "script": "edited"}[op]
    return last


def status(chart: Chart, part: str, diff: str, chart_file: Path | None = None) -> str:
    """'reducer' / 'generator' (safe to regenerate), 'tab' / 'edited' (hand-written), or 'unknown'."""
    p = chart.parts.get(part)
    if not isinstance(p, (FivePart, DrumPart)):
        return "unknown"
    rec = get(chart, part, diff)
    if rec and rec.get("sig") == gem_sig(p, diff):
        return rec.get("by", "unknown")
    hist = from_history(chart_file, part, diff, chart) if chart_file is not None else "unknown"
    if rec and hist == "unknown":
        return "edited"                  # changed after our own record by something unrecorded
    return hist


def describe(chart: Chart, part: str, chart_file: Path | None = None) -> dict:
    return {d: status(chart, part, d, chart_file) for d in DIFFS}
