"""Chart model: the in-memory form of `songs/<slug>/chart/chart.json` (DESIGN §3).

Gems and spans are NamedTuples, so they index like the JSON lists and serialise as JSON
arrays:

* five-lane  `FiveGem(tick, dur, lanes, flags)`   lanes subset of "GRYBO" in that order;
  flags "h" force HOPO, "s" force strum. dur 0 = no sustain.
* drums      `DrumGem(tick, lanes)`              lanes from "KRYyBbGg" in that order
  (K kick, R snare, Y/B/G cymbals, y/b/g toms).
* vocals     `VocalNote(tick, dur, pitch, lyric, flags)`  pitch MIDI int or None (unpitched);
  flags may contain "#" talky, "^" lenient talky, "+" slide continuation. The lyric is
  stored without the talky suffix (the MIDI writer re-appends it).
* `Span(tick, dur[, vel])` for overdrive, solos, fills, phrases, trills ... vel is only kept
  when it is not the default (e.g. 41-50 = Hard-enabled trill/tremolo/roll lanes).

Additive fields beyond the DESIGN contract (all optional in JSON, omitted when empty):
five-lane `bre`, `text`; drums `mix_events`, `rolls`, `swells`, `kick2x`, `text`;
vocals `phrases_p2` (note 106), `percussion_hidden` (97), `lyric_shifts` (1),
`range_shifts` (0), `text`; `parts["harm1"]` only when a source MIDI's HARM1 differs from
PART VOCALS; top-level `extra` (opaque EVENTS text/notes, unmodelled track names, warnings).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Optional

DIFFS = ("X", "H", "M", "E")
DIFF_NAMES = {"X": "expert", "H": "hard", "M": "medium", "E": "easy"}
FIVE_LANES = "GRYBO"
DRUM_LANES = "KRYyBbGg"          # canonical order of drum gem letters
FIVE_PARTS = ("guitar", "bass", "keys")
VOCAL_PARTS = ("vocals", "harm1", "harm2", "harm3")
PART_TRACKS = {
    "guitar": "PART GUITAR", "bass": "PART BASS", "keys": "PART KEYS", "drums": "PART DRUMS",
    "vocals": "PART VOCALS", "harm1": "HARM1", "harm2": "HARM2", "harm3": "HARM3",
}
TRACK_PARTS = {v: k for k, v in PART_TRACKS.items()}


class FiveGem(NamedTuple):
    tick: int
    dur: int
    lanes: str
    flags: str = ""


class DrumGem(NamedTuple):
    tick: int
    lanes: str


class VocalNote(NamedTuple):
    tick: int
    dur: int
    pitch: Optional[int]
    lyric: str
    flags: str = ""


class Span(NamedTuple):
    tick: int
    dur: int
    vel: Optional[int] = None

    @property
    def end(self) -> int:
        return self.tick + self.dur

    def to_json(self) -> list:
        return [self.tick, self.dur] if self.vel is None else [self.tick, self.dur, self.vel]


def canon_five(lanes: str) -> str:
    return "".join(c for c in FIVE_LANES if c in lanes)


def canon_drums(lanes: str) -> str:
    return "".join(c for c in DRUM_LANES if c in lanes)


def _spans(v) -> list[Span]:
    out = []
    for x in v or []:
        out.append(Span(int(x[0]), int(x[1]), int(x[2]) if len(x) > 2 and x[2] is not None else None))
    return out


def _spans_json(v: list[Span]) -> list:
    return [Span(*s).to_json() if not isinstance(s, Span) else s.to_json() for s in v]


# ---------------------------------------------------------------------- parts
@dataclass
class FivePart:
    kind: str = "five"
    diffs: dict = field(default_factory=lambda: {d: [] for d in DIFFS})
    overdrive: list = field(default_factory=list)
    solos: list = field(default_factory=list)
    trills: list = field(default_factory=list)
    tremolos: list = field(default_factory=list)
    bre: list = field(default_factory=list)
    text: list = field(default_factory=list)          # [[tick, "[map HandMap_Default]"], ...]

    def to_json(self) -> dict:
        d = {"kind": "five",
             "diffs": {k: [list(g) for g in self.diffs.get(k, [])] for k in DIFFS},
             "overdrive": _spans_json(self.overdrive), "solos": _spans_json(self.solos),
             "trills": _spans_json(self.trills), "tremolos": _spans_json(self.tremolos)}
        if self.bre:
            d["bre"] = _spans_json(self.bre)
        if self.text:
            d["text"] = [[int(t), s] for t, s in self.text]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "FivePart":
        diffs = {k: [FiveGem(int(g[0]), int(g[1]), str(g[2]), str(g[3]) if len(g) > 3 and g[3] else "")
                     for g in d.get("diffs", {}).get(k, [])] for k in DIFFS}
        return cls(diffs=diffs, overdrive=_spans(d.get("overdrive")), solos=_spans(d.get("solos")),
                   trills=_spans(d.get("trills")), tremolos=_spans(d.get("tremolos")),
                   bre=_spans(d.get("bre")), text=[(int(t), s) for t, s in d.get("text", [])])


@dataclass
class DrumPart:
    kind: str = "drums"
    diffs: dict = field(default_factory=lambda: {d: [] for d in DIFFS})
    overdrive: list = field(default_factory=list)
    fills: list = field(default_factory=list)         # also the BRE when it starts at/after [coda]
    solos: list = field(default_factory=list)
    mix: str = "drums0"
    mix_events: list = field(default_factory=list)    # [[tick, diff 0-3, "drums0d"]] when not trivial
    rolls: list = field(default_factory=list)         # note 126
    swells: list = field(default_factory=list)        # note 127
    kick2x: list = field(default_factory=list)        # note 95 ticks (Expert+ / 2x kick)
    text: list = field(default_factory=list)

    def to_json(self) -> dict:
        d = {"kind": "drums",
             "diffs": {k: [list(g) for g in self.diffs.get(k, [])] for k in DIFFS},
             "overdrive": _spans_json(self.overdrive), "fills": _spans_json(self.fills),
             "solos": _spans_json(self.solos), "mix": self.mix}
        if self.mix_events:
            d["mix_events"] = [[int(t), int(n), s] for t, n, s in self.mix_events]
        if self.rolls:
            d["rolls"] = _spans_json(self.rolls)
        if self.swells:
            d["swells"] = _spans_json(self.swells)
        if self.kick2x:
            d["kick2x"] = [int(t) for t in self.kick2x]
        if self.text:
            d["text"] = [[int(t), s] for t, s in self.text]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "DrumPart":
        diffs = {k: [DrumGem(int(g[0]), str(g[1])) for g in d.get("diffs", {}).get(k, [])] for k in DIFFS}
        return cls(diffs=diffs, overdrive=_spans(d.get("overdrive")), fills=_spans(d.get("fills")),
                   solos=_spans(d.get("solos")), mix=d.get("mix") or "drums0",
                   mix_events=[(int(t), int(n), s) for t, n, s in d.get("mix_events", [])],
                   rolls=_spans(d.get("rolls")), swells=_spans(d.get("swells")),
                   kick2x=[int(t) for t in d.get("kick2x", [])],
                   text=[(int(t), s) for t, s in d.get("text", [])])


@dataclass
class VocalPart:
    kind: str = "vocals"
    phrases: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    overdrive: list = field(default_factory=list)
    percussion: list = field(default_factory=list)          # note 96 ticks
    percussion_hidden: list = field(default_factory=list)   # note 97 ticks
    phrases_p2: list = field(default_factory=list)          # note 106 spans
    lyric_shifts: list = field(default_factory=list)        # note 1
    range_shifts: list = field(default_factory=list)        # note 0
    text: list = field(default_factory=list)

    def to_json(self) -> dict:
        d = {"kind": "vocals", "phrases": _spans_json(self.phrases),
             "notes": [[n.tick, n.dur, n.pitch, n.lyric, n.flags] for n in self.notes],
             "overdrive": _spans_json(self.overdrive), "percussion": [int(t) for t in self.percussion]}
        for k in ("phrases_p2", "lyric_shifts", "range_shifts"):
            v = getattr(self, k)
            if v:
                d[k] = _spans_json(v)
        if self.percussion_hidden:
            d["percussion_hidden"] = [int(t) for t in self.percussion_hidden]
        if self.text:
            d["text"] = [[int(t), s] for t, s in self.text]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "VocalPart":
        notes = [VocalNote(int(n[0]), int(n[1]), None if n[2] is None else int(n[2]),
                           str(n[3]) if len(n) > 3 and n[3] is not None else "",
                           str(n[4]) if len(n) > 4 and n[4] else "") for n in d.get("notes", [])]
        return cls(phrases=_spans(d.get("phrases")), notes=notes, overdrive=_spans(d.get("overdrive")),
                   percussion=[int(t) for t in d.get("percussion", [])],
                   percussion_hidden=[int(t) for t in d.get("percussion_hidden", [])],
                   phrases_p2=_spans(d.get("phrases_p2")), lyric_shifts=_spans(d.get("lyric_shifts")),
                   range_shifts=_spans(d.get("range_shifts")),
                   text=[(int(t), s) for t, s in d.get("text", [])])


def part_from_json(d: dict):
    kind = d.get("kind")
    if kind == "five":
        return FivePart.from_json(d)
    if kind == "drums":
        return DrumPart.from_json(d)
    if kind == "vocals" or "notes" in d:
        return VocalPart.from_json(d)
    raise ValueError(f"unknown part kind {kind!r}")


# ---------------------------------------------------------------------- chart
@dataclass
class Events:
    music_start: Optional[int] = None
    music_end: Optional[int] = None
    end: Optional[int] = None
    coda: Optional[int] = None

    def to_json(self) -> dict:
        return {"music_start": self.music_start, "music_end": self.music_end, "end": self.end, "coda": self.coda}

    @classmethod
    def from_json(cls, d: dict | None) -> "Events":
        d = d or {}
        g = lambda k: None if d.get(k) is None else int(d[k])  # noqa: E731
        return cls(g("music_start"), g("music_end"), g("end"), g("coda"))


@dataclass
class Chart:
    tpq: int = 480
    tempo_map: list = field(default_factory=lambda: [[0, 120.0]])
    time_signatures: list = field(default_factory=lambda: [[0, 4, 4]])
    events: Events = field(default_factory=Events)
    sections: list = field(default_factory=list)      # [[tick, "prc_verse_1"]]
    parts: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    # -- construction / IO
    @classmethod
    def empty(cls, tempo_map, time_signatures=None) -> "Chart":
        """New chart with no parts. `tempo_map` is a TempoMap or a [[tick, bpm]] list."""
        from rb3f.timing import TempoMap

        if isinstance(tempo_map, TempoMap):
            tl, ts = tempo_map.to_lists()
            if time_signatures is None:
                time_signatures = ts
            ch = cls(tempo_map=tl, time_signatures=[list(x) for x in time_signatures])
            if tempo_map.end_tick is not None:
                ch.extra["grid_end"] = int(tempo_map.end_tick)
            return ch
        return cls(tempo_map=[[int(t), float(b)] for t, b in tempo_map],
                   time_signatures=[[int(t), int(n), int(d)] for t, n, d in (time_signatures or [[0, 4, 4]])])

    def to_json(self) -> dict:
        return {"tpq": self.tpq,
                "tempo_map": [[int(t), float(b)] for t, b in self.tempo_map],
                "time_signatures": [[int(t), int(n), int(d)] for t, n, d in self.time_signatures],
                "events": self.events.to_json(),
                "sections": [[int(t), s] for t, s in self.sections],
                "parts": {k: p.to_json() for k, p in self.parts.items()},
                **({"extra": self.extra} if self.extra else {})}

    @classmethod
    def from_json(cls, d: dict) -> "Chart":
        if int(d.get("tpq", 480)) != 480:
            raise ValueError("chart.json must use 480 ticks per quarter")
        return cls(tpq=480,
                   tempo_map=[[int(t), float(b)] for t, b in d.get("tempo_map", [[0, 120.0]])],
                   time_signatures=[[int(t), int(n), int(dd)] for t, n, dd in d.get("time_signatures", [[0, 4, 4]])],
                   events=Events.from_json(d.get("events")),
                   sections=[[int(t), str(s)] for t, s in d.get("sections", [])],
                   parts={k: part_from_json(v) for k, v in d.get("parts", {}).items()},
                   extra=dict(d.get("extra", {})))

    @classmethod
    def load(cls, path) -> "Chart":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(dumps(self.to_json()), encoding="utf-8")
        tmp.replace(p)

    def copy(self) -> "Chart":
        return Chart.from_json(json.loads(json.dumps(self.to_json())))

    # -- helpers
    def tempo(self):
        from rb3f.timing import TempoMap

        return TempoMap.from_chart(self)

    def sort(self) -> None:
        """Sort every list by tick (in place) and canonicalise lane strings."""
        for p in self.parts.values():
            if isinstance(p, FivePart):
                for k in DIFFS:
                    p.diffs[k] = sorted((FiveGem(g.tick, g.dur, canon_five(g.lanes), g.flags) for g in p.diffs.get(k, [])),
                                        key=lambda g: g.tick)
            elif isinstance(p, DrumPart):
                for k in DIFFS:
                    p.diffs[k] = sorted((DrumGem(g.tick, canon_drums(g.lanes)) for g in p.diffs.get(k, [])),
                                        key=lambda g: g.tick)
                p.kick2x.sort()
            elif isinstance(p, VocalPart):
                p.notes.sort(key=lambda n: n.tick)
                p.phrases.sort()
                p.percussion.sort()
        self.sections.sort(key=lambda s: s[0])

    def last_content_tick(self) -> int:
        last = 0
        for p in self.parts.values():
            if isinstance(p, FivePart):
                for k in DIFFS:
                    for g in p.diffs.get(k, []):
                        last = max(last, g.tick + g.dur)
            elif isinstance(p, DrumPart):
                for k in DIFFS:
                    for g in p.diffs.get(k, []):
                        last = max(last, g.tick)
            elif isinstance(p, VocalPart):
                for n in p.notes:
                    last = max(last, n.tick + n.dur)
                for s in p.phrases:
                    last = max(last, s.tick + s.dur)
        return last


def dumps(obj: Any) -> str:
    """Compact-but-readable JSON: dicts indented, each gem/span on its own line."""
    def enc(o, ind):
        pad = " " * ind
        if isinstance(o, dict):
            if not o:
                return "{}"
            items = [f'{pad} {json.dumps(k)}: {enc(v, ind + 1)}' for k, v in o.items()]
            return "{\n" + ",\n".join(items) + "\n" + pad + "}"
        if isinstance(o, (list, tuple)):
            if not o:
                return "[]"
            if all(not isinstance(x, (list, tuple, dict)) for x in o):
                return json.dumps(list(o), ensure_ascii=False)
            if all(isinstance(x, (list, tuple)) and all(not isinstance(y, (list, tuple, dict)) for y in x) for x in o):
                return "[\n" + ",\n".join(pad + "  " + json.dumps(list(x), ensure_ascii=False) for x in o) + "\n" + pad + "]"
            return "[\n" + ",\n".join(pad + "  " + enc(x, ind + 2) for x in o) + "\n" + pad + "]"
        return json.dumps(o, ensure_ascii=False)
    return enc(obj, 0) + "\n"
