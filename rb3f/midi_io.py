"""RB3 MIDI <-> chart model. The only module that knows RB3 note numbers.

`read_midi(path) -> Chart` parses real Harmonix / Magma / Onyx charts;
`write_midi(chart, path)` emits a file RB3, Onyx and Magma accept (480 TPQ, tempo map on
track 0 only, generated BEAT track, `[end]` as the last event of the file).
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

import mido

from rb3f.model import (DIFFS, DRUM_LANES, FIVE_LANES, PART_TRACKS, TRACK_PARTS, Chart, DrumGem, DrumPart, Events,
                        FiveGem, FivePart, Span, VocalNote, VocalPart, canon_drums, canon_five)
from rb3f.timing import TempoMap, bpm_to_usec, usec_to_bpm

log = logging.getLogger(__name__)

TPQ = 480
BASE = {"X": 96, "H": 84, "M": 72, "E": 60}          # green / kick note per difficulty
MIX_DIFF = {"E": 0, "M": 1, "H": 2, "X": 3}
OD, SOLO, TRILL, TREMOLO = 116, 103, 127, 126
FILL_LANES = (120, 121, 122, 123, 124)
TOMS = {110: "y", 111: "b", 112: "g"}
TOM_NOTE = {"y": 110, "b": 111, "g": 112}
KICK2X = 95
PHRASE, PHRASE2, PERC, PERC_HIDDEN, LYRIC_SHIFT, RANGE_SHIFT = 105, 106, 96, 97, 1, 0
VOCAL_MIN, VOCAL_MAX = 36, 84
SUSTAIN_MIN = 121          # MIDI notes longer than a 1/16 (120 ticks) are sustains
GEM_LEN = 60               # 1/32: written length of a non-sustained gem
CHORD_SNAP = 10            # notes within 10 ticks form one chord (RB behaviour)
BEAT_LEN = 120
TALKY = "#^"
SECTION_RE = re.compile(r"^\[(?:prc_|section[ _])(.+)\]$", re.I)
MIX_RE = re.compile(r"^\[mix\s+([0-3])\s+(drums\d)([a-z]*)\]$", re.I)
EVENT_ORDER = {"music_start": 0}


# =============================================================================== reading
def parse_smf(path) -> tuple[int, int, list[list[tuple]]]:
    """Minimal fast Standard MIDI File reader.

    Returns (format, ticks_per_quarter, tracks); each track is a list of
    (abs_tick, kind, a, b) with kind in "on" (a=note, b=vel; vel 0 already turned into
    "off"), "off", "meta" (a=meta type, b=bytes) or "other" (a=status byte).
    """
    data = open(path, "rb").read()
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    hlen = int.from_bytes(data[4:8], "big")
    fmt, ntrk, div = (int.from_bytes(data[8 + 2 * i:10 + 2 * i], "big") for i in range(3))
    if div & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    pos = 8 + hlen
    tracks = []
    while pos + 8 <= len(data) and len(tracks) < ntrk:
        cid, clen = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "big")
        body = data[pos + 8:pos + 8 + clen]
        pos += 8 + clen
        if cid != b"MTrk":
            continue
        ev = []
        i, t, run = 0, 0, 0
        n = len(body)
        while i < n:
            d = 0
            while True:
                c = body[i]
                i += 1
                d = (d << 7) | (c & 0x7F)
                if not c & 0x80:
                    break
            t += d
            st = body[i]
            if st & 0x80:
                i += 1
                if st < 0xF0:
                    run = st
            else:
                st = run
            if st == 0xFF:
                mt = body[i]
                i += 1
                ln = 0
                while True:
                    c = body[i]
                    i += 1
                    ln = (ln << 7) | (c & 0x7F)
                    if not c & 0x80:
                        break
                ev.append((t, "meta", mt, body[i:i + ln]))
                i += ln
                if mt == 0x2F:
                    break
            elif st in (0xF0, 0xF7):
                ln = 0
                while True:
                    c = body[i]
                    i += 1
                    ln = (ln << 7) | (c & 0x7F)
                    if not c & 0x80:
                        break
                ev.append((t, "other", st, None))
                i += ln
            else:
                hi = st & 0xF0
                if hi in (0xC0, 0xD0):
                    i += 1
                    ev.append((t, "other", st, None))
                else:
                    a, b = body[i], body[i + 1]
                    i += 2
                    if hi == 0x90 and b > 0:
                        ev.append((t, "on", a, b))
                    elif hi in (0x80, 0x90):
                        ev.append((t, "off", a, b))
                    else:
                        ev.append((t, "other", st, None))
        tracks.append(ev)
    return fmt, div, tracks


_META_TEXT = {0x01: "text", 0x05: "lyrics", 0x06: "marker", 0x07: "cue_marker"}


class _Track:
    """Absolute-tick notes and text events of one MIDI track."""

    def __init__(self, events, scale: float = 1.0):
        self.name = None
        self.notes: list[tuple[int, int, int, int]] = []     # (start, end, pitch, vel)
        self.texts: list[tuple[int, str, str]] = []           # (tick, meta type, text)
        self.tempos: list[tuple[int, int]] = []
        self.sigs: list[tuple[int, int, int]] = []
        self.other = Counter()
        opened: dict[int, tuple[int, int]] = {}
        last = 0
        for t, kind, a, b in events:
            tick = int(round(t * scale)) if scale != 1.0 else t
            last = tick
            if kind == "on":
                if a in opened:          # re-trigger closes the earlier note
                    s0, v = opened.pop(a)
                    self.notes.append((s0, tick, a, v))
                opened[a] = (tick, b)
            elif kind == "off":
                if a in opened:
                    s0, v = opened.pop(a)
                    self.notes.append((s0, tick, a, v))
            elif kind == "meta":
                if a == 0x03:
                    if self.name is None:
                        self.name = b.decode("latin-1")
                elif a in _META_TEXT:
                    self.texts.append((tick, _META_TEXT[a], b.decode("latin-1")))
                elif a == 0x51 and len(b) == 3:
                    self.tempos.append((tick, int.from_bytes(b, "big")))
                elif a == 0x58 and len(b) >= 2:
                    self.sigs.append((tick, b[0], 2 ** b[1]))
                elif a != 0x2F:
                    self.other[f"meta{a:02x}"] += 1
            else:
                self.other["sysex" if a in (0xF0, 0xF7) else "channel"] += 1
        for pch, (s0, v) in opened.items():
            self.notes.append((s0, last, pch, v))
        self.notes.sort(key=lambda n: (n[0], n[2]))

    def by_pitch(self) -> dict[int, list[tuple[int, int, int]]]:
        d = defaultdict(list)
        for s, e, p, v in self.notes:
            d[p].append((s, e, v))
        return d


def _spans_for(bp, pitch, keep_vel=False) -> list[Span]:
    out = []
    for s, e, v in bp.get(pitch, []):
        vel = v if keep_vel and v <= 50 else None
        out.append(Span(s, max(0, e - s), vel))
    return out


def _covered(spans: list[tuple[int, int]], tick: int) -> bool:
    for s, e in spans:
        if s <= tick < e or (s == e == tick):
            return True
    return False


def _cluster(notes: list[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
    """Group (start, end, lane) by start tick, snapping starts within CHORD_SNAP ticks."""
    notes = sorted(notes)
    groups: list[list] = []
    for n in notes:
        if groups and n[0] - groups[-1][0][0] <= CHORD_SNAP:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def _read_five(tr: _Track, warn: list) -> FivePart:
    bp = tr.by_pitch()
    part = FivePart()
    for d, base in BASE.items():
        lane_notes = [(s, e, p - base) for p in range(base, base + 5) for s, e, _v in bp.get(p, [])]
        hopo_on = [(s, e) for s, e, _ in bp.get(base + 5, [])]
        hopo_off = [(s, e) for s, e, _ in bp.get(base + 6, [])]
        if bp.get(base - 1):
            warn.append(f"{tr.name}: {len(bp[base - 1])} open notes on {d} ignored")
        gems = []
        for g in _cluster(lane_notes):
            tick = g[0][0]
            lanes = canon_five("".join(FIVE_LANES[x[2]] for x in g))
            dur = min(x[1] - x[0] for x in g)
            dur = dur if dur >= SUSTAIN_MIN else 0
            fl = ""
            on = [s for s, e in hopo_on if s <= tick < e or s == tick]
            off = [s for s, e in hopo_off if s <= tick < e or s == tick]
            if on and off:
                fl = "h" if max(on) >= max(off) else "s"
            elif on:
                fl = "h"
            elif off:
                fl = "s"
            gems.append(FiveGem(tick, dur, lanes, fl))
        part.diffs[d] = gems
    part.overdrive = _spans_for(bp, OD)
    part.solos = _spans_for(bp, SOLO)
    part.trills = _spans_for(bp, TRILL, keep_vel=True)
    part.tremolos = _spans_for(bp, TREMOLO, keep_vel=True)
    part.bre = _spans_for(bp, FILL_LANES[0]) or _spans_for(bp, FILL_LANES[-1])
    part.text = [(t, s) for t, _ty, s in tr.texts]
    return part


def _read_drums(tr: _Track, warn: list) -> DrumPart:
    bp = tr.by_pitch()
    part = DrumPart()
    toms = {c: [(s, e) for s, e, _ in bp.get(n, [])] for n, c in TOMS.items()}
    letters = "KRYBG"
    for d, base in BASE.items():
        notes = [(s, e, p - base) for p in range(base, base + 5) for s, e, _v in bp.get(p, [])]
        if bp.get(base + 5):
            warn.append(f"PART DRUMS: {len(bp[base + 5])} 5-lane green notes on {d} ignored")
        gems = []
        for g in _cluster(notes):
            tick = g[0][0]
            ls = set()
            for x in g:
                c = letters[x[2]]
                if c in "YBG" and _covered(toms[c.lower()], tick):
                    c = c.lower()
                ls.add(c)
            gems.append(DrumGem(tick, canon_drums("".join(ls))))
        part.diffs[d] = gems
    part.overdrive = _spans_for(bp, OD)
    part.solos = _spans_for(bp, SOLO)
    part.fills = _spans_for(bp, FILL_LANES[0]) or _spans_for(bp, FILL_LANES[-1])
    part.rolls = _spans_for(bp, TREMOLO, keep_vel=True)
    part.swells = _spans_for(bp, TRILL, keep_vel=True)
    part.kick2x = [s for s, _e, _v in bp.get(KICK2X, [])]
    mixes, text = [], []
    for t, _ty, s in tr.texts:
        m = MIX_RE.match(s.strip())
        if m:
            mixes.append((t, int(m.group(1)), m.group(2).lower() + _norm_mix_suffix(m.group(3))))
        else:
            text.append((t, s))
    part.text = text
    if mixes:
        x_mix = [m for m in mixes if m[1] == 3] or mixes
        part.mix = x_mix[0][2]
        first_tick = min(m[0] for m in mixes)
        trivial = (len(mixes) == 4 and sorted(m[1] for m in mixes) == [0, 1, 2, 3]
                   and all(m[0] == first_tick and m[2] == part.mix for m in mixes) and first_tick == 0)
        part.mix_events = [] if trivial else sorted(mixes)
    else:
        warn.append("PART DRUMS: no [mix] events")
    return part


def _norm_mix_suffix(suf: str) -> str:
    suf = suf.lower()
    for bad in ("easynokick", "easy"):     # no longer supported; the game derives them
        if suf.endswith(bad):
            suf = suf[: -len(bad)]
    return suf if suf in ("", "d", "dnoflip") else ""


def split_lyric(raw: str) -> tuple[str, str]:
    """MIDI lyric -> (lyric without talky suffix, flags)."""
    s = raw
    tail = ""
    while s and s[-1] in "$%":
        tail = s[-1] + tail
        s = s[:-1]
    flags = ""
    if s and s[-1] in TALKY:
        flags = s[-1]
        s = s[:-1]
    if s.startswith("+"):
        flags += "+"
    return s + tail, flags


def join_lyric(lyric: str, flags: str) -> str:
    """Inverse of split_lyric."""
    s = lyric or ""
    if not s and "+" in flags:
        s = "+"
    tail = ""
    while s and s[-1] in "$%":
        tail = s[-1] + tail
        s = s[:-1]
    for c in TALKY:
        if c in flags:
            s += c
            break
    return s + tail


def _read_vocals(tr: _Track, warn: list) -> VocalPart:
    bp = tr.by_pitch()
    part = VocalPart()
    lyr: dict[int, str] = {}
    text = []
    for t, ty, s in tr.texts:
        if s.startswith("[") or ty in ("marker", "cue_marker"):
            text.append((t, s))
        elif t not in lyr:
            lyr[t] = s
    used = set()
    notes = []
    for p in range(VOCAL_MIN, VOCAL_MAX + 1):
        for s, e, _v in bp.get(p, []):
            raw = lyr.get(s)
            if raw is None:
                raw = ""
            else:
                used.add(s)
            ly, fl = split_lyric(raw)
            notes.append(VocalNote(s, max(0, e - s), p, ly, fl))
    notes.sort(key=lambda n: (n.tick, n.pitch))
    part.notes = notes
    missing = sum(1 for n in notes if not n.lyric and "+" not in n.flags)
    if missing:
        warn.append(f"{tr.name}: {missing} notes without lyric")
    orphans = len(set(lyr) - used)
    if orphans:
        warn.append(f"{tr.name}: {orphans} lyric events without a note")
    other = sorted(p for p in bp if not (VOCAL_MIN <= p <= VOCAL_MAX)
                   and p not in (PHRASE, PHRASE2, OD, PERC, PERC_HIDDEN, LYRIC_SHIFT, RANGE_SHIFT))
    if other:
        warn.append(f"{tr.name}: unmodelled notes {other}")
    part.phrases = _spans_for(bp, PHRASE)
    part.phrases_p2 = _spans_for(bp, PHRASE2)
    part.overdrive = _spans_for(bp, OD)
    part.percussion = [s for s, _e, _v in bp.get(PERC, [])]
    part.percussion_hidden = [s for s, _e, _v in bp.get(PERC_HIDDEN, [])]
    part.lyric_shifts = _spans_for(bp, LYRIC_SHIFT)
    part.range_shifts = _spans_for(bp, RANGE_SHIFT)
    part.text = text
    return part


def read_midi(path) -> Chart:
    _fmt, tpq, raw = parse_smf(path)
    scale = TPQ / tpq
    tracks = [_Track(t, scale) for t in raw]
    warn: list[str] = []
    if tpq != TPQ:
        warn.append(f"rescaled from {tpq} TPQ")
    tempos, sigs = [], []
    for tr in tracks:
        tempos.extend(tr.tempos)
        sigs.extend(tr.sigs)
    tempos.sort(key=lambda x: x[0])
    tmap = []
    for t, us in tempos:
        if tmap and tmap[-1][0] == t:
            tmap[-1] = [t, usec_to_bpm(us)]
        else:
            tmap.append([t, usec_to_bpm(us)])
    if not tmap or tmap[0][0] != 0:
        tmap.insert(0, [0, tmap[0][1] if tmap else 120.0])
    tsl = []
    for t, n, d in sorted(sigs, key=lambda x: x[0]):
        if tsl and tsl[-1][0] == t:
            tsl[-1] = [t, n, d]
        else:
            tsl.append([t, n, d])
    if not tsl or tsl[0][0] != 0:
        tsl.insert(0, [0, 4, 4])
    ch = Chart(tempo_map=tmap, time_signatures=tsl)
    unmodelled = []
    events_text, events_notes = [], []
    body = tracks[1:] if len(tracks) > 1 else []
    for tr in body:
        name = (tr.name or "").strip()
        part = TRACK_PARTS.get(name)
        if part in ("guitar", "bass", "keys"):
            ch.parts[part] = _read_five(tr, warn)
        elif part == "drums":
            ch.parts[part] = _read_drums(tr, warn)
        elif part in ("vocals", "harm1", "harm2", "harm3"):
            ch.parts[part] = _read_vocals(tr, warn)
        elif name == "EVENTS":
            for t, _ty, s in tr.texts:
                st = s.strip()
                key = st[1:-1].lower() if st.startswith("[") and st.endswith("]") else None
                if key in ("music_start", "music_end", "end", "coda"):
                    if getattr(ch.events, key) is None or key == "end":
                        if key == "end" and ch.events.end is not None:
                            continue
                        setattr(ch.events, key, t)
                    continue
                m = SECTION_RE.match(st)
                if m:
                    ch.sections.append([t, "prc_" + _norm_section(m.group(1))])
                    continue
                events_text.append([t, s])
            events_notes = [[s, e - s, p] for s, e, p, _v in tr.notes]
        elif name == "BEAT":
            pass                    # regenerated on write from the tempo map
        else:
            unmodelled.append(name or "<unnamed>")
        if tr.other.get("sysex") and part in ("guitar", "bass", "keys"):
            warn.append(f"{name}: {tr.other['sysex']} sysex events ignored")
    # HARM1 is the same as PART VOCALS in our model unless the source differs
    h1, v = ch.parts.get("harm1"), ch.parts.get("vocals")
    h2, h3 = ch.parts.get("harm2"), ch.parts.get("harm3")
    if h1 is not None and v is not None:
        cov = cover_phrases(v.phrases, h2.notes if h2 else [], h3.notes if h3 else [])
        if h1.notes == v.notes and h1.overdrive == v.overdrive and h1.phrases == cov:
            del ch.parts["harm1"]
    if h1 is not None and h2 is not None and h2.phrases == h1.phrases:
        h2.phrases = []           # writer copies HARM1's phrases
    if events_text:
        ch.extra["events_text"] = events_text
    if events_notes:
        ch.extra["events_notes"] = events_notes
    if unmodelled:
        ch.extra["unmodelled_tracks"] = unmodelled
    if warn:
        ch.extra["warnings"] = warn
    ch.extra["source"] = Path(path).name
    ch.sort()
    return ch


def _norm_section(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip()).lower()


# =============================================================================== writing
class _Out:
    """Collects absolute-tick events for one track; sorts note-offs before text before note-ons."""

    def __init__(self, name: str):
        self.name = name
        self.ev: list[tuple[int, int, int, mido.Message | mido.MetaMessage]] = []
        self.seq = 0

    def _add(self, tick, order, msg):
        self.ev.append((int(tick), order, self.seq, msg))
        self.seq += 1

    def note(self, tick, length, pitch, vel=100):
        length = max(1, int(length))
        self._add(tick, 2, ("on", pitch, vel))
        self._add(tick + length, 0, ("off", pitch, 0))

    def text(self, tick, s, kind="text", order=1):
        self._add(tick, order, ("meta", kind, s))

    def meta(self, tick, msg, order=1):
        self._add(tick, order, msg)

    def last_tick(self) -> int:
        return max((e[0] for e in self.ev), default=0)

    def build(self) -> mido.MidiTrack:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=self.name, time=0))
        cur = 0
        for tick, _o, _s, msg in sorted(self.ev, key=lambda e: (e[0], e[1], e[2])):
            dt = tick - cur
            if isinstance(msg, tuple):
                if msg[0] == "on":
                    m = mido.Message("note_on", note=msg[1], velocity=msg[2], time=dt)
                elif msg[0] == "off":
                    m = mido.Message("note_off", note=msg[1], velocity=0, time=dt)
                else:
                    m = mido.MetaMessage(msg[1], text=msg[2], time=dt)
            else:
                m = msg.copy(time=dt)
            tr.append(m)
            cur = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
        return tr


def _gem_lengths(ticks: list[int], durs: list[int]) -> list[int]:
    """Written MIDI length per gem: sustain or 1/32, never reaching the next gem's start."""
    out = []
    for i, (t, d) in enumerate(zip(ticks, durs)):
        nxt = ticks[i + 1] if i + 1 < len(ticks) else None
        if d and d > 0:
            L = d
        else:
            L = GEM_LEN
            if nxt is not None:
                L = min(L, nxt - t)
        out.append(max(1, L))
    return out


def _clip(spans, end):
    for s in spans:
        if s.tick >= end:
            continue
        yield Span(s.tick, max(1, min(s.dur, end - s.tick)), s.vel)


def _write_spans(out: _Out, spans, pitches, end, default_vel=100):
    for s in _clip(spans, end):
        for p in pitches:
            out.note(s.tick, s.dur, p, s.vel if s.vel is not None else default_vel)


def _write_five(name: str, part: FivePart, end: int, warn: list) -> _Out:
    out = _Out(name)
    for d, base in BASE.items():
        gems = sorted(part.diffs.get(d, []), key=lambda g: g.tick)
        kept = [g for g in gems if g.tick < end]
        if len(kept) < len(gems):
            warn.append(f"{name} {d}: {len(gems) - len(kept)} gems at/after [end] dropped")
        ticks = [g.tick for g in kept]
        lens = _gem_lengths(ticks, [g.dur for g in kept])
        for i, (g, L) in enumerate(zip(kept, lens)):
            L = min(L, end - g.tick)
            for c in canon_five(g.lanes):
                out.note(g.tick, L, base + FIVE_LANES.index(c))
            if g.flags:
                ML = L if i + 1 >= len(kept) else max(1, min(L, kept[i + 1].tick - g.tick))
                if "h" in g.flags:
                    out.note(g.tick, ML, base + 5)
                elif "s" in g.flags:
                    out.note(g.tick, ML, base + 6)
    _write_spans(out, part.overdrive, [OD], end)
    _write_spans(out, part.solos, [SOLO], end)
    _write_spans(out, part.trills, [TRILL], end)
    _write_spans(out, part.tremolos, [TREMOLO], end)
    _write_spans(out, part.bre, FILL_LANES, end)
    for t, s in part.text:
        if t <= end:
            out.text(t, s)
    return out


def _write_drums(part: DrumPart, end: int, warn: list) -> _Out:
    out = _Out("PART DRUMS")
    # mix events first (text at the very start of the track)
    if part.mix_events:
        for t, n, s in part.mix_events:
            out.text(t, f"[mix {int(n)} {s}]")
    else:
        mix = (part.mix or "drums0").lower()
        m = re.match(r"^(drums\d)([a-z]*)$", mix)
        mix = (m.group(1) + _norm_mix_suffix(m.group(2))) if m else "drums0"
        for n in range(4):
            out.text(0, f"[mix {n} {mix}]")
    all_ticks: set[int] = set()
    tom_ticks = {c: set() for c in "ybg"}
    cym_ticks = {c: set() for c in "ybg"}
    for d, base in BASE.items():
        gems = [g for g in part.diffs.get(d, []) if g.tick < end]
        dropped = len(part.diffs.get(d, [])) - len(gems)
        if dropped:
            warn.append(f"PART DRUMS {d}: {dropped} gems at/after [end] dropped")
        gems.sort(key=lambda g: g.tick)
        ticks = [g.tick for g in gems]
        lens = _gem_lengths(ticks, [0] * len(ticks))
        for g, L in zip(gems, lens):
            all_ticks.add(g.tick)
            for c in canon_drums(g.lanes):
                lane = "KRYBG".index(c.upper())
                out.note(g.tick, min(L, end - g.tick), base + lane)
                if c in "ybg":
                    tom_ticks[c].add(g.tick)
                elif c in "YBG":
                    cym_ticks[c.lower()].add(g.tick)
    all_sorted = sorted(all_ticks | set(t for t in part.kick2x if t < end))
    import bisect
    for c, ticks in tom_ticks.items():
        clash = ticks & cym_ticks[c]
        if clash:
            warn.append(f"PART DRUMS: {len(clash)} ticks have {c.upper()} as tom on one difficulty and cymbal on another (written as tom)")
        for t in sorted(ticks):
            i = bisect.bisect_right(all_sorted, t)
            nxt = all_sorted[i] if i < len(all_sorted) else None
            L = GEM_LEN if nxt is None else min(GEM_LEN, nxt - t)
            out.note(t, min(L, end - t), TOM_NOTE[c])
    k2 = sorted(t for t in part.kick2x if t < end)
    for t, L in zip(k2, _gem_lengths(k2, [0] * len(k2))):
        out.note(t, min(L, end - t), KICK2X)
    _write_spans(out, part.overdrive, [OD], end)
    _write_spans(out, part.solos, [SOLO], end)
    _write_spans(out, part.fills, FILL_LANES, end)
    _write_spans(out, part.rolls, [TREMOLO], end)
    _write_spans(out, part.swells, [TRILL], end)
    for t, s in part.text:
        if t <= end:
            out.text(t, s)
    return out


def _fill_pitches(notes: list[VocalNote]) -> list[int]:
    """Pitch for every note; unpitched (None) notes borrow the nearest pitched neighbour."""
    pitches = [n.pitch for n in notes]
    last = None
    for i, p in enumerate(pitches):
        if p is not None:
            last = p
        elif last is not None:
            pitches[i] = last
    nxt = None
    for i in range(len(pitches) - 1, -1, -1):
        if pitches[i] is not None:
            nxt = pitches[i]
        else:
            pitches[i] = nxt if nxt is not None else 60
    return [max(VOCAL_MIN, min(VOCAL_MAX, int(p))) for p in pitches]


def _write_vocal_track(name: str, part: VocalPart, end: int, phrases, overdrive, percussion: bool = True) -> _Out:
    out = _Out(name)
    notes = sorted((n for n in part.notes if n.tick < end), key=lambda n: (n.tick, n.pitch or 0))
    for n, p in zip(notes, _fill_pitches(notes)):
        out.text(n.tick, join_lyric(n.lyric, n.flags), kind="lyrics")
        out.note(n.tick, min(max(1, n.dur), end - n.tick), p)
    _write_spans(out, phrases, [PHRASE], end)
    _write_spans(out, part.phrases_p2, [PHRASE2], end)
    _write_spans(out, overdrive, [OD], end)
    _write_spans(out, part.lyric_shifts, [LYRIC_SHIFT], end)
    _write_spans(out, part.range_shifts, [RANGE_SHIFT], end)
    if percussion:
        perc = sorted(t for t in part.percussion if t < end)
        for t, L in zip(perc, _gem_lengths(perc, [0] * len(perc))):
            out.note(t, min(L, end - t), PERC)
        ph = sorted(t for t in part.percussion_hidden if t < end)
        for t, L in zip(ph, _gem_lengths(ph, [0] * len(ph))):
            out.note(t, min(L, end - t), PERC_HIDDEN)
    for t, s in part.text:
        if t <= end:
            out.text(t, s)
    return out


def cover_phrases(phrases: list[Span], *note_lists) -> list[Span]:
    """Extend/add phrases so every note in `note_lists` lies inside one (HARM1 rule)."""
    spans = [[s.tick, s.tick + s.dur] for s in phrases]
    for notes in note_lists:
        for n in notes:
            a, b = n.tick, n.tick + max(1, n.dur)
            if any(s <= a and b <= e for s, e in spans):
                continue
            spans.append([a, b])
    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and s < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [Span(s, e - s) for s, e in merged]


def default_end(chart: Chart, tm: TempoMap) -> int:
    last = chart.last_content_tick()
    return tm.bar_start_tick(tm.bar_of(last) + 2)


def write_midi(chart: Chart, path) -> list[str]:
    """Write `chart` as an RB3 MIDI file. Returns a list of warnings (also logged)."""
    if int(chart.tpq) != TPQ:
        raise ValueError("chart must be 480 TPQ")
    warn: list[str] = []
    tm = TempoMap.from_chart(chart)
    ev = chart.events
    end = ev.end if ev.end is not None else default_end(chart, tm)
    mf = mido.MidiFile(type=1, ticks_per_beat=TPQ)

    # -- track 0: tempo map + time signatures only
    t0 = _Out("notes")
    for t, b in chart.tempo_map:
        if t <= end:
            t0.meta(t, mido.MetaMessage("set_tempo", tempo=bpm_to_usec(b), time=0))
    for t, n, d in chart.time_signatures:
        if t <= end:
            t0.meta(t, mido.MetaMessage("time_signature", numerator=int(n), denominator=int(d),
                                        clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))
    mf.tracks.append(t0.build())

    parts = chart.parts
    if "drums" in parts:
        mf.tracks.append(_write_drums(parts["drums"], end, warn).build())
    for k in ("bass", "guitar", "keys"):
        if k in parts:
            mf.tracks.append(_write_five(PART_TRACKS[k], parts[k], end, warn).build())
    voc = parts.get("vocals")
    if voc is not None:
        mf.tracks.append(_write_vocal_track("PART VOCALS", voc, end, voc.phrases, voc.overdrive, True).build())
        h2, h3 = parts.get("harm2"), parts.get("harm3")
        has_harm = bool((h2 and h2.notes) or (h3 and h3.notes))
        if has_harm or "harm1" in parts:
            h1 = parts.get("harm1")
            if h1 is None:
                h1 = VocalPart(notes=list(voc.notes), phrases=list(voc.phrases), overdrive=list(voc.overdrive),
                               text=[(t, s) for t, s in voc.text if not re.match(r"\[(tambourine|cowbell|clap)_", s)])
                h1_phr = cover_phrases(voc.phrases, h2.notes if h2 else [], h3.notes if h3 else [])
            else:
                h1_phr = h1.phrases
            mf.tracks.append(_write_vocal_track("HARM1", h1, end, h1_phr, voc.overdrive if "harm1" not in parts else h1.overdrive).build())
            if h2 is not None:
                mf.tracks.append(_write_vocal_track("HARM2", h2, end, h2.phrases or h1_phr, h2.overdrive).build())
            if h3 is not None:
                mf.tracks.append(_write_vocal_track("HARM3", h3, end, h3.phrases, h3.overdrive).build())
    else:
        for k in ("harm1", "harm2", "harm3"):
            if k in parts:
                p = parts[k]
                mf.tracks.append(_write_vocal_track(PART_TRACKS[k], p, end, p.phrases, p.overdrive).build())

    # -- EVENTS
    evo = _Out("EVENTS")
    ms = ev.music_start if ev.music_start is not None else 0
    me = ev.music_end if ev.music_end is not None else min(end, chart.last_content_tick())
    evo.text(ms, "[music_start]")
    for t, s in chart.sections:
        if t <= end:
            evo.text(t, f"[{s}]" if s.startswith("prc_") or s.startswith("section") else f"[prc_{s}]")
    if ev.coda is not None and ev.coda < end:
        evo.text(ev.coda, "[coda]")
    for t, s in chart.extra.get("events_text", []):
        if t <= end:
            evo.text(t, s)
    for t, dur, p in chart.extra.get("events_notes", []):
        if t < end:
            evo.note(t, min(max(1, dur), end - t), p)
    evo.text(min(me, end), "[music_end]", order=3)
    evo.text(end, "[end]", order=9)
    # -- BEAT
    bo = _Out("BEAT")
    beats = list(tm.beats(end))
    if beats:
        last_len = tm.beat_len_at(max(0, end - 1))
        target = end - last_len
        near = min(beats, key=lambda b: abs(b[0] - target))
        if abs(near[0] - target) <= last_len // 2:
            flag = near[1]
        else:
            near, flag = None, tm.bar_start_tick(tm.bar_of(target)) == target
        beats = [b for b in beats if b[0] < target and b != near] + [(target, flag)]
        for i, (t, down) in enumerate(beats):
            nxt = beats[i + 1][0] if i + 1 < len(beats) else end
            bo.note(t, min(BEAT_LEN, nxt - t), 12 if down else 13)
    mf.tracks.append(evo.build())
    mf.tracks.append(bo.build())
    # sanity: nothing after [end]
    for tr in mf.tracks:
        t = 0
        for m in tr:
            t += m.time
        if t > end:
            raise AssertionError(f"track {tr.name} runs past [end]")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(path))
    for w in warn:
        log.warning(w)
    return warn


# =============================================================================== checks
def compare(a: Chart, b: Chart) -> list[str]:
    """Differences between the modelled content of two charts (ignores `extra` bookkeeping)."""
    ja, jb = a.to_json(), b.to_json()
    diffs = []
    for k in ("tpq", "tempo_map", "time_signatures", "events", "sections"):
        if ja[k] != jb[k]:
            diffs.append(k)
    for k in ("events_text", "events_notes"):
        if ja.get("extra", {}).get(k, []) != jb.get("extra", {}).get(k, []):
            diffs.append("extra." + k)
    pa, pb = ja["parts"], jb["parts"]
    for k in sorted(set(pa) | set(pb)):
        if k not in pa or k not in pb:
            diffs.append(f"parts.{k} missing")
            continue
        for f in sorted(set(pa[k]) | set(pb[k])):
            if pa[k].get(f) != pb[k].get(f):
                if f == "diffs":
                    for d in DIFFS:
                        if pa[k]["diffs"].get(d) != pb[k]["diffs"].get(d):
                            diffs.append(f"parts.{k}.diffs.{d}")
                else:
                    diffs.append(f"parts.{k}.{f}")
    return diffs


def roundtrip(path, tmp_path) -> tuple[Chart, Chart, list[str]]:
    a = read_midi(path)
    write_midi(a, tmp_path)
    b = read_midi(tmp_path)
    return a, b, compare(a, b)


def check_written(path) -> list[str]:
    """Structural invariants of a written file (track 0, BEAT, [end] last)."""
    _fmt, tpq, raw = parse_smf(path)
    errs = []
    if tpq != TPQ:
        errs.append("tpq")
    tracks = [_Track(t) for t in raw]
    end = None
    last = 0
    for i, (ev, tr) in enumerate(zip(raw, tracks)):
        for t, kind, a, b in ev:
            if not (kind == "meta" and a == 0x2F):
                last = max(last, t)
            if i == 0 and not (kind == "meta" and a in (0x51, 0x58, 0x03, 0x2F)):
                errs.append("track0 has non-tempo events")
                break
            if i > 0 and kind == "meta" and a in (0x51, 0x58):
                errs.append(f"{tr.name} has tempo/time signature")
        if i > 0 and tr.name is None:
            errs.append(f"track {i} has no name")
        for t, _ty, txt in tr.texts:
            if txt == "[end]" and tr.name == "EVENTS":
                end = t
    if end is None:
        errs.append("no [end]")
        return errs
    if last > end:
        errs.append("events after [end]")
    beat = [tr for tr in tracks if tr.name == "BEAT"]
    if not beat:
        errs.append("no BEAT")
        return errs
    ons = sorted((s0, p) for s0, _e, p, _v in beat[0].notes)
    if any(p not in (12, 13) for _, p in ons):
        errs.append("BEAT notes other than 12/13")
    tempo, sigs = tracks[0].tempos, tracks[0].sigs
    tm = TempoMap([(t, usec_to_bpm(u)) for t, u in tempo] or [(0, 120.0)], sigs or [(0, 4, 4)])
    if ons and ons[-1][0] != end - tm.beat_len_at(end - 1):
        errs.append(f"last BEAT {ons[-1][0]} not one beat before [end] {end}")
    exp = [t for t, _d in tm.beats(end)]
    downs = {t for t, d in tm.beats(end) if d}
    for t, pch in ons[:-1]:
        if (pch == 12) != (t in downs):
            errs.append(f"BEAT note {pch} at {t} does not match the downbeat grid")
            break
    if len(ons) < len(exp) - 1:
        errs.append("BEAT track has missing beats")
    return errs
