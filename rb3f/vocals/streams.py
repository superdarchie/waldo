"""Harmony lines from the backing stem's own content (round 6).

Before: a backing note became harmony only when it overlapped a sung lead note, and per lead note
only the strongest note above and the strongest below were kept. So a second voice above the
lead was never charted, a chord built while the lead rests got nothing, and echoes were lost.

Now:
1. **Events.** Backing notes (basic-pitch polyphonic notes + the FCPE line, already in
   vocals.json `backing.notes`) with conf >= MIN_CONF. Duplicates of one pitch are merged. The
   stretches that double the lead (unison within 1 st, or an octave) are cut out: that is bleed of the lead
   into the backing stem, or doubling, not a part. The lead is not subtracted from the audio - the
   separator already did that, and the doubling rule removes what bleeds through.
2. **Streams** (`form_streams`). Voice-leading assignment in time order. A note continues the free
   voice whose last pitch is nearest (<= MAX_JUMP st, gap <= MAX_GAP s), preferring the voice that
   keeps the voices' pitch order (no crossing). Otherwise it opens a new voice. At most MAX_VOICES
   sound at once (a 4th simultaneous note is dropped). A held note keeps its voice, so a voice
   entering below or above a held chord never relabels the others.
3. **Parts** (`assign`). Per passage (a HARM1 phrase), the streams present are ranked by median
   pitch: the higher one goes to HARM2, the next to HARM3, any further one is dropped. The ranking
   is fixed for the whole phrase, so parts never swap mid-phrase.

Words and timing are added by rb3f.vocals.tochart:
* a stream note that sings with a lead note (overlap >= 50 % of the lead note, onset within
  BLOCK_ONSET s) takes the lead note's timing and lyric (block harmony; Harmonix: 82 % of HARM2
  notes share tick and lyric with the lead);
* other notes keep their own timing, with recognised backing words (`backing.words`) where they
  exist and `ah` / `+` placeholders otherwise.
"""
from __future__ import annotations

import numpy as np

MIN_CONF = 0.25
MAX_VOICES = 3
MAX_JUMP = 7.0           # st a voice moves between consecutive notes
MAX_GAP = 2.0            # s a voice may rest and still be the same stream
BLOCK_ONSET = 0.15       # s: harmony onset this close to a lead onset sings "with" it
MERGE_GAP = 0.05
MIN_PIECE = 0.15         # s: shortest remainder of a held note after its doubled stretch is removed


def _minus(iv: tuple[float, float], spans: list) -> list[tuple[float, float]]:
    """Interval `iv` with the response spans removed (the part of a held note inside a response
    is the response, not doubling, even when the note started under the lead)."""
    out = [iv]
    for a_, b_, *_r in spans:
        nxt = []
        for a, b in out:
            if b <= a_ or b_ <= a:
                nxt.append((a, b))
                continue
            if a < a_:
                nxt.append((a, a_))
            if b_ < b:
                nxt.append((b_, b))
        out = nxt
    return out


def prepare_events(back: list[dict], lead: list[dict], min_conf: float = MIN_CONF,
                   exempt: list | None = None) -> tuple[list[dict], dict]:
    """Backing notes -> events {t0, t1, pitch, conf}; merged duplicates, lead doubling removed.
    `lead`: [{t0, t1, pitch}] in seconds at the sung (analysis) pitch."""
    ev = sorted(({"t0": float(b["t"]), "t1": float(b["t"]) + float(b["dur"]), "pitch": int(b["pitch"]),
                  "conf": float(b.get("conf", 0.5))} for b in back if b.get("conf", 0) >= min_conf),
                key=lambda e: (e["pitch"], e["t0"]))
    merged: list[dict] = []
    for e in ev:                                   # same pitch, overlapping or touching: one note
        if merged and merged[-1]["pitch"] == e["pitch"] and e["t0"] <= merged[-1]["t1"] + MERGE_GAP:
            m = merged[-1]
            m["t1"] = max(m["t1"], e["t1"])
            m["conf"] = max(m["conf"], e["conf"])
        else:
            merged.append(dict(e))
    ln = sorted((x for x in lead if x.get("pitch") is not None), key=lambda x: x["t0"])
    starts = np.array([x["t0"] for x in ln]) if ln else np.zeros(0)
    out, n_dbl = [], 0
    exempt = exempt or []
    for e in merged:
        # inside a response span (lyrics: a parenthesised response) the backing voices ARE the
        # response, whatever the lead line did there: never cut as doubling (`_minus` below)
        i0 = int(np.searchsorted(starts, e["t0"] - 10.0))
        cuts = []                                  # stretches where the event doubles a lead note
        for x in ln[i0:]:
            if x["t0"] >= e["t1"]:
                break
            if min(e["t1"], x["t1"]) <= max(e["t0"], x["t0"]):
                continue
            d = abs(e["pitch"] - x["pitch"])
            if d < 1.0 or abs(d - 12) < 1.0 or abs(d - 24) < 1.0:
                cuts.extend(_minus((max(e["t0"], x["t0"]), min(e["t1"], x["t1"])), exempt))
        if not cuts:
            out.append(e)
            continue
        n_dbl += 1
        pos = e["t0"]                              # keep the parts of a held note that do not double
        for a, b in sorted(cuts):
            if a - pos >= MIN_PIECE:
                out.append(dict(e, t0=pos, t1=a))
            pos = max(pos, b)
        if e["t1"] - pos >= MIN_PIECE:
            out.append(dict(e, t0=pos, t1=e["t1"]))
    out.sort(key=lambda e: (e["t0"], -e["pitch"]))
    return out, {"events": len(out), "merged_from": len(ev), "doubling_removed": n_dbl}


def form_streams(events: list[dict], max_voices: int = MAX_VOICES, max_jump: float = MAX_JUMP,
                 max_gap: float = MAX_GAP) -> tuple[list[list[dict]], dict]:
    """Voice-leading assignment of events to streams (see module doc). Each event gets "stream"."""
    voices: list[dict] = []                  # {"id", "pitch", "end", "notes"}
    streams: list[list[dict]] = []
    dropped = 0
    for e in sorted(events, key=lambda e: (e["t0"], -e["pitch"])):
        sounding = [v for v in voices if v["end"] > e["t0"] + MERGE_GAP]
        free = [v for v in voices if v["end"] <= e["t0"] + MERGE_GAP and e["t0"] - v["end"] <= max_gap
                and abs(v["pitch"] - e["pitch"]) <= max_jump]
        if len(sounding) >= max_voices and not free:
            dropped += 1
            continue

        def cost(v):
            c = abs(v["pitch"] - e["pitch"]) + 0.5 * (e["t0"] - v["end"])
            # crossing: this voice was below a sounding voice and would now be above it (or v.v.)
            for s in sounding:
                if (v["pitch"] < s["pitch"]) != (e["pitch"] < s["pitch"]):
                    c += 4.0
            return c
        if free:
            v = min(free, key=cost)
        else:
            v = {"id": len(streams), "notes": []}
            streams.append(v["notes"])
            voices.append(v)
        v["pitch"], v["end"] = e["pitch"], e["t1"]
        e = dict(e, stream=v["id"])
        v["notes"].append(e)
        # voices that have rested too long close (a later entry opens a new stream)
        voices = [w for w in voices if e["t0"] - w["end"] <= max_gap or w is v]
    return streams, {"streams": len(streams), "dropped_4th_voice": dropped}


def form_streams_joint(events: list[dict], max_voices: int = MAX_VOICES) -> tuple[list[list[dict]], dict]:
    """Assign attacks arriving within 35 ms as a chord. Held voices remain occupied.

    A greedy nearest-pitch choice for the first new note can strand the next
    singer. Minimize total movement, including register order, for the group.
    """
    from scipy.optimize import linear_sum_assignment

    pending = sorted(events, key=lambda e: e["t0"])
    streams, active = [], []
    i = dropped = chords = 0
    while i < len(pending):
        start = pending[i]["t0"]
        j = i + 1
        while j < len(pending) and pending[j]["t0"] - start <= 0.035:
            j += 1
        group = pending[i:j]
        i = j
        active = [k for k in active if start - streams[k][-1]["t1"] <= MAX_GAP]
        free = [k for k in active if streams[k][-1]["t1"] <= start]
        free.sort(key=lambda k: -streams[k][-1]["pitch"])
        slots = max_voices - (len(active) - len(free))
        strongest = sorted(group, key=lambda e: (-e.get("conf", 0.5), -e["pitch"]))[:slots]
        dropped += len(group) - len(strongest)
        if not strongest:
            continue
        batch = sorted(strongest, key=lambda e: -e["pitch"])
        chords += int(len(batch) > 1)
        # One fresh voice option per attack. A held singer is never a candidate.
        costs = np.full((len(batch), len(free) + len(batch)), MAX_JUMP + 2.0)
        for r, event in enumerate(batch):
            for c, k in enumerate(free):
                prev = streams[k][-1]
                jump = abs(event["pitch"] - prev["pitch"])
                order = abs(r - c) if len(batch) == len(free) else 0
                costs[r, c] = (jump + 0.5 * (start - prev["t1"]) + 2 * order
                               if jump <= MAX_JUMP else 1e6)
        rows, cols = linear_sum_assignment(costs)
        for r, c in zip(rows, cols):
            if c < len(free):
                k = free[c]
            else:
                k = len(streams)
                streams.append([])
                active.append(k)
            streams[k].append(dict(batch[r], stream=k))
    return streams, {"streams": len(streams), "dropped_4th_voice": dropped, "joint_attacks": chords}


def supported_stack(h2, h3, lead, backing):
    """Find short, sustained three-part chords lost to the song-wide note count threshold.

    Require continuous high-confidence polyphonic evidence for both backing pitches.
    A peak confidence on a long merged F0 event is insufficient.
    """
    sustained = 1.5
    detected, _ = prepare_events([e for e in backing if e.get("src") != "f0"], [], min_conf=0.55)
    def supported(line):
        for event in line:
            if event["t1"] - event["t0"] < sustained:
                continue
            for source in detected:
                if source["pitch"] != event["pitch"]:
                    continue
                a, b = max(event["t0"], source["t0"]), min(event["t1"], source["t1"])
                if b - a >= sustained and b - a >= 0.8 * (event["t1"] - event["t0"]):
                    yield event, a, b

    def distinct(p, q):
        return abs((p - q + 6) % 12 - 6) >= 1.5

    keep = set()
    lower = list(supported(h3))
    for x, a, b in supported(h2):
        for y, c, d in lower:
            start, end = max(a, c), min(b, d)
            if end - start < sustained or not distinct(x["pitch"], y["pitch"]):
                continue
            overlap = sum(max(0, min(n["t1"], end) - max(n["t0"], start)) for n in lead
                          if n["pitch"] is not None and distinct(n["pitch"], x["pitch"])
                          and distinct(n["pitch"], y["pitch"]))
            if overlap >= sustained:
                keep.update((id(x), id(y)))
    return keep


def _held_together(groups: list[list[dict]], min_overlap: float = 0.2) -> bool:
    """Do at least two of these streams sound at the same time (>= min_overlap s)?"""
    for i, g in enumerate(groups):
        for h in groups[i + 1:]:
            if any(min(e["t1"], f["t1"]) - max(e["t0"], f["t0"]) >= min_overlap for e in g for f in h):
                return True
    return False


def assign(streams: list[list[dict]], spans: list[tuple[float, float]],
           entry_order: list[tuple[float, float]] | None = None, *,
           prioritize_held: bool = False) -> tuple[list[dict], list[dict], dict]:
    """Per span (a HARM1 phrase, seconds), rank the streams sounding in it by median pitch: the
    highest -> HARM2, the next -> HARM3. Returns (harm2 events, harm3 events, info)."""
    h2, h3 = [], []
    extra = 0
    by_span: dict[int, dict[int, list[dict]]] = {}
    for st in streams:
        for e in st:
            mid = 0.5 * (e["t0"] + e["t1"])
            k = next((i for i, (a, b) in enumerate(spans) if a <= mid < b), None)
            if k is not None:
                by_span.setdefault(k, {}).setdefault(e["stream"], []).append(e)
    for k, per in by_span.items():
        a_, b_ = spans[k]
        if (entry_order and any(x < b_ and a_ < y for x, y in entry_order)
                and _held_together(list(per.values()))):
            # a stacked build: voices enter one at a time and hold - parts follow the order of entry
            # (only where they do hold together: voices heard one after another rank by pitch)
            ranked = sorted(per, key=lambda sid: min(e["t0"] for e in per[sid]))
        else:
            ranked = sorted(per, key=lambda sid: -float(np.median([e["pitch"] for e in per[sid]])))
        if prioritize_held and len(ranked) > 2:
            # A fleeting high partial must not evict a sustained voice from a chord.
            duration = {sid: sum(min(b_, e["t1"]) - max(a_, e["t0"]) for e in line)
                        for sid, line in per.items()}
            if sum(sec >= 1.5 for sec in duration.values()) >= 2:
                ranked.sort(key=lambda sid: duration[sid] < 0.25)
        if ranked:
            h2.extend(per[ranked[0]])
        if len(ranked) > 1:
            h3.extend(per[ranked[1]])
        extra += sum(len(per[s]) for s in ranked[2:])
    return h2, h3, {"third_stream_notes_dropped": extra, "passages": len(by_span)}
