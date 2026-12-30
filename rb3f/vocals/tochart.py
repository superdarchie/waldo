"""analysis/vocals.json -> chart.json vocal parts (DESIGN §3, ticks at 480 TPQ).

`vocals_to_chart(slug, tempo_map) -> {"vocals": {...}, "harm2": {...} | None, "harm3": {...} | None}`

Rules applied (authoring reference §5.2-5.5, DESIGN §7):
* one note per syllable, extra `+` notes for melisma; notes snapped to 1/64 (1/128 below 90 BPM);
* gaps >= 1/64 between notes, a 16th between a pitched phrase end and an unpitched phrase start;
* lyric tokens: `syl-` joins, `=` literal hyphen, talkies `#` (`^` lenient for 1-3 short
  syllables), first syllable of each phrase capitalised, Latin-1, no , . ";
* pitches: whole phrases moved by octaves when they sit far from the preceding phrases'
  register (mixed male/female leads), then into 36-83 (84 avoided: it does not render in Blitz);
* phrase markers: start on/before the first note, end after the last (rounded up to an 8th
  where free), >= a quarter note, never overlapping;
* HARM2/HARM3 share the lead's timing and lyric (HARM3 lyric hidden with `$`), only where
  rb3f.vocals.harmony finds clean, sustained backing lines.
Also suggests `vocal_parts` and `vocal_gender` in song.json.
"""
from __future__ import annotations

import numpy as np

from rb3f import config
from rb3f.timing import TempoMap
from rb3f.vocals import harmony
from rb3f.vocals.lyrics import MAX_CORE, capitalize_first, collapse_repeats, to_latin1

GAP = 30                  # 1/64 note at 480 TPQ
TALKY_GAP = 120           # 1/16 between a pitched phrase end and a talky phrase start
MIN_NOTE = 30
MIN_PHRASE = 480
HEAD = 120                # phrase marker lead-in / tail (1/16 note), when there is room
VMIN, VMAX = 36, 83
SHIFT_COST = 6.0          # cost of moving a phrase by an octave (in semitones of excess jump)
JUMP_FREE = 5.0           # register change between consecutive phrases that costs nothing
FOLD_ST = 10.0            # a note further than this from its phrase median is moved an octave toward it


def _snap_unit(tm: TempoMap, tick: int) -> int:
    return 15 if tm.bpm_at(tick) < 90 else GAP


def _snap(tm: TempoMap, sec: float) -> int:
    t = tm.sec_to_tick_float(sec)
    u = _snap_unit(tm, int(t))
    return int(round(t / u) * u)


def sanitize_token(tok: str) -> str:
    """Final lyric clean-up: Latin-1, no , . " ; keeps - = ' ? ! $ +."""
    t = to_latin1(tok or "")
    t = "".join(c for c in t if c.isalnum() or c in "-='?!$+")
    if t == "+":
        return t
    m = len(t) - len(t.rstrip("-=$#^%"))
    core, tail = (t[:-m], t[-m:]) if m else (t, "")
    core = collapse_repeats(core, MAX_CORE)          # never a 255+ character text event
    return core + tail[:2]


def fix_continuations(notes: list[list], phrases: list[list]) -> int:
    """Every `+` note must follow, inside the same phrase, a note that carries a real token (or
    a chain of `+` notes back to one) and sit within a beat of it; orphans are removed."""
    if not notes:
        return 0
    spans = [(s, s + d) for s, d in phrases]

    def phrase_of(t):
        for k, (a, b) in enumerate(spans):
            if a <= t < b:
                return k
        return -1
    keep, removed = [], 0
    for n in sorted(notes, key=lambda n: n[0]):
        if n[3] == "+" or "+" in (n[4] or ""):
            prev = keep[-1] if keep else None
            ok = (prev is not None and phrase_of(prev[0]) == phrase_of(n[0]) and phrase_of(n[0]) >= 0
                  and n[0] - (prev[0] + prev[1]) <= 480 and prev[2] is not None and n[2] is not None)
            if not ok:
                removed += 1
                continue
        keep.append(n)
    notes[:] = keep
    return removed


def lead_events(vj: dict) -> list[dict]:
    """Flatten vocals.json lead into note events in seconds: {t0, t1, pitch, lyric, cont, phrase, spoken, word}."""
    ev = []
    for pi, ph in enumerate(vj["lead"]["phrases"]):
        spoken = bool(ph.get("spoken"))
        singer = ph.get("singer")                       # duets only
        for wi, w in enumerate(ph["words"]):
            for s in w["syllables"]:
                toks = s.get("notes") if (not spoken and s.get("notes")) else None
                if toks:
                    for k, nn in enumerate(toks):
                        ev.append({"t0": nn["t0"], "t1": nn["t1"], "pitch": nn["pitch"],
                                   "lyric": s["text"] if k == 0 else "+", "cont": k > 0, "phrase": pi,
                                   "spoken": False, "word": (pi, wi), "singer": singer})
                else:
                    ev.append({"t0": s["t0"], "t1": s["t1"], "pitch": None if spoken else s.get("pitch"),
                               "lyric": s["text"], "cont": False, "phrase": pi, "spoken": spoken, "word": (pi, wi),
                               "singer": singer})
    ev.sort(key=lambda e: e["t0"])
    # pitched phrases: syllables without a pitch borrow from their neighbours in the phrase
    for i, e in enumerate(ev):
        if e["pitch"] is None and not e["spoken"]:
            cands = [(abs(j - i), ev[j]["pitch"]) for j in range(max(0, i - 4), min(len(ev), i + 5))
                     if ev[j]["phrase"] == e["phrase"] and ev[j]["pitch"] is not None]
            e["pitch"] = min(cands)[1] if cands else None
            if e["pitch"] is None:
                e["spoken"] = True          # nothing pitched around it: a talky
    return ev


def octave_plan(ev: list[dict], n_phr: int) -> dict[int, int]:
    """Per phrase octave shift (semitones, multiple of 12)."""
    meds = {}
    for pi in range(n_phr):
        ps = [e["pitch"] for e in ev if e["phrase"] == pi and e["pitch"] is not None and not e["spoken"]]
        if ps:
            meds[pi] = float(np.median(ps))
    if not meds:
        return {}
    song_med = float(np.median([e["pitch"] for e in ev if e["pitch"] is not None and not e["spoken"]]))
    order = sorted(meds)
    rng = {pi: (min(e["pitch"] for e in ev if e["phrase"] == pi and e["pitch"] is not None),
                max(e["pitch"] for e in ev if e["phrase"] == pi and e["pitch"] is not None)) for pi in order}
    states = (-24, -12, 0, 12, 24)

    def local(pi, s):
        lo, hi = rng[pi][0] + s, rng[pi][1] + s
        c = SHIFT_COST * (abs(s) // 12)
        c += 10.0 * (max(0.0, VMIN - lo) + max(0.0, hi - VMAX))            # stay playable (36-83)
        c += 0.5 * max(0.0, abs(meds[pi] + s - song_med) - 10.0)           # do not drift from the song register
        return c

    # Viterbi over pitched phrases: an octave move costs SHIFT_COST; a register jump between
    # consecutive phrases costs its size beyond JUMP_FREE semitones
    t_start = {pi: min(e["t0"] for e in ev if e["phrase"] == pi) for pi in order}
    t_end = {pi: max(e["t1"] for e in ev if e["phrase"] == pi) for pi in order}
    singer = {e["phrase"]: e.get("singer") for e in ev}
    cost = {s: local(order[0], s) for s in states}
    back: list[dict] = []
    for a, b in zip(order, order[1:]):
        # a register change right after the previous line is hard to follow; after a long
        # rest (instrumental break, new singer entering) the player has time to adapt
        rest = max(0.0, t_start[b] - t_end[a])
        wj = 1.0 if rest <= 1.0 else max(0.25, 1.0 - (rest - 1.0) / 6.0)
        if singer.get(a) is not None and singer.get(b) is not None and singer[a] != singer[b]:
            wj = 0.0                # duet: a register change at a change of singer is the song, not an error
        new, bp = {}, {}
        for s in states:
            best = None
            for s0 in states:
                c = cost[s0] + wj * max(0.0, abs((meds[b] + s) - (meds[a] + s0)) - JUMP_FREE)
                if best is None or c < best[0]:
                    best = (c, s0)
            new[s] = best[0] + local(b, s)
            bp[s] = best[1]
        cost = new
        back.append(bp)
    s = min(cost, key=cost.get)
    plan = [s]
    for bp in reversed(back):
        s = bp[s]
        plan.append(s)
    plan.reverse()
    return {pi: s for pi, s in zip(order, plan) if s}


def _phrase_spans(notes: list[list], groups: list[list[int]], tm: TempoMap) -> list[list[int]]:
    spans = []
    for g in groups:
        a = notes[g[0]][0]
        b = notes[g[-1]][0] + max(1, notes[g[-1]][1])
        spans.append([a, b])
    out = []
    for k, (a, b) in enumerate(spans):
        prev_end = out[-1][1] if out else 0
        prev_note_end = spans[k - 1][1] if k > 0 else 0
        nxt = spans[k + 1][0] if k + 1 < len(spans) else None
        # Harmonix charts: the marker starts ~1/16 note before the first note and ends ~1/16
        # after the last (p50 0.25 beat each side), shared rests are split between neighbours
        lead_in = min(HEAD, max(GAP, (a - prev_note_end) // 2))
        s = max(prev_end, a - lead_in)
        tail = HEAD if nxt is None else min(HEAD, max(GAP, (nxt - b) // 2))
        e = b + tail
        # round the end up to the next 8th where there is room
        eighth = tm.tpq // 2
        e8 = ((e + eighth - 1) // eighth) * eighth
        limit = (nxt - GAP) if nxt is not None else e8
        if e8 <= limit and e8 - b <= HEAD:          # tight: never show a phrase over silence
            e = e8
        elif nxt is not None:
            e = min(e, max(b, nxt - GAP // 2))
        if e - s < MIN_PHRASE:                       # Magma minimum: grow both sides evenly
            need = MIN_PHRASE - (e - s)
            room_e = ((nxt - GAP // 2) if nxt is not None else e + need) - e
            room_s = s - prev_end
            add_s = min(room_s, need // 2)
            add_e = min(room_e, need - add_s)
            add_s = min(room_s, need - add_e)
            s, e = s - add_s, e + add_e
        out.append([s, e])
    # a phrase that could not reach the Magma minimum (squeezed between neighbours, e.g. a short
    # turn in a duet) is merged with its nearer neighbour - the marker only, notes are unchanged
    k = 0
    while len(out) > 1 and k < len(out):
        s, e = out[k]
        if e - s >= MIN_PHRASE:
            k += 1
            continue
        gl = s - out[k - 1][1] if k > 0 else None
        gr = out[k + 1][0] - e if k + 1 < len(out) else None
        j = k - 1 if gr is None or (gl is not None and gl <= gr) else k + 1
        a, b = min(j, k), max(j, k)
        out[a:b + 1] = [[out[a][0], out[b][1]]]
        k = max(0, a - 1)
    return out


_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def key_pitch_classes(key: str | None) -> set[int] | None:
    """'F major' / 'A minor' / 'Bb major' -> pitch classes of the diatonic scale."""
    if not key:
        return None
    parts = key.replace("♭", "b").replace("♯", "#").split()
    if not parts or parts[0][:1].upper() not in _NOTE_PC:
        return None
    root = _NOTE_PC[parts[0][0].upper()] + (1 if "#" in parts[0] else 0) - (1 if parts[0][1:2] == "b" else 0)
    minor = len(parts) > 1 and parts[1].lower().startswith("min")
    steps = (0, 2, 3, 5, 7, 8, 10) if minor else (0, 2, 4, 5, 7, 9, 11)
    return {(root + s) % 12 for s in steps}


def round_pitch(p: float, scale: set[int] | None, amb: float = 0.3) -> int:
    """Nearest semitone; when the sung pitch sits between two semitones (within `amb` of the
    half-way point) prefer the one in the song's key."""
    r = int(round(p))
    if scale is None or abs(p - r) < 0.5 - amb:
        return r
    lo, hi = int(np.floor(p)), int(np.floor(p)) + 1
    in_lo, in_hi = lo % 12 in scale, hi % 12 in scale
    if in_lo != in_hi:
        return lo if in_lo else hi
    return r


def build_lead(vj: dict, tm: TempoMap) -> tuple[dict, list[dict], dict]:
    ev = lead_events(vj)
    scale = key_pitch_classes((vj.get("summary") or {}).get("key"))
    n_phr = len(vj["lead"]["phrases"])
    shift = octave_plan(ev, n_phr)
    # lenient talkies for very short spoken phrases
    lenient = set()
    for pi in range(n_phr):
        pe = [e for e in ev if e["phrase"] == pi and not e["cont"]]
        if pe and all(e["spoken"] for e in pe) and len(pe) <= 3 and all(e["t1"] - e["t0"] < 0.35 for e in pe):
            lenient.add(pi)
    # phrase medians after the octave plan (for folding stray single notes back into the line)
    pmed = {}
    for pi in range(n_phr):
        ps = [e["pitch"] + shift.get(pi, 0) for e in ev if e["phrase"] == pi and e["pitch"] is not None
              and not e["spoken"]]
        if len(ps) >= 3:
            pmed[pi] = float(np.median(ps))
    n_fold = 0
    notes: list[list] = []
    meta: list[dict] = []
    for e in ev:
        t = _snap(tm, e["t0"])
        t1 = _snap(tm, e["t1"])
        p = None
        if not e["spoken"] and e["pitch"] is not None:
            pf = e["pitch"] + shift.get(e["phrase"], 0)
            m = pmed.get(e["phrase"])
            if m is not None and abs(pf - m) > FOLD_ST:         # a note far outside its phrase's line
                pf -= 12 * np.sign(pf - m)
                n_fold += 1
            p = round_pitch(pf, scale)
            while p > VMAX:
                p -= 12
            while p < VMIN:
                p += 12
        flags = ""
        lyric = sanitize_token(e["lyric"])
        if e["cont"]:
            lyric, flags = "+", "+"
        elif e["spoken"]:
            flags = "^" if e["phrase"] in lenient else "#"
        if not lyric:
            lyric = "+" if e["cont"] else "a"
        notes.append([t, max(MIN_NOTE, t1 - t), p, lyric, flags])
        meta.append(e)
    # order + minimum spacing (gap >= 1/64; 1/16 before a talky phrase after a pitched one)
    order = sorted(range(len(notes)), key=lambda i: notes[i][0])
    notes = [notes[i] for i in order]
    meta = [meta[i] for i in order]
    for i in range(1, len(notes)):
        a, b = notes[i - 1], notes[i]
        need = GAP
        if meta[i]["phrase"] != meta[i - 1]["phrase"] and b[2] is None and a[2] is not None:
            need = TALKY_GAP
        if b[0] < a[0] + MIN_NOTE + need:
            b_end = b[0] + b[1]
            b[0] = a[0] + MIN_NOTE + need
            b[1] = max(MIN_NOTE, b_end - b[0])
        if a[0] + a[1] > b[0] - need:
            a[1] = max(MIN_NOTE, b[0] - need - a[0])
    # phrases
    groups: dict[int, list[int]] = {}
    for i, m in enumerate(meta):
        groups.setdefault(m["phrase"], []).append(i)
    glist = [groups[k] for k in sorted(groups, key=lambda k: notes[groups[k][0]][0])]
    spans = _phrase_spans(notes, glist, tm)
    # capitalise the first sung syllable of each phrase
    for g in glist:
        for i in g:
            if notes[i][4] != "+":
                notes[i][3] = capitalize_first(notes[i][3])
                break
    phr_json = [[s, e - s] for s, e in spans]
    tagged = [n + [i] for i, n in enumerate(notes)]
    n_orphan = fix_continuations(tagged, phr_json)
    if n_orphan:
        keep_idx = [n[5] for n in tagged]
        notes = [notes[i] for i in keep_idx]
        meta = [meta[i] for i in keep_idx]
    part = {"kind": "vocals", "phrases": phr_json,
            "notes": [[int(n[0]), int(n[1]), n[2], n[3], n[4]] for n in notes],
            "overdrive": [], "percussion": []}
    info = {"octave_shifts": {int(k): v for k, v in shift.items()}, "lenient_phrases": sorted(lenient),
            "folded_notes": n_fold}
    return part, meta, info


def build_harmonies(vj: dict, lead: dict, meta: list[dict], shift: dict) -> tuple[dict | None, dict | None]:
    back = (vj.get("backing") or {}).get("notes") or []
    if not back:
        return None, None
    ln = [{"t0": m["t0"], "t1": m["t1"], "pitch": None if (m["spoken"] or m["pitch"] is None) else m["pitch"],
           "phrase": m["phrase"]} for m in meta]
    h2, h3 = harmony.pick_harmonies(ln, back)

    def part(sel, hide):
        if not sel:
            return None
        out = []
        for idx, hp in sel:
            n = lead["notes"][idx]
            if n[2] is None:
                continue
            # keep the sung interval to the lead after the lead's octave/range moves
            interval = int(round(hp - ln[idx]["pitch"]))
            p = n[2] + interval
            while p > VMAX:
                p -= 12
            while p < VMIN:
                p += 12
            lyr = n[3]
            if hide and lyr != "+":
                lyr += "$"
            out.append([n[0], n[1], p, lyr, n[4]])
        if not out:
            return None
        return {"kind": "vocals", "phrases": [], "notes": out, "overdrive": [], "percussion": []}

    return part(h2, False), part(h3, True)


def _line_notes(vj: dict, tm: TempoMap) -> list[list]:
    """Harmony lines with their own words (ensemble numbers: a second voice singing other words
    at the same time as the solo line) -> notes with their own lyric tokens."""
    out = []
    for hl in vj.get("harmony_lines") or []:
        if not hl.get("phrases"):
            continue
        part, _m, _i = build_lead({"lead": {"phrases": hl["phrases"]}, "summary": vj.get("summary") or {}}, tm)
        out.extend(part["notes"])
    return sorted(out, key=lambda n: n[0])


def _free(slot: list[list], n: list) -> bool:
    a, b = n[0] - GAP, n[0] + max(1, n[1]) + GAP
    return all(m[0] + max(1, m[1]) <= a or m[0] >= b for m in slot)


def merge_harmony_slots(lines: list[list], par2: list[list], par3: list[list]) -> tuple[list, list, dict]:
    """HARM2 takes the other voice's own lines first; parallel (lead-timed) harmony notes fill
    HARM2 where it is free, else HARM3; anything that collides with both is dropped. Lyrics of
    lead-timed notes in HARM3 are hidden ($); HARM2 always shows its words."""
    h2, h3 = [list(n) for n in lines], []
    dropped = 0
    for n in sorted(par2 + par3, key=lambda n: n[0]):
        base = [n[0], n[1], n[2], n[3].rstrip("$"), n[4]]
        if _free(h2, base):
            h2.append(base)
        elif _free(h3, base):
            h3.append([base[0], base[1], base[2], base[3] + ("$" if base[3] != "+" else ""), base[4]])
        else:
            dropped += 1
    h2.sort(key=lambda n: n[0])
    h3.sort(key=lambda n: n[0])
    for slot in (h2, h3):
        for a, b in zip(slot, slot[1:]):
            if a[0] + a[1] > b[0] - GAP:
                a[1] = max(MIN_NOTE, b[0] - GAP - a[0])
    return h2, h3, {"harmony_line_notes": len(lines), "parallel_dropped": dropped}


def extend_phrases(phrases: list[list[int]], notes: list[list], max_grow: int = 1920) -> int:
    """Grow phrase markers ([tick, dur], in place, sorted) so notes that start inside or just
    outside one are covered; never into a neighbour (a 1/64 gap is kept), never by more than
    `max_grow` ticks. Returns the number of phrases changed."""
    phrases.sort(key=lambda p: p[0])
    changed = set()
    for n in sorted(notes, key=lambda n: n[0]):
        a, b = n[0], n[0] + max(1, n[1])
        sp = [(p[0], p[0] + p[1]) for p in phrases]
        if any(s <= a and b <= e for s, e in sp):
            continue
        k = max((i for i, (s, _e) in enumerate(sp) if s <= a), default=None)
        opts = []                                                # (growth, phrase index, new start, new end)
        if k is not None and b - sp[k][1] <= max_grow:           # extend the phrase before the note
            lim = sp[k + 1][0] - GAP if k + 1 < len(sp) else b + GAP
            if b + GAP // 2 <= lim:
                e_new = max(sp[k][1], min(lim, b + GAP))
                opts.append((e_new - sp[k][1], k, sp[k][0], e_new))
        j = k + 1 if k is not None else 0                        # or pull the next phrase's start back
        if j < len(sp) and sp[j][0] - a <= max_grow and b <= sp[j][1]:
            lim = sp[j - 1][1] + GAP if j > 0 else 0
            if a - GAP // 2 >= lim:
                s_new = min(sp[j][0], max(lim, a - GAP))
                opts.append((sp[j][0] - s_new, j, s_new, sp[j][1]))
        if opts:
            _g, i, s_new, e_new = min(opts)
            phrases[i][0], phrases[i][1] = s_new, e_new - s_new
            changed.add(i)
    return len(changed)


def parts_from_vocals(vj: dict, tempo_map: TempoMap) -> tuple[dict, dict]:
    """Pure conversion (no file access): vocals.json dict -> ({vocals, harm2, harm3}, info)."""
    lead, meta, info = build_lead(vj, tempo_map)
    h2, h3 = build_harmonies(vj, lead, meta, info["octave_shifts"])
    lines = _line_notes(vj, tempo_map)
    if lines:
        # the other simultaneous voice's own words go to HARM2 (HARM1 phrases are extended over
        # them by the MIDI writer's cover_phrases; PART VOCALS is unaffected)
        n2, n3, st = merge_harmony_slots(lines, h2["notes"] if h2 else [], h3["notes"] if h3 else [])
        info.update(st)
        mk = lambda ns: {"kind": "vocals", "phrases": [], "notes": ns, "overdrive": [], "percussion": []} if ns else None
        h2, h3 = mk(n2), mk(n3)
    if h2 is None and h3 is not None:
        h2, h3 = h3, None
        h2["notes"] = [[a, b, c, d.rstrip("$"), e] for a, b, c, d, e in h2["notes"]]
    # harmony parts are scored under HARM1 (= lead) phrases plus their own line phrases
    cover = list(lead["phrases"])
    for hl in vj.get("harmony_lines") or []:
        for ph in hl.get("phrases") or []:
            cover.append([tempo_map.sec_to_tick(ph["t0"]) - HEAD, tempo_map.sec_to_tick(ph["t1"]) -
                          tempo_map.sec_to_tick(ph["t0"]) + 2 * HEAD])
    # The Rock Band compiler rejects harmony notes that fall outside the lead's own phrases, and
    # stretching HARM1 phrases over them breaks vocal overdrive (which must match a phrase
    # exactly). So a harmony note is kept only when it sits fully inside a lead phrase.
    if any(hl.get("role") == "second_singer" for hl in vj.get("harmony_lines") or []) and h2 is not None:
        # duets: the second line may sing through the solo singer's rests - grow the lead phrases
        # over its notes where the neighbours leave room (HARM1 = PART VOCALS phrases, so overdrive
        # stays identical on both)
        info["phrases_extended"] = extend_phrases(lead["phrases"], h2["notes"])
    spans = [(s, s + d) for s, d in lead["phrases"]]
    info["harmony_outside_phrase_removed"] = 0
    for h in (h2, h3):
        if h is not None:
            keep = [n for n in h["notes"] if any(a <= n[0] and n[0] + n[1] <= b for a, b in spans)]
            info["harmony_outside_phrase_removed"] += len(h["notes"]) - len(keep)
            h["notes"] = keep
    cover = list(lead["phrases"])
    info["orphan_continuations_removed"] = 0
    for k, h in (("h2", h2), ("h3", h3)):
        if h is not None:
            info["orphan_continuations_removed"] += fix_continuations(h["notes"], cover)
    if h2 is not None and not h2["notes"]:
        h2 = None
    if h3 is not None and not h3["notes"]:
        h3 = None
    return {"vocals": lead, "harm2": h2, "harm3": h3}, info


def vocals_to_chart(slug: str, tempo_map: TempoMap, update_song: bool = True) -> dict:
    p = config.song_dir(slug)
    vj = config.load_json(p / "analysis" / "vocals.json")
    parts, _info = parts_from_vocals(vj, tempo_map)
    lead, h2, h3 = parts["vocals"], parts["harm2"], parts["harm3"]
    if update_song and (p / "song.json").exists():
        song = config.load_song(slug)
        pitched = [n[2] for n in lead["notes"] if n[2] is not None]
        med = float(np.median(pitched)) if pitched else None
        gg = (vj.get("summary") or {}).get("gender")
        if gg:                                   # rb3f.vocals.gender: pitch + vocal-tract length, with confidence
            gender = None if gg.get("unsure") else gg.get("gender")
            song["vocal_gender_confidence"] = gg.get("confidence")
            song["vocal_gender_unsure"] = bool(gg.get("unsure"))
        else:                                    # older vocals.json: median pitch only
            gender = None if med is None else ("male" if med < 61.5 else "female")
        detected = 1 + (h2 is not None) + (h3 is not None)
        tgt = song.get("target_vocals")
        song["vocal_parts"] = min(detected, int(tgt)) if tgt else detected
        song["vocal_gender_suggested"] = gender
        if not song.get("vocal_gender") and gender:
            song["vocal_gender"] = gender
        config.save_song(slug, song)
    return parts


def write_into_chart(slug: str) -> None:
    """Put the vocal parts into an existing chart/chart.json (snapshot first)."""
    import shutil
    import time

    from rb3f.model import Chart, part_from_json

    cp = config.song_dir(slug) / "chart" / "chart.json"
    if not cp.exists():
        print("[vocals] chart/chart.json does not exist yet - vocal parts are produced by `rb3f chart`")
        return
    hist = cp.parent / "history"
    hist.mkdir(exist_ok=True)
    shutil.copy2(cp, hist / f"chart_{time.strftime('%Y%m%d_%H%M%S')}_before_vocals.json")
    ch = Chart.load(cp)
    tm = TempoMap.from_chart(ch)
    parts = vocals_to_chart(slug, tm)
    old_od = ch.parts["vocals"].overdrive if "vocals" in ch.parts else []
    for k in ("vocals", "harm2", "harm3"):
        if parts[k] is None:
            ch.parts.pop(k, None)
        else:
            ch.parts[k] = part_from_json(parts[k])
    if old_od:                                     # chart/overdrive.py owns vocal OD: keep what still fits
        ph = {(s.tick, s.dur) for s in ch.parts["vocals"].phrases}
        ch.parts["vocals"].overdrive = [o for o in old_od if (o.tick, o.dur) in ph]
    if old_od and len(ch.parts["vocals"].overdrive) < max(1, len(old_od) // 2):
        # the phrases moved: re-place vocal OD with chart/overdrive.py's own rule (else od_missing blocks the build)
        from rb3f.chart.overdrive import place_vocal_overdrive

        r = place_vocal_overdrive(ch, tm)
        print(f"[vocals] vocal overdrive re-placed: {r.get('phrases')} of {r.get('of')} phrases")
    ch.save(cp)
    print(f"[vocals] chart.json updated: {len(parts['vocals']['notes'])} lead notes, "
          f"harm2 {len(parts['harm2']['notes']) if parts['harm2'] else 0}, "
          f"harm3 {len(parts['harm3']['notes']) if parts['harm3'] else 0}")
