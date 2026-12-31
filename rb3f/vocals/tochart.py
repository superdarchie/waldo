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

import re

import numpy as np

from rb3f import config
from rb3f.timing import TempoMap
from rb3f.vocals import harmony
from rb3f.vocals.lyrics import MAX_CORE, capitalize_first, collapse_repeats, to_latin1

HARMONY_MODE = "streams"  # "streams" (round 6: the backing stem's own voices) or "paired" (lead-note pairing)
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
        phrase_spoken = bool(ph.get("spoken"))
        singer = ph.get("singer")                       # duets only
        for wi, w in enumerate(ph["words"]):
            spoken = phrase_spoken or bool(w.get("talky"))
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
    if any(e.get("singer") for e in ev):
        # duets: each singer is charted in their own octave (RBN: author in the singer's real octave);
        # the octave plan exists for one mixed male/female line, which the duet layout does not have
        return {}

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


RANGE_SPLIT_ST = 30      # RBN: split the static display range (%) when the part spans more than 2.5 octaves


def add_range_dividers(notes: list[list], groups: list[list[int]]) -> int:
    """`%` on the last lyric of the phrase before the largest register move, when the pitched range
    exceeds RANGE_SPLIT_ST (static-HUD range divider). Repeats inside each half until each fits."""
    pitched = [n[2] for n in notes if n[2] is not None]
    if not pitched or max(pitched) - min(pitched) <= RANGE_SPLIT_ST or len(groups) < 2:
        return 0
    med = []
    for g in groups:
        ps = [notes[i][2] for i in g if notes[i][2] is not None]
        med.append(float(np.median(ps)) if ps else None)
    count = 0

    def split(lo, hi):                          # phrases groups[lo:hi]
        nonlocal count
        ps = [notes[i][2] for g in groups[lo:hi] for i in g if notes[i][2] is not None]
        if hi - lo < 2 or not ps or max(ps) - min(ps) <= RANGE_SPLIT_ST:
            return
        cand = [(abs(med[k + 1] - med[k]), k) for k in range(lo, hi - 1) if med[k] is not None and med[k + 1] is not None]
        if not cand:
            return
        _d, k = max(cand)
        last = next((i for i in reversed(groups[k]) if notes[i][3] != "+"), None)
        if last is None or "%" in notes[last][3]:
            return
        notes[last][3] += "%"
        count += 1
        split(lo, k + 1)
        split(k + 1, hi)
    split(0, len(groups))
    return count


def build_lead(vj: dict, tm: TempoMap) -> tuple[dict, list[dict], dict]:
    ev = lead_events(vj)
    scale = key_pitch_classes((vj.get("summary") or {}).get("key"))
    n_phr = len(vj["lead"]["phrases"])
    range_only = (vj.get("summary") or {}).get("octaves") == "range"
    shift = {} if range_only else octave_plan(ev, n_phr)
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
            if not range_only and m is not None and abs(pf - m) > FOLD_ST:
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
    sing = [ph.get("singer") for ph in vj["lead"]["phrases"]]
    n_talky1 = merge_single_talkies(notes, glist, [sing[meta[g[0]]["phrase"]] if meta[g[0]]["phrase"] < len(sing)
                                                   else None for g in glist], tm.tpq)
    spans = _phrase_spans(notes, glist, tm)
    # capitalise the first sung syllable of each phrase; inside a phrase only proper nouns, I, and
    # the word after ? / ! keep a capital (RBN Lyrics_and_Spelling)
    for g in glist:
        for i in g:
            if notes[i][4] != "+":
                notes[i][3] = capitalize_first(notes[i][3])
                break
    phr_json = [[s, e - s] for s, e in spans]
    # (by the phrase markers as written: a one-note group can sit inside a grown neighbour)
    n_decap = decap_mid_phrase(notes, [[i for i, n in enumerate(notes) if a_ <= n[0] < a_ + d_]
                                       for a_, d_ in phr_json])
    n_div = add_range_dividers(notes, glist)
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
            "folded_notes": n_fold, "range_dividers": n_div, "single_talky_phrases_merged": n_talky1,
            "mid_phrase_capitals_lowered": n_decap}
    return part, meta, info


_ALWAYS_CAP = {"i", "i'm", "i'll", "i've", "i'd", "o"}


def _wkey(tok: str) -> str:
    return re.sub(r"[^a-z']", "", (tok or "").rstrip("$%#^").rstrip("-=").lower())


def decap_mid_phrase(notes: list[list], glist: list[list[int]]) -> int:
    """Lower-case a capitalised word inside a phrase when the song writes the same word in lower
    case elsewhere (so it is no proper noun), except I and its contractions and the word after a
    ? or !. In place; returns the count. (A lyrics.txt line start lands mid-phrase when a phrase
    holds two short lines.)"""
    lower = {_wkey(n[3]) for n in notes if (n[3] or "")[:1].islower()}
    k = 0
    for g in glist:
        sung = [i for i in g if notes[i][4] != "+" and notes[i][3] != "+"]
        for a, b in zip(sung, sung[1:]):
            prev, tok = notes[a][3].rstrip("$%#^"), notes[b][3]
            c = next((x for x in tok if x.isalpha()), "")
            w = _wkey(tok)
            if c.isupper() and w in lower and w not in _ALWAYS_CAP and not prev.endswith(("?", "!", "-", "=")):
                j = tok.index(c)
                notes[b][3] = tok[:j] + c.lower() + tok[j + 1:]
                k += 1
    return k


def order_harmonies(h2: list[list], h3: list[list], spans: list[tuple[int, int]]) -> int:
    """HARM2 is the high part: in a phrase (as finally written) where HARM3's median pitch sits
    above HARM2's, the two swap that phrase's notes (streams rank per phrase too, but boundary
    moves and slot merges come later). In place (lists re-sorted); returns phrases swapped."""
    import statistics as _st

    k = 0
    for a, b in spans:
        i2 = [n for n in h2 if a <= n[0] < b]
        i3 = [n for n in h3 if a <= n[0] < b]
        p2 = [n[2] for n in i2 if n[2] is not None]
        p3 = [n[2] for n in i3 if n[2] is not None]
        if p2 and p3 and _st.median(p2) < _st.median(p3) - 1:
            for n in i2:
                h2.remove(n)
            for n in i3:
                h3.remove(n)
            h2.extend(i3)
            h3.extend(i2)
            k += 1
    h2.sort(key=lambda n: n[0])
    h3.sort(key=lambda n: n[0])
    return k


def hide_harm3(h2: list[list], h3: list[list]) -> int:
    """`$` (hidden lyric) on HARM3 exactly where HARM2 sings different words at the same time; a
    HARM3 note singing alone or with HARM2's same word shows its lyric (Harmonix: HARM3 with
    HARM2's word shown 97 %, with a different word hidden 63 %, alone shown 80 %). HARM2 always
    shows. In place; returns the number hidden."""
    k = 0
    for n in h2:
        n[3] = n[3].rstrip("$") or n[3]
    for n in h3:
        base = n[3].rstrip("$") or n[3]
        n[3] = base
        if base == "+" or "+" in (n[4] or ""):
            continue
        o = [m for m in h2 if m[0] < n[0] + max(1, n[1]) and n[0] < m[0] + max(1, m[1])]
        if o and not any(m[3] != "+" and _wkey(m[3]) == _wkey(base) for m in o):
            n[3] = base + "$"
            k += 1
    return k


def merge_single_talkies(notes: list[list], glist: list[list[int]], singers: list, tpq: int) -> int:
    """A phrase of one talky syllable is too little to score (RBN: every talky phrase must be
    scoreable; Harmonix has 7 such phrases in 115 charts). Join it to the nearer neighbouring phrase
    of the same singer when that is within a bar; a talky first / last word is allowed. In place."""
    k = 0
    i = 0
    while i < len(glist):
        g = glist[i]
        if len(g) == 1 and notes[g[0]][2] is None and len(glist) > 1:
            n = notes[g[0]]
            opts = []
            if i > 0 and singers[i - 1] == singers[i]:
                p = glist[i - 1]
                opts.append((n[0] - max(notes[j][0] + notes[j][1] for j in p), i - 1))
            if i + 1 < len(glist) and singers[i + 1] == singers[i]:
                q = glist[i + 1]
                opts.append((min(notes[j][0] for j in q) - (n[0] + n[1]), i + 1))
            opts = [o for o in opts if o[0] <= 4 * tpq]
            if opts:
                _gap, j = min(opts)
                glist[j] = sorted(glist[j] + g, key=lambda x: notes[x][0])
                del glist[i]
                del singers[i]
                k += 1
                continue
        i += 1
    return k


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


PLACEHOLDER = "ah"
TOP_VOICE_MIN = 2.0      # st: a backing voice this far above the promoted lead line is the top voice


def top_voice_in_promoted(vj: dict, lead: dict, meta: list[dict], moved_list: list | None = None) -> tuple[list[dict], int]:
    """Where PART VOCALS carries a promoted backing passage (lead stem silent, backing loud) and a
    stack sounds, PART VOCALS takes the TOP voice - measured on the 78 Harmonix harmony charts: where
    PART VOCALS sings while HARM1 rests, it sings the top harmony voice 91 % of the time. Returns
    extra backing events (the voice PART VOCALS left, now a harmony candidate) and the count."""
    spans = (vj.get("summary") or {}).get("backing_promoted_spans") or []
    back = (vj.get("backing") or {}).get("notes") or []
    moved_list = moved_list if moved_list is not None else []
    moved_list.clear()
    if not spans or not back:
        return [], 0
    extra, moved = [], 0
    for i, m in enumerate(meta):
        n = lead["notes"][i]
        if n[2] is None or m["pitch"] is None or m["cont"]:
            continue
        if not any(a <= 0.5 * (m["t0"] + m["t1"]) < b for a, b in spans):
            continue
        L_ = m["t1"] - m["t0"]
        above = [bk for bk in back if bk.get("conf", 0) >= 0.3 and
                 min(m["t1"], bk["t"] + bk["dur"]) - max(m["t0"], bk["t"]) >= 0.6 * L_ and
                 TOP_VOICE_MIN <= bk["pitch"] - m["pitch"] <= 12]
        if not above:
            continue
        top = max(above, key=lambda bk: bk["pitch"])
        d = int(round(top["pitch"] - m["pitch"]))
        extra.append({"t": m["t0"], "dur": L_, "pitch": int(round(m["pitch"])), "conf": 0.8})
        moved_list.append((i, n[2]))
        n[2] = min(VMAX, n[2] + d)
        m["pitch"] = float(top["pitch"])
        moved += 1
    return extra, moved


def build_stream_harmonies(vj: dict, lead: dict, meta: list[dict], shift: dict, tm: TempoMap,
                           extra_back: list[dict] | None = None) -> tuple[dict | None, dict | None, dict]:
    """HARM2 / HARM3 from the backing stem's own voices (rb3f.vocals.streams)."""
    from rb3f.vocals import streams as S

    back = list((vj.get("backing") or {}).get("notes") or []) + list(extra_back or [])
    info: dict = {}
    if not back:
        return None, None, info
    ln = [{"t0": m["t0"], "t1": m["t1"], "pitch": None if (m["spoken"] or m["pitch"] is None) else m["pitch"]}
          for m in meta]
    resp = (vj.get("backing") or {}).get("response_spans") or []
    events, i1 = S.prepare_events(back, ln, exempt=resp)
    joint = (vj.get("summary") or {}).get("harmony_routing") == "joint"
    streams, i2 = S.form_streams_joint(events) if joint else S.form_streams(events)
    info.update(i1)
    info.update(i2)
    notes = lead["notes"]
    # phrase octave shift by time (independent notes keep the shift of the phrase they sit in / near)
    ph_t = [(min(m["t0"] for m in meta if m["phrase"] == k), k) for k in sorted({m["phrase"] for m in meta})]

    def shift_at(t):
        k = max((kk for t0, kk in ph_t if t0 <= t + 0.5), default=ph_t[0][1] if ph_t else None)
        return shift.get(k, 0) if k is not None else 0
    starts = np.array([m["t0"] for m in meta]) if meta else np.zeros(0)
    cand: dict[int, dict] = {}
    for st in streams:
        for e in st:
            j0 = int(np.searchsorted(starts, e["t0"] - 1.0))
            blk = None
            for j in range(j0, min(len(meta), j0 + 40)):
                m = meta[j]
                if m["t0"] > e["t1"]:
                    break
                if notes[j][2] is None or m["pitch"] is None or m["cont"]:
                    continue
                ov = min(e["t1"], m["t1"]) - max(e["t0"], m["t0"])
                if (abs(m["t0"] - e["t0"]) <= S.BLOCK_ONSET and ov >= 0.5 * (m["t1"] - m["t0"])
                        and (e["t1"] - e["t0"]) <= 1.5 * (m["t1"] - m["t0"]) + 0.1):   # not a chord held under a line
                    blk = j
                    break
            if blk is not None:
                p = notes[blk][2] + int(round(e["pitch"] - meta[blk]["pitch"]))
                c = {"tick": notes[blk][0], "dur": notes[blk][1], "lyr": notes[blk][3], "fl": notes[blk][4], "block": True}
            else:
                t0, t1 = _snap(tm, e["t0"]), _snap(tm, e["t1"])
                p = e["pitch"] + shift_at(e["t0"])
                c = {"tick": t0, "dur": max(MIN_NOTE, t1 - t0), "lyr": None, "fl": "", "block": False}
            while p > VMAX:
                p -= 12
            while p < VMIN:
                p += 12
            c.update(p=int(p), e=e)
            cand[id(e)] = c
    # HARM1 (= PART VOCALS) phrases grow over harmony sung in the lead's rests (<= 1 bar, never into
    # a neighbour): Harmonix covers backing-only harmony with HARM1 phrases the same way
    info["phrases_extended"] = extend_phrases(lead["phrases"], [[c["tick"], c["dur"], c["p"], "", ""]
                                                                  for c in cand.values()])
    spans = [(tm.tick_to_sec(s), tm.tick_to_sec(s + d)) for s, d in lead["phrases"]]
    builds = [(a_, b_) for a_, b_, *r_ in resp if r_[1:2] == [True]]      # [t0, t1, n_words, build]
    h2e, h3e, i3 = S.assign(streams, spans, entry_order=builds, prioritize_held=joint)
    info.update(i3)
    words = ((vj.get("backing") or {}).get("words") or [])
    syls = sorted(((sy["t0"], sy["t1"], sy["text"]) for w in words for sy in w.get("syllables", [])), key=lambda x: x[0])

    def part(evs):
        out, last_syl, last_end = [], None, -1.0
        for e in sorted(evs, key=lambda e: e["t0"]):
            c = cand.get(id(e))
            if c is None:
                continue
            if c["block"]:
                lyr, fl = c["lyr"], c["fl"]
                last_syl = None
            else:
                best, bo = None, 0.0
                for a, b, tx in syls:
                    if a > e["t1"]:
                        break
                    ov = min(b, e["t1"]) - max(a, e["t0"])
                    if ov > bo:
                        best, bo = (a, b, tx), ov
                if best is not None and best != last_syl:
                    lyr, fl = sanitize_token(best[2]), ""
                elif best is not None or (out and e["t0"] - last_end < 0.1):
                    lyr, fl = "+", "+"                 # same syllable / legato: continuation
                else:
                    lyr, fl = PLACEHOLDER, ""
                last_syl = best
            out.append([c["tick"], c["dur"], c["p"], lyr or PLACEHOLDER, fl])
            last_end = e["t1"]
        out.sort(key=lambda n: n[0])
        keep = []
        for n in out:                                  # one note at a time per part
            if keep and n[0] < keep[-1][0] + keep[-1][1] + GAP:
                if n[0] - keep[-1][0] < MIN_NOTE + GAP:
                    continue
                keep[-1][1] = max(MIN_NOTE, n[0] - GAP - keep[-1][0])
            keep.append(n)
        return keep
    n2, n3 = part(h2e), part(h3e)
    hide_harm3(n2, n3)
    pitched = sum(1 for n in notes if n[2] is not None)
    need = max(12, 0.03 * pitched)
    info.update(harm2_stream_notes=len(n2), harm3_stream_notes=len(n3))
    # a part is kept when it is a real passage: enough notes, or enough held singing (a held chord is few notes)
    secs = lambda ns: sum(tm.tick_to_sec(n[0] + n[1]) - tm.tick_to_sec(n[0]) for n in ns)
    mk = lambda ns: ({"kind": "vocals", "phrases": [], "notes": ns, "overdrive": [], "percussion": []}
                     if (len(ns) >= need or secs(ns) >= 4.0) else None)
    h2, h3 = mk(n2), mk(n3)
    if joint and n2 and n3 and (h2 is None or h3 is None):
        keep = S.supported_stack(h2e, h3e, ln, (vj.get("backing") or {}).get("notes") or [])
        if keep:
            # Only admit the corroborated held notes on an otherwise sparse part.
            # Retain the usual note/duration threshold for all other events.
            def held(events):
                ns = part([e for e in events if id(e) in keep])
                return {"kind": "vocals", "phrases": [], "notes": ns, "overdrive": [], "percussion": []}
            h2, h3 = h2 or held(h2e), h3 or held(h3e)
            info["held_stack_notes"] = len(keep)
    if h2 is None and h3 is not None:
        h2, h3 = h3, None
        h2["notes"] = [[a, b, c, d.rstrip("$"), e] for a, b, c, d, e in h2["notes"]]
    return h2, h3, info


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


def fit_boundaries(phrases: list[list[int]], lead_notes: list[list], harm: list[list]) -> tuple[int, int]:
    """A harmony note that straddles the boundary of two touching phrases (a response sung across
    the lead's next entry) would be dropped: every harmony note must sit inside one phrase. Move the
    boundary past the note where the lead allows it (no lead note crosses the new boundary), else
    trim the note to the side holding most of it (when that piece is >= MIN_NOTE). In place;
    returns (boundaries moved, notes trimmed)."""
    phrases.sort(key=lambda p: p[0])
    moved = trimmed = 0
    for n in sorted(harm, key=lambda n: n[0]):
        a, b = n[0], n[0] + max(1, n[1])
        for i in range(len(phrases) - 1):
            p, q = phrases[i], phrases[i + 1]
            x = p[0] + p[1]                               # boundary
            if not (p[0] <= a < x < b <= q[0] + q[1]) or q[0] - x > GAP:
                continue
            ends_p = max((m[0] + max(1, m[1]) for m in lead_notes if p[0] <= m[0] < x), default=p[0])
            starts_q = min((m[0] for m in lead_notes if q[0] <= m[0] < q[0] + q[1]), default=q[0] + q[1])
            gap = q[0] - x                                          # the rest kept between the two
            q_end = q[0] + q[1]
            # new (end of p, start of q): every lead note stays inside its own phrase (q starts at
            # or before its first note, p ends at or after its last) and the harmony note fits one
            # (a lead note never ends at the next phrase's start: overdrive may begin there, and the
            # compiler rejects overdrive that "begins during a note" - Harmonix: 0 such notes)
            if b + gap <= starts_q and b + gap < q_end:             # move it after the note
                new = (b, b + gap)
            elif a - ends_p >= GAP and a - gap > p[0]:              # or before it
                new = (a - gap, a)
            else:
                new = None
            if new is not None:
                p[1] = new[0] - p[0]
                q[0], q[1] = new[1], q_end - new[1]
                moved += 1
            elif x - GAP - a >= MIN_NOTE and x - a >= b - x:
                n[1] = x - GAP - a
                trimmed += 1
            elif b - (x + GAP) >= MIN_NOTE:
                n[1] = b - (x + GAP)
                n[0] = x + GAP
                trimmed += 1
            break
    return moved, trimmed


def parts_from_vocals(vj: dict, tempo_map: TempoMap) -> tuple[dict, dict]:
    """Pure conversion (no file access): vocals.json dict -> ({vocals, harm1?, harm2, harm3}, info).
    Ends with the phrase invariant: every PART VOCALS / HARM1 / HARM2 / HARM3 note lies inside a
    PART VOCALS (= HARM1) phrase marker (`enclose_notes`; the compiler and the validator reject
    anything else), whatever note-timing step ran before."""
    parts, info = _parts_from_vocals(vj, tempo_map)
    lead = parts["vocals"]
    notes = [n for k in ("vocals", "harm1", "harm2", "harm3") if parts.get(k) for n in parts[k]["notes"]]
    info["phrase_invariant_fixed"], info["phrase_invariant_unresolved"] = enclose_notes(lead["phrases"], notes)
    info["phrase_starts_cleared"] = clear_phrase_starts(lead["phrases"], notes)
    if parts.get("harm1") is not None:
        parts["harm1"]["phrases"] = [list(x) for x in lead["phrases"]]      # HARM1 markers = PART VOCALS markers
    for k in ("harm2", "harm3"):                   # anything still outside after that is dropped, never shipped
        if parts.get(k) is not None:
            parts[k]["notes"] = [n for n in parts[k]["notes"] if _enclosed(lead["phrases"], n)]
            if not parts[k]["notes"]:
                parts[k] = None
    if info["phrase_invariant_unresolved"]:
        print(f"[vocals] {info['phrase_invariant_unresolved']} notes could not be put inside a phrase marker")
    return parts, info


EDGE = GAP // 2          # ticks kept between a note's end and the next phrase marker's start


def clear_phrase_starts(phrases: list[list[int]], notes: list[list]) -> int:
    """No note may still sound at a phrase marker's start - a note ending exactly there included -
    nor run past a marker's end into the next one: vocal overdrive coincides with phrase markers,
    and the compiler rejects overdrive that begins or ends during a note (Harmonix: no note ends
    at an overdrive start in 1479 overdrive phrases). Such a note is shortened to end EDGE ticks
    before that start (kept >= MIN_NOTE; else the marker start moves to the note's end + EDGE when
    the phrase's own first note allows it). In place; returns the number of notes / markers changed."""
    k = 0
    starts = sorted(p[0] for p in phrases)
    for n in notes:
        a, b = n[0], n[0] + max(1, n[1])
        for s0 in starts:
            if a < s0 <= b and s0 - a > 0:
                if s0 - EDGE - a >= MIN_NOTE:
                    n[1] = s0 - EDGE - a
                    k += 1
                else:
                    ph = next(p for p in phrases if p[0] == s0)
                    first = min((m[0] for m in notes if ph[0] <= m[0] < ph[0] + ph[1] and m is not n), default=None)
                    ns = b + EDGE
                    if first is None or ns <= first:
                        e = ph[0] + ph[1]
                        ph[0], ph[1] = ns, e - ns
                        k += 1
                break
    return k


def _enclosed(phrases: list[list[int]], n: list) -> bool:
    return any(s <= n[0] and n[0] + max(1, n[1]) <= s + d for s, d in phrases)


def enclose_notes(phrases: list[list[int]], notes: list[list]) -> tuple[int, int]:
    """Make every note sit inside one phrase marker ([tick, dur], sorted, in place). A note that
    runs past its phrase end extends that end (never into the next phrase); one that starts in the
    rest before a phrase pulls that phrase's start back to it (never into the previous one), else
    extends the previous phrase over it. Where neither fits, the note is trimmed to its phrase
    (kept >= MIN_NOTE). Returns (fixed, unresolved)."""
    phrases.sort(key=lambda p: p[0])
    fixed = bad = 0
    for n in sorted(notes, key=lambda n: n[0]):
        if not phrases or _enclosed(phrases, n):
            continue
        a, b = n[0], n[0] + max(1, n[1])
        k = next((i for i, (s, d) in enumerate(phrases) if s <= a < s + d), None)
        if k is not None:                                    # starts inside, runs past the end
            nxt = phrases[k + 1][0] if k + 1 < len(phrases) else None
            if nxt is None or b + EDGE <= nxt:
                phrases[k][1] = b - phrases[k][0]
                fixed += 1
            elif nxt - EDGE - a >= MIN_NOTE:
                n[1] = nxt - EDGE - a
                phrases[k][1] = max(phrases[k][1], a + n[1] - phrases[k][0])
                fixed += 1
            else:
                bad += 1
            continue
        j = next((i for i, (s, _d) in enumerate(phrases) if s > a), None)          # next phrase
        prv = (j - 1) if j is not None else len(phrases) - 1                         # previous one
        opts = []                     # (cost, how): the note starts in a rest between phrases
        if j is not None and b <= phrases[j][0] + phrases[j][1] and                 (prv < 0 or a - (phrases[prv][0] + phrases[prv][1]) >= EDGE):
            opts.append((max(0, phrases[j][0] - b), "pull"))          # pull the next start back to it
        if prv >= 0 and (j is None or b + EDGE <= phrases[j][0]):
            opts.append((a - (phrases[prv][0] + phrases[prv][1]), "extend"))   # extend the previous end
        if not opts:
            bad += 1
            continue
        _c, how = min(opts)
        if how == "pull":
            e = phrases[j][0] + phrases[j][1]
            phrases[j][0], phrases[j][1] = a, e - a
        else:
            phrases[prv][1] = b - phrases[prv][0]
        fixed += 1
    return fixed, bad


def _parts_from_vocals(vj: dict, tempo_map: TempoMap) -> tuple[dict, dict]:
    """Pure conversion (no file access): vocals.json dict -> ({vocals, harm2, harm3}, info)."""
    lead, meta, info = build_lead(vj, tempo_map)
    duet = any(hl.get("role") == "second_singer" for hl in vj.get("harmony_lines") or [])
    h1_keep = None
    if HARMONY_MODE == "streams" and not duet:      # duets keep their round-4 harmony path unchanged
        moved_list: list = []
        extra, moved = top_voice_in_promoted(vj, lead, meta, moved_list)
        info["pv_top_voice_moves"] = moved
        if moved and not any("%" in n[3] for n in lead["notes"]):
            # the top voice can widen PART VOCALS' range past the divider limit
            info["range_dividers"] += add_range_dividers(
                lead["notes"], [[i for i, n in enumerate(lead["notes"]) if a_ <= n[0] < a_ + d_]
                                for a_, d_ in lead["phrases"]])
        if moved_list:
            # PART VOCALS took the top voice of a stack; HARM1 keeps the voice it left (the first
            # voice of a build), so that voice is not added again as a harmony candidate
            h1_keep = {"kind": "vocals", "phrases": None, "notes": [list(n) for n in lead["notes"]],
                       "overdrive": [], "percussion": []}
            for i, old in moved_list:
                h1_keep["notes"][i][2] = old
            extra = []
        h2, h3, hi = build_stream_harmonies(vj, lead, meta, info["octave_shifts"], tempo_map, extra)
        info.update(hi)
    else:
        h2, h3 = build_harmonies(vj, lead, meta, info["octave_shifts"])
    if (vj.get("summary") or {}).get("playtest"):
        return playtest_layout(vj, lead, meta, tempo_map, info, h2, h3)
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
    info["phrase_boundaries_moved"], info["harmony_notes_trimmed"] = fit_boundaries(
        lead["phrases"], lead["notes"], [n for h in (h2, h3) if h is not None for n in h["notes"]])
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
    if h2 is not None and h3 is not None:
        builds = [(tempo_map.sec_to_tick(r_[0]), tempo_map.sec_to_tick(r_[1]))
                  for r_ in (vj.get("backing") or {}).get("response_spans") or [] if r_[3:4] == [True]]
        # a stacked build keeps its order of entry (streams.assign)
        info["harmony_phrases_swapped"] = order_harmonies(
            h2["notes"], h3["notes"], [(a, b) for a, b in spans if not any(x < b and a < y for x, y in builds)])
    if h3 is not None:                       # after the slot merge / removals: `$` from what is left
        info["harm3_hidden"] = hide_harm3(h2["notes"] if h2 is not None else [], h3["notes"])
    if h2 is not None and not h2["notes"]:
        h2 = None
    if h3 is not None and not h3["notes"]:
        h3 = None
    singers = {ph.get("singer") for ph in vj["lead"]["phrases"]} - {None}
    if h1_keep is not None and not ({"A", "B"} <= singers):
        h1_keep["phrases"] = [list(x) for x in lead["phrases"]]       # = PART VOCALS phrases (covers HARM2/3)
        return {"vocals": lead, "harm1": h1_keep, "harm2": h2, "harm3": h3}, info
    if {"A", "B"} <= singers:
        h1, h2, h3, di = duet_layout(vj, lead, meta, tempo_map)
        info.update(di)
        return {"vocals": lead, "harm1": h1, "harm2": h2, "harm3": h3}, info
    return {"vocals": lead, "harm2": h2, "harm3": h3}, info


def playtest_layout(vj, lead, meta, tm, info, h2, h3):
    """Distribute the already playable Solo words, then fit answers, doubles and held vowels.

    Preserve character ownership across phrases. Never let a guessed parallel line
    displace a supplied word, or split a reply across two players.
    """
    slots = [[], [], []]
    shared = {}
    phrases = vj["lead"]["phrases"]
    for n, event in zip(lead["notes"], meta, strict=True):
        pi, wi = event["word"]
        w = phrases[pi]["words"][wi]
        slots[w.get("lane", 0)].append(n.copy())
        if "share_with" in w:
            double = n.copy()
            sy = min(w["syllables"], key=lambda s: abs(s["t0"] - event["t0"]))
            if n[2] is not None and "other_pitch" in sy:
                double[2] = int(round(sy["other_pitch"]))
                while double[2] > VMAX:
                    double[2] -= 12
                while double[2] < VMIN:
                    double[2] += 12
            shared.setdefault((pi, wi, w["share_with"]), []).append(double)

    def insert(group, choices):
        for i in choices:
            if group and all(_free(slots[i], n) for n in group):
                slots[i].extend(group)
                return True
        return False

    for line in vj.get("harmony_lines") or []:
        owner = 0 if line.get("singer") == "A" else 1
        for ph in line["phrases"]:
            group = _line_notes({"harmony_lines": [{"phrases": [ph]}], "summary": vj["summary"]}, tm)
            insert(group, [owner, 2])

    replies = {}
    for w in vj["backing"].get("words", []):
        if not w.get("syllables") or not all("pitch" in s for s in w["syllables"]):
            continue
        # A supplied part is a single answer. Adjacent recognized words form a turn.
        key = w.get("part")
        if key is None:
            key = "asr"
            if key in replies and w["t0"] > replies[key][-1]["t1"] + .45:
                replies["clip" + str(len(replies))] = replies.pop(key)
        replies.setdefault(key, []).append(dict(w, talky=all(s["pitch"] is None for s in w["syllables"])))
    info["answers_placed"] = 0
    placed = []
    supplied = []
    for ws in replies.values():
        group, _, _ = build_lead({"lead": {"phrases": [{"words": ws}]}, "summary": vj["summary"]}, tm)
        choices = [1, 2, 0]
        if "handoffs" in vj["summary"] and isinstance(ws[0].get("part"), int):
            # A reply after HARM2's line should give another player a turn.
            caller = max((w for ph in phrases for w in ph["words"]
                          if 0 <= ws[0]["t0"] - w["t1"] < 1.5),
                         key=lambda w: w["t1"], default=None)
            if caller is not None and "share_with" not in caller:
                lane = caller.get("lane", 0)
                choices = [i for i in (1, 0, 2) if i != lane] + [lane]
        if insert(group["notes"], choices):
            info["answers_placed"] += 1
            placed.append(group["notes"])
            if ws[0].get("part") is not None:
                supplied.append(group["notes"])
    for (_, _, lane), notes in shared.items():
        insert(notes, [lane])

    # Keep a real held chord. Do not scatter detached lyric fragments across
    # players when only a few syllables happen to line up with the backing.
    for lane, stream in enumerate((h2, h3), 1):
        if not stream:
            continue
        for n in stream["notes"]:
            dur = tm.tick_to_sec(n[0] + n[1]) - tm.tick_to_sec(n[0])
            if n[3].rstrip("$").lower() == "ah" and dur < .45:
                continue
            if any(abs(m[0] - n[0]) < GAP and m[2] == n[2] for j, slot in enumerate(slots)
                   if j != lane for m in slot):
                continue
            if n[3].rstrip("$") not in ("+", "ah", "Ah") and not any(
                    m[0] == n[0] and _wkey(m[3]) == _wkey(n[3]) for m in lead["notes"]):
                continue
            insert([n.copy()], [lane])

    for slot in slots:
        slot.sort(key=lambda n: n[0])
    harmony = [n for slot in slots for n in slot]
    spans = lead["phrases"]
    info["phrases_extended"] = extend_phrases(spans, harmony)
    if "handoffs" in vj["summary"] and len([s for s in slots if s]) >= 2:
        # An intro or a distant answer can be outside the usual one-bar reach.
        # Cover the whole audible group before fitting individual notes. Do not
        # add a Solo note, cross a neighbour or span long instrumental breaks.
        from rb3f.vocals.rbn_rules import PHRASE_MAX_BEATS

        for group in supplied:
            a, b = group[0][0], group[-1][0] + group[-1][1]
            trial = [p.copy() for p in spans]
            changed = extend_phrases(trial, [[a, b-a]], max_grow=8*tm.tpq)
            if changed and all(p == q or (p[1] <= PHRASE_MAX_BEATS * tm.tpq and
                                         tm.duration_sec(p[0], p[1]) <= 10.) for p, q in zip(trial, spans)):
                spans[:] = trial
                info["phrases_extended"] += changed
    info["phrase_boundaries_moved"], info["harmony_notes_trimmed"] = fit_boundaries(spans, lead["notes"], harmony)
    for slot in slots:
        slot[:] = [n for n in slot if _enclosed(spans, n)]
        fix_continuations(slot, spans)
    used = [slot for slot in slots if slot]
    if "handoffs" in vj["summary"]:
        kept = {id(n) for slot in used for n in slot}
        info["answers_placed"] = sum(all(id(n) in kept for n in group) for group in placed) if len(used) > 1 else 0
    if len(used) < 2:
        return {"vocals": lead, "harm2": None, "harm3": None}, info
    used.extend([[]] * (3 - len(used)))
    info["harm3_hidden"] = hide_harm3(used[1], used[2])
    parts = {"vocals": lead}
    for i, part in enumerate(used, 1):
        parts[f"harm{i}"] = ({"kind": "vocals", "phrases": [], "notes": part,
                              "overdrive": [], "percussion": []} if part else None)
    return parts, info


def duet_layout(vj: dict, lead: dict, meta: list[dict], tm: TempoMap) -> tuple[dict, dict | None, None, dict]:
    """Duets (two singers, from stems, one stem, or a singer-tagged lyrics.txt):
    * PART VOCALS = the single-player composite (always someone to sing) - as built;
    * HARM1 = singer A's own line only (rests while B sings alone), HARM2 = singer B's own line;
      each includes the simultaneous lines (`harmony_lines` sung with the other singer's turn);
    * HARM1 phrase markers = PART VOCALS phrase markers, so they cover every HARM2 note (the
      compiler rule) and vocal overdrive is the same on PART VOCALS and HARM1; a HARM1 phrase may
      hold no HARM1 note while B sings alone (Harmonix does this too: 72 such phrases in the
      corpus). HARM2 takes HARM1's markers from the writer. No HARM3."""
    pv_singer = [vj["lead"]["phrases"][m["phrase"]].get("singer") or "A" for m in meta]
    parts = {"A": [], "B": []}
    for n, sg in zip(lead["notes"], pv_singer):
        parts["B" if sg == "B" else "A"].append(list(n))
    n_lines = {"A": 0, "B": 0}
    for hl in vj.get("harmony_lines") or []:
        if not hl.get("phrases"):
            continue
        sg = hl.get("singer") or ("B" if hl.get("role") == "co_singer" else "A")
        sg = "B" if sg == "B" else "A"
        pl, _m, _i = build_lead({"lead": {"phrases": hl["phrases"]}, "summary": vj.get("summary") or {}}, tm)
        parts[sg].extend(list(n) for n in pl["notes"])
        n_lines[sg] += len(pl["notes"])
    spans = [(s, s + d) for s, d in lead["phrases"]]
    out = {}
    dropped = 0
    for sg, ns in parts.items():
        ns.sort(key=lambda n: n[0])
        keep = []
        for n in ns:
            if not any(a <= n[0] and n[0] + n[1] <= b for a, b in spans):
                dropped += 1                          # outside every HARM1 phrase: not allowed
                continue
            if keep and n[0] < keep[-1][0] + keep[-1][1] + GAP:
                if n[0] - keep[-1][0] < MIN_NOTE + GAP:
                    dropped += 1
                    continue
                keep[-1][1] = max(MIN_NOTE, n[0] - GAP - keep[-1][0])
            keep.append(n)
        fix_continuations(keep, list(lead["phrases"]))
        # each singer's own line starts its phrases capitalised
        for s0, e0 in spans:
            first = next((n for n in keep if s0 <= n[0] < e0 and n[3] != "+"), None)
            if first is not None:
                first[3] = capitalize_first(first[3])
        out[sg] = keep
    mk = lambda ns, ph: {"kind": "vocals", "phrases": ph, "notes": ns, "overdrive": [], "percussion": []}
    h1 = mk(out["A"], [list(x) for x in lead["phrases"]])
    h2 = mk(out["B"], []) if out["B"] else None
    return h1, h2, None, {"duet_layout": True, "harm1_notes": len(out["A"]), "harm2_notes": len(out["B"]),
                          "line_notes_A": n_lines["A"], "line_notes_B": n_lines["B"], "duet_notes_dropped": dropped}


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
    for k in ("vocals", "harm1", "harm2", "harm3"):
        if parts.get(k) is None:
            ch.parts.pop(k, None)
        else:
            ch.parts[k] = part_from_json(parts[k])
    if old_od:                                     # chart/overdrive.py owns vocal OD: keep what still fits
        ph = {(s.tick, s.dur) for s in ch.parts["vocals"].phrases}
        ch.parts["vocals"].overdrive = [o for o in old_od if (o.tick, o.dur) in ph]
    if "harm1" in ch.parts:                         # duet layout: HARM1 overdrive = PART VOCALS overdrive
        ch.parts["harm1"].overdrive = list(ch.parts["vocals"].overdrive)
    if old_od and len(ch.parts["vocals"].overdrive) < max(1, len(old_od) // 2):
        # the phrases moved: re-place vocal OD with chart/overdrive.py's own rule (else od_missing blocks the build)
        from rb3f.chart.overdrive import place_vocal_overdrive

        r = place_vocal_overdrive(ch, tm)
        print(f"[vocals] vocal overdrive re-placed: {r.get('phrases')} of {r.get('of')} phrases")
    ch.save(cp)
    print(f"[vocals] chart.json updated: {len(parts['vocals']['notes'])} lead notes, "
          f"harm2 {len(parts['harm2']['notes']) if parts['harm2'] else 0}, "
          f"harm3 {len(parts['harm3']['notes']) if parts['harm3'] else 0}")
