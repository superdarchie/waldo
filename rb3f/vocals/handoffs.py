"""Second pass over a saved D analysis. Timing evidence comes from the isolated
stems and SwiftF0. The independent CREPE checks never enter the editor.
"""
from __future__ import annotations

from pathlib import Path
import unicodedata

import numpy as np

from rb3f.vocals import check, pitch
from rb3f.vocals.common import HOP, read_mono
from rb3f.vocals.coverage import runs


def tracks(root: Path):
    st = root / "stems"
    lead, back = st / "vocals_lead.wav", st / "vocals_backing.wav"
    if not lead.exists():
        lead = st / "vocals.wav"
    return (pitch.track(read_mono(lead), tracker="swift"),
            pitch.track(read_mono(back), tracker="swift") if back.exists() else None)


def _frame(t):
    return max(0, round(t / HOP))


def _tone(track, a, b):
    """Stable, audible pitch. Insufficient evidence must leave the target alone."""
    x = track["midi"][a:b]
    db = track["db"][a:b]
    keep = x[np.isfinite(x) & (db > track["ref_db"] - 22)]
    if len(keep) < max(5, .5 * (b-a)):
        return None
    value = float(np.median(keep))
    return value if np.mean(np.abs(keep - value) <= 1.1) >= .75 else None


def _attack(track, sy):
    """Find a nearby rise after a sustained level valley, even with F0 in the valley."""
    a, b = _frame(sy["t0"]), _frame(sy["t1"])
    db = track["db"]
    lo, hi = max(0, a-22), min(b, a+39, len(db))
    window = db[lo:hi]
    if not len(window):
        return None
    loud = float(np.percentile(window, 85))
    if loud < max(-58., track["ref_db"] - 18):
        return None
    candidates = []
    for u, v in runs(window >= loud - 10):
        k = lo + u
        if v-u < 7 or u < 4 or k > b-8 or k-a > 28 or a-k > 16:
            continue
        if np.median(window[u-4:u]) > loud-14:
            continue
        if k > a and np.any(db[a:k] > loud - 10):
            continue
        if k-a > 16 and np.median(db[a:k]) > loud - 19:
            continue
        tone = _tone(track, k, min(k+12, lo+v))
        if tone is None or abs((tone - sy["pitch"] + 6) % 12 - 6) > 1.5:
            continue
        candidates.append(k)
    return min(candidates, key=lambda k: abs(k-a)) if candidates else None


def _separate(previous, onset, track):
    """Split a carried vowel only where two strong attacks enclose a deep valley."""
    sy = previous["syllables"][-1]
    if (previous.get("placeholder") or previous.get("talky") or "share_with" in previous or sy.get("pitch") is None
            or onset * HOP - sy["t0"] < .18):
        return False
    a = max(_frame(sy["t0"]), onset - 40)
    db = track["db"][a:onset]
    high = min(float(np.percentile(db, 90)), float(np.median(track["db"][onset:onset+7])))
    # The centre of a 40 ms energy frame can anticipate a sharp second attack
    # by two frames. Do not count this rise as part of the preceding vowel.
    strong = np.flatnonzero(db[:-2] >= high-12)
    if len(strong) < 5 or len(db)-strong[-1]-1 < 6 or high < track["ref_db"]-18:
        return False
    at = round((a + int(strong[-1]) + 1)*HOP, 3)
    if sy["t0"] + .08 <= at < previous["t1"] - .025 and _cut(sy, at):
        previous["t1"] = at
        return True
    return False


def _spill(db, top, ref):
    """A pitch can persist in low-level spill long after an abrupt stop.
    A slow fade, short breath, or soft dip into another note is insufficient.
    """
    for i, j in runs(db < min(top, ref)-17):
        if i < 10 or j-i < 16 or (j < len(db) and j-i < 45):
            continue
        # Use the louder half of the preceding 100 ms. The analysis window
        # smooths the final few frames before the crossing into the decay.
        high = np.percentile(db[max(0, i-13):i-4], 75)
        low = np.percentile(db[i:j], 70)
        if high >= top-6 and high-low >= 17 and high-np.median(db[i:i+6]) >= 15:
            return i+1
    return None


def _end(track, other, sy, responses):
    """Find a terminal run of silence, sustained spill or corroborated response bleed."""
    a, b = _frame(sy["t0"]), _frame(sy["t1"])
    db = track["db"][a:b]
    if len(db) < 17 or b > len(track["db"]):
        return None
    top = float(np.percentile(db[:min(len(db), 30)], 80))
    if top < track["ref_db"] - 22:
        return None
    spill = _spill(db, top, track["ref_db"])
    if spill is not None:
        return a + spill
    quiet = (db < top-25) & (db < track["ref_db"]-31) & ~np.isfinite(track["midi"][a:b])
    if other is not None and b <= len(other["db"]):
        back = other["db"][a:b]
        supported = (back > other["ref_db"]-20) & (back > db+10)
        # If both singers are still strongly audible, leave their overlap intact.
        quiet |= supported & (db < top-14) & (db < track["ref_db"]-14) & (
            responses[a:b] | np.isfinite(other["midi"][a:b]))
    audible = np.flatnonzero(~quiet)
    if not len(audible) or len(db) - audible[-1] - 1 < 9:
        return None
    return max(a + 8, a + int(audible[-1]) + 1)


def _cut(sy, at):
    """Clip continuation notes with the syllable. Never remove the lyric attack."""
    if sy.get("notes"):
        ns = [n for n in sy["notes"] if n["t0"] <= at - .055]
        if not ns:
            return False
        ns[-1]["t1"] = at
        sy["notes"] = ns
        sy["pitch"] = ns[0]["pitch"]
    sy["t1"] = at
    return True


def _octaves(phrases, track_for):
    """Only repair an isolated leap when the second tracker and both neighbours agree."""
    changed = 0
    for ph in phrases:
        if ph.get("spoken"):
            continue
        seq = [(w, sy) for w in ph["words"] for sy in w["syllables"]]
        corrections = []
        for (left, p), (w, s), (right, q) in zip(seq, seq[1:], seq[2:]):
            if (w.get("placeholder") or w.get("share_with") is not None
                    or not (left.get("lane") == w.get("lane") == right.get("lane"))
                    or any(y.get("pitch") is None or y.get("notes") for y in (p, s, q))
                    or max(s["t0"]-p["t1"], q["t0"]-s["t1"]) > .25):
                continue
            t, _ = track_for(w)
            tone = _tone(t, _frame(s["t0"]), _frame(s["t1"]))
            if tone is None or abs(abs(tone - s["pitch"])-12) > .65:
                continue
            if max(abs(tone - p["pitch"]), abs(tone - q["pitch"])) <= 3:
                corrections.append((s, 12 if tone > s["pitch"] else -12))
        for s, shift in corrections:
            s["pitch"] += shift
        changed += len(corrections)
    return changed


def _recover_words(answers, lead, back, phrases):
    """Retry a supplied but unpitched response on its original stem and clock.

    A missing key means no result. An explicit null is a deliberate talky.
    Require the whole word to be playable before accepting an additional pitch.
    """
    count = 0
    for w in answers:
        if not isinstance(w.get("part"), int):
            continue
        use_lead = w.get("lead_rest") or back is None
        if use_lead and any(x["t0"] < w["t1"] and w["t0"] < x["t1"]
                            for ph in phrases for x in ph["words"]):
            continue
        track = lead if use_lead else back
        pending = []
        for sy in w["syllables"]:
            if "pitch" in sy:
                continue
            a, b = _frame(sy["t0"]), _frame(sy["t1"])
            p = _tone(track, a, b)
            if (p is None or b-a < 8 or b > len(track["db"])
                    or np.median(track["db"][a:b]) < max(-55., track["ref_db"]-15)):
                break
            pending.append((sy, round(p, 2)))
        else:
            for sy, p in pending:
                sy["pitch"] = p
            count += int(bool(pending))
    return count


def _complete_words(answers):
    """Keep a whole supplied word if a tiny consonant fragment lacks a pitch.
    Merge spelling only. Never extend a note into an unvoiced fragment.
    """
    restored = 0
    for word in answers:
        syls = word.get("syllables", [])
        missing = [s for s in syls if "pitch" not in s]
        if (word.get("part") is None or len(missing) != 1 or len(syls) < 2
                or missing[0]["t1"] - missing[0]["t0"] > .11):
            continue
        i = syls.index(missing[0])
        j = i-1 if i else 1
        if syls[j].get("pitch") is None:
            continue
        a, b = sorted((i, j))
        if syls[b]["t0"] - syls[a]["t1"] > .05:
            continue
        syls[j]["text"] = syls[a]["text"].rstrip("-=") + syls[b]["text"]
        del syls[i]
        word.update(t0=syls[0]["t0"], t1=syls[-1]["t1"])
        restored += 1
    return restored


def _double(w, lead, back, occupied):
    """Require a separate vocal attack and a singable pitch for every syllable."""
    if (w.get("placeholder") or w.get("answer") or w.get("talky") or "share_with" in w or
            any(a < w["t1"] and w["t0"] < b for a, b in occupied)):
        return None
    pitches = []
    for sy in w["syllables"]:
        a, b = _frame(sy["t0"]), _frame(sy["t1"])
        if (not sy.get("pitch") or sy.get("notes") or a < 8 or b-a < 9
                or b > min(len(lead["db"]), len(back["db"]))):
            return None
        p = _tone(back, a, b)
        if p is None or not 1.6 <= abs(sy["pitch"]-p) <= 13.:
            return None
        level = np.median(back["db"][a:b])
        lead_level = np.median(lead["db"][a:b])
        if (lead_level < lead["ref_db"]-20 or level < lead_level-10 or level < lead["ref_db"]-22
                or np.mean(back["db"][a:b] >= level-10) < .75):
            return None
        pitches.append(round(p, 2))
    # A held choir pad is one sustained note, not a series of copied words.
    a = _frame(w["t0"])
    if np.median(back["db"][a-8:a-2]) > np.median(back["db"][a:a+8])-10:
        return None
    return pitches


def _parallel(phrases, lead, back, answers):
    occupied = [(w["t0"], w["t1"]) for w in answers]
    count = 0
    for ph in phrases:
        if ph.get("spoken"):
            continue
        blocks = []
        block = []
        for w in ph["words"]:
            pitches = _double(w, lead, back, occupied)
            if block:
                prev = block[-1][0]
                if (not pitches or prev.get("line") != w.get("line") or prev.get("lane") != w.get("lane")
                        or w["t0"] - prev["t1"] > .5):
                    block = []
            if pitches:
                if not block:
                    blocks.append(block)
                block.append((w, pitches))
        for group in blocks:
            if len(group) < 3:
                continue
            for w, pitches in group:
                w["share_with"] = 0 if w.get("lane") == 1 else 1
                for s, p in zip(w["syllables"], pitches, strict=True):
                    s["other_pitch"] = p
                count += 1
    return count


def _alternate(vj, lead, back, promoted):
    """Give a second player a whole turn when the backing alone carried the line.
    Require both the separator's long quiet-lead decision and fresh pitch evidence.
    Explicit singer labels, duets and simultaneous singers take priority.
    """
    if not promoted or back is None or vj.get("duet") or vj["summary"]["playtest"].get("roles"):
        return 0
    phrases = vj["lead"]["phrases"]
    if any(ph.get("singer") or any(w.get("singer") or w.get("lane") for w in ph["words"]) for ph in phrases):
        return 0
    groups = []
    for ph in phrases:
        ws = ph["words"]
        if (ph.get("spoken") or len(ws) < 2
                or not any(a <= ph["t0"] and ph["t1"] <= b for a, b in promoted)
                or any(w.get("talky") or w.get("placeholder") or "share_with" in w for w in ws)):
            continue
        for w in ws:
            s = max(w["syllables"], key=lambda s: s["t1"]-s["t0"])
            a, b = _frame(s["t0"]), _frame(s["t1"])
            if s.get("pitch") is None or b > min(len(lead["db"]), len(back["db"])) or b-a < 8:
                break
            p = _tone(back, a, b)
            if (p is None or abs((p - s["pitch"] + 6) % 12 - 6) > 1.5
                    or np.median(lead["db"][a:b]) > np.median(back["db"][a:b])-18):
                break
        else:
            groups.append(ws)
    if len(groups) == len(phrases):
        return 0
    for ws in groups:
        for w in ws:
            w["lane"] = 1
    return sum(map(len, groups))


def refine(vj, lead, back):
    """Operate on a private analysis copy only. Do not edit source words or song data."""
    phrases = vj["lead"]["phrases"]
    duet = bool(vj.get("duet"))
    promoted = vj["summary"].get("backing_promoted_spans", [])
    spans = vj["backing"].get("response_spans", [])
    response = np.zeros(max(len(t["db"]) for t in (lead, back) if t is not None), bool)
    for a, b, _, stack in spans:
        if not stack:
            response[_frame(a):_frame(b)] = True
    counts = dict(onsets=0, releases=0, turns=0)

    def track_for(w):
        mid = (w["t0"] + w["t1"])/2
        if back is not None and ((duet and w.get("singer") == "B") or any(a <= mid < b for a, b in promoted)):
            return back, lead
        return lead, back

    previous = None
    boundary = 0.
    caller = None
    inherited = None
    for ph in phrases:
        for w in ph["words"]:
            if w.get("answer"):
                if inherited is None and caller is not None:
                    lane = w.get("lane", 0)
                    inherited = lane if lane != caller else int(caller == 0)
                if inherited is not None and w.get("lane") != inherited:
                    w["lane"] = inherited
                    if w.get("share_with") == inherited:
                        del w["share_with"]
                    counts["turns"] += 1
            else:
                inherited = None
                caller = w.get("lane", 0)
            trk, other = track_for(w)
            first, last = w["syllables"][0], w["syllables"][-1]
            pitched = not (ph.get("spoken") or w.get("talky") or w.get("placeholder"))
            if pitched and first.get("pitch") is not None:
                k = _attack(trk, first)
                initial = (first.get("notes") or [first])[0]
                if (k is not None and abs(k*HOP - first["t0"]) >= .035
                        and k*HOP <= initial["t1"] - .075):
                    at = round(k*HOP, 3)
                    if (at >= 2.6 and previous and previous.get("lane") == w.get("lane")
                            and track_for(previous)[0] is trk and at < previous["t1"] + .35
                            and _separate(previous, k, trk)):
                        counts["releases"] += 1
                    if at >= max(2.6, boundary + .025) and (previous is None or at >= previous["t1"] + .025):
                        w["t0"] = first["t0"] = initial["t0"] = at
                        counts["onsets"] += 1
            if (pitched and last.get("pitch") is not None and "share_with" not in w
                    and not any(stack and a < last["t1"] and last["t0"] < b for a, b, _, stack in spans)):
                k = _end(trk, other, last, response)
                if k is not None and _cut(last, round(k*HOP, 3)):
                    w["t1"] = last["t1"]
                    counts["releases"] += 1
            previous = w
        previous = None
        ph["t0"], ph["t1"] = ph["words"][0]["t0"], ph["words"][-1]["t1"]
        boundary = ph["t1"]
    counts["octaves"] = _octaves(phrases, track_for)
    counts["turns"] += _alternate(vj, lead, back, promoted)
    answers = vj["backing"].get("words", [])
    counts["complete_words"] = _recover_words(answers, lead, back, phrases) + _complete_words(answers)
    counts["parallel"] = (_parallel(phrases, lead, back, answers)
                          if back is not None and not duet else 0)
    vj["summary"]["handoffs"] = counts
    return counts


def token(text):
    return "".join(c for c in unicodedata.normalize("NFC", text or "").casefold() if c.isalnum())


def _words(chart, key):
    """Normalize whole chart words in memory. Never include their text in QA."""
    from rb3f.vocals.phrasestats import chart_words

    if key not in chart.parts:
        return []
    notes = chart.parts[key].notes
    texts = {n.tick: token(n.lyric) for n in notes if "+" not in n.flags}
    return [(w["t0"], w["t1"], "".join(texts.get(t, "") for t in w["_ticks"]))
            for w in chart_words(notes, chart.tempo())]


def replies(chart, analysis):
    """Require each complete D answer on a single playable lane in order."""
    groups = {}
    for w in analysis.get("backing", {}).get("words", []):
        if isinstance(w.get("part"), int) and w.get("syllables"):
            groups.setdefault(w["part"], []).append(w)
    lanes = [_words(chart, k) for k in ("harm1", "harm2", "harm3")]

    def covers(lane, group):
        remaining = iter(lane)
        for w in sorted(group, key=lambda w: w["t0"]):
            target = "".join(token(s["text"]) for s in w["syllables"])
            if not target or not any(t == target and w["t0"]-.08 <= a <= min(w["t0"]+.16, w["t1"]+.05)
                                     for a, _, t in remaining):
                return False
        return True

    return {key for key, g in groups.items() if any(covers(lane, g) for lane in lanes)}, len(groups)


def cue_audit(chart, cues):
    """Score the user's exact feedback contexts against final playable words."""
    from rb3f.vocals.lyrics import split_words

    if not cues:
        return []
    solo = _words(chart, "vocals")
    parts = [_words(chart, k) for k in ("harm1", "harm2", "harm3")]
    if not parts[0] and any(parts):
        parts[0] = solo

    def locations(words, text):
        target = [token(t) for t in split_words(text)]
        values = [w[2] for w in words]
        for i in range(len(words) - len(target) + 1):
            if target and values[i:i+len(target)] == target:
                yield i, words[i][0], words[i+len(target)-1][1]

    result = []
    for cue in cues:
        action = next((key for key in ("reply", "share", "replace") if cue.get(key)), "match")
        hits = list(locations(solo, cue["match"]))
        callers = [(i, a, b) for i, lane in enumerate(parts) for _, a, b in locations(lane, cue["match"])]
        success = 0
        for idx, start, end in hits:
            owners = {i for i, a, b in callers if abs(a-start) <= .15 and abs(b-end) <= .2}
            if action == "reply":
                ok = owners and any(i not in owners and end-.15 <= a <= end+3.
                                    for i, lane in enumerate(parts) for _, a, _ in locations(lane, cue["reply"]))
            elif action == "share":
                ok = len(owners) >= 2
            elif action == "replace":
                ok = idx > 0 and solo[idx-1][2] == token(cue["replace"])
            else:
                ok = True
            success += int(bool(ok))
        result.append(dict(action=action, found=len(hits), passed=success))
    return result


def response_counts(chart, analysis):
    matches, total = replies(chart, analysis)
    return len(matches), total


def retention(before, after, reference):
    """Audit the final Solo tracks against one independent CREPE pass.

    Count only strong frames to avoid rewarding holds through low-level bleed.
    Preserve the unrestricted QA separately so disagreement remains visible.
    """
    strong = reference["voiced"].copy()
    if "db" in reference:
        strong &= reference["db"] >= max(-60., reference["ref_db"] - 14.)

    def covered(chart):
        tm = chart.tempo()
        hits = np.zeros_like(strong)
        for n in chart.parts["vocals"].notes:
            region = slice(_frame(tm.tick_to_sec(n.tick)), _frame(tm.tick_to_sec(n.tick+n.dur)))
            if n.pitch is None or set(n.flags or "") & set("#^"):
                hits[region] |= strong[region]
            else:
                delta = (reference["midi"][region] - n.pitch + 6) % 12 - 6
                hits[region] |= strong[region] & (np.abs(delta) <= check.OK_ST)
        return hits

    d, e = covered(before), covered(after)
    lost = d & ~e
    start, end = max(runs(lost), key=lambda pair: pair[1]-pair[0], default=(0, 0))

    def seconds(mask):
        return round(float(mask.sum()) * HOP, 2)

    return dict(strong_s=seconds(strong), d_s=seconds(d), e_s=seconds(e),
                lost_s=seconds(lost), gained_s=seconds(e & ~d),
                longest_loss_s=round((end-start)*HOP, 2), loss_at_s=round(start*HOP, 2) if end else None)
