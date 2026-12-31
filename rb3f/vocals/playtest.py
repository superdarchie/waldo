"""Opt-in D analysis. Keep lyric evidence and measured voice activity separate."""
from __future__ import annotations

import numpy as np

from rb3f.vocals import lyrics
from rb3f.vocals.common import HOP
from rb3f.vocals.coverage import confident_mask, runs


def apply_cues(words, lines, cues):
    """Use private, exact context anchors. No fuzzy matches or song-wide substitutions."""
    def tokens(text):
        return [lyrics.strip_for_compare(t).replace("'", "") for t in lyrics.split_words(text)]

    text = [lyrics.strip_for_compare(w["text"]).replace("'", "") for w in words]
    matched = 0
    for cue in cues:
        anchor = tokens(cue["match"])
        if len(anchor) < 2 or not all(anchor):
            raise ValueError("Each playtest cue needs at least two context words.")
        for i in range(len(text) - len(anchor) + 1):
            j = i + len(anchor)
            if text[i:j] != anchor:
                continue
            matched += 1
            words[i]["cue"] = True
            if cue.get("previous") and i and [text[i-1]] == tokens(cue["previous"]):
                new = lyrics.split_words(cue["replace"])
                if len(new) != 1:
                    raise ValueError("A cue can replace one preceding word.")
                words[i-1].update(text=new[0], corrected=True)
                words[i-1].pop("agree", None)
            for w in words[i:j]:
                w["anchored"] = True
            li = words[j-1].get("line")
            if cue.get("share"):
                for w in words[i:j]:
                    w["shared"] = True
                if li is not None:
                    for w in words[j:]:
                        if w.get("line") != li:
                            break
                        w["shared"] = True
            if not cue.get("reply"):
                continue
            reply = tokens(cue["reply"])
            if not reply:
                continue
            if text[j:j+len(reply)] == reply:
                for w in words[j:j+len(reply)]:
                    w["answer"] = True
                continue
            # Only insert an alignment request at a line end, never mid-sentence.
            if li is None or (j < len(words) and words[j].get("line") == li):
                continue
            if any(tokens(" ".join(part)) == reply for ln in lines[li:li+2] for part in ln.get("backing", [])):
                continue
            lines[li].setdefault("backing", []).append(lyrics.split_words(cue["reply"]))
            lines[li].setdefault("backing_after", []).append(True)
    return matched


def rescue_answers(aligned, phrases, backing, trk_b):
    """Find supplied words lost from the lead where a separate voice actually sang."""
    if trk_b is None:
        return []
    remaining = {id(w) for ph in phrases for w in ph["words"]}
    occupied = [(w["t0"], w["t1"]) for w in backing]
    found = []
    for original, w in aligned:
        if id(original) in remaining:
            continue
        a, b = w["t0"], w["t1"]
        if b - a < .055 or any(a < y and x < b for x, y in occupied):
            continue
        pitch, loud = _measure(trk_b, w)
        if loud and (pitch is not None or w.get("answer")):
            found.append(dict(w, part=-1 - w["line"]))
            occupied.append((a, b))
    return found


def _frames(a, b):
    return slice(max(0, round(a / HOP)), max(0, round(b / HOP)))


def _active(track):
    n = min(len(track["f0"]), len(track["db"]))
    return (track["f0"][:n] > 0) & (track["db"][:n] >= max(-68, track["ref_db"] - 30))


def pickups(words, trk, responses, other=None):
    """After vowel extension, before pitch estimation. Never shift an entire line."""
    active = _active(trk)
    dominant = np.zeros_like(active)
    if other is not None:
        back = _active(other)
        n = min(len(back), len(active))
        dominant[:n] = back[:n] & (other["db"][:n] > trk["db"][:n] + 10)
    starts = [a + .05 for a, b, count, build in responses if not build]
    for i, w in enumerate(words):
        if w.get("spoken_hint") or w.get("placeholder"):
            continue
        a, b = w["ctc_t0"], w["ctc_t1"]
        # A consonant can precede the pitch attack. Require both a rest and a sustained
        # entry, and leave a small consonant lead-in. Never cross the previous word.
        prev = words[i - 1]["t1"] + .025 if i else 0.
        start = round(a / HOP)
        left = max(0, start - 20)
        right = min(start + 24, round(w["t1"] / HOP))
        for u, v in runs(active[left:right]):
            k = left + u
            if v - u < 6 or k == left or active[max(0, k-4):k].any():
                continue
            if abs(k - start) > 15 or k * HOP < prev or k * HOP > w["t1"] - .06:
                continue
            if k > start and active[start:k].any():
                continue
            w["t0"] = max(prev, k * HOP - .02)
            break
        # Do not let bleed from the answer prolong the previous vowel. Only trim
        # the inferred tail for a stem handoff, never a whole promoted word.
        lo = max(w["t0"] + .07, b - .06)
        end = w["t1"]
        for at in starts:
            if lo <= at < end:
                end = at
        k = round(lo / HOP)
        span = slice(k, round(end / HOP))
        for mask, need in ((~active, 6), (dominant, 9)):
            for u, v in runs(mask[span]):
                if v - u >= need:
                    end = min(end, max(b, (k + u) * HOP))
                    break
        w["t1"] = end


def unreliable_insert(w, trk):
    """Reject only a recognizer-only estimated insertion with no acoustic support."""
    if (w.get("route") != "asr" or w.get("agree") is not False or not w.get("t_est")
            or w.get("ctc_score", 0) >= .35 or w.get("spoken_hint")):
        return False
    section = _frames(w["t0"], w["t1"])
    db = trk["db"][section]
    return bool(len(db) and np.max(db) < trk["ref_db"] - 20
                and np.mean(trk["f0"][section] > 0) < .2)


def recover(words, candidates, trk, blocked):
    """Fill a genuine gap with a confident local transcript. Never replace supplied words."""
    occupied = [(w["t0"], w["t1"]) for w in words if w.get("t0") is not None]
    occupied.extend((s[0], s[1]) for s in blocked)
    active = _active(trk)
    extra = []
    for w in candidates:
        a, b = w["t0"], w["t1"]
        if (w.get("conf") or 0) < .85 or w.get("agree") is False or not .09 <= b - a <= 1.4:
            continue
        if any(a < y + .035 and x < b + .035 for x, y in occupied):
            continue
        frames = active[_frames(a, b)]
        if len(frames) and frames.mean() >= .6:
            extra.append(w)
            occupied.append((a, b))
    return extra


def _measure(trk, syl):
    sl = _frames(syl["t0"], syl["t1"])
    db = trk["db"][sl]
    midi = trk["midi"][sl]
    n = min(len(db), len(midi))
    if not n:
        return None, False
    loud = db[:n] >= max(-65, trk["ref_db"] - 25)
    pitched = midi[:n][loud & np.isfinite(midi[:n])]
    if len(pitched) >= max(3, n * .35):
        return round(float(np.median(pitched)), 2), True
    return None, bool(np.mean(db >= trk["ref_db"] - 17) >= .4)


def reply_in_rest(aligner, part, response, trk_b, fallback, start, stop, fps):
    """Retry a weak backing alignment on the lead stem, strictly inside a rest."""
    if response and all(s and _measure(trk_b, s)[1] for s in response):
        return response, False
    if not fallback or stop - start < .065 * len(part):
        return response, False
    logp, silence, trk = fallback
    found = aligner.align_words(logp, part, int(np.ceil(start * fps)), int(stop * fps), silence)
    if (found and len(found) == len(part)
            and all(s and start <= s["t0"] < s["t1"] <= stop and _measure(trk, s)[1] for s in found)
            and np.mean([s["score"] for s in found]) >= .45):
        return found, True
    return response, False


def annotate(vj, lines, trk_b, *, intro=False, inferred=False, lead_track=None):
    """Attach lane ownership to each word, including changes within a single phrase."""
    lead = [w for ph in vj["lead"]["phrases"] for w in ph["words"]]
    first = min((w["t0"] for w in lead if not w.get("placeholder")), default=0)
    cast = {}
    for ln in lines:
        for name in ln.get("section_singers", []):
            if name not in lyrics.BOTH_TOKENS:
                cast.setdefault(name, len(cast) % 3)
    counts = {"roles": len(cast), "replies": 0, "shared_words": 0, "intro": 0}
    for ph in vj["lead"]["phrases"]:
        for w in ph["words"]:
            li = w.get("line")
            ln = lines[li] if li is not None and 0 <= li < len(lines) else {}
            names = ln.get("section_singers", [])
            roles = list(dict.fromkeys(cast[n] for n in names if n in cast))
            tag = ln.get("singer")
            singer = w.get("singer") or ph.get("singer")
            lane = int((tag or singer) == "B")
            if not tag and roles and (len(roles) == 1 or not inferred):
                lane = roles[0]
            if w.get("answer") and not tag and not roles:
                lane = 1
            w["lane"] = lane
            if intro and w.get("placeholder") and w["t1"] <= first:
                w["text"] = "ooh"
                for sy in w["syllables"]:
                    sy["text"] = "ooh"
                counts["intro"] += 1
            shared = bool(set(names) & lyrics.BOTH_TOKENS) or len(roles) > 1
            if not w.get("shared") and tag != "AB" and (tag or not shared):
                continue
            # A multi-name header can mean alternating lines. Require a measured
            # second voice unless the lyric line is explicitly marked for both.
            other = next((i for i in roles if i != lane), int(lane == 0))
            if trk_b is not None and not (singer == "B" and (vj.get("duet") or {})):
                for sy in w["syllables"]:
                    pitch, _ = _measure(trk_b, sy)
                    if pitch is not None:
                        sy["other_pitch"] = pitch
            if (w.get("shared") or tag == "AB" or any("other_pitch" in sy for sy in w["syllables"])
                    or (set(names) & lyrics.BOTH_TOKENS and not inferred and not roles)):
                w["share_with"] = other
                counts["shared_words"] += 1
    if intro and first and not counts["intro"] and trk_b is not None:
        # The separator can put the opening entirely on the choir stem. Restrict
        # this cue to an unoccupied, stable passage before the first real word.
        backing = vj["backing"].setdefault("words", [])
        for i, j in runs(confident_mask(trk_b)[:int(first / HOP)]):
            a, b = max(2.6, i * HOP), min(first - .06, j * HOP)
            if b - a < .35 or any(w["t0"] < b and a < w["t1"] for w in backing):
                continue
            sy = dict(t0=a, t1=b, text="ooh")
            backing.append(dict(t0=a, t1=b, syllables=[sy], part=f"intro{i}"))
            counts["intro"] += 1
    if trk_b is not None or lead_track is not None:
        for w in vj["backing"].get("words", []):
            reply_track = lead_track if w.get("lead_rest") or trk_b is None else trk_b
            for sy in w["syllables"]:
                pitch, loud = _measure(reply_track, sy)
                if loud and (pitch is not None or w.get("part") is not None):
                    sy["pitch"] = pitch   # explicit None is a supplied spoken reply
            if w["syllables"] and all("pitch" in sy for sy in w["syllables"]):
                counts["replies"] += 1
    vj["summary"]["playtest"] = counts
    return counts
