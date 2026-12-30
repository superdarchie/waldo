"""Validator rules for the instrument parts that need audio or the whole-song view
(called from rb3f.validate; kept here so the shared validator file only gets small hooks).

* `five_after_music_end` (error): a five-lane or drum gem starts after the music has ended
  (analysis/beatgrid.json `music_end`, + MUSIC_END_TOL_S), except within MUSIC_END_GRACE_S of it
  on an attack of the part's own stem (`five_near_music_end`, warning: check music_end).
  test_starman's old chart has two guitar gems 0.08 / 0.36 s after music_end: no stem has an
  attack after music_end - 1.6 s there (the final chord; the human chart ends on it) and the
  guitar stem is a decaying ring-out, so those gems are detector notes and stay errors.
* `five_silent_stem` (warning): a stretch of five-lane gems where the part's routed stem is
  silent (attack level more than 45 dB below the stem's own p95 level, rb3f.audio.transcribe).
  Bars the generator recorded as deliberately orchestrated (chart/chart_report.json
  parts.<part>.expert.sources, `orchestrated: true`) are exempt - but only while the part's
  Expert is still the generator's (`rb3f.provenance` record and gem signature match). After a
  hand edit of Expert the bookkeeping is stale: no exemption, and an info line says so.
* `fun_long_rest` (warning, guitar/bass/keys/drums Expert): a rest longer than LONG_REST_BARS
  bars after the part's first entry (bars where every instrument part rests do not count).
* `fun_low_presence` (warning): the part has gems in less than LOW_PRESENCE of the bars between
  the song's first and last instrument gem (all-rest bars excluded).
* `od_thin` (warning, five-lane): an overdrive phrase with fewer than OD_MIN_GEMS[diff] gems (none
  of them held a beat or more) on a lower difficulty while Expert has at least 3 in it.
* `sync_error()`: the fun-metric sync figure for five-lane parts. Analysis onsets of slow-attack
  sounds run late (flux peaks 17-28 ms behind the attacks the arrangers placed), so an onset
  counts for a gem when it lies from SYNC_EARLY_MS before to SYNC_LATE_MS after it, and gems
  on a silent stem are left out (they are reported by `five_silent_stem` instead).
"""
from __future__ import annotations

import bisect
import json
import statistics as st
from pathlib import Path

MUSIC_END_TOL_S = 0.05
# A gem up to MUSIC_END_GRACE_S after music_end that sits on an attack of its own stem (analysis
# onsets / drum hits within ATTACK_TOL_S) is a warning, not an error: music_end is the last frame
# above the lead-out level, and a soft final note can start just after it. Anything later, or with
# no attack under it (detector notes in a ring-out, notes charted after the fade), stays an error.
MUSIC_END_GRACE_S = 1.0
ATTACK_TOL_S = 0.06
SILENT_RUN_MIN = 2              # silent-stem gems in a row needed for a warning (single blips ignored)
LONG_REST_BARS = 12             # owner: "about eight bars"; Harmonix X: 92-96 % of guitar/bass/drums parts pass at 12 (87-93 % at 8)
LOW_PRESENCE = 0.6
OD_MIN_GEMS = {"H": 3, "M": 3, "E": 2}
SYNC_EARLY_MS = 40.0
SYNC_LATE_MS = 90.0
INSTR = ("guitar", "bass", "drums", "keys")
FIVE = ("guitar", "bass", "keys")


# ----------------------------------------------------------------------------- analysis
def load_audio_info(song_dir) -> dict:
    """Music end, five-lane stem files and the orchestrated tick ranges of a song folder."""
    sd = Path(song_dir)
    out: dict = {"stem_files": {}, "orchestrated": {}}
    try:
        bg = json.loads((sd / "analysis" / "beatgrid.json").read_text(encoding="utf-8"))
        out["music_end"] = bg.get("music_end")
    except Exception:
        pass
    for p in FIVE:
        try:
            nj = json.loads((sd / "analysis" / f"notes_{p}.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        f = nj.get("stem_file")
        if f and (sd / f).exists():
            out["stem_files"][p] = str(sd / f)
    try:
        rep = json.loads((sd / "chart" / "chart_report.json").read_text(encoding="utf-8"))
        for p, pr in (rep.get("parts") or {}).items():
            src = ((pr or {}).get("expert") or {}).get("sources") or []
            spans = [list(s["ticks"]) for s in src if s.get("orchestrated") and s.get("ticks")]
            if spans:
                out["orchestrated"][p] = spans
    except Exception:
        pass
    return out


def orchestration_current(chart, part: str) -> bool:
    """True while `chart_report.json`'s orchestration bookkeeping (sources / orchestrated bar
    ranges, written with the generator's Expert) still describes the part: its Expert is the
    one the generator recorded (provenance by "generator" with a matching gem signature).
    `tab apply` or a script on Expert makes it stale; reductions and marker edits do not."""
    from rb3f import provenance

    p = chart.parts.get(part)
    rec = provenance.get(chart, part, "X")
    return bool(p is not None and rec and rec.get("by") == "generator" and rec.get("sig") == provenance.gem_sig(p, "X"))


def _in_spans(tick, spans) -> bool:
    return any(a <= tick < b for a, b in spans or [])


# ----------------------------------------------------------------------------- audio rules
def check_audio(chart, tm, I, analysis: dict | None) -> dict:
    """five_after_music_end + five_silent_stem; returns metrics per part."""
    from rb3f.model import DrumPart, FivePart

    an = analysis or {}
    me = an.get("music_end")
    mets: dict = {}
    for name in INSTR:
        p = chart.parts.get(name)
        if not isinstance(p, (FivePart, DrumPart)):
            continue
        if me is not None:
            lim = float(me) + MUSIC_END_TOL_S
            att = sorted((an.get("attacks") or {}).get(name) or [])
            for d in ("X", "H", "M", "E"):
                for g in sorted(p.diffs.get(d, []), key=lambda g: g.tick):
                    s = tm.tick_to_sec(g.tick)
                    if s <= lim:
                        continue
                    k = bisect.bisect_left(att, s - ATTACK_TOL_S)
                    backed = k < len(att) and att[k] <= s + ATTACK_TOL_S
                    if backed and s <= float(me) + MUSIC_END_GRACE_S:
                        I.warn("five_near_music_end", f"gem at {s:.2f} s is {s - float(me):.2f} s after the beat grid's "
                               f"music_end ({float(me):.2f} s) but on a {name} stem attack: a real final note? "
                               "(music_end may be early)", name, d, g.tick)
                    else:
                        I.err("five_after_music_end", f"gem at {s:.2f} s, after the music ends ({float(me):.2f} s)"
                              + ("" if backed else f"; no {name} stem attack within {ATTACK_TOL_S * 1000:.0f} ms"),
                              name, d, g.tick)
    lv = an.get("stem_levels") or {}
    for name in FIVE:
        p = chart.parts.get(name)
        if not isinstance(p, FivePart) or name not in lv:
            continue
        t, db, thr = lv[name]
        from rb3f.audio.transcribe import level_at

        orch = (an.get("orchestrated") or {}).get(name, [])
        rec = {}
        if orch and not orchestration_current(chart, name):
            I.info("orchestration_stale", f"{name} Expert was edited after the generator recorded its orchestrated bars; "
                   "those bars are not exempt from five_silent_stem (mark orchestrated bars in the arranger notes)",
                   name, "X")
            orch = []
            rec["orchestration_stale"] = True
        for d in ("X", "H", "M", "E"):
            gems = sorted(p.diffs.get(d, []), key=lambda g: g.tick)
            if not gems:
                continue
            levels = level_at(t, db, [tm.tick_to_sec(g.tick) for g in gems])
            silent = [bool(l < thr) and not _in_spans(g.tick, orch) for g, l in zip(gems, levels)]
            rec[d] = int(sum(silent))            # plain int: qa/report.json is JSON
            k = 0
            while k < len(gems):
                if not silent[k]:
                    k += 1
                    continue
                j = k
                while j + 1 < len(gems) and silent[j + 1]:
                    j += 1
                if j - k + 1 >= SILENT_RUN_MIN:
                    I.warn("five_silent_stem", f"{j - k + 1} gems up to {I.pos(gems[j].tick)} where the {name} stem is "
                           f"silent (not marked as orchestrated)", name, d, gems[k].tick)
                k = j + 1
        stale = rec.pop("orchestration_stale", False)
        mets[name] = {"silent_stem_gems": rec, **({"orchestration_stale": True} if stale else {})}
    return mets


def stem_levels(stem_files: dict) -> dict:
    """part -> (times, dB, silence threshold) for the validator (cached by transcribe)."""
    from rb3f.audio.transcribe import level_reference, silence_threshold, stem_level

    out = {}
    for p, f in (stem_files or {}).items():
        try:
            t, db = stem_level(f)
        except Exception:
            continue
        out[p] = (t, db, silence_threshold(level_reference(db)))
    return out


def silent_mask(gems, tm, lv) -> list[bool] | None:
    if lv is None:
        return None
    from rb3f.audio.transcribe import level_at

    t, db, thr = lv
    return [bool(l < thr) for l in level_at(t, db, [tm.tick_to_sec(g.tick) for g in gems])]


# ----------------------------------------------------------------------------- presence
def _bars_with(gems, tm) -> set:
    return {tm.bar_of(g.tick) for g in gems}


def presence(chart, tm) -> dict:
    """Per instrument part (Expert): presence share and longest rest in bars (see module doc)."""
    xs = {}
    for name in INSTR:
        p = chart.parts.get(name)
        if p is not None and getattr(p, "diffs", None) and p.diffs.get("X"):
            xs[name] = _bars_with(p.diffs["X"], tm)
    if not xs:
        return {}
    allb = set().union(*xs.values())
    first, last = min(allb), max(allb)
    played = sorted(allb)            # bars where some instrument part plays (others: all rest)
    out = {}
    for name, bars in xs.items():
        cnt = [b for b in played if first <= b <= last]
        share = len([b for b in cnt if b in bars]) / max(1, len(cnt))
        entry = min(bars)
        best, cur, start, best_at = 0, 0, None, None
        for b in played:
            if b < entry:
                continue
            if b in bars:
                cur = 0
                continue
            if cur == 0:
                start = b
            cur += 1
            if cur > best:
                best, best_at = cur, start
        out[name] = {"presence": round(share, 3), "longest_rest_bars": best, "longest_rest_at_bar": best_at}
    return out


def check_presence(chart, tm, I) -> dict:
    pr = presence(chart, tm)
    for name, r in pr.items():
        if r["longest_rest_bars"] > LONG_REST_BARS:
            b = r["longest_rest_at_bar"]
            I.warn("fun_long_rest", f"{r['longest_rest_bars']} bars of rest from bar {b} while other parts play "
                   f"(guide: <= {LONG_REST_BARS})", name, "X", tm.bar_start_tick(b))
        if r["presence"] < LOW_PRESENCE:
            I.warn("fun_low_presence", f"gems in {r['presence'] * 100:.0f}% of the song's bars (guide: >= "
                   f"{LOW_PRESENCE * 100:.0f}%)", name, "X")
    return pr


# ----------------------------------------------------------------------------- overdrive
def check_od_thin(name, p, tm, I) -> None:
    """Overdrive phrases nearly empty on a lower difficulty: fewer than OD_MIN_GEMS[d] gems and
    none of them held (Harmonix: Easy phrases hold 2+ gems in 95 % of cases, Medium/Hard 3+ in
    90 % / 98 %)."""
    X = sorted(g.tick for g in p.diffs.get("X", []))
    for s in sorted(p.overdrive, key=lambda s: s.tick):
        a, b = s.tick, s.tick + max(1, s.dur)
        nx = bisect.bisect_left(X, b) - bisect.bisect_left(X, a)
        if nx < 3:
            continue
        for d in ("H", "M", "E"):
            gs = [g for g in p.diffs.get(d, []) if a <= g.tick < b]
            if 0 < len(gs) < OD_MIN_GEMS[d] and not any(g.dur >= tm.beat_len_at(g.tick) for g in gs):
                I.warn("od_thin", f"overdrive phrase has only {len(gs)} gem(s) on {d} ({nx} on Expert)", name, d, a)


# ----------------------------------------------------------------------------- sync
def sync_error(gems, tm, onset_secs, silent=None) -> dict | None:
    """Sync of gems vs stem onsets with the late-onset allowance (module doc)."""
    if not gems or not onset_secs:
        return None
    on = sorted(onset_secs)
    errs, signed, miss, used = [], [], 0, 0
    for k, g in enumerate(gems):
        if silent is not None and silent[k]:
            continue
        s = tm.tick_to_sec(g.tick)
        i = bisect.bisect_left(on, s)
        cand = [on[j] - s for j in (i - 1, i) if 0 <= j < len(on)]
        d = min(cand, key=abs)
        errs.append(abs(d) * 1000.0)
        lo, hi = s - SYNC_EARLY_MS / 1000.0, s + SYNC_LATE_MS / 1000.0
        a = bisect.bisect_left(on, lo)
        hit = a < len(on) and on[a] <= hi
        if hit:
            near = [x for x in on[a:bisect.bisect_right(on, hi)]]
            signed.append(1000.0 * min((x - s for x in near), key=abs))
        else:
            miss += 1
        used += 1
    if not used:
        return None
    return {"median_ms": round(st.median(errs), 1), "median_signed_ms": round(st.median(signed), 1) if signed else None,
            "no_onset_share": round(miss / used, 3), "gems": used,
            "silent_skipped": (len(gems) - used), "window_ms": [-SYNC_EARLY_MS, SYNC_LATE_MS]}
