"""Standalone listening sheet. Keep recordings, lyrics and note data out of this file."""
from html import escape
from itertools import groupby

HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Waldo · Vocal comparison</title>
<style>
*{box-sizing:border-box}
body{background:#f5f4ef;color:#192b32;font:16px/1.5 system-ui,sans-serif;margin:0 auto;padding:3vw;max-width:940px}
h1,h2,p{margin:0} h1{font-size:clamp(2rem,6vw,3.2rem);letter-spacing:-.05em;line-height:1.1;margin:.2em 0}
small{color:#126859;letter-spacing:.12em;font-weight:750}
section{background:white;border:1px solid #d4dedb;padding:2.5%;border-radius:16px;margin:1.4em 0;break-inside:avoid}
h2{line-height:1.2;letter-spacing:-.025em}p{color:#455760}
table{width:100%;table-layout:fixed;border-collapse:collapse;margin:1em 0;font-variant-numeric:tabular-nums}
th,td{padding:.55em .25em;border-bottom:1px solid #e6eae8;overflow-wrap:anywhere;text-align:center}
th:first-child{width:30%;text-align:left;font-weight:500}
thead th{background:#f0f3f2}thead th:nth-child(3){background:#dcf4ea}thead th:nth-child(4){background:#e6ecfe}
strong{display:block;font-size:1.4em}b{color:#126859}
.cues{display:flex;gap:1.4em;flex-wrap:wrap}.cues span{font-variant-numeric:tabular-nums}
@media(max-width:600px){body{font-size:14px;padding:4vw}table{font-size:12px}thead th span{display:none}.cues{gap:.55em}}
@media print{body{background:white;padding:0;font-size:11pt}}
</style>
<main><small>WALDO &nbsp; / &nbsp; VOCAL PLAYTEST</small>
<h1>Compare the vocals</h1>
<p>A uses your saved chart. B changes the notes and harmonies. C adds a vote from three pitch trackers.
Keep the same difficulty and mix. Sing each suggested ten-second passage in the versions available.</p>
"""


def listening_sheet(rows, *, revision=False, paired=False):
    out = [HEADER if not revision else HEADER.split("<h1>")[0] + """
<h1>D Playtest</h1>
<p>D uses B’s pitch tracker. Times highlight ten-second passages that differ from your saved chart.
Check Solo for early starts and long holds. In Harmonies listen for replies and singer changes.</p>"""]
    if paired:
        out = [HEADER.split("<h1>")[0] + """
<h1>D vs E · Vocal handoffs</h1>
<p>E starts with D’s transcript. Compare the highlighted times at the same calibration and difficulty.
Only changed E copies that pass the checks are offered for installation.</p>"""]
    for _, group in groupby(rows, key=lambda r: r["source"]):
        versions = list(group)
        first = versions[0]
        out.append(f'<section><h2>{escape(first["song"])}</h2><p>{escape(first["artist"])}</p>')
        out.append('<table><thead><tr><th scope="col">Version</th>')
        for row in versions:
            letter, name = row["version"].split(" ", 1)
            out.append(f'<th scope="col"><strong>{escape(letter)}</strong><span>{escape(name)}</span></th>')
        out.append('</tr></thead><tbody>')
        for label, value in (
            ("Title in game", lambda r: "Same as " + r["same_as"][0] if r["same_as"] else r["title"]),
            ("Build", lambda r: "Package" if r["package"] else r.get("status") or ("Skipped" if r["same_as"] else "Project")),
            ("Vocal parts", lambda r: str(r["parts"])),
            ("Missed singing", lambda r: f'{r["missed_s"]:.2f} s'),
            ("Pitch match", lambda r: "—" if r["recall"] is None else f'{r["recall"]:.1%}'),
            ("Three voices together", lambda r: f'{r["three_part_s"]:.2f} s'),
        ):
            out.append(f'<tr><th scope="row">{label}</th>')
            out.extend(f'<td>{escape(value(row))}</td>' for row in versions)
            out.append('</tr>')
        if paired:
            for label, value in (
                ("Solo syllables", lambda r: str(r["lead_syllables"])),
                ("Strong singing covered", lambda r: f'{r["strong_hit_s"]:.2f} s'),
                ("Solo targets without pitch evidence", lambda r: f'{r["unvoiced_s"]:.2f} s'),
                ("Silent Solo notes", lambda r: str(r["silent"])),
                ("Silent harmony pitches", lambda r: str(r["harm_silent"]) if r["harm_silent"] is not None else "—"),
                ("Octave mismatches", lambda r: str(r["octave"])),
                ("Complete replies", lambda r: f'{r["answers"]} / {r["answer_total"]}' if r["answer_total"] else "—"),
                ("Notes on H1 / H2 / H3", lambda r: " / ".join(str(r[k]) for k in ("harm1","harm2","harm3"))),
            ):
                out.append(f'<tr><th scope="row">{label}</th>')
                out.extend(f'<td>{escape(value(row))}</td>' for row in versions)
                out.append('</tr>')
            for i, cue in enumerate(first["cues"]):
                kind = {"reply": "different singer", "share": "shared words",
                        "replace": "correction", "match": "words present"}[cue["action"]]
                out.append(f'<tr><th scope="row">Cue {i+1} · {kind}</th>')
                for version in versions:
                    check = version["cues"][i]
                    display = f'{check["passed"]} / {check["found"]}' if check["found"] else "No match"
                    out.append(f'<td>{display}</td>')
                out.append('</tr>')
            if versions[-1]["chart_scores"]:
                out.append('<tr><th scope="row">Reference MIDI<br>Onset / pitch / lyric</th><td colspan="2">'
                           + escape(versions[-1]["chart_scores"]) + '</td></tr>')
        elif revision:
            def metric(label, value):
                out.append(f'<tr><th scope="row">{label}</th><td>{escape(value)}</td></tr>')

            metric("Notes on H1 / H2 / H3", " / ".join(str(first[k]) for k in ("harm1", "harm2", "harm3")))
            if first["cue_times"]:
                metric("Feedback passages", first["cue_times"])
            if first["phrases_s"] is not None:
                metric("Median phrase", f'{first["phrases_s"]:.2f} s · '
                       f'{first["reference_phrases_s"]:.2f} s across {first["reference_songs"]} Harmonix charts')
            if first["guitar_tail_s"] is not None:
                metric("Quiet guitar tap removed", f'{first["guitar_tail_s"]:.2f} s')
            if first["chart_scores"]:
                metric("Reference MIDI", first["chart_scores"] + " (onset F1 / pitch F1 / lyric match)")
        out.append('</tbody></table><div class="cues">')
        for label, key in (("Solo", "solo_at"), ("Harmonies", "harmonies_at")):
            out.append(f'<span><b>{label}</b> &nbsp;{escape(first[key]) or "No target changes"}</span>')
        if paired and versions[-1]["cue_times"]:
            out.append(f'<span><b>Feedback</b> &nbsp;{escape(versions[-1]["cue_times"])}</span>')
        if paired and versions[-1]["review"]:
            out.append(f'<span><b>Held for review</b> &nbsp;{escape(versions[-1]["review"])}</span>')
        out.append('</div></section>')
    if paired:
        out.append("""<p>A complete reply has all the aligned answer words together on one harmony lane.
The count only includes replies with supplied timings from D. A dash means there were none to check.
Strong singing covered measures time on target for the louder vocals, allowing octave changes.
The cue rows use the order in your private file. Each counts successful checks out of exact matches in Solo.
Review means E lost a reply or cue, added silent notes or missed strong singing. These estimates cannot tell who you heard.</p>""")
    out.append("""<p><b>How to read this</b> &nbsp; Missed singing is detected singing with no charted lead note.
Pitch match counts the share of singing covered by the expected pitch, allowing octave changes.
The detector can follow another singer. Use your ears to decide which version to keep.</p>
<p>Confirm installation in Songbook. Open the matching title and use <b>Vocal playtest</b> to save a moment.</p>
</main></html>""")
    return "\n".join(out)
