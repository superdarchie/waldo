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


def listening_sheet(rows, *, revision=False):
    out = [HEADER if not revision else HEADER.split("<h1>")[0] + """
<h1>D Playtest</h1>
<p>D uses B’s pitch tracker. Times highlight ten-second passages that differ from your saved chart.
Check Solo for early starts and long holds. In Harmonies listen for replies and singer changes.</p>"""]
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
            ("Build", lambda r: "Skipped" if r["same_as"] else "Package" if r["package"] else "Project"),
            ("Vocal parts", lambda r: str(r["parts"])),
            ("Missed singing", lambda r: f'{r["missed_s"]:.2f} s'),
            ("Pitch match", lambda r: "—" if r["recall"] is None else f'{r["recall"]:.1%}'),
            ("Three voices together", lambda r: f'{r["three_part_s"]:.2f} s'),
        ):
            out.append(f'<tr><th scope="row">{label}</th>')
            out.extend(f'<td>{escape(value(row))}</td>' for row in versions)
            out.append('</tr>')
        if revision:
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
        out.append('</div></section>')
    out.append("""<p><b>How to read this</b> &nbsp; Missed singing is detected singing with no charted lead note.
Pitch match counts the share of singing covered by the expected pitch, allowing octave changes.
The detector can follow another singer. Use your ears to decide which version to keep.</p>
<p>Confirm installation in Songbook. Open the matching title and use <b>Vocal playtest</b> to save a moment.</p>
</main></html>""")
    return "\n".join(out)
