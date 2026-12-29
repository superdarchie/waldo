"""Round-trip every corpus chart: read -> write -> read, compare modelled content.

Usage: R:\.venv\Scripts\python.exe -I R:\scripts\midi_roundtrip.py [--out report.json]
Prints only counts and part/field names (never lyric text).
"""
import argparse, collections, glob, json, os, sys, tempfile, traceback

from rb3f import midi_io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="R:/corpus/mid/*.mid")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(a.glob))
    tmpd = tempfile.mkdtemp(prefix="rb3rt_")
    res = {}
    causes = collections.Counter()
    for f in files:
        name = os.path.basename(f)
        tmp = os.path.join(tmpd, "rt.mid")
        try:
            ca, cb, diffs = midi_io.roundtrip(f, tmp)
            errs = midi_io.check_written(tmp)
            res[name] = {"diffs": diffs, "structure": errs}
            for d in diffs:
                causes[d] += 1
            for e in errs:
                causes["structure:" + e.split(" ")[0]] += 1
        except Exception as e:
            res[name] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-800:]}
            causes["exception:" + type(e).__name__] += 1
    ok = sum(1 for v in res.values() if not v.get("diffs") and not v.get("structure") and "error" not in v)
    print(f"round-trip: {ok}/{len(files)} pass")
    for k, v in causes.most_common(30):
        print(f"  {v:4d}  {k}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"pass": ok, "total": len(files), "causes": causes, "files": res}, fh, indent=1)
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
