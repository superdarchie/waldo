"""`python -m rb3f <command>` — each area registers its own subcommands.

A module listed in MODULES must expose `register(subparsers)` and set a handler with
`parser.set_defaults(func=handler)`; handlers take the parsed args and return an exit code
(or None). Modules that are not written yet are skipped silently.
"""
from __future__ import annotations

import argparse
import importlib
import sys

MODULES = [
    "rb3f.audio.cli",        # new, separate, beats, analyze
    "rb3f.vocals.cli",       # vocals
    "rb3f.chart.cli",        # chart
    "rb3f.tabcli",           # tab show / apply
    "rb3f.marks",            # marks show / apply / unison
    "rb3f.validate",         # validate
    "rb3f.build",            # build
    "rb3f.ps3",              # deploy, library
    "rb3f.corpus_profile",   # corpus-profile
    "rb3f.runner",           # run (whole pipeline)
    "rb3f.sheets",           # sheets
    "rb3f.covers",           # cover (AI album art, SDXL-Turbo)
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rb3f", description="Rock Band 3 custom song factory")
    sub = ap.add_subparsers(dest="cmd")
    missing = []
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name and e.name.startswith("rb3f"):
                missing.append(name)
                continue
            raise
        if hasattr(mod, "register"):
            mod.register(sub)
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        if missing:
            print("\n(not implemented yet: " + ", ".join(missing) + ")")
        return 2
    rc = args.func(args)
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
