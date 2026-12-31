"""Local CSV stand-in for the Google Sheet (used until credentials exist).

`LocalBackend` implements the same tiny storage interface as the gspread backend in
`rb3f.sheets`, so all queue/library logic is shared:

    ensure_tab(spec)                      create/repair a tab (headers etc.)
    read_all(tab) -> list[list[str]]      every row including the header (row 1)
    write_rows(tab, first_row, rows)      overwrite/extend rows starting at 1-based row
    update_cells(tab, [(row, col, val)])  1-based row/col single-cell updates

Files: queue tab -> R:\\queue.csv, library tab -> R:\\corpus\\songbook.csv. Both are UTF-8 with a
BOM so Excel opens the check marks correctly; you can edit queue.csv by hand (or with
`sheets add`) exactly like the Google Sheet.
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TabSpec:
    """Layout of one tab. Only the Google backend uses everything but `name` and `headers`."""
    name: str
    headers: list[str]
    widths: list[int] = field(default_factory=list)          # pixels, per column
    dropdown_col: str | None = None                          # header whose cells get a dropdown
    dropdown_values: list[str] = field(default_factory=list)
    # conditional formats: (header or list of headers, exact text, background hex, text hex or None)
    cf_rules: list[tuple] = field(default_factory=list)
    frozen_rows: int = 1
    dropdowns: dict = field(default_factory=dict)


def _pad(row, n):
    row = ["" if v is None else str(v) for v in row]
    return row + [""] * (n - len(row))


class LocalBackend:
    def __init__(self, paths: dict[str, Path]):
        self.paths = {k: Path(v) for k, v in paths.items()}
        self.specs: dict[str, TabSpec] = {}

    # -- file helpers
    def _read(self, tab: str) -> list[list[str]]:
        p = self.paths[tab]
        if not p.exists():
            return []
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            return [r for r in csv.reader(f)]

    def _write(self, tab: str, rows: list[list[str]]) -> None:
        p = self.paths[tab]
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        for attempt in range(8):   # Windows: Excel/AV may briefly hold the file
            try:
                tmp.replace(p)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.25)

    # -- interface
    def ensure_tab(self, spec: TabSpec) -> None:
        self.specs[spec.name] = spec
        rows = self._read(spec.name)
        if not rows:
            self._write(spec.name, [list(spec.headers)])
        elif rows[0] != list(spec.headers):
            rows[0] = list(spec.headers)
            self._write(spec.name, [_pad(r, len(spec.headers)) if i else r for i, r in enumerate(rows)])

    def read_all(self, tab: str) -> list[list[str]]:
        return self._read(tab)

    def delete_column(self, tab: str, index: int, expected: str) -> bool:
        """Remove one column (0-based) while its header still reads `expected`."""
        rows = self._read(tab)
        if not rows or index >= len(rows[0]) or rows[0][index].strip() != expected.strip():
            return False
        self._write(tab, [r[:index] + r[index + 1:] for r in rows])
        return True

    def write_rows(self, tab: str, first_row: int, rows: list[list]) -> None:
        cur = self._read(tab)
        width = max([len(r) for r in cur] + [len(r) for r in rows] + [1])
        while len(cur) < first_row - 1:
            cur.append([""] * width)
        for i, r in enumerate(rows):
            idx = first_row - 1 + i
            r = _pad(r, width)
            if idx < len(cur):
                cur[idx] = r
            else:
                cur.append(r)
        self._write(tab, cur)

    def update_cells(self, tab: str, updates: list[tuple[int, int, object]]) -> None:
        cur = self._read(tab)
        for row, col, val in updates:
            while len(cur) < row:
                cur.append([])
            r = cur[row - 1]
            while len(r) < col:
                r.append("")
            r[col - 1] = "" if val is None else str(val)
        self._write(tab, cur)
