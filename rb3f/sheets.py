"""Google Sheets control plane: a Library view and a Request Queue for the factory.

Flow: the user types a song (title, artist) on the *Request Queue* tab. `sheets poll` looks
for an audio file the user already owns (see `find_audio`), runs the pipeline and advances the
Status column. Optionally import from the owner's shared Drive folder. No audio -> `Needs audio`.

Storage is abstracted behind a tiny backend interface (see `rb3f.queue_local`), implemented by
`GspreadBackend` (Google) and `LocalBackend` (CSV files). Tests inject an in-memory fake.

Pipeline callback protocol (``process_request``)
------------------------------------------------
``process_request(row) -> result`` where ``row`` is a dict with ``title``, ``artist``,
``audio_path`` (str, an existing file), ``target_vocals`` (None for Auto, else 1/2/3),
``row_id``, ``notes``, ``slug`` (an unfinished project an earlier queue request created, to
continue; None for a new song) and ``progress`` - a function ``progress(status, note="")`` which sets the
row's Status (one of STATUSES) and writes ``note`` to the QA Summary column. It returns
``{"ok": bool, "slug": str, "shortname": str, "qa_summary": str}``; optional extras
(``status`` to force a final status such as "QA Failed", ``album``, ``year``, ``song_id``,
``folder``, ``vocal_parts``, ``rank``, ``author``) are used for the Library archive row.
The default callback lazily imports ``rb3f.runner.run_request`` with the same signature.

Row ids are sheet row numbers (header = row 1). Do not sort the queue tab while a poll runs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import unicodedata
from datetime import date
from functools import wraps
from pathlib import Path
from typing import Callable, NamedTuple

from rb3f import catalog, intake
from rb3f import config as _cfg
from rb3f.catalog import rank_to_tier  # re-export for callers of sheets.rank_to_tier
from rb3f.intake import AUDIO_EXTS
from rb3f.queue_local import LocalBackend, TabSpec

# --------------------------------------------------------------------------- layout

STATUSES = ["Queued", "Needs audio", "Separating", "Analyzing", "Charting", "QA Failed",
            "QA Passed", "Building", "Deploying", "Installed", "Error", "Built", "Exported", "Install failed"]
PENDING = {"", "Queued", "Needs audio"}

LIBRARY_HEADERS = ["Song Title", "Artist", "Album", "Year", "Shortname", "Song ID", "Guitar", "Bass",
                   "Drums", "Keys", "Vocals", "Diff Tiers (G/B/D/K/V)", "Origin", "Author", "Folder", "Added",
                   "Genre", "Harmony", "Busiest", "Solos", "Length", "State", "Sections",
                   "Expert notes (G/B/D/K/V)", "Distinct (G/B/D/K/V)", "Notes/s (G/B/D/K/V)", "Lyrics"]
QUEUE_HEADERS = ["Song Title", "Artist", "Audio File (optional)", "Target Vocals", "Notes", "Status",
                 "QA Summary", "Shortname", "Updated", "Vocal Gender (optional)", "Genre", "Mode", "Cloud request"]
# New columns go at the end so that `sheets setup` can upgrade an existing queue tab
# without moving the data of older rows (the header row is rewritten in place).
# Retired columns are removed (with their data) by `ensure_layout` before the header is
# rewritten, so the columns after them keep their data.
RETIRED_QUEUE_COLUMNS = ("Studio reference",)
TARGET_VOCALS = ["Auto", "1", "2", "3"]
VOCAL_GENDERS = ["", "male", "female"]

# Factory notes without paths, names or IDs. Songbook shows exactly these on the hosted page
# (rb3f.connected); any other QA Summary text stays on this PC.
LINKED_BUILT = "Already built at the factory."
ON_PS3 = "Already on the PS3."
ON_PS3_TITLE_ONLY = "A song with this title is already on the PS3. Add the artist if you meant a different one."
LINKED_WAITING = "The factory already has this song in progress. It will be ready when the owner finishes it."
AMBIGUOUS = "Several songs match this request. Add the artist."
PUBLIC_NOTES = {LINKED_BUILT, ON_PS3, ON_PS3_TITLE_ONLY, LINKED_WAITING, AMBIGUOUS}


def _parse_gender(s) -> str | None:
    v = _s(s).strip().lower()
    return {"m": "male", "male": "male", "f": "female", "female": "female"}.get(v)

_GREEN, _RED, _AMBER, _BLUE, _GREY = "#d9ead3", "#f4cccc", "#fce5cd", "#cfe2f3", "#efefef"


def library_spec(name="Library") -> TabSpec:
    return TabSpec(name, LIBRARY_HEADERS,
                   widths=[240, 180, 180, 55, 150, 100, 60, 55, 60, 55, 60, 140, 110, 140, 230, 90,
                           115, 90, 120, 135, 80, 95, 85, 205, 180, 200, 80],
                   cf_rules=[(["Guitar", "Bass", "Drums", "Keys"], "✗", _GREY, "#999999"),
                             ("Origin", "Factory", _BLUE, None), ("Harmony", "Yes", _GREEN, None)])


def queue_spec(name="Request Queue") -> TabSpec:
    rules = [("Status", "Built", _GREEN, None), ("Status", "Exported", _GREEN, None),
             ("Status", "Installed", _GREEN, None), ("Status", "QA Passed", _GREEN, None),
             ("Status", "Needs audio", _AMBER, None), ("Status", "Error", _RED, None),
             ("Status", "QA Failed", _RED, None), ("Status", "Queued", _GREY, None)]
    rules += [("Status", s, _BLUE, None) for s in ("Separating", "Analyzing", "Charting", "Building", "Deploying")]
    return TabSpec(name, QUEUE_HEADERS, widths=[240, 180, 260, 100, 220, 110, 320, 150, 140, 120, 115, 120, 220],
                   dropdown_col="Status", dropdown_values=STATUSES, cf_rules=rules,
                   dropdowns={"Mode": intake.MODES, "Target Vocals": TARGET_VOCALS,
                              "Vocal Gender (optional)": VOCAL_GENDERS[1:]})


def library_row(rec: dict, origin: str, added: str) -> list:
    """Map a corpus/library.json-style record to Library columns."""
    if "difficulty" not in rec:
        rec = catalog.enrich(rec)
    tiers = [rec["difficulty"][part] for part in catalog.PARTS]
    stats = rec.get("stats", {})
    vp = rec["vocal_parts"]
    seconds = rec.get("seconds")
    length = f"{seconds // 60}:{seconds % 60:02d}" if seconds else ""

    def metric(key):
        return "/".join(str(stats.get(p, {}).get(key, "-")) for p in catalog.PARTS) if stats else ""

    def mark(i):
        return "✓" if tiers[i] is not None or catalog.PARTS[i] in stats else "✗"
    return [rec.get("title") or "", rec.get("artist") or "", rec.get("album") or "", rec.get("year") or "",
            rec.get("shortname") or "", rec.get("song_id") or "",
            mark(0), mark(1), mark(2), mark(3), vp,
            "/".join("-" if t is None else str(t) for t in tiers),
            origin, rec.get("author") or "", rec.get("folder") or "", added, rec.get("genre") or "",
            "Yes" if rec["harmony"] else "No", ", ".join(rec["busiest"]), ", ".join(rec["solo_parts"]),
            length, rec.get("state") or "", rec.get("sections", ""), metric("notes"), metric("unique"),
            metric("nps"), rec.get("lyrics_source") or ""]


# --------------------------------------------------------------------------- client

class SheetsError(RuntimeError):
    pass


def _s(v) -> str:
    return "" if v is None else str(v)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


def _serialized(fn):
    @wraps(fn)
    def operation(self, *args, **kwargs):
        with self.lock:
            return fn(self, *args, **kwargs)
    return operation


class SheetClient:
    """High-level queue/library operations over any backend."""

    def __init__(self, backend, library_tab: str = "Library", queue_tab: str = "Request Queue", mode: str = "custom"):
        self.backend = backend
        self.lib_spec = library_spec(library_tab)
        self.q_spec = queue_spec(queue_tab)
        self.mode = mode
        self.lock = threading.RLock()

    # -- layout
    @_serialized
    def ensure_layout(self) -> None:
        self.backend.ensure_tab(self.lib_spec)
        if self._drop_retired_columns():
            self.backend.ensure_tab(self.q_spec)
        else:
            # never rewrite the header over a column that is still there: rows are read and
            # written by header, so the tab keeps working in its older layout
            print("[sheets] the queue tab still has a retired column; its layout was left as it is")

    def _queue_header(self) -> list[str] | None:
        try:
            rows = self.backend.read_all(self.q_spec.name)
        except Exception:  # noqa: BLE001 - the tab does not exist yet; ensure_tab creates it
            return None
        return list(rows[0]) if rows else None

    def _drop_retired_columns(self) -> bool:
        """Delete retired queue columns (and only them: the backend removes the column itself,
        so formulas, formats and notes elsewhere stay). False when one could not be removed."""
        header = self._queue_header()
        drop = [i for i, h in enumerate(header or []) if h.strip() in RETIRED_QUEUE_COLUMNS]
        if not drop:
            return True
        delete = getattr(self.backend, "delete_column", None)
        if delete is None:
            return False
        for i in sorted(drop, reverse=True):      # right to left keeps the other indexes valid
            delete(self.q_spec.name, i, header[i])
        header = self._queue_header() or []
        return not any(h.strip() in RETIRED_QUEUE_COLUMNS for h in header)

    def _table(self, spec: TabSpec):
        rows = self.backend.read_all(spec.name)
        headers = rows[0] if rows else list(spec.headers)
        return headers, [list(r) for r in rows[1:]]

    @staticmethod
    def _col(headers, name) -> int:
        """0-based index of a column by header (tolerates a trailing ' (optional)' etc.)."""
        for i, h in enumerate(headers):
            if h == name or h.startswith(name):
                return i
        raise SheetsError(f"column {name!r} missing - run `sheets setup`")

    # -- library
    @_serialized
    def sync_library(self, rows: list[dict] | None = None, origin: str = "PS3-Existing", overwrite_factory=False) -> dict:
        """Upsert records by Shortname (else Song ID). Idempotent; one read + at most one write."""
        if rows is None:
            rows = catalog.records()
        headers, table = self._table(self.lib_spec)
        ncol = len(self.lib_spec.headers)
        table = [r + [""] * (ncol - len(r)) for r in table]
        c = {n: self._col(headers, n) for n in ("Shortname", "Song ID", "Origin", "Added")}
        by_short = {r[c["Shortname"]].lower(): i for i, r in enumerate(table) if r[c["Shortname"]]}
        by_id = {r[c["Song ID"]]: i for i, r in enumerate(table) if r[c["Song ID"]]}
        added = updated = skipped = 0
        today = date.today().isoformat()
        for rec in rows:
            source = "Factory" if rec.get("origin") == "rb3f" else origin
            key = _s(rec.get("shortname")).lower()
            sid = _s(rec.get("song_id"))
            idx = by_short.get(key) if key else None
            if idx is None and sid:
                idx = by_id.get(sid)
            if idx is None:
                table.append([_s(v) for v in library_row(rec, source, today)])
                i = len(table) - 1
                if key:
                    by_short[key] = i
                if sid:
                    by_id[sid] = i
                added += 1
                continue
            old = table[idx]
            if old[c["Origin"]] == "Factory" and source != "Factory" and not overwrite_factory:
                skipped += 1
                continue
            new = [_s(v) for v in library_row(rec, source, old[c["Added"]] or today)]
            if new != old:
                table[idx] = new
                updated += 1
        if added or updated:
            self.backend.write_rows(self.lib_spec.name, 2, table)
        return {"added": added, "updated": updated, "skipped": skipped, "unchanged": len(rows) - added - updated - skipped}

    def archive_factory(self, row: dict) -> dict:
        """Append (or refresh) a built or deployed song in Library with Origin=Factory."""
        rec = dict(row)
        slug = rec.get("slug")
        if slug:
            try:
                song = _cfg.load_song(slug)
                for k in ("title", "artist", "album", "year", "song_id", "author"):
                    rec.setdefault(k, song.get(k))
                    if rec.get(k) in (None, ""):
                        rec[k] = song.get(k)
            except Exception:
                pass
        rec.setdefault("author", _cfg.load_config().get("author"))
        return self.sync_library([rec], origin="Factory", overwrite_factory=True)

    def archive_installed(self, row: dict) -> dict:
        return self.archive_factory({**row, "state": "Installed"})

    # -- queue
    @_serialized
    def read_queue(self) -> list[dict]:
        headers, table = self._table(self.q_spec)
        idx = {k: self._col(headers, n) for k, n in (
            ("title", "Song Title"), ("artist", "Artist"), ("audio_file", "Audio File"),
            ("target_vocals", "Target Vocals"), ("notes", "Notes"), ("status", "Status"),
            ("qa_summary", "QA Summary"), ("shortname", "Shortname"), ("updated", "Updated"))}
        for key, label in (("vocal_gender", "Vocal Gender"), ("genre", "Genre"), ("mode", "Mode"),
                           ("cloud_id", "Cloud request")):
            if any(h.startswith(label) for h in headers):
                idx[key] = self._col(headers, label)
        out = []
        for n, r in enumerate(table, start=2):
            rec = {k: (r[i].strip() if i < len(r) else "") for k, i in idx.items()}
            if not rec["title"]:
                continue
            rec.setdefault("vocal_gender", "")
            rec.setdefault("genre", "")
            rec.setdefault("cloud_id", "")
            rec["mode"] = rec.get("mode") or "Song"
            rec["row_id"] = n
            out.append(rec)
        return out

    def pending(self) -> list[dict]:
        return [r for r in self.read_queue() if r["status"] in PENDING]

    @_serialized
    def set_status(self, row_id: int, status: str, qa_summary: str | None = None, shortname: str | None = None,
                   *, expected=None) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        headers, table = self._table(self.q_spec)
        if expected is not None:
            cells = table[row_id - 2] if 2 <= row_id <= len(table) + 1 else []
            checks = [("title", "Song Title"), ("artist", "Artist"), ("audio_file", "Audio File")]
            if expected.get("cloud_id"):
                checks.append(("cloud_id", "Cloud request"))
            for field, label in checks:
                i = self._col(headers, label)
                if (cells[i].strip() if i < len(cells) else "") != expected[field]:
                    raise SheetsError("Request changed while processing. Refresh the queue before retrying.")
        ups = [(row_id, self._col(headers, "Status") + 1, status),
               (row_id, self._col(headers, "Updated") + 1, _now())]
        if qa_summary is not None:
            ups.append((row_id, self._col(headers, "QA Summary") + 1, qa_summary))
        if shortname is not None:
            ups.append((row_id, self._col(headers, "Shortname") + 1, shortname))
        self.backend.update_cells(self.q_spec.name, ups)

    def add_request(self, title: str, artist: str, audio_file: str = "", target_vocals: str = "Auto",
                    vocal_gender: str = "", genre: str = "", mode: str = "Song") -> int:
        return self.add_requests([dict(title=title, artist=artist, audio_file=audio_file,
                                       target_vocals=target_vocals, vocal_gender=vocal_gender,
                                       genre=genre, mode=mode)])

    def add_requests(self, requests: list[dict]) -> int:
        """One append per batch. In Google mode append_rows handles simultaneous phone edits."""
        rows = []
        for item in requests:
            if not item["title"].strip() or item.get("mode", "Song") not in intake.MODES:
                raise ValueError("Each request needs a title and a valid mode")
            rows.append({"Song Title": item["title"], "Artist": item.get("artist", ""),
                         "Audio File": item.get("audio_file", ""), "Target Vocals": item.get("target_vocals", "Auto"),
                         "Status": "Queued", "Updated": _now(), "Notes": item.get("notes", ""),
                         "Vocal Gender": _parse_gender(item.get("vocal_gender")) or "",
                         "Mode": item.get("mode", "Song"), "Genre": item.get("genre", ""),
                         "Cloud request": item.get("cloud_id", "")})
        with self.lock:
            tab = self.q_spec.name
            table = self.backend.read_all(tab)
            n = len(table) + 1
            # by the tab's own header, so a tab in an older layout lines up too
            headers = table[0] if table else self.q_spec.headers
            rows = [[next((v for k, v in row.items() if h.startswith(k)), "") for h in headers] for row in rows]
            if self.mode == "google":
                self.backend.append_rows(tab, rows)
            else:
                self.backend.write_rows(tab, n, rows)
            return n

    def retry(self, row_id, title, artist, audio_file=None, *, cloud_id=None):
        with self.lock:
            old = next((r for r in self.read_queue() if r["row_id"] == row_id), None)
            if not old or (old["title"], old["artist"]) != (title, artist) or old["status"] not in {
                    "Needs audio", "Error", "QA Failed"}:
                raise ValueError("This request changed. Refresh the queue and try again.")
            updates = {"Status": "Queued", "QA Summary": "", "Updated": _now()}
            if audio_file:
                updates["Audio File"] = audio_file
            if cloud_id:
                updates["Cloud request"] = cloud_id
                updates["Shortname"] = ""
            headers, _ = self._table(self.q_spec)
            self.backend.update_cells(self.q_spec.name, [
                (row_id, self._col(headers, k) + 1, v) for k, v in updates.items()])


# --------------------------------------------------------------------------- gspread backend

class GspreadBackend:
    """Service-account gspread access. Few, batched calls; retries on HTTP 429."""

    def __init__(self, spreadsheet_id: str, credentials_file: str | Path, client=None):
        import gspread  # lazy: not needed for local mode / tests
        self.gspread = gspread
        self.creds = Path(credentials_file)
        gc = client or gspread.service_account(filename=str(self.creds))
        try:
            self.sp = gc.open_by_key(spreadsheet_id)
        except gspread.exceptions.SpreadsheetNotFound as e:
            raise SheetsError("Spreadsheet not found. Check google_sheets.spreadsheet_id and share the sheet "
                              f"with {self.service_email()} as Editor.") from e
        self._ws: dict = {}

    def service_email(self) -> str:
        try:
            return json.loads(self.creds.read_text(encoding="utf-8")).get("client_email", "<service account e-mail>")
        except Exception:
            return "<service account e-mail>"

    def _retry(self, fn, *a, **kw):
        for attempt in range(6):
            try:
                return fn(*a, **kw)
            except self.gspread.exceptions.APIError as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if code == 429 and attempt < 5:
                    time.sleep(2 ** attempt * 5)
                    continue
                raise

    def _worksheet(self, name: str):
        if name not in self._ws:
            self._ws[name] = self._retry(self.sp.worksheet, name)
        return self._ws[name]

    # -- interface
    def ensure_tab(self, spec: TabSpec) -> None:
        g = self.gspread
        ncol = len(spec.headers)
        try:
            ws = self._worksheet(spec.name)
        except g.exceptions.WorksheetNotFound:
            sheets = self._retry(self.sp.worksheets)
            first = sheets[0] if sheets else None
            if first is not None and first.title in ("Sheet1", "Sheet 1") and len(sheets) == 1 \
                    and not self._retry(first.get_all_values):
                self._retry(first.update_title, spec.name)
                ws = first
            else:
                ws = self._retry(self.sp.add_worksheet, title=spec.name, rows=1000, cols=ncol)
            self._ws[spec.name] = ws
        if ws.col_count < ncol:
            self._retry(ws.add_cols, ncol - ws.col_count)
        if self._retry(ws.row_values, 1)[:ncol] != spec.headers:
            self._retry(ws.update, range_name="A1", values=[spec.headers])
        sid = ws.id
        meta = self._retry(self.sp.fetch_sheet_metadata,
                           params={"fields": "sheets(properties(sheetId),conditionalFormats)"})
        n_old = next((len(s.get("conditionalFormats", [])) for s in meta["sheets"]
                      if s["properties"]["sheetId"] == sid), 0)
        reqs = [{"updateSheetProperties": {"properties": {"sheetId": sid, "gridProperties": {"frozenRowCount": spec.frozen_rows}},
                                           "fields": "gridProperties.frozenRowCount"}},
                {"repeatCell": {"range": {"sheetId": sid, "startRowIndex": 0, "endRowIndex": 1},
                                "cell": {"userEnteredFormat": {"textFormat": {"bold": True},
                                                               "backgroundColor": _rgb("#434343")}},
                                "fields": "userEnteredFormat(textFormat,backgroundColor)"}},
                {"repeatCell": {"range": {"sheetId": sid, "startRowIndex": 0, "endRowIndex": 1},
                                "cell": {"userEnteredFormat": {"textFormat": {"bold": True, "foregroundColor": _rgb("#ffffff")}}},
                                "fields": "userEnteredFormat.textFormat"}},
                {"setBasicFilter": {"filter": {"range": {"sheetId": sid, "startRowIndex": 0, "startColumnIndex": 0,
                                                         "endColumnIndex": ncol}}}}]
        for i, w in enumerate(spec.widths[:ncol]):
            reqs.append({"updateDimensionProperties": {
                "range": {"sheetId": sid, "dimension": "COLUMNS", "startIndex": i, "endIndex": i + 1},
                "properties": {"pixelSize": w}, "fields": "pixelSize"}})
        dropdowns = dict(spec.dropdowns)
        if spec.dropdown_col:
            dropdowns[spec.dropdown_col] = spec.dropdown_values
        for label, options in dropdowns.items():
            ci = spec.headers.index(label)
            reqs.append({"setDataValidation": {
                "range": {"sheetId": sid, "startRowIndex": 1, "startColumnIndex": ci, "endColumnIndex": ci + 1},
                "rule": {"condition": {"type": "ONE_OF_LIST", "values": [{"userEnteredValue": v} for v in options]},
                         "showCustomUi": True, "strict": True}}})
        reqs += [{"deleteConditionalFormatRule": {"sheetId": sid, "index": 0}} for _ in range(n_old)]
        for i, (cols, text, bg, fg) in enumerate(spec.cf_rules):
            cols = [cols] if isinstance(cols, str) else cols
            ranges = []
            for cname in cols:
                ci = spec.headers.index(cname)
                ranges.append({"sheetId": sid, "startRowIndex": 1, "startColumnIndex": ci, "endColumnIndex": ci + 1})
            fmt = {"backgroundColor": _rgb(bg)}
            if fg:
                fmt["textFormat"] = {"foregroundColor": _rgb(fg)}
            reqs.append({"addConditionalFormatRule": {"index": i, "rule": {
                "ranges": ranges, "booleanRule": {"condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": text}]},
                                                  "format": fmt}}}})
        self._retry(self.sp.batch_update, {"requests": reqs})

    def read_all(self, tab: str) -> list[list[str]]:
        return self._retry(self._worksheet(tab).get_all_values)

    def delete_column(self, tab: str, index: int, expected: str) -> bool:
        """Delete one column (0-based) with the Sheets API, only while its header still reads
        `expected`; the rest of the sheet (formulas, formats, notes) is left alone."""
        ws = self._worksheet(tab)
        if str(self._retry(ws.cell, 1, index + 1).value or "").strip() != expected.strip():
            return False
        self._retry(ws.delete_columns, index + 1)
        return True

    def append_rows(self, tab, rows):
        self._worksheet(tab).append_rows(rows, value_input_option="RAW")

    def write_rows(self, tab: str, first_row: int, rows: list[list]) -> None:
        if not rows:
            return
        ws = self._worksheet(tab)
        need = first_row - 1 + len(rows)
        if ws.row_count < need:
            self._retry(ws.add_rows, need - ws.row_count + 200)
        self._retry(ws.update, range_name=f"A{first_row}", values=rows)

    def update_cells(self, tab: str, updates: list[tuple[int, int, object]]) -> None:
        from gspread.utils import rowcol_to_a1
        data = [{"range": rowcol_to_a1(r, c), "values": [[v]]} for r, c, v in updates]
        self._retry(self._worksheet(tab).batch_update, data)


def _rgb(h: str) -> dict:
    h = h.lstrip("#")
    return {"red": int(h[0:2], 16) / 255, "green": int(h[2:4], 16) / 255, "blue": int(h[4:6], 16) / 255}


# --------------------------------------------------------------------------- client factory

def make_client(cfg: dict | None = None, force_local: bool = False, quiet: bool = False) -> SheetClient:
    """Google-backed client when enabled and credentials exist, else the CSV fallback."""
    cfg = cfg or _cfg.load_config()
    gs = cfg.get("google_sheets", {})
    lib_tab, q_tab = gs.get("library_tab", "Library"), gs.get("queue_tab", "Request Queue")
    reason = None
    cred = Path(os.path.expanduser(str(gs.get("credentials_file") or "")))
    if not cred.is_absolute():
        cred = _cfg.ROOT / cred
    if force_local:
        reason = "--local given"
    elif not gs.get("enabled"):
        reason = "google_sheets.enabled is false in config.yaml"
    elif not gs.get("spreadsheet_id"):
        reason = "google_sheets.spreadsheet_id is empty"
    elif not cred.is_file():
        reason = f"credentials file not found ({cred})"
    else:
        try:
            import gspread  # noqa: F401
        except ImportError:
            reason = "gspread is not installed"
    if reason:
        if not quiet:
            print(f"[sheets] Using local files queue.csv + corpus/songbook.csv instead of Google Sheets ({reason}).")
        backend = LocalBackend({lib_tab: _cfg.CORPUS / "songbook.csv", q_tab: _cfg.ROOT / "queue.csv"})
        # Older releases shared a filename with the console scanner. Import only a Sheets layout.
        if not backend.paths[lib_tab].exists():
            legacy = LocalBackend({lib_tab: _cfg.CORPUS / "library.csv"}).read_all(lib_tab)
            if legacy and legacy[0][:3] == LIBRARY_HEADERS[:3]:
                backend.write_rows(lib_tab, 1, legacy)
        from filelock import FileLock
        client = SheetClient(backend, lib_tab, q_tab, mode="local")
        client.lock = FileLock(str(_cfg.ROOT / "queue.csv.lock"), timeout=15)
        return client
    return SheetClient(GspreadBackend(gs["spreadsheet_id"], cred), lib_tab, q_tab, mode="google")


# --------------------------------------------------------------------------- audio matching

_EXT_PREF = {e: i for i, e in enumerate([".flac", ".wav", ".aiff", ".m4a", ".mp3", ".ogg", ".opus", ".aac", ".wma",
                                         ".mp4", ".mkv", ".mov", ".webm"])}
MIN_TITLE, MIN_ARTIST = 88, 75      # per-field minimum similarity (0-100)
TAG_BONUS = 5                       # embedded tags are more trustworthy than filenames


class AudioMatch(NamedTuple):
    path: Path | None
    explanation: str
    score: float = 0.0


def _norm(s) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", _s(s)).casefold() if not unicodedata.combining(c))
    s = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", s).replace("&", " and ")
    return " ".join(re.sub(r"[\W_]+", " ", s).split())


def _contains(tokens: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(tokens[i:i + n] == sub for i in range(len(tokens) - n + 1))


_tag_cache: dict = {}


def _tags(path: Path) -> tuple[str, str]:
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return "", ""
    if key not in _tag_cache:
        title = artist = ""
        try:
            import mutagen
            mf = mutagen.File(str(path), easy=True)
            if mf is not None and mf.tags:
                title = (mf.tags.get("title") or [""])[0]
                artist = (mf.tags.get("artist") or mf.tags.get("albumartist") or [""])[0]
            if not title:   # containers without an "easy" mapping (e.g. ID3 inside WAV/AIFF)
                mf = mutagen.File(str(path))
                if mf is not None and mf.tags:
                    title = str(mf.tags.get("TIT2") or "")
                    artist = str(mf.tags.get("TPE1") or mf.tags.get("TPE2") or "")
        except Exception:
            pass
        _tag_cache[key] = (_s(title), _s(artist))
    return _tag_cache[key]


def score_candidate(path: Path, title: str, artist: str) -> tuple[float, str]:
    """Score one file against the request.

    Rule: a candidate must clear BOTH minimums - title similarity >= 88 and (when the request
    names an artist) artist similarity >= 75; score = 0.65*title + 0.35*artist (+5 if the
    title came from embedded tags). Title/artist come from embedded tags when the tag title
    matches; otherwise from the filename + parent folder name (a contiguous word run of the
    title/artist scores 100, else fuzzy ratio). Returns (0, why) when below the minimums.
    """
    from rapidfuzz import fuzz
    tq, aq = _norm(title), _norm(artist)
    best = (0.0, "")
    ttl, art = _tags(path)
    # Do this before normalization removes bracketed version labels.
    variants = r"\b(?:live|cover|karaoke|remix|reaction|instrumental|acoustic|sped up|slowed|nightcore|demo|concert)\b"
    labels = set(re.findall(variants, f"{ttl} {path.stem}".lower()))
    if labels - set(re.findall(variants, f"{title} {artist}".lower())):
        return 0.0, "alternate version"
    if not tq:
        return 0.0, "use an explicit file"
    if ttl:
        t = fuzz.ratio(tq, _norm(ttl))
        a = fuzz.token_set_ratio(aq, _norm(art)) if (aq and art) else None
        if t >= MIN_TITLE:
            src = "tags"
            if aq and a is None:     # no artist tag: look for the artist in the path instead
                a = _path_artist_score(path, aq)
                src = "tags+path"
            a = 100.0 if not aq else a
            if a >= MIN_ARTIST:
                best = (0.65 * t + 0.35 * a + TAG_BONUS, f"{src}: title {t:.0f}, artist {a:.0f}")
    name = _norm(f"{path.stem} {path.parent.name}")
    toks, ttoks, atoks = name.split(), tq.split(), aq.split()
    rest = toks
    if atoks and _contains(toks, atoks):
        rest = [x for x in toks if x not in set(atoks)] or toks
    t = 100.0 if _contains(toks, ttoks) else fuzz.ratio(tq, " ".join(rest))
    a = 100.0 if (not aq or _contains(toks, atoks)) else fuzz.partial_ratio(aq, name)
    if t >= MIN_TITLE and a >= MIN_ARTIST:
        sc = 0.65 * t + 0.35 * a
        if sc > best[0]:
            best = (sc, f"filename: title {t:.0f}, artist {a:.0f}")
    return best


def _path_artist_score(path: Path, aq: str) -> float:
    from rapidfuzz import fuzz
    name = _norm(f"{path.stem} {path.parent.name} {path.parent.parent.name}")
    return 100.0 if _contains(name.split(), aq.split()) else fuzz.partial_ratio(aq, name)


def search_dirs(cfg: dict | None = None) -> list[Path]:
    cfg = cfg or _cfg.load_config()
    dirs = [Path(os.path.expanduser(os.path.expandvars(str(d)))) for d in cfg.get("music_library") or []]
    dirs.append(_cfg.INPUT)
    seen, out = set(), []
    for d in dirs:
        if str(d).lower() not in seen:
            seen.add(str(d).lower())
            out.append(d)
    return out


def _walk_audio(dirs: list[Path]):
    for d in dirs:
        if not d.is_dir():
            continue
        for root, _, files in os.walk(d):
            for f in files:
                if os.path.splitext(f)[1].lower() in AUDIO_EXTS:
                    yield Path(root) / f


def find_audio(title: str, artist: str, hint: str | None = None, dirs: list[Path] | None = None) -> AudioMatch:
    """Find the user's own audio/video file for a request. Returns AudioMatch(path, explanation, score)
    (path is None if nothing qualifies; the explanation says what was searched).

    1. `hint` (the Audio File cell) wins: an absolute path, a relative path or a bare filename
       inside one of the configured search folders. A hint that cannot be resolved is a
       failure - there is no fuzzy fallback for an explicit choice.
    2. Otherwise every audio file under the search folders is scored with `score_candidate`;
       the best score wins, ties go to lossless/larger files.
    """
    dirs = search_dirs() if dirs is None else [Path(d) for d in dirs]
    roots = [d.resolve() for d in dirs]
    where = ", ".join(str(d) for d in dirs) or "(no folders)"

    def allowed(f):
        return (f.suffix.lower() in AUDIO_EXTS and any(f.resolve().is_relative_to(d) for d in roots)
                and f.is_file())

    if hint and hint.strip():
        h = hint.strip().strip('"')
        p = Path(h)
        if ".." in p.parts or h.startswith(("//", "\\\\")) or "://" in h:
            return AudioMatch(None, "Choose a media file inside input or music_library.")
        for candidate in ([p] if p.is_absolute() else [d / p for d in dirs]):
            if allowed(candidate):
                return AudioMatch(candidate, f"explicit Audio File: {candidate.name}", 100.0)
        if p.name == h:
            for f in _walk_audio(dirs):
                if f.name.lower() == h.lower() and allowed(f):
                    return AudioMatch(f, f"explicit Audio File name found: {f.name}", 100.0)
        return AudioMatch(None, "Audio File not found. Choose a media file inside input or music_library.")
    files = list(_walk_audio(dirs))
    scored = []
    for f in files:
        if f.is_symlink():
            continue
        sc, why = score_candidate(f, title, artist)
        if sc > 0 and not artist:
            tag, _ = _tags(f)
            name = (tag or f.stem.split(" - ", 1)[-1]).strip().casefold()
            if name != title.strip().casefold():
                continue
        if sc > 0 and allowed(f):
            try:
                size = f.stat().st_size
            except OSError:
                size = 0
            scored.append((sc, -_EXT_PREF.get(f.suffix.lower(), 99), size, f, why))
    if not artist and len(scored) > 1:
        return AudioMatch(None, "Multiple matches. Attach the recording or specify the artist.")
    if scored:
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        sc, _, _, f, why = scored[0]
        extra = f" ({len(scored) - 1} other candidate(s))" if len(scored) > 1 else ""
        return AudioMatch(f, f"matched {f.name} [{why}; score {sc:.0f}]{extra}", sc)
    return AudioMatch(None, f"no audio file matching '{title}' by '{artist}' among {len(files)} file(s) in: {where}. "
                            "Put the file in one of those folders or type its path in Audio File.")


# --------------------------------------------------------------------------- polling

class RunnerUnavailable(RuntimeError):
    pass


def default_process_request(row: dict):
    """Lazy bridge to rb3f.runner.run_request (see module docstring for the protocol)."""
    try:
        from rb3f.runner import run_request
    except ModuleNotFoundError as e:
        if e.name and e.name.startswith("rb3f"):
            raise RunnerUnavailable("rb3f.runner is not written yet") from e
        raise
    return run_request(row)


def inferred_artist(src: Path, title: str) -> str:
    """The builder requires an artist even for title-only requests."""
    _, artist = _tags(src)
    if not artist:
        name = src.stem
        if src.parent.parent == _cfg.INPUT / "drive":
            name = Path(_cfg.load_json(src.with_name("drive.json"), {}).get("name", "")).stem
        prefix, separator, track = name.partition(" - ")
        if separator and _norm(track) == _norm(title):
            artist = prefix
    return artist.strip() or "Unknown Artist"


def _parse_vocals(s: str):
    return int(s) if s.strip() in ("1", "2", "3") else None


def process_pending(client: SheetClient, process_request: Callable | None = None, say=print, dirs=None) -> dict:
    """One poll pass. Returns counts. Rows whose audio is missing become `Needs audio`.

    A request for a song that already exists (a songs/ project or a console song) is linked to
    it instead of starting a second project: see `rb3f.catalog.link_request`."""
    process_request = process_request or default_process_request
    counts = dict.fromkeys(("pending", "needs_audio", "installed", "built", "exported", "failed", "skipped",
                            "linked"), 0)
    runner_ok = True
    for row in client.pending():
        counts["pending"] += 1
        rid = row["row_id"]

        def update(status, **kwargs):
            client.set_status(rid, status, expected=row, **kwargs)

        def wait(status, note):
            """A row that stays pending: write only when something changed."""
            if row["status"] != status or row["qa_summary"] != note:
                update(status, qa_summary=note)

        if row["mode"] not in intake.MODES:
            update("Error", qa_summary="Choose Song, Song + MP3 or Media.")
            counts["failed"] += 1
            continue
        resume = None
        if row["mode"] != "Media":
            link = catalog.link_request(row["title"], row["artist"])
            if link and link.kind in ("built", "console"):
                status = "Installed" if link.installed else "Built"
                note = LINKED_BUILT if status == "Built" else ON_PS3 if row["artist"] else ON_PS3_TITLE_ONLY
                update(status, qa_summary=note, shortname=link.shortname)
                say(f"  row {rid}: {row['title']} - linked to an existing song ({status.lower()})")
                counts["linked"] += 1
                continue
            if link and link.kind == "busy":
                wait("Queued", LINKED_WAITING)
                say(f"  row {rid}: {row['title']} - waits for songs/{link.slug}")
                counts["linked"] += 1
                continue
            if link and link.kind == "ambiguous":
                wait("Needs audio", AMBIGUOUS)
                counts["needs_audio"] += 1
                continue
            resume = link.slug if link else None
        m = find_audio(row["title"], row["artist"], row["audio_file"], dirs=dirs)
        if resume and m.path is None:
            # continue the queue's own unfinished project from the recording it already holds
            song = _cfg.load_song(resume)
            own = _cfg.song_dir(resume) / song["source_file"] if song.get("source_file") else None
            if own is not None and own.is_file():
                m = AudioMatch(own, f"continuing songs/{resume}", 100.0)
        if (m.path is None and not row["audio_file"] and dirs is None
                and not m.explanation.startswith("Multiple")):
            from rb3f.drive import fetch

            try:
                src = fetch(row["title"], row["artist"], _cfg.load_config())
            except Exception as e:
                update("Error", qa_summary=f"Google Drive import failed ({type(e).__name__}). Check folder access.")
                counts["failed"] += 1
                continue
            if src:
                m = AudioMatch(src, "imported from shared Google Drive", 100)
        if m.path is None:
            counts["needs_audio"] += 1
            name = row["title"] + (" by " + row["artist"] if row["artist"] else "")
            note = (m.explanation if row["audio_file"] or m.explanation.startswith("Multiple") else
                    f"No unique recording found for {name}. Attach your file or add it to your library.")
            wait("Needs audio", note)
            say(f"  row {rid}: {row['title']} - needs audio")
            continue
        if not runner_ok and row["mode"] != "Media":
            counts["skipped"] += 1
            continue
        say(f"  row {rid}: {row['title']} - {m.explanation}")

        def progress(status, note=""):
            update(status, qa_summary=note or None)

        req = {"row_id": rid, "title": row["title"], "artist": row["artist"], "audio_path": str(m.path),
               "target_vocals": _parse_vocals(row["target_vocals"]), "notes": row["notes"], "progress": progress,
               "vocal_gender": _parse_gender(row.get("vocal_gender")), "genre": row["genre"], "slug": resume}
        try:
            if row["mode"] in ("Media", "Song + MP3"):
                progress("Building", "Exporting MP3")
                mp3 = intake.export_mp3(m.path, row["title"], row["artist"])
                if row["mode"] == "Media":
                    update("Exported", qa_summary=f"dist/media/{mp3.name}")
                    counts["exported"] += 1
                    continue
            res = process_request(req)
        except RunnerUnavailable as e:
            say(f"  pipeline runner unavailable ({e}); audio was found for the remaining rows but nothing was started "
                "and their status is unchanged.")
            runner_ok = False
            counts["skipped"] += 1
            continue
        except Exception as e:  # noqa: BLE001 - surfaced in the sheet
            update("Error", qa_summary=f"{type(e).__name__}: {e}"[:500])
            counts["failed"] += 1
            continue
        res = res or {}
        if res.get("ok"):
            status = "Installed" if res.get("status") == "Installed" else "Built"
            summary = res.get("qa_summary") or ""
            if row["mode"] == "Song + MP3":
                summary += f" · dist/media/{mp3.name}"
            update(status, qa_summary=summary, shortname=res.get("shortname") or "")
            client.archive_factory({**res, "state": status, "title": row["title"],
                                    "artist": row["artist"] or res.get("artist", "")})
            counts[status.lower()] += 1
        else:
            st = res.get("status")
            update(st if st in STATUSES else "Error", qa_summary=res.get("qa_summary") or "failed",
                   shortname=res.get("shortname"))
            counts["failed"] += 1
    return counts


# --------------------------------------------------------------------------- CLI

def _client(args) -> SheetClient:
    try:
        return make_client(force_local=getattr(args, "local", False))
    except SheetsError as e:
        print(f"[sheets] {e}")
        raise SystemExit(1)


def _cmd_setup(args):
    c = _client(args)
    c.ensure_layout()
    print(f"[sheets] layout ready ({c.mode}): tabs '{c.lib_spec.name}' and '{c.q_spec.name}'.")


def _cmd_sync(args):
    c = _client(args)
    c.ensure_layout()
    print("[sheets] library:", c.sync_library())


def _cmd_queue(args):
    c = _client(args)
    c.ensure_layout()
    rows = c.pending() if not args.all else c.read_queue()
    if not rows:
        print("(queue empty)")
    for r in rows:
        print(f"{r['row_id']:>4}  {r['status'] or 'Queued':<12} {r['title']} - {r['artist']}"
              + (f"  [{r['audio_file']}]" if r["audio_file"] else ""))


def _cmd_add(args):
    c = _client(args)
    c.ensure_layout()
    print("[sheets] added row", c.add_request(args.title, args.artist, args.audio or "", args.vocals,
                                              args.vocal_gender or "", args.genre, args.mode))


def _cmd_approve(args):
    from rb3f import approvals

    c = _client(args)            # reads and writes by header: no layout change from here
    return approvals.approve(c, args.row, yes=args.yes, decline=args.decline, wait=args.wait)


def _cmd_poll(args):
    from filelock import FileLock, Timeout

    from rb3f import consolelock

    c = _client(args)
    try:
        with FileLock(str(_cfg.ROOT / "queue.worker.lock"), timeout=0):
            c.ensure_layout()
            if not getattr(args, "no_worker", False):
                for row in c.read_queue():
                    if row["status"] in ("Separating", "Analyzing", "Charting", "Building"):
                        c.set_status(row["row_id"], "Queued", "Resuming interrupted build", expected=row)
                    # an approved install may be running right now in `sheets approve`
                    if row["cloud_id"] and row["status"] == "Deploying" and not consolelock.install_locked():
                        c.set_status(row["row_id"], "Install failed",
                                     "Installation interrupted. Check the PS3 before retrying.", expected=row)
            if args.sheets_cmd == "serve":
                from rb3f.mobile import serve
                return serve(c, args)
            return poll(c, args)
    except Timeout:
        raise SystemExit("Queue locked. Run just one worker per factory.")


def poll(c, args):
    last_sync = None
    while True:
        try:
            print(f"[sheets] {time.strftime('%H:%M:%S')} checking queue ({c.mode})")
            if last_sync is None or time.monotonic() - last_sync >= 300:
                c.sync_library()
                last_sync = time.monotonic()
            print("[sheets]", process_pending(c))
        except Exception as e:  # noqa: BLE001 - keep a long-running poller alive
            if args.once:
                raise
            print(f"[sheets] poll error: {type(e).__name__}: {e}")
        if args.once:
            return 0
        time.sleep(max(15, args.interval))


def register(subparsers) -> None:
    p = subparsers.add_parser("sheets", help="Google Sheets queue/library (local CSV fallback)")
    sub = p.add_subparsers(dest="sheets_cmd", required=True)
    for name, fn, help_ in (("setup", _cmd_setup, "create/repair the Library and Request Queue tabs"),
                            ("sync-library", _cmd_sync, "upsert corpus/library.json into the Library tab"),
                            ("queue", _cmd_queue, "print pending queue rows"),
                            ("add", _cmd_add, "append a request row"),
                            ("poll", _cmd_poll, "process queued requests"),
                            ("serve", _cmd_poll, "mobile song library and queue worker")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--local", action="store_true", help="force the local CSV files")
        sp.set_defaults(func=fn)
        if name == "queue":
            sp.add_argument("--all", action="store_true")
        if name == "add":
            sp.add_argument("title")
            sp.add_argument("artist")
            sp.add_argument("--audio")
            sp.add_argument("--genre", default="")
            sp.add_argument("--mode", choices=intake.MODES, default="Song")
            sp.add_argument("--vocals", default="Auto", choices=TARGET_VOCALS)
            sp.add_argument("--vocal-gender", choices=["male", "female"],
                            help="lead singer (otherwise guessed from pitch by `rb3f vocals`)")
        if name in ("poll", "serve"):
            sp.add_argument("--interval", type=int, default=60)
            if name == "poll":
                sp.add_argument("--once", action="store_true")
            else:
                sp.set_defaults(once=False)
                sp.add_argument("--port", type=int, default=8765)
                sp.add_argument("--lan", action="store_true", help="allow phones on trusted private Wi-Fi (HTTP)")
                sp.add_argument("--connect", action="store_true", help="link this computer to private hosted Songbook")
                sp.add_argument("--open-browser", action="store_true", help="open the --connect pairing link on this PC")
                # removed: installs asked for on Songbook are approved on this PC (`sheets approve`)
                sp.add_argument("--allow-install", action="store_true", help=argparse.SUPPRESS)
                sp.add_argument("--no-worker", action="store_true", help="browse and queue without starting builds")
    ap = sub.add_parser("approve", help="list Songbook install requests, or approve and install one (queue ROW) "
                                        "on the PS3; only this local command can install a Songbook request")
    ap.add_argument("row", nargs="?", type=int, help="queue row of the request (see the list)")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--decline", action="store_true", help="refuse the request for ROW instead of installing it")
    ap.add_argument("--wait", type=float, default=600,
                    help="seconds to wait for another job's console lock before giving up (default 600)")
    ap.add_argument("--local", action="store_true", help="force the local CSV files")
    ap.set_defaults(func=_cmd_approve)
