"""Sheets control plane tests: in-memory fake backend, no network."""
import csv
import struct
import wave
from pathlib import Path

import pytest

from rb3f import config, sheets
from rb3f.queue_local import LocalBackend, TabSpec
from rb3f.sheets import SheetClient, find_audio, rank_to_tier


class FakeBackend:
    def __init__(self):
        self.tabs, self.specs, self.calls = {}, {}, []

    def ensure_tab(self, spec: TabSpec):
        self.specs[spec.name] = spec
        rows = self.tabs.setdefault(spec.name, [])
        if not rows:
            rows.append(list(spec.headers))
        else:
            rows[0] = list(spec.headers)

    def read_all(self, tab):
        return [list(r) for r in self.tabs[tab]]

    def write_rows(self, tab, first_row, rows):
        self.calls.append("write")
        t = self.tabs[tab]
        for i, r in enumerate(rows):
            r = ["" if v is None else str(v) for v in r]
            idx = first_row - 1 + i
            if idx < len(t):
                t[idx] = r
            else:
                t.append(r)

    def update_cells(self, tab, updates):
        self.calls.append("cells")
        for r, c, v in updates:
            row = self.tabs[tab][r - 1]
            row += [""] * (c - len(row))
            row[c - 1] = str(v)


@pytest.fixture
def client(tmp_path, monkeypatch):
    # process_pending links a request to an existing song (songs/ or the console inventory):
    # keep the factory's real folders out of these tests
    monkeypatch.setattr(config, "SONGS", tmp_path / "songs")
    monkeypatch.setattr(config, "CORPUS", tmp_path / "corpus")
    c = SheetClient(FakeBackend())
    c.ensure_layout()
    return c


REC = {"shortname": "Complicated", "title": "Complicated", "artist": "Avril Lavigne", "album": "Let Go", "year": 2002,
       "song_id": 1123300647, "vocal_parts": 2, "author": None, "folder": "O1AVRIL",
       "rank": {"guitar": 139, "bass": 135, "drum": 124, "keys": 0, "vocals": 175, "band": 165}}


def test_layout(client):
    b = client.backend
    assert b.tabs["Library"][0][:3] == ["Song Title", "Artist", "Album"]
    assert b.tabs["Library"][0][16:20] == ["Genre", "Harmony", "Busiest", "Solos"]
    assert len(b.tabs["Library"][0]) == len(client.lib_spec.widths)
    q = b.specs["Request Queue"]
    assert q.headers[6:9] == ["QA Summary", "Shortname", "Updated"]
    assert q.dropdowns["Mode"] == ("Song", "Song + MP3", "Media")
    assert q.dropdown_col == "Status" and q.dropdown_values == sheets.STATUSES
    assert q.frozen_rows == 1 and q.widths and q.cf_rules
    assert {"Installed", "Built", "Exported"} <= set(sheets.STATUSES)
    # repair: damaged header is rewritten, data untouched
    b.tabs["Request Queue"][0][0] = "wrong"
    b.tabs["Request Queue"].append(["x"] + [""] * 8)
    client.ensure_layout()
    assert b.tabs["Request Queue"][0][0] == "Song Title" and b.tabs["Request Queue"][1][0] == "x"


def test_tiers():
    assert rank_to_tier(0, "guitar") is None
    assert rank_to_tier(1, "guitar") == 0
    assert rank_to_tier(139, "guitar") == 0
    assert rank_to_tier(145, "guitar") == 1
    assert rank_to_tier(500, "drum") == 6


def test_library_upsert_idempotent(client):
    r = client.sync_library([REC])
    assert r["added"] == 1
    row = client.backend.tabs["Library"][1]
    assert row[6:11] == ["\u2713", "\u2713", "\u2713", "\u2717", "2"]
    assert row[11] == "0/0/0/-/1" and row[12] == "PS3-Existing"
    client.backend.calls.clear()
    r = client.sync_library([REC])
    assert r["added"] == r["updated"] == 0 and client.backend.calls == []
    r = client.sync_library([{**REC, "album": "Changed"}])
    assert r["updated"] == 1 and len(client.backend.tabs["Library"]) == 2
    assert client.backend.tabs["Library"][1][2] == "Changed"
    # match by song id when shortname differs
    r = client.sync_library([{**REC, "shortname": "", "album": "Changed"}])
    assert len(client.backend.tabs["Library"]) == 2


def test_factory_rows_protected_and_archive(client):
    client.archive_installed({"title": "Mine", "artist": "Me", "shortname": "mine", "song_id": 1950000001, "vocal_parts": 1,
                              "rank": {"guitar": 200}})
    t = client.backend.tabs["Library"]
    assert t[1][12] == "Factory"
    client.sync_library([{**REC, "shortname": "mine", "title": "Other"}])
    assert client.backend.tabs["Library"][1][0] == "Mine"
    client.archive_installed({"title": "Mine", "artist": "Me", "shortname": "mine", "album": "A"})
    assert len(client.backend.tabs["Library"]) == 2 and client.backend.tabs["Library"][1][2] == "A"


def _add(client, title, artist, **kw):
    return client.add_request(title, artist, **kw)


def test_queue_transitions(client):
    r1 = _add(client, "Song A", "Art A")
    r2 = _add(client, "Song B", "Art B", target_vocals="2")
    q = client.read_queue()
    assert [x["title"] for x in q] == ["Song A", "Song B"] and q[1]["target_vocals"] == "2"
    assert len(client.pending()) == 2
    client.set_status(r1, "Separating", qa_summary="stems")
    client.set_status(r1, "Installed", shortname="songa")
    row = client.read_queue()[0]
    assert (row["status"], row["shortname"], row["qa_summary"]) == ("Installed", "songa", "stems")
    assert row["updated"]
    assert [x["row_id"] for x in client.pending()] == [r2]
    with pytest.raises(ValueError):
        client.set_status(r2, "Bogus")


def _tone(path: Path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes(struct.pack("<h", 0) * 800)


def test_find_audio(tmp_path):
    from mutagen.wave import WAVE
    lib = tmp_path / "lib"; lib.mkdir()
    # tagged file with an unhelpful name
    f1 = lib / "track07.wav"; _tone(f1)
    w = WAVE(str(f1)); w.add_tags(); 
    from mutagen.id3 import TIT2, TPE1
    w.tags.add(TIT2(encoding=3, text="Complicated")); w.tags.add(TPE1(encoding=3, text="Avril Lavigne")); w.save()
    # filename-only matches
    f2 = lib / "Queen - Bohemian Rhapsody.wav"; _tone(f2)
    (lib / "sub").mkdir(); f3 = lib / "sub" / "01 Complicated (Live) - Someone Else.wav"; _tone(f3)
    (lib / "notes.txt").write_text("x")
    d = [lib]
    m = find_audio("Complicated", "Avril Lavigne", dirs=d)
    assert m.path == f1 and "tags" in m.explanation
    m = find_audio("bohemian rhapsody", "queen", dirs=d)
    assert m.path == f2 and "filename" in m.explanation
    m = find_audio("Bohemian Rhapsody", "Metallica", dirs=d)
    assert m.path is None and "no audio file" in m.explanation and str(lib) in m.explanation
    m = find_audio("Nonexistent Song", "Nobody", dirs=d)
    assert m.path is None
    # explicit hint wins, by absolute path and by bare name; bad hint fails
    assert find_audio("zzz", "zzz", hint=str(f2), dirs=d).path == f2
    assert find_audio("zzz", "zzz", hint="01 Complicated (Live) - Someone Else.wav", dirs=d).path == f3
    assert find_audio("Complicated", "Avril Lavigne", hint="missing.wav", dirs=d).path is None


def test_poll_flow(client, tmp_path):
    lib = tmp_path / "lib"; lib.mkdir()
    _tone(lib / "Queen - Bohemian Rhapsody.wav")
    _add(client, "Bohemian Rhapsody", "Queen")
    _add(client, "Missing Song", "Nobody")
    seen = []

    def proc(req):
        seen.append(req)
        req["progress"]("Charting", "working")
        return {"ok": True, "slug": "bohemian", "shortname": "bohemian", "qa_summary": "all good"}

    c = sheets.process_pending(client, proc, say=lambda *_: None, dirs=[lib])
    assert c["built"] == 1 and c["needs_audio"] == 1 and c["installed"] == 0
    q = {r["title"]: r for r in client.read_queue()}
    assert q["Bohemian Rhapsody"]["status"] == "Built" and q["Bohemian Rhapsody"]["shortname"] == "bohemian"
    assert q["Missing Song"]["status"] == "Needs audio" and "Nobody" in q["Missing Song"]["qa_summary"]
    assert seen[0]["target_vocals"] is None and seen[0]["audio_path"].endswith("Bohemian Rhapsody.wav")
    assert client.backend.tabs["Library"][1][12] == "Factory"
    # needs-audio row is retried; once audio appears it is processed, and a no-op poll writes nothing
    before = list(client.backend.calls)
    sheets.process_pending(client, proc, say=lambda *_: None, dirs=[lib])
    assert client.backend.calls == before
    _tone(lib / "Missing Song - Nobody.wav")
    sheets.process_pending(client, proc, say=lambda *_: None, dirs=[lib])
    assert {r["title"]: r["status"] for r in client.read_queue()}["Missing Song"] == "Built"


def test_poll_runner_missing_and_errors(client, tmp_path):
    lib = tmp_path / "lib"; lib.mkdir()
    _tone(lib / "A - B.wav")
    _add(client, "A", "B")
    msgs = []
    def unavailable(req):
        raise sheets.RunnerUnavailable("not available")
    sheets.process_pending(client, unavailable, say=msgs.append, dirs=[lib])
    st = client.read_queue()[0]["status"]
    assert any("unavailable" in m for m in msgs)
    assert st == "Queued"
    def boom(req): raise RuntimeError("kaput")
    sheets.process_pending(client, boom, say=lambda *_: None, dirs=[lib])
    row = client.read_queue()[0]
    assert row["status"] == "Error" and "kaput" in row["qa_summary"]


def test_local_backend_roundtrip_and_fallback(tmp_path, monkeypatch, capsys):
    lb = LocalBackend({"Library": tmp_path / "library.csv", "Request Queue": tmp_path / "queue.csv"})
    c = SheetClient(lb)
    c.ensure_layout()
    c.sync_library([REC])
    n = c.add_request("T", "A")
    c.set_status(n, "Needs audio", qa_summary="x, \"y\"")
    c2 = SheetClient(LocalBackend({"Library": tmp_path / "library.csv", "Request Queue": tmp_path / "queue.csv"}))
    c2.ensure_layout()
    assert c2.read_queue()[0]["qa_summary"] == 'x, "y"'
    assert c2.sync_library([REC])["unchanged"] == 1
    with open(tmp_path / "library.csv", encoding="utf-8-sig") as f:
        assert next(csv.reader(f))[0] == "Song Title"
    # factory falls back with one clear line
    monkeypatch.setattr(sheets._cfg, "ROOT", tmp_path)
    monkeypatch.setattr(sheets._cfg, "CORPUS", tmp_path)
    cl = sheets.make_client({"google_sheets": {"enabled": True, "spreadsheet_id": "abc",
                                               "credentials_file": "nope.json"}})
    out = capsys.readouterr().out
    assert cl.mode == "local" and out.count("\n") == 1 and "credentials file not found" in out
