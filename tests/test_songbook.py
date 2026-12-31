"""Songbook tests use private temporary folders, no network, GPU, Onyx or PS3."""
import io
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from rb3f import catalog, config, intake, runner, sheets
from rb3f.model import Chart, Events, FiveGem, FivePart, Span, VocalNote, VocalPart


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key in ("ROOT", "SONGS", "INPUT", "DIST", "CORPUS", "CONFIG_FILE"):
        monkeypatch.setattr(config, key, tmp_path if key == "ROOT" else tmp_path / key.lower())
    config.INPUT.mkdir()
    c = sheets.make_client(force_local=True, quiet=True)
    c.ensure_layout()
    return c


def audio():
    fp = io.BytesIO()
    with wave.open(fp, "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", ""))
        out.writeframes(bytes(16000))
    fp.seek(0)
    return fp


def chart():
    g = FivePart(diffs={"X": [FiveGem(i*480, 0, lanes) for i, lanes in enumerate(["GR", "R", "GR"])]},
                 solos=[Span(0, 960)])
    v = VocalPart(notes=[VocalNote(0, 240, 64, "private", ""), VocalNote(480, 240, None, "", "#")])
    return Chart(events=Events(0, 1920, 2400), parts={"guitar": g, "vocals": v, "harm2": v})


def test_chart_stats_and_merge(client):
    song = dict(title="Signal", artist="Sun", genre="rock", lyrics_source="file")
    config.save_song("signal", song)
    folder = config.song_dir("signal")
    chart().save(folder / "chart/chart.json")
    config.save_json(folder / "dist/build.json", {
        "shortname": "short", "folder": "OEXAMPLE", "song_id": 1977000123,
        "dta": {"rank": {"guitar": 354, "vocals": 180}, "song": {"vocal_parts": 2}}})
    row, = catalog.records()
    assert row["state"] == "Built" and row["harmony"] and row["seconds"] == 2
    assert row["difficulty"]["guitar"] == 5
    assert row["stats"]["guitar"] == dict(notes=3, unique=2, nps=1.5, solos=1)
    assert row["stats"]["vocals"]["unique"] == 1
    assert row["solo_parts"] == row["busiest"] == ["guitar"]
    assert "private" not in json.dumps(row)
    assert client.sync_library()["added"] == 1
    config.save_json(config.CORPUS / "library.json", [dict(song, shortname="short", folder="OEXAMPLE",
                                                           song_id=1977000123, rank={"guitar": 354})])
    assert client.sync_library()["updated"] == 1
    assert client.sync_library()["unchanged"] == 1
    headers, values = client.backend.read_all("Library")
    record = dict(zip(headers, values))
    assert record["State"] == "Installed" and record["Harmony"] == "Yes" and record["Genre"] == "rock"
    assert record["Distinct (G/B/D/K/V)"] == "2/-/-/-/1"


def test_installed_midi_and_missing_data(client):
    from rb3f.midi_io import write_midi

    path = config.CORPUS / "mid/signal.mid"
    path.parent.mkdir(exist_ok=True, parents=True)
    write_midi(chart(), path)
    song = dict(title="Signal", artist="Sun", mid="corpus/mid/signal.mid", vocal_parts=2)
    row = catalog.enrich(song)
    assert row["stats"]["guitar"]["unique"] == 2 and row["busiest"] == ["guitar"]
    path.write_bytes(b"not a chart")
    fallback = catalog.enrich(song)
    assert fallback["harmony"] and not fallback["busiest"] and "stats" not in fallback


def test_matching_sidecars_and_mp3(client, tmp_path):
    folder = config.INPUT
    alt = folder / "Artist - Signal (Live).wav"
    alt.write_bytes(audio().read())
    assert not sheets.find_audio("Signal", "Artist").path
    assert sheets.find_audio("Signal", "Artist", hint=alt.name).path == alt
    clean = folder / "Artist - Signal.wav"
    clean.write_bytes(audio().read())
    assert sheets.find_audio("Signal", "Artist").path == clean
    (folder / "lyrics.txt").touch()
    assert intake.sidecars(clean)["lyrics"] is None
    clean.with_suffix(".txt").touch()
    assert intake.sidecars(clean)["lyrics"] == str(clean.with_suffix(".txt"))
    assert sheets.find_audio("x", "y", hint="lyrics.txt").path is None
    for hint in ("../outside.wav", str(tmp_path / "outside.wav"), "https://example.com/media.wav"):
        (tmp_path / "outside.wav").touch()
        assert not sheets.find_audio("x", "y", hint=hint).path
    client.add_request("Signal", "Artist", mode="Media")
    result = sheets.process_pending(client, lambda req: pytest.fail("no factory on MP3-only exports"))
    assert result["exported"] == 1 and client.read_queue()[0]["status"] == "Exported"
    from mutagen.mp3 import MP3
    mp3, = (config.DIST / "media").glob("*.mp3")
    assert MP3(mp3).info.length > 0.9
    assert intake.export_mp3(clean, "Signal", "Artist") == mp3


def test_real_ingest_and_runner_bridge(client, monkeypatch):
    src = config.INPUT / "Artist - Signal.wav"
    src.write_bytes(audio().read())
    src.with_suffix(".lyrics.txt").write_text("private", encoding="utf-8")
    src.with_suffix(".jpg").touch()                 # album artwork next to the file: never adopted
    (config.INPUT / "cover.png").touch()
    client.add_request("Signal", "Artist", mode="Song + MP3", genre="rock", target_vocals="2")

    def simulate_stages(slug, start, through, quiet, progress):
        song = config.load_song(slug)
        assert song["genre"] == "rock" and song["target_vocals"] == 2 and song["cover"] is None
        assert not list(config.song_dir(slug).glob("cover.*"))
        assert song["lyrics_source"] == "file" and song["request_origin"] == "queue"
        assert through == "build" and start == "separate" and quiet
        progress("validate")
        dest = config.song_dir(slug) / "dist"
        config.save_json(dest / "build.json", {"pkg_file": "test.pkg", "shortname": "test",
                                               "dta": {"rank": {"vocals": 180}, "song": {"vocal_parts": 2}}})
        (dest / "test.pkg").touch()
        return {"ok": True}

    monkeypatch.setattr(runner, "run", simulate_stages)
    assert sheets.process_pending(client)["built"] == 1
    row, = client.read_queue()
    assert row["status"] == "Built" and ".mp3" in row["qa_summary"]
    assert not client.pending()
    headers, record = client.backend.read_all("Library")
    assert dict(zip(headers, record))["Harmony"] == "Yes"
    assert "private" not in json.dumps(record) + json.dumps(row)


def test_csv_safety_and_concurrent_add(client):
    scan = config.CORPUS / "library.csv"
    scan.write_text("title,artist,shortname\nTrack,Band,original\n")
    other = sheets.make_client(force_local=True, quiet=True)
    other.ensure_layout()
    assert "original" in scan.read_text() and len(other.backend.read_all("Library")) == 1
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: (client if n % 2 else other).add_request(str(n), "Artist"), range(30)))
    assert len({r["title"] for r in client.read_queue()}) == 30


@pytest.fixture
def phone(client):
    pytest.importorskip("flask")
    from rb3f.mobile import create_app
    app = create_app(client, "private-token", worker=False)
    app.testing = True
    return app.test_client()


AUTH = {"Authorization": "Bearer private-token"}


def test_phone_api(client, phone):
    assert phone.get("/").status_code == 200
    assert phone.get("/api/library").status_code == 401
    assert phone.post("/api/queue").status_code == 401
    assert phone.get("/api/cover/test").status_code == 401
    assert phone.get("/api/queue", headers=AUTH).json == []
    rows = [{"title": "First", "artist": "Band"}, {"title": "Next", "artist": "B"}]
    assert phone.post("/api/queue", headers=AUTH, data={"items": json.dumps(rows)}).status_code == 201
    assert len(client.pending()) == 2
    sheets.process_pending(client)
    assert "audio_file" not in phone.get("/api/queue", headers=AUTH).json[0]
    url = "/api/queue/2/retry"
    assert phone.post(url, headers=AUTH, data={"items": json.dumps(rows[1:])}).status_code == 409
    data = {"items": json.dumps(rows[:1]), "audio": (audio(), "../../track.wav"),
            "lyrics": (io.BytesIO(b"private"), "track.txt")}
    assert phone.post(url, headers=AUTH, data=data).status_code == 201
    row = client.read_queue()[0]
    assert row["status"] == "Queued"
    src = (config.INPUT / row["audio_file"]).resolve()
    assert src.is_relative_to(config.INPUT) and src.is_file() and src.with_name("lyrics.txt").exists()
    assert "private" not in phone.get("/api/queue", headers=AUTH).text


@pytest.mark.parametrize("bad", [{"title": " "}, {"title": "=1", "artist": "B"},
                                {"title": "Track", "artist": "B", "audio_file": "bad.wav"}])
def test_phone_rejects_bad_batches(client, phone, bad):
    items = json.dumps([dict(title="First", artist="Me"), bad])
    assert phone.post("/api/queue", headers=AUTH, data={"items": items}).status_code == 400
    assert not client.pending()


def test_missing_audio_just_waits_for_a_file(client, monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: pytest.fail("no outside lookups"))
    client.add_request("Signal", "Artist")
    client.add_request("Speech", "Artist", mode="Media")
    for _ in range(2):
        assert sheets.process_pending(client)["needs_audio"] == 2
    r1, r2 = client.read_queue()
    assert r1["status"] == r2["status"] == "Needs audio" and "reference" not in r1
    assert "Studio reference" not in client.backend.read_all("Request Queue")[0]


def test_old_queue_with_the_retired_reference_column_still_loads(client):
    old = sheets.QUEUE_HEADERS[:12] + ["Studio reference", "Cloud request"]
    link = "https://www.youtube.com/watch?v=" + "e" * 11
    cloud = "12345678-1234-1234-1234-123456789abc"
    row = ["Signal", "Artist", "", "Auto", "", "Needs audio", "waiting", "", "2026-01-01 10:00", "", "", "Song",
           link, cloud]
    path = config.ROOT / "queue.csv"
    path.write_text("", encoding="utf-8")
    client.backend.write_rows("Request Queue", 1, [old, row])
    loaded, = client.read_queue()                   # readable before any upgrade
    assert loaded["cloud_id"] == cloud and loaded["status"] == "Needs audio"
    client.ensure_layout()                          # `sheets setup` / every worker start
    headers = client.backend.read_all("Request Queue")[0]
    assert headers[:13] == sheets.QUEUE_HEADERS and "Studio reference" not in headers
    loaded, = client.read_queue()
    assert loaded["cloud_id"] == cloud and loaded["status"] == "Needs audio" and loaded["mode"] == "Song"
    assert link not in path.read_text(encoding="utf-8-sig")
    client.add_request("Next", "Band")              # new rows line up with the upgraded header
    assert client.read_queue()[1]["title"] == "Next" and client.read_queue()[1]["cloud_id"] == ""
    client.set_status(2, "Queued", "again", expected=loaded)
    assert client.read_queue()[0]["qa_summary"] == "again"


class FakeWorksheet:
    """Records every call; values as the Sheets API would show them."""
    def __init__(self, rows):
        self.rows, self.calls = [list(r) for r in rows], []

    def get_all_values(self):
        self.calls.append("get_all_values")
        return [list(r) for r in self.rows]

    def cell(self, row, col):
        self.calls.append(("cell", row, col))
        return SimpleNamespace(value=self.rows[row - 1][col - 1])

    def delete_columns(self, start, end=None):
        self.calls.append(("delete_columns", start))
        for r in self.rows:
            del r[start - 1]

    def __getattr__(self, name):            # anything else (update, batch_clear, ...) is a write
        def write(*a, **kw):
            self.calls.append((name, a, kw))
        return write


def google_queue(rows):
    import gspread

    backend = sheets.GspreadBackend.__new__(sheets.GspreadBackend)
    backend.gspread, ws = gspread, FakeWorksheet(rows)
    backend._ws = {"Request Queue": ws}
    return backend, ws


def test_google_sheet_loses_only_the_retired_column(monkeypatch):
    pytest.importorskip("gspread")
    old = sheets.QUEUE_HEADERS[:12] + ["Studio reference", "Cloud request"]
    cloud = "12345678-1234-1234-1234-123456789abc"
    backend, ws = google_queue([old, ["Signal", "Artist"] + [""] * 10 + ["link", cloud]])
    c = sheets.SheetClient(backend, mode="google")
    assert c.read_queue()[0]["cloud_id"] == cloud                   # either layout reads by header
    assert c._drop_retired_columns() is True
    writes = [call for call in ws.calls if call != "get_all_values" and call[0] != "cell"]
    assert writes == [("delete_columns", 13)]                         # one API column delete, nothing rewritten
    assert ws.rows[0] == sheets.QUEUE_HEADERS and c.read_queue()[0]["cloud_id"] == cloud
    # a header that changed in the meantime is left alone
    backend, ws = google_queue([old[:12] + ["Studio reference (moved)", "Cloud request"]])
    assert backend.delete_column("Request Queue", 12, "Studio reference") is False
    assert not any(call[0] == "delete_columns" for call in ws.calls if call != "get_all_values")


def test_a_tab_whose_old_column_cannot_go_keeps_its_layout(client, monkeypatch):
    old = sheets.QUEUE_HEADERS[:12] + ["Studio reference", "Cloud request"]
    cloud = "12345678-1234-1234-1234-123456789abc"
    client.backend.write_rows("Request Queue", 1, [old, ["Signal", "Artist"] + [""] * 10 + ["link", cloud]])
    monkeypatch.setattr(client.backend, "delete_column", lambda *a: False)
    client.ensure_layout()
    assert client.backend.read_all("Request Queue")[0] == old          # header not rewritten over the data
    client.add_request("Next", "Band")
    nxt = client.read_queue()[1]
    assert nxt["title"] == "Next" and nxt["mode"] == "Song" and nxt["cloud_id"] == ""
    assert client.read_queue()[0]["cloud_id"] == cloud


def test_embedded_lyrics_and_moved_rows(client):
    from mutagen.id3 import USLT
    from mutagen.wave import WAVE

    src = config.INPUT / "sample.wav"
    src.write_bytes(audio().read())
    w = WAVE(src)
    w.add_tags()
    w.tags.add(USLT(encoding=3, lang="eng", text="private"))
    w.save()
    assert intake.embedded_lyrics(src) == "private"
    client.add_request("Signal", "Sun")
    original, = client.read_queue()
    client.backend.update_cells(client.q_spec.name, [(2, 1, "Changed")])
    with pytest.raises(sheets.SheetsError):
        client.set_status(2, "Built", expected=original)
    assert client.read_queue()[0]["status"] == "Queued"


def test_mobile_cover_and_rejected_uploads(client, phone, monkeypatch):
    from PIL import Image

    photo = io.BytesIO()
    Image.new("RGB", (24, 24)).save(photo, "PNG")
    item = json.dumps([{"title": "Signal", "artist": "Sun"}])
    data = {"items": item, "audio": (audio(), "bad.txt")}
    assert phone.post("/api/queue", headers=AUTH, data=data).status_code == 400
    assert not client.pending()
    data = {"items": item, "audio": (audio(), "../audio.wav"), "cover": (io.BytesIO(photo.getvalue()), "../x.png")}
    assert phone.post("/api/queue", headers=AUTH, data=data).status_code == 201
    src = config.INPUT / client.pending()[0]["audio_file"]
    folder = src.parent
    assert src.name == "track.wav" and folder.parent == config.INPUT / "mobile"
    assert sorted(p.name for p in folder.iterdir()) == ["cover.png", "track.wav", "upload.json"]
    # the requester's uploaded cover is an explicit choice and is used
    assert intake.uploaded_cover(src) == str(folder / "cover.png")

    def stages(slug, **kw):
        assert config.load_song(slug)["cover"] == "cover.png"
        return {"ok": False, "failed": "separate", "stages": {"separate": {"note": "stop"}}}

    monkeypatch.setattr(runner, "run", stages)
    sheets.process_pending(client)
    assert (config.song_dir("signal_sun") / "cover.png").is_file()
    # an image that merely sits next to a recording is not a cover, not even in an upload folder
    (folder / "upload.json").unlink()
    assert intake.uploaded_cover(src) is None
    album = config.song_dir("signal") / "onyx"
    album.mkdir(parents=True)
    (album / "cover.png").write_bytes(photo.getvalue())
    assert phone.get("/api/cover/signal", headers=AUTH).mimetype == "image/jpeg"
    assert phone.get("/api/cover/..", headers=AUTH).status_code == 404


def test_duplicate_upload_does_not_replace_a_project(client, monkeypatch):
    source = config.INPUT / "track.wav"
    source.write_bytes(audio().read())
    from rb3f.audio.ingest import new_song
    slug = new_song(str(source), "Day", "Morning")
    source.write_bytes(b"other recording")
    monkeypatch.setattr(runner, "run", lambda *a, **kw: pytest.fail("wrong project"))
    # a project the queue did not create is never continued or re-ingested
    result = runner.run_request("Day", "Morning", str(source))
    assert result["status"] == "Error" and "left unchanged" in result["qa_summary"]
    assert (config.song_dir(slug) / "audio/source.wav").read_bytes() == audio().read()
    # one the queue created is continued, but not with a different recording
    song = config.load_song(slug)
    config.save_song(slug, dict(song, request_origin="queue"))
    result = runner.run_request("Day", "Morning", str(source))
    assert result["status"] == "Error" and "another recording" in result["qa_summary"]
    assert (config.song_dir(slug) / "audio/source.wav").read_bytes() == audio().read()


def test_mobile_playtests_are_bound_to_the_chart_without_lyrics(client, phone):
    from rb3f.vocals.check import vocals_hash
    from rb3f import playtests
    config.save_song("signal", dict(title="Signal", artist="Sun"))
    folder = config.song_dir("signal")
    ch = chart()
    ch.save(folder / "chart/chart.json")
    config.save_json(folder / "dist/build.json", {"shortname": "short", "folder": "OEXAMPLE"})
    digest = vocals_hash(ch)
    report = {"source": "chart", "chart_vocals_hash": digest, "windows": [{"t0": 0, "flags": ["private"]}],
              "playability": {"octave_folded_voiced_recall": .75, "voiced_without_note_s": .25,
                              "talky_s": .12, "voiced_s": 1., "secret": "private"}}
    dest = folder / "qa/vocals_compare/current/check.json"
    config.save_json(dest, report)
    song, = phone.get("/api/library", headers=AUTH).json["songs"]
    assert "private" not in json.dumps(song)
    assert song["quality"]["review_times"] == [0]
    assert song["revision"] == digest
    flag = dict(song=song["play_id"], revision=digest, at_s=1, part="vocals", issue="late")
    url = "/api/playtests/" + song["play_id"]
    assert phone.post(url, json=flag).status_code == 401
    for overrides in [dict(issue="lyrics"), dict(part=None), dict(at_s=True), dict(at_s=3000), dict(text="private")]:
        assert phone.post(url, json={**flag, **overrides}, headers=AUTH).status_code == 400
    assert phone.post(url, json=flag, headers=AUTH).status_code == 200
    actual, = playtests.for_song(folder)
    assert actual == {k:v for k,v in flag.items() if k != "song"}
    assert [actual] == phone.get(url, headers=AUTH).json
    ch.parts["vocals"].notes[0] = VocalNote(0, 240, 65, "private", "")
    ch.save(folder / "chart/chart.json")
    updated, = phone.get("/api/library", headers=AUTH).json["songs"]
    assert updated["play_id"] == song["play_id"] and "quality" not in updated
    assert phone.post(url, json=flag, headers=AUTH).status_code == 409


# ----------------------------------------------------------------------------- one song, one folder
def built_song(slug, title, artist, song_id, arranged=False, installed=False):
    """A finished factory project (possibly hand-arranged) with a validated build."""
    sd = config.song_dir(slug)
    stages = {k: {"done": True} for k in ("new", "separate", "chart", "validate", "build")}
    config.save_song(slug, {"slug": slug, "title": title, "artist": artist, "song_id": song_id, "stages": stages})
    config.save_json(sd / "qa/report.json", {"ok": True, "errors": []})
    (sd / "dist").mkdir(parents=True)
    (sd / "dist" / f"{slug}.pkg").write_bytes(b"pkg")
    config.save_json(sd / "dist/build.json", {"slug": slug, "pkg_file": f"{slug}.pkg", "shortname": slug,
                                              "folder": "O" + slug.upper(), "song_id": song_id, "magma": "require"})
    if arranged:
        (sd / "chart").mkdir()
        (sd / "chart/notes_guitar.md").write_text("bars 1-8: hand-arranged", encoding="utf-8")
    if installed:
        config.save_json(config.CORPUS / "library.json", [{"title": title, "artist": artist, "shortname": slug,
                                                            "folder": "O" + slug.upper(), "song_id": song_id}])
    return sd


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("installed", [False, True])
def test_duplicate_request_links_to_the_existing_song(client, monkeypatch, installed):
    sd = built_song("tidesong", "Tide Song", "The Band", 1950000042, arranged=True, installed=installed)
    before = snapshot(sd)
    (config.INPUT / "The Band - Tide Song.wav").write_bytes(audio().read())
    monkeypatch.setattr(runner, "run", lambda *a, **kw: pytest.fail("an existing song is never rebuilt"))
    allocated = []
    from rb3f import ps3
    monkeypatch.setattr(ps3, "allocate_song_id", lambda *a, **kw: allocated.append(1) or 1950000099)
    client.add_request("Tide Song", "The Band")
    client.add_request("tide song", "the band")             # the same song asked for twice
    client.add_request("Tide Song", "")                      # and by title only
    counts = sheets.process_pending(client)
    assert counts["linked"] == 3 and counts["built"] == 0
    rows = client.read_queue()
    want = "Installed" if installed else "Built"
    assert [r["status"] for r in rows] == [want] * 3 and {r["shortname"] for r in rows} == {"tidesong"}
    assert sorted(p.name for p in config.SONGS.iterdir()) == ["tidesong"]      # no second folder
    assert snapshot(sd) == before and not allocated                              # nothing overwritten, no new ID


def test_request_for_a_song_in_progress_waits_without_touching_it(client, monkeypatch):
    sd = config.song_dir("draft")
    config.save_song("draft", {"slug": "draft", "title": "Draft Tune", "artist": "Me", "stages": {"new": {"done": True}}})
    (sd / "chart").mkdir()
    (sd / "chart/review.md").write_text("bar 12: fix", encoding="utf-8")
    before = snapshot(sd)
    (config.INPUT / "Me - Draft Tune.wav").write_bytes(audio().read())
    monkeypatch.setattr(runner, "run", lambda *a, **kw: pytest.fail("the owner's song is not the queue's to run"))
    # a request that also asks for settings changes none of them
    client.add_request("Draft Tune", "Me", target_vocals="2", vocal_gender="female", genre="rock")
    for _ in range(2):
        assert sheets.process_pending(client)["linked"] == 1
    row, = client.read_queue()
    assert row["status"] == "Queued" and row["qa_summary"] == sheets.LINKED_WAITING
    assert snapshot(sd) == before and sorted(p.name for p in config.SONGS.iterdir()) == ["draft"]
    # nor does the pipeline bridge when called directly (only `request_origin: queue` projects run)
    result = runner.run_request({"title": "Draft Tune", "artist": "Me", "audio_path": "", "target_vocals": 2,
                                 "vocal_gender": "female", "genre": "rock", "slug": "draft"})
    assert result["status"] == "Error" and "left unchanged" in result["qa_summary"]
    assert snapshot(sd) == before


def test_request_for_a_console_song_links_to_it(client, monkeypatch):
    config.save_json(config.CORPUS / "library.json", [{"title": "Old Hit", "artist": "Legends", "shortname": "oldhit",
                                                        "folder": "PACK1", "song_id": 77}])
    monkeypatch.setattr(runner, "run", lambda *a, **kw: pytest.fail("already on the console"))
    client.add_request("Old Hit", "Legends")
    client.add_request("Old Hit", "")
    assert sheets.process_pending(client)["linked"] == 2
    a, b = client.read_queue()
    assert a["status"] == b["status"] == "Installed"
    assert a["qa_summary"] == sheets.ON_PS3 and b["qa_summary"] == sheets.ON_PS3_TITLE_ONLY
    assert not config.SONGS.exists() or not list(config.SONGS.iterdir())


def test_songs_that_slugify_alike_get_their_own_folders(client, monkeypatch):
    built_song("helloworld", "Hello World", "", 1950000001)
    # "HelloWorld" is another song with the same slug: it gets a fresh folder
    assert catalog.factory_songs("HelloWorld") == [] and catalog.factory_songs("hello, world!") == ["helloworld"]
    assert catalog.unique_slug("HelloWorld") == "helloworld_2"
    # titles with no Latin letters all slugify to "song"; long titles share their first 40 letters
    assert catalog.unique_slug("東京") == "song"
    config.song_dir("song").mkdir()
    assert catalog.unique_slug("大阪") == "song_2"
    long_a = "A" * 50
    config.song_dir(config.slugify(long_a)).mkdir(parents=True)
    assert catalog.unique_slug(long_a + " B") != config.slugify(long_a)
    seen = []

    def stages(slug, **kw):
        seen.append(slug)
        return {"ok": False, "failed": "separate", "stages": {"separate": {"note": "stop"}}}

    monkeypatch.setattr(runner, "run", stages)
    (config.INPUT / "HelloWorld.wav").write_bytes(audio().read())
    client.add_request("HelloWorld", "", audio_file="HelloWorld.wav")
    sheets.process_pending(client)
    assert seen == ["helloworld_2"] and config.load_song("helloworld")["title"] == "Hello World"
    assert config.load_song("helloworld_2")["title"] == "HelloWorld"


def test_two_requests_for_one_new_song_share_one_folder(client, monkeypatch):
    (config.INPUT / "Pair - Twin.wav").write_bytes(audio().read())
    runs = []

    def stages(slug, start, **kw):
        runs.append((slug, start))
        if len(runs) == 1:                      # the first request stops early (e.g. GPU busy)
            return {"ok": False, "failed": "separate", "stages": {"separate": {"note": "busy"}}}
        config.save_json(config.song_dir(slug) / "qa/report.json", {"ok": True, "errors": []})
        for stage in ("separate", "chart", "validate", "build"):
            config.mark_stage(slug, stage)
        config.save_json(config.song_dir(slug) / "dist/build.json",
                         {"slug": slug, "pkg_file": "twin.pkg", "shortname": "twin", "magma": "require"})
        (config.song_dir(slug) / "dist/twin.pkg").touch()
        return {"ok": True}

    monkeypatch.setattr(runner, "run", stages)
    client.add_request("Twin", "Pair")
    client.add_request("Twin", "Pair")
    sheets.process_pending(client)
    assert runs == [("twin_pair", "separate"), ("twin_pair", "separate")]    # the second continued the first
    assert [r["status"] for r in client.read_queue()] == ["Error", "Built"]
    client.add_request("Twin", "Pair")
    assert sheets.process_pending(client)["linked"] == 1 and len(runs) == 2
    assert sorted(p.name for p in config.SONGS.iterdir()) == ["twin_pair"]


def test_lyrics_txt_next_to_a_single_recording(client, tmp_path):
    from rb3f.audio.ingest import new_song

    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "take.wav").write_bytes(audio().read())
    (alone / "lyrics.txt").write_text("la la", encoding="utf-8")
    slug = new_song(str(alone / "take.wav"), "Alone", "Solo")
    assert config.load_song(slug)["lyrics_source"] == "file"
    assert (config.song_dir(slug) / "lyrics.txt").read_text(encoding="utf-8") == "la la"
    shared = tmp_path / "shared"
    shared.mkdir()
    for name in ("one.wav", "two.wav"):
        (shared / name).write_bytes(audio().read())
    (shared / "lyrics.txt").write_text("la la", encoding="utf-8")
    slug = new_song(str(shared / "one.wav"), "One", "Duo")
    assert config.load_song(slug)["lyrics_source"] == "none"          # never another track's lyrics
    (tmp_path / "given.txt").write_text("na na", encoding="utf-8")
    slug = new_song(str(shared / "two.wav"), "Two", "Duo", lyrics=str(tmp_path / "given.txt"))
    assert (config.song_dir(slug) / "lyrics.txt").read_text(encoding="utf-8") == "na na"


def test_pace_uses_real_tempo_sustain_and_both_difficulties():
    from rb3f.model import DrumGem, DrumPart

    # At 120 then 60 bpm the four attacks land on 0, 0.5, 1.0 and 2.0 seconds.
    # The chord rings through the second hit. Gaps after release are 0, .25 and 1.
    guitar = FivePart(diffs={"X": [FiveGem(960, 0, "R"), FiveGem(480, 0, "R"),
                                   FiveGem(0, 720, "GR"), FiveGem(1440, 0, "G")],
                            "H": [FiveGem(0, 480, "R"), FiveGem(1440, 0, "G")]})
    drums = DrumPart(diffs={"X": [DrumGem(0, "KR"), DrumGem(0, "Y"), DrumGem(480, "K")]})
    vocal = VocalPart(notes=[VocalNote(0, 720, 62, "private")])
    c = Chart(tempo_map=[[0, 120], [960, 60]], events=Events(0, 5280, 5760),
              parts={"guitar": guitar, "drums": drums, "vocals": vocal})
    result = catalog.chart_stats(c)["pace"]
    assert result["guitar"]["X"] == dict(nps=0.4, idle_ms=417, run_nps=0.8, burst=2, at_s=0)
    assert result["guitar"]["H"] == dict(nps=0.2, idle_ms=1500, run_nps=0.4, burst=1, at_s=0)
    assert result["drums"]["X"]["burst"] == 2 and result["drums"]["X"]["idle_ms"] == 500
    assert result["vocals"]["X"]["idle_ms"] is None and "H" not in result["vocals"]
    assert "private" not in json.dumps(result)


def test_pace_rolling_window_without_bin_or_boundary_errors(client):
    from rb3f.midi_io import write_midi

    # A later dense passage straddles both 5- and 10-second boundaries.
    times = [0, 4.875, 5, 5.25, 5.5, 5.75, 9.875, 10, 10.125, 10.25, 10.5]
    guitar = FivePart(diffs={"X": [FiveGem(round(t*960), 0, "G") for t in times]})
    c = Chart(parts={"guitar": guitar}, events=Events(0, 12000, 12480))
    pace = catalog.chart_stats(c)["pace"]["guitar"]["X"]
    assert (pace["at_s"], pace["burst"], pace["run_nps"]) == (5.25, 5, 1.2)  # earliest of three tied runs
    # A metadata-only scan can find an existing local chart by the folder + shortname pair.
    mid = config.CORPUS / "mid/EXAMPLE__signal.mid"
    mid.parent.mkdir(parents=True, exist_ok=True)
    write_midi(c, mid)
    assert catalog.enrich({"folder": "EXAMPLE", "shortname": "signal"})["pace"]["guitar"]["X"] == pace
    assert "pace" not in catalog.enrich({"folder": "OTHER", "shortname": "signal"})


def test_installed_song_precedes_an_unfinished_request(client):
    config.save_song("first", {"title": "Tidé Song", "artist": "Sun & Rain", "request_origin": "queue"})
    config.save_json(config.CORPUS / "library.json", [
        {"title": "TIDE song!", "artist": "Sun and Rain", "shortname": "same", "folder": "PACK"}])
    assert catalog.link_request("Tide Song", "Sun & Rain").installed
    config.save_song("first", {"title": "Tidé Song", "artist": "Another", "request_origin": "queue"})
    assert catalog.link_request("Tide Song").kind == "ambiguous"
    assert catalog.link_request("Tide Song", "Another").kind == "resume"
