"""Songbook tests use private temporary folders, no network, GPU, Onyx or PS3."""
import io
import json
import wave
from concurrent.futures import ThreadPoolExecutor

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
    src.with_suffix(".jpg").touch()
    client.add_request("Signal", "Artist", mode="Song + MP3", genre="rock", target_vocals="2")

    def simulate_stages(slug, start, through, quiet, progress):
        song = config.load_song(slug)
        assert song["genre"] == "rock" and song["target_vocals"] == 2 and song["cover"] == "cover.jpg"
        assert song["lyrics_source"] == "file"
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


def test_reference_ranking_and_missing_audio_flow(client, monkeypatch):
    from rb3f import references

    def result(channel, name, video_id):
        return {"snippet": {"channelTitle": channel, "title": name}, "id": {"videoId": video_id}}

    other = [result("Not the Artist", "Signal", "a" * 11), result("Artist", "Signal (Live)", "b" * 11),
             result("ArtistVEVO", "Artist - Signal (Official Video)", "c" * 11)]
    assert references.choose_reference("Signal", "Artist", other) == ""
    other += [result("ArtistVEVO", "Artist - Signal (Official Audio)", "d" * 11),
              result("Artist - Topic", "Signal", "e" * 11)]
    calls = []
    def search(req, timeout):
        calls.append(req.full_url)
        return io.BytesIO(json.dumps({"items": other}).encode())

    references.lookup.cache_clear()
    monkeypatch.setenv("WALDO_YOUTUBE_API_KEY", "test-key")
    monkeypatch.setattr(references.urllib.request, "urlopen", search)
    client.add_request("Signal", "Artist")
    client.add_request("Speech", "Artist", mode="Media")
    for _ in range(2):
        assert sheets.process_pending(client)["needs_audio"] == 2
    r1, r2 = client.read_queue()
    assert len(calls) == 1 and calls[0].startswith("https://www.googleapis.com/youtube/v3/search?")
    assert r1["reference"].endswith("e" * 11) and not r2["reference"]
    assert "test-key" not in str(r1)
    references.lookup.cache_clear()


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


def test_mobile_cover_and_rejected_uploads(client, phone):
    from PIL import Image

    photo = io.BytesIO()
    Image.new("RGB", (24, 24)).save(photo, "PNG")
    item = json.dumps([{"title": "Signal", "artist": "Sun"}])
    data = {"items": item, "audio": (audio(), "bad.txt")}
    assert phone.post("/api/queue", headers=AUTH, data=data).status_code == 400
    assert not client.pending()
    data = {"items": item, "audio": (audio(), "audio.wav"), "cover": (io.BytesIO(photo.getvalue()), "cover.png")}
    assert phone.post("/api/queue", headers=AUTH, data=data).status_code == 201
    folder = (config.INPUT / client.pending()[0]["audio_file"]).parent
    assert (folder / "cover.png").exists()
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
