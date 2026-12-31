"""Offline Songbook rehearsal. No PS3 traffic or copyrighted media."""
import io
import json
import time
import wave
from types import SimpleNamespace
from functools import partial

import pytest

from rb3f import build, config, drive, ps3, runner, sheets

pytest.importorskip("flask")
from rb3f import connected, mobile

JOB = "12345678-1234-1234-1234-123456789abc"
TITLE = "Let It Grow"
SLUG = "letitgrow"
AUTH = {"Authorization": "Bearer test", "Origin": connected.ORIGIN}


@pytest.fixture
def home(tmp_path, monkeypatch):
    for key in ("ROOT", "INPUT", "CORPUS", "SONGS", "DIST", "CONFIG_FILE"):
        monkeypatch.setattr(config, key, tmp_path if key == "ROOT" else tmp_path / key.lower())
    client = sheets.make_client(force_local=True, quiet=True)
    client.ensure_layout()
    console = ps3.LocalConsole(tmp_path / "fake")
    monkeypatch.setattr(connected, "console", lambda: console)
    app = mobile.create_app(client, "test", worker=True, connect=True, allow_install=True)
    app.testing = True
    return app.test_client(), client, console


def submit(tab):
    fields = {"items":json.dumps([{"title":TITLE}]), "cloud_id":JOB}
    return tab.post("/api/link/import", data=fields, headers=AUTH)


def test_private_pairing_idempotency_and_title_only_without_audio(home):
    tab, client, console = home
    assert tab.get("/api/link").status_code == 401
    assert "Access-Control-Allow-Origin" not in tab.options("/api/link", headers={"Origin":"https://other.test"}).headers
    assert tab.options("/api/link/import", headers=AUTH).headers["Access-Control-Allow-Origin"] == connected.ORIGIN
    assert submit(tab).json["added"] == 1
    assert submit(tab).json["added"] == 0
    assert sheets.process_pending(client)["needs_audio"] == 1
    report = tab.get("/api/link?library=1", headers=AUTH).json
    assert report["console"] == "At XMB" and report["rows"][0]["status"] == "Needs audio"
    assert str(config.ROOT) not in json.dumps(report)
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 409
    assert console.http_log == ["/cpursx.ps3"]


def test_title_only_declines_multiple_recordings(home):
    _, client, _ = home
    config.INPUT.mkdir()
    for band in ("North","East"):
        (config.INPUT / f"{band} - {TITLE}.wav").touch()
    assert sheets.find_audio(TITLE, "").path is None
    assert sheets.find_audio(TITLE, "North").path.name.startswith("North")


def test_hosted_retry_updates_same_job_and_rejects_late_writes(home):
    tab, client, _ = home
    submit(tab)
    sheets.process_pending(client)
    original, = client.read_queue()
    next_id = JOB[:-1] + "d"
    data = {"items": json.dumps([{"title": TITLE}]), "previous": JOB, "cloud_id": next_id,
            "audio": (io.BytesIO(b"sample"), "track.wav")}
    assert tab.post("/api/link/import", data=data, headers=AUTH).status_code == 201
    current, = client.read_queue()
    assert current["cloud_id"] == next_id and current["status"] == "Queued"
    assert (config.INPUT / current["audio_file"]).read_bytes() == b"sample"
    client.set_status(current["row_id"], "Error", expected=current)
    data = {"items": json.dumps([{"title": TITLE}]), "previous": next_id, "cloud_id": JOB[:-1] + "e"}
    assert tab.post("/api/link/import", data=data, headers=AUTH).status_code == 201
    after, = client.read_queue()
    assert after["row_id"] == original["row_id"] and after["audio_file"] == current["audio_file"]
    with pytest.raises(sheets.SheetsError):
        client.set_status(current["row_id"], "Built", expected=current)


def test_long_history_reports_every_song(home):
    tab, client, _ = home
    client.add_requests([{"title": str(i), "cloud_id": f"{i:08d}" + JOB[8:]} for i in range(502)])
    ids = [item["cloud_id"] for _ in range(2) for item in tab.get("/api/link", headers=AUTH).json["rows"]]
    assert len(set(ids)) == 502


def test_authorized_drive_fetch(home, monkeypatch):
    tab, client, console = home
    submit(tab)
    assert sheets.process_pending(client)["needs_audio"] == 1
    config.CONFIG_FILE.write_text("drive_folder_id: folder\n")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as fp:
        fp.setparams((1, 2, 8000, 0, "NONE", ""))
        fp.writeframes(bytes(16000))
    files = [dict(id="id1",name="Cast - Let It Grow.wav"), dict(id="id2",name="Cast - Let It Grow.lyrics.txt"),
             dict(id="id3",name="Cast - Let It Grow.jpg"), dict(id="id4",name="Cast - Let It Grow (Live).wav")]
    assert drive.select(files, TITLE, "Other") == []
    assert drive.select(files + [files[0]], TITLE, "") == []
    class Response:
        def __init__(self, value):
            self.value = value
        def json(self):
            return {"files":files}
        def raise_for_status(self):
            pass
        def iter_content(self, size):
            yield audio.getvalue() if self.value == "id1" else self.value.encode()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    class Drive:
        def get(self, url, params, **kw):
            assert url.startswith(drive.API)
            if url == drive.API:
                assert params["q"] == "'folder' in parents and trashed = false"
            return Response(url.split("/")[-1])
    monkeypatch.setattr(drive, "fetch", partial(drive.fetch, session=Drive()))
    monkeypatch.setattr(runner, "run", partial(stage_fixture, expected_artist="Cast"))
    assert sheets.process_pending(client)["built"] == 1
    project = config.song_dir(SLUG)
    assert (project / "audio/source.wav").read_bytes() == audio.getvalue()
    assert (project / "lyrics.txt").read_bytes() == b"id2"
    assert (project / "cover.jpg").read_bytes() == b"id3"
    assert console.http_log == []


class FixturePackage:
    """Only the PKG reader is substituted. Waldo's transfer, install and inventory checks run."""
    content_id = "UP8802-BLUS30463_00-OTEST"
    def __init__(self, path):
        self.f = path.open("rb")

    def items(self):
        return [{"name":"USRDIR/OTEST/songs/songs.dta", "offset":0, "size":len(self.f.read()),
                 "overwrite":True, "is_dir":False}]

    def read_data(self, offset, length):
        self.f.seek(offset)
        return self.f.read(length)


def stage_fixture(slug, expected_artist="Unknown Artist", **kw):
    assert kw["through"] == "build" and kw["start"] == "separate"
    sd = config.song_dir(slug)
    assert (sd / "audio/decoded.wav").is_file()
    assert config.load_song(slug)["artist"] == expected_artist
    raw = b'(letitgrow (name "Let It Grow") (artist "Cast") (song_id 1950000001) (rank (guitar 150)))'
    config.save_json(sd / "qa/report.json", {"ok":True,"errors":[]})
    config.mark_stage(slug, "validate")
    config.mark_stage(slug, "build")
    dist = sd / "dist"
    dist.mkdir()
    pkg = dist / f"{slug}.pkg"
    pkg.write_bytes(raw)
    config.save_json(dist / "build.json",dict(slug=slug, pkg_file=pkg.name, shortname=slug, song_id=1950000001,
                     folder="OTEST", magma="require", sha256=build.sha256_file(pkg), pkg_size=len(raw)))
    return {"ok":True}


@pytest.mark.parametrize("scenario",["ok","hard errors","game running","tamper","disabled"])
def test_let_it_grow_to_simulated_console(home, monkeypatch, scenario):
    tab, client, console = home
    submit(tab)
    config.INPUT.mkdir()
    with wave.open(str(config.INPUT / f"{TITLE}.wav"), "wb") as fp:
        fp.setparams((1,2,8000,0,"NONE",""))
        fp.writeframes(bytes(16000))
    monkeypatch.setattr(runner,"run",stage_fixture)
    monkeypatch.setattr(ps3,"_pkg_module",lambda: SimpleNamespace(Pkg=FixturePackage))
    monkeypatch.setattr(ps3, "deploy", partial(ps3.deploy, poll=0.01, timeout=2))
    assert sheets.process_pending(client)["built"] == 1
    assert console.http_log == []
    if scenario == "hard errors":
        config.save_json(config.song_dir(SLUG) / "qa/report.json", {"ok":False,"errors":["bad chart"]})
    if scenario == "game running":
        (console.root / "cpursx.html").write_text("[ Exit ] BLUS30463 Rock Band 3 CPU: 60C")
    if scenario == "tamper":
        (config.song_dir(SLUG) / "dist/letitgrow.pkg").write_bytes(b"changed")
    if scenario == "disabled":
        tab = mobile.create_app(client, "test", True, connect=True).test_client()
        assert tab.post("/api/link/install/"+JOB,headers=AUTH).status_code == 409
        assert console.http_log == []
        return
    assert tab.post("/api/link/install/"+JOB,headers=AUTH).status_code == 200
    for _ in range(200):
        status = client.read_queue()[0]["status"]
        if status != "Deploying":
            break
        time.sleep(0.01)
    if scenario == "ok":
        assert status == "Installed"
        assert "/install.ps3/dev_hdd0/packages/letitgrow.pkg" in console.http_log
        assert config.load_json(config.CORPUS / "library.json")[0]["title"] == TITLE
        assert not list((console.root / "dev_hdd0/packages").iterdir())
        assert tab.post("/api/link/install/"+JOB,headers=AUTH).status_code == 409
    else:
        assert status == "Install failed"
        assert not any("/install.ps3/" in path for path in console.http_log)


def test_pairing_imports_installed_songs_and_keeps_cache_on_failure(home, monkeypatch):
    tab, _, console = home
    base = console.root / "dev_hdd0/game/BLUS30463/USRDIR"
    for n in range(3):
        folder = base / f"PACK{n}" / "songs"
        folder.mkdir(parents=True)
        (folder / "songs.dta").write_bytes(
            f'(track{n} (name "Track {n}") (artist "Band") (song_id {500+n}) (rank (guitar 150)))'.encode())
    reads = []
    read = console.read

    def record(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(console, "read", record)
    path = config.CORPUS / "library.json"
    cached = [{"folder": "PACK0", "shortname": "track0", "title": "Old", "mid": "track0.mid"}]
    config.save_json(path, cached)
    for _ in range(200):
        snapshot = tab.get("/api/link?library=1", headers=AUTH).json
        if len(snapshot.get("songs", [])) == 3:
            break
        time.sleep(0.01)
    assert sorted(r["title"] for r in snapshot["songs"]) == ["Track 0", "Track 1", "Track 2"]
    assert all(r["state"] == "Installed" for r in snapshot["songs"])
    assert len(reads) == 3 and all(p.endswith("/songs/songs.dta") for p in reads)
    assert config.load_json(path)[0]["mid"] == "track0.mid"
    assert console.http_log == ["/cpursx.ps3"]
    previous = path.read_bytes()
    monkeypatch.setattr(console, "read", lambda p: b"")
    with pytest.raises(ps3.DeployError):
        ps3.refresh_songbook(console)
    assert path.read_bytes() == previous
    monkeypatch.setattr(console, "read", lambda p: read(p) if "PACK1" in p else b"")
    assert ps3.refresh_songbook(console) == 1
    assert len(config.load_json(path)) == 3


def test_scan_defers_while_playing_and_resumes_at_xmb(home, monkeypatch):
    tab, client, console = home
    clock = SimpleNamespace(monotonic=lambda: 1000)
    monkeypatch.setattr(connected, "time", clock)
    page = console.root / "cpursx.html"
    page.write_text("[ Exit ] BLUS30463 Rock Band 3 CPU: 60C")
    report = tab.get("/api/link?library=1", headers=AUTH).json
    assert report["console"] == "Game running" and not report.get("songs")
    assert not (config.CORPUS / "library.json").exists()
    page.write_text(console.XMB_PAGE)
    clock.monotonic = lambda: 1050
    import threading
    started = threading.Event()
    finish = threading.Event()

    def scan(con):
        started.set()
        assert finish.wait(5)
        return 3

    monkeypatch.setattr(ps3, "refresh_songbook", scan)
    try:
        snapshot = tab.get("/api/link", headers=AUTH).json
        assert started.wait(2)
        assert "Reading PS3" in snapshot["inventory"]
        submit(tab)
        client.set_status(2, "Built")
        assert tab.post("/api/link/install/" + JOB, headers=AUTH).status_code == 409
    finally:
        finish.set()


def test_offline_playtest_sync_replays_safely(home, monkeypatch):
    tab, client, console = home
    monkeypatch.setattr(connected, "probe", lambda: "Offline")
    config.save_json(config.CORPUS / "library.json", [dict(title="Title", shortname="short", folder="pack")])
    def snapshot():
        return tab.get("/api/link?library=1",headers=AUTH).json
    report = snapshot()
    assert report["playtest_cursor"] == 0
    song, = report["songs"]
    assert "quality" not in song
    path = "/api/link/playtests"
    row = dict(id=1,song=song["play_id"],revision="",at_s=20,part="harm2",issue="handoff")
    assert tab.post(path, json=[row]).status_code == 401
    assert tab.post(path, json=[row,dict(row,id=2,at_s=-1)],headers=AUTH).status_code == 400
    assert snapshot()["playtest_cursor"] == 0
    for _ in range(2):
        assert tab.post(path, data=json.dumps([row]),headers=AUTH).status_code == 200
    assert snapshot()["playtest_cursor"] == 1
    assert len(tab.get("/api/playtests/"+row["song"], headers=AUTH).json) == 1
    assert not client.read_queue()
