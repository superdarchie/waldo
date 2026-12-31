"""Offline Songbook rehearsal. No PS3 traffic or copyrighted media."""
import io
import json
import os
import threading
import time
import wave
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from rb3f import approvals, build, config, consolelock, drive, installcheck, ps3, runner, sheets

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
    monkeypatch.setattr(approvals, "console", lambda: console)
    monkeypatch.setattr(consolelock, "READER_QUIET", 0)
    app = mobile.create_app(client, "test", worker=True, connect=True)
    app.testing = True
    return app.test_client(), client, console


def submit(tab, job=JOB, **files):
    fields = {"items": json.dumps([{"title": TITLE}]), "cloud_id": job, **files}
    return tab.post("/api/link/import", data=fields, headers=AUTH)


def wav(path=None):
    out = io.BytesIO() if path is None else str(path)
    with wave.open(out, "wb") as fp:
        fp.setparams((1, 2, 8000, 0, "NONE", ""))
        fp.writeframes(bytes(16000))
    return out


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
    # a request without local audio simply waits for a file
    assert report["rows"][0]["qa_summary"] == connected.STATUS_NOTES["Needs audio"]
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


def test_rejected_upload_is_answered_so_the_hosted_copy_is_dropped(home):
    tab, client, _ = home
    bad = JOB[:-1] + "f"
    r = submit(tab, bad, audio=(io.BytesIO(b"x"), "notes.exe"))
    assert r.status_code == 200 and r.json["rejected"]
    assert not client.read_queue() and not list(config.INPUT.glob("mobile/*"))
    row, = [r for r in tab.get("/api/link", headers=AUTH).json["rows"] if r["cloud_id"] == bad]
    assert row["status"] == "Error" and row["qa_summary"] == connected.REJECTED
    assert submit(tab, bad).json["added"] == 0          # offered again: still not imported


def test_authorized_drive_fetch(home, monkeypatch):
    tab, client, console = home
    submit(tab)
    assert sheets.process_pending(client)["needs_audio"] == 1
    config.CONFIG_FILE.write_text("drive_folder_id: folder\n")
    audio = wav()
    files = [dict(id="id1",name="Cast - Let It Grow.wav"), dict(id="id2",name="Cast - Let It Grow.lyrics.txt"),
             dict(id="id3",name="Cast - Let It Grow.jpg"), dict(id="id4",name="Cast - Let It Grow (Live).wav")]
    assert drive.select(files, TITLE, "Other") == []
    assert drive.select(files + [files[0]], TITLE, "") == []
    fetched = []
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
            fetched.append(url.split("/")[-1])
            return Response(url.split("/")[-1])
    monkeypatch.setattr(drive, "fetch", partial(drive.fetch, session=Drive()))
    monkeypatch.setattr(runner, "run", partial(stage_fixture, expected_artist="Cast"))
    assert sheets.process_pending(client)["built"] == 1
    project = config.song_dir(SLUG)
    assert (project / "audio/source.wav").read_bytes() == audio.getvalue()
    assert (project / "lyrics.txt").read_bytes() == b"id2"
    # album artwork next to the recording is never fetched or adopted
    assert "id3" not in fetched and config.load_song(SLUG)["cover"] is None
    assert not list(project.glob("cover.*"))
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
    mid = sd / "onyx/notes.mid"
    mid.parent.mkdir(exist_ok=True)
    mid.write_bytes(b"MThd chart")
    config.save_json(dist / "build.json",dict(slug=slug, pkg_file=pkg.name, shortname=slug, song_id=1950000001,
                     folder="OTEST", magma="require", sha256=build.sha256_file(pkg), pkg_size=len(raw),
                     notes_mid_sha256=build.sha256_file(mid)))
    return {"ok":True}


@pytest.fixture
def built(home, monkeypatch):
    """A hosted request for Let It Grow, built by the (simulated) factory."""
    tab, client, console = home
    submit(tab)
    config.INPUT.mkdir()
    wav(config.INPUT / f"{TITLE}.wav")
    monkeypatch.setattr(runner, "run", stage_fixture)
    monkeypatch.setattr(ps3, "_pkg_module", lambda: SimpleNamespace(Pkg=FixturePackage))
    monkeypatch.setattr(ps3, "deploy", partial(ps3.deploy, poll=0.01, timeout=2))
    checks = []
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: checks.append(slug) or (True, "OK"))
    monkeypatch.setattr(connected, "probe", lambda: "Not reachable")    # no background scan in these tests
    assert sheets.process_pending(client)["built"] == 1
    assert console.http_log == []
    row, = client.read_queue()
    return SimpleNamespace(tab=tab, client=client, console=console, row=row, checks=checks)


def approve(b, **kw):
    kw.setdefault("yes", True)
    return approvals.approve(b.client, b.row["row_id"], wait=0, quiet_seconds=0, say=lambda *a: None,
                             con_factory=lambda: b.console, **kw)


def test_hosted_install_request_needs_local_approval(built):
    tab, client, console = built.tab, built.client, built.console
    r = tab.post("/api/link/install/"+JOB, headers=AUTH)
    assert r.status_code == 202 and r.json["pending"]
    # asking never opens the console and never installs
    assert console.http_log == [] and not (console.root / "dev_hdd0/game/BLUS30463/USRDIR/OTEST").exists()
    assert client.read_queue()[0]["status"] == "Built"
    assert list(approvals.pending()) == [JOB]
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202      # idempotent
    hosted = [r for r in tab.get("/api/link", headers=AUTH).json["rows"] if r["cloud_id"] == JOB][0]
    assert hosted["qa_summary"] == approvals.WAITING
    # the owner declines at the prompt: nothing happens, the request stays
    assert approve(built, yes=False, ask=lambda q: "no") == 1
    assert "/install.ps3/dev_hdd0/packages/letitgrow.pkg" not in console.http_log and approvals.pending()
    # the owner approves on this PC
    assert approve(built, yes=False, ask=lambda q: "yes") == 0
    assert client.read_queue()[0]["status"] == "Installed"
    assert "/install.ps3/dev_hdd0/packages/letitgrow.pkg" in console.http_log
    assert config.load_json(config.CORPUS / "library.json")[0]["title"] == TITLE
    assert built.checks == [SLUG]                                   # end-of-song check ran first
    assert not consolelock.install_lock_path().exists()            # the console lock was released
    # one approval, one install: it is used up
    assert approvals.pending() == {} and approve(built) == 1


def test_remote_installs_cannot_be_switched_on(home):
    _, client, _ = home
    args = SimpleNamespace(allow_install=True, open_browser=False, connect=True, lan=False, no_worker=False, port=1)
    with pytest.raises(SystemExit, match="sheets approve"):
        mobile.serve(client, args)
    launcher = Path(__file__).parents[1] / "Start Songbook.cmd"
    assert "--allow-install" not in launcher.read_text(encoding="utf-8")


def test_approval_without_a_request_installs_nothing(built):
    assert approve(built) == 1
    assert built.console.http_log == [] and built.client.read_queue()[0]["status"] == "Built"


@pytest.mark.parametrize("scenario", ["hard errors", "end check", "game running", "tamper", "unknown slug", "media"])
def test_refused_installs(built, monkeypatch, scenario):
    tab, client, console = built.tab, built.client, built.console
    if scenario == "unknown slug":
        # the factory has no build with this row's shortname: hosted requests cannot name a song
        cells = [(2, client._col(client.q_spec.headers, "Shortname") + 1, "othersong")]
        client.backend.update_cells(client.q_spec.name, cells)
        assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 409
        assert approvals.pending() == {}
        return
    if scenario == "media":
        client.backend.update_cells(client.q_spec.name, [(2, client._col(client.q_spec.headers, "Mode") + 1, "Media")])
        assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 409
        return
    if scenario == "hard errors":
        config.save_json(config.song_dir(SLUG) / "qa/report.json", {"ok": False, "errors": ["bad chart"]})
        assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 409
        assert approvals.pending() == {}
        return
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    if scenario == "end check":
        monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (False, "DEFECT: audio stops early"))
    if scenario == "game running":
        (console.root / "cpursx.html").write_text("[ Exit ] BLUS30463 Rock Band 3 CPU: 60C")
    if scenario == "tamper":
        (config.song_dir(SLUG) / "dist/letitgrow.pkg").write_bytes(b"changed")
    assert approve(built) == 1
    assert client.read_queue()[0]["status"] == "Install failed"
    assert not any("/install.ps3/" in path for path in console.http_log)
    assert approvals.pending() == {}
    if scenario in ("end check", "tamper"):
        assert console.http_log == []                               # refused before the console


def test_a_refused_build_is_not_offered_again_until_it_is_rebuilt(built, monkeypatch):
    tab, client = built.tab, built.client
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (False, "DEFECT: audio stops early"))
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    assert approve(built) == 1 and client.read_queue()[0]["status"] == "Install failed"
    asked = []
    for _ in range(3):                                              # the requester keeps asking
        assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 409
        asked.append(approve(built, yes=False, ask=lambda q: pytest.fail("never prompted")))
    assert asked == [1, 1, 1] and approvals.pending() == {}
    info = config.load_json(config.song_dir(SLUG) / "dist/build.json")  # the owner rebuilds the song
    pkg = config.song_dir(SLUG) / "dist/letitgrow.pkg"
    pkg.write_bytes(pkg.read_bytes() + b" ")
    config.save_json(config.song_dir(SLUG) / "dist/build.json", dict(info, sha256=build.sha256_file(pkg)))
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202


@pytest.mark.parametrize("failure", ["could not run (FileNotFoundError)", "onyx/notes.mid missing"])
def test_a_temporary_check_failure_is_not_remembered(built, monkeypatch, failure):
    tab = built.tab
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (False, failure))
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    assert approve(built) == 1
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202      # may be asked again


def test_a_rebuild_during_the_check_does_not_blacklist_the_new_build(built, monkeypatch):
    tab = built.tab
    sd = config.song_dir(SLUG)

    def defect_then_rebuild(slug, pkg=None, mid=None):
        info = config.load_json(sd / "dist/build.json")              # the owner rebuilds meanwhile
        (sd / "dist/letitgrow.pkg").write_bytes(b"rebuilt package")
        config.save_json(sd / "dist/build.json", dict(info, sha256=build.sha256_file(sd / "dist/letitgrow.pkg")))
        return False, "DEFECT: audio stops early"                     # verdict on the OLD (checked) copy

    monkeypatch.setattr(installcheck, "end_of_song", defect_then_rebuild)
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    assert approve(built) == 1
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202      # the new build is welcome


def test_requests_from_before_timestamps_count_as_just_arrived(built):
    path = approvals._path()
    path.parent.mkdir(parents=True, exist_ok=True)
    config.save_json(path, {JOB: {"row_id": built.row["row_id"], "title": TITLE, "artist": "", "slug": SLUG,
                                  "requested": "2026-12-01 10:00"}})
    assert list(approvals.pending()) == [JOB]
    assert isinstance(config.load_json(path)["pending"][JOB]["at"], float)


def test_requests_expire_after_two_hours_and_can_be_declined(built, monkeypatch):
    tab, client = built.tab, built.client
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    lines = []
    assert approvals.approve(client, None, say=lines.append) == 0
    assert any("expires in 1 h 59 min" in line or "expires in 2 h 00 min" in line for line in lines)
    path = approvals._path()
    data = config.load_json(path)
    data["pending"][JOB]["at"] -= approvals.EXPIRES + 1             # two hours later
    config.save_json(path, data)
    assert approvals.pending() == {} and approve(built) == 1          # expired: nothing to approve
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    assert approve(built, decline=True) == 0
    assert approvals.pending() == {} and client.read_queue()[0]["qa_summary"] == approvals.DECLINED
    assert built.console.http_log == []


def route_paths(app):
    samples = {"kind": "preview", "token": "a" * 24, "row_id": "2", "cloud_id": JOB, "slug": "x", "filename": "app.js", "play_id": "a" * 24}
    for rule in app.url_map.iter_rules():
        path = rule.rule
        for arg in rule.arguments:
            path = path.replace(f"<int:{arg}>", samples[arg]).replace(f"<path:{arg}>", samples[arg])
            path = path.replace(f"<{arg}>", samples[arg])
        yield rule, path, sorted(rule.methods - {"HEAD", "OPTIONS"})


LINK_KEYS = set(connected.LINK_KEYS)
# Every route the app has: a new one must be added here, so this test is extended deliberately.
ROUTES = {"/", "/assets/<path:filename>", "/api/library", "/api/playtests/<play_id>", "/api/cover/<slug>",
          "/api/media/<kind>/<token>", "/api/link/media/<kind>/<token>",
          "/api/queue", "/api/queue/<int:row_id>/retry", "/api/link", "/api/link/playtests",
          "/api/link/install/<cloud_id>", "/api/link/import"}


def test_cross_origin_access_only_for_the_paired_tab_on_link_routes(home):
    tab, client, _ = home
    app = tab.application
    other = "https://other.test"
    seen = set()
    assert {rule.rule for rule in app.url_map.iter_rules()} == ROUTES
    for rule, path, methods in route_paths(app):
        link = path.startswith("/api/link")
        seen.add(link)
        for origin in (other, connected.ORIGIN):
            pre = tab.options(path, headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "authorization"})
            cors = {k for k in pre.headers.keys() if k.lower().startswith("access-control-allow")}
            if link and origin == connected.ORIGIN:
                assert pre.status_code == 204 and pre.headers["Access-Control-Allow-Origin"] == origin, path
            else:
                assert pre.status_code == 403 and not cors, (path, origin)
            for method in methods:
                r = tab.open(path, method=method, headers={"Origin": origin, "Authorization": "Bearer test"},
                             data={} if method == "POST" else None)
                cors = {k for k in r.headers.keys() if k.lower().startswith("access-control-allow")}
                if not (link and origin == connected.ORIGIN):
                    assert not cors, (path, method, origin)
                if link:
                    body = r.get_json()
                    assert isinstance(body, dict) and set(body) <= LINK_KEYS, (path, method, body)
                    assert str(config.ROOT) not in json.dumps(body)
    assert seen == {True, False}
    # error answers on the link routes are JSON with fixed texts too
    for path, method in (("/api/link/nothing", "GET"), ("/api/link/install/" + JOB, "GET"),
                         ("/api/link/install/not-an-id", "POST"), ("/api/link/import", "POST")):
        r = tab.open(path, method=method, headers=AUTH)
        assert r.status_code >= 400 and set(r.get_json()) == {"error"}, path


def test_install_waits_for_the_console_lock_then_reports_busy(built, monkeypatch):
    tab, client, console = built.tab, built.client, built.console
    assert tab.post("/api/link/install/"+JOB, headers=AUTH).status_code == 202
    other = consolelock.take(wait=0)                                # the batch installer holds the link
    assert approve(built) == 1
    assert console.http_log == [] and client.read_queue()[0]["status"] == "Built"
    assert list(approvals.pending()) == [JOB]                       # kept for another try
    other.release()
    seen = []
    deploy = ps3.deploy

    def locked_deploy(slug, con, **kw):
        seen.append(consolelock.install_lock_path().is_dir() and consolelock.ftp_paused())
        return deploy(slug, con=con, **kw)

    monkeypatch.setattr(ps3, "deploy", locked_deploy)
    assert approve(built) == 0
    assert seen == [True]                                           # lock and pause flag held during the install
    assert not consolelock.ftp_paused() and not consolelock.install_lock_path().exists()


def test_hosted_payload_has_only_allowed_fields(built, monkeypatch):
    tab, client = built.tab, built.client
    config.save_json(config.CORPUS / "library.json", [
        {"title": "Other", "artist": "Band", "folder": "PACK9", "shortname": "other", "song_id": 1950000077,
         "author": "Some Person", "mid": "other.mid", "rank": {"guitar": 200}}])
    # a local failure whose text names a path never leaves the PC
    client.add_requests([{"title": "Broken", "cloud_id": JOB[:-1] + "0"}])
    broken = client.read_queue()[-1]
    client.set_status(broken["row_id"], "Error", f"OSError: cannot read {config.ROOT / 'input' / 'x.wav'}")
    vocal_check(config.song_dir(SLUG))
    snapshot = tab.get("/api/link?library=1", headers=AUTH).json
    assert set(snapshot) <= {"rows", "console", "allow_install", "busy", "inventory", "songs", "playtest_cursor"}
    assert type(snapshot["playtest_cursor"]) is int
    allowed = set(connected.STATUS_NOTES.values()) | connected.PUBLIC_NOTES | {connected.REJECTED}
    for row in snapshot["rows"]:
        assert set(row) == {"cloud_id", "status", "qa_summary", "shortname", "reference"}
        assert row["shortname"] == row["reference"] == ""
        assert row["qa_summary"] in allowed
    assert {s["title"] for s in snapshot["songs"]} == {TITLE, "Other"}
    for song in snapshot["songs"]:
        assert set(song) <= set(connected.HOSTED_SONG_FIELDS) | set(connected.HOSTED_PLAYTEST_FIELDS)
    ours, = [s for s in snapshot["songs"] if s["title"] == TITLE]
    assert set(ours) - set(connected.HOSTED_SONG_FIELDS) == {"play_id", "revision", "quality"}
    assert set(ours["quality"]) == set(connected.HOSTED_QUALITY_FIELDS)        # voiced_s and the rest stay here
    assert ours["quality"]["review_times"] == [3, 12]
    text = json.dumps(snapshot)
    console_address = config.load_config()["ps3"]["ip"]
    for secret in (str(config.ROOT), str(config.ROOT).replace("\\", "/"), console_address, "1950000077", "1950000001",
                   "PACK9", "OTEST", SLUG + ".pkg", "Some Person", "\"test\"", "Bearer", "x.wav", "private", "voiced_s"):   # "test": the pairing token
        assert secret not in text, (secret, text[max(0, text.find(secret) - 60):text.find(secret) + 30])


def vocal_check(folder):
    """A charted lead vocal and a current local vocal check for `folder` (placeholder syllables)."""
    from rb3f.model import Chart, Span, VocalNote, VocalPart
    from rb3f.vocals.check import vocals_hash

    chart = Chart(parts={"vocals": VocalPart(phrases=[Span(0, 1920)], notes=[VocalNote(0, 480, 60, "private")])})
    chart.save(folder / "chart/chart.json")
    report = {"source": "chart", "chart_vocals_hash": vocals_hash(Chart.load(folder / "chart/chart.json")),
              "comparison_times": [3, -1, "x"], "windows": [{"t0": 12.5, "flags": ["private"]}],
              "playability": {"octave_folded_voiced_recall": .75, "voiced_without_note_s": .25,
                              "talky_s": .5, "voiced_s": 8., "private": "private"}}
    config.save_json(folder / "qa/vocals/check.json", report)
    return report


def test_playtest_payload_keys_by_name(built):
    """What a playtest needs on the hosted side, and nothing else: an opaque play id, the chart
    revision, and flags of (play id, revision, time, part, issue code)."""
    from rb3f import playtests

    tab, client = built.tab, built.client
    config.save_json(config.CORPUS / "library.json", [
        {"title": "Other", "artist": "Band", "album": "LP", "folder": "PACK9", "shortname": "other", "song_id": 1950000077}])
    report = vocal_check(config.song_dir(SLUG))
    songs = {s["title"]: s for s in tab.get("/api/link?library=1", headers=AUTH).json["songs"]}
    ours, other = songs[TITLE], songs["Other"]
    assert ours["revision"] == report["chart_vocals_hash"] and set(other) - set(connected.HOSTED_SONG_FIELDS) == {"play_id"}
    # the play id is keyed: the hosted side cannot test guesses of a folder, shortname or song ID
    import hashlib
    for row, play_id in ((dict(folder="OTEST", shortname=SLUG), ours["play_id"]),
                         (dict(folder="PACK9", shortname="other"), other["play_id"])):
        assert connected.PLAY_ID.fullmatch(play_id)
        guesses = [json.dumps([row["folder"], row["shortname"]]), json.dumps(["Band", "Other", "LP", 1950000077]),
                   SLUG, "other", "OTEST", "PACK9", "1950000077", "1950000001"]
        for guess in guesses:
            for digest in (hashlib.sha256, hashlib.sha1, hashlib.md5):
                assert digest(guess.encode()).hexdigest()[:24] != play_id
    assert ours["play_id"] == playtests.identity(dict(folder="OTEST", shortname=SLUG))
    key = playtests._key_path()
    assert len(key.read_bytes()) == 32 and str(key) not in json.dumps(songs)
    # flags: exactly these keys, both ways
    assert set(connected.PLAYTEST_FLAG_FIELDS) == set(playtests.COLUMNS) | {"id"}
    flag = dict(id=7, song=ours["play_id"], revision=ours["revision"], at_s=3, part="vocals", issue="late")
    for extra in (dict(text="private"), dict(slug=SLUG), dict(shortname=SLUG), dict(song_id=1950000001)):
        assert tab.post("/api/link/playtests", json=[{**flag, **extra}], headers=AUTH).status_code == 400
    assert tab.post("/api/link/playtests", json=[{k: v for k, v in flag.items() if k != "issue"}],
                    headers=AUTH).status_code == 400
    assert tab.post("/api/link/playtests", json=[flag], headers=AUTH).status_code == 200
    assert playtests.for_song(config.song_dir(SLUG)) == [dict(at_s=3, part="vocals", issue="late",
                                                              revision=ours["revision"])]
    # only the cursor goes back up: the hosted side already has its flags
    snapshot = tab.get("/api/link?library=1", headers=AUTH).json
    assert snapshot["playtest_cursor"] == 7 and "playtests" not in snapshot


def test_hosted_quality_is_sent_only_when_well_formed():
    good = {"octave_folded_voiced_recall": None, "voiced_without_note_s": 1.5, "talky_s": 0,
            "review_times": [5, 99999, 2.5, True, 7, 8, 9, 10, 11, 12], "voiced_s": 3, "private": "x"}
    assert connected.hosted_quality(good) == {"octave_folded_voiced_recall": None, "voiced_without_note_s": 1.5,
                                              "talky_s": 0, "review_times": [5, 7, 8, 9, 10, 11]}
    assert connected.hosted_quality(dict(good, talky_s="private")) is None
    assert connected.hosted_quality(dict(good, talky_s=float("nan"))) is None
    assert connected.hosted_quality("private") is None
    base = {"title": "T", "play_id": "a" * 24}
    assert "revision" not in connected.hosted_song(dict(base, revision="private"))
    assert set(connected.hosted_song(dict(base, play_id="../x", revision="b" * 16, quality=good))) == \
        set(connected.HOSTED_SONG_FIELDS)                           # no play id: no playtest fields at all


# ----------------------------------------------------------------------------- the background scan
def fill_console(console, n=3):
    base = console.root / "dev_hdd0/game/BLUS30463/USRDIR"
    for i in range(n):
        folder = base / f"PACK{i}" / "songs"
        folder.mkdir(parents=True)
        (folder / "songs.dta").write_bytes(
            f'(track{i} (name "Track {i}") (artist "Band") (song_id {500+i}) (rank (guitar 150)))'.encode())


def wait_for_songs(tab, n):
    for _ in range(300):
        snapshot = tab.get("/api/link?library=1", headers=AUTH).json
        if len(snapshot.get("songs", [])) == n:
            return snapshot
        time.sleep(0.01)
    return snapshot


def test_pairing_imports_installed_songs_and_keeps_cache_on_failure(home, monkeypatch):
    tab, _, console = home
    # webMAN MOD omits the in-game Exit action at the XMB.
    (console.root / "cpursx.html").write_text(
        "CPU: 59°C (MAX: 68°C)<br>RSX: 67°C<hr>MEM: 1,580 KB (XMB)<br>HDD: 9.5 GB free",
        encoding="utf-8")
    fill_console(console)
    reads = []
    read = console.read

    def record(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(console, "read", record)
    path = config.CORPUS / "library.json"
    cached = [{"folder": "PACK0", "shortname": "track0", "title": "Old", "mid": "track0.mid"}]
    config.save_json(path, cached)
    snapshot = wait_for_songs(tab, 3)
    assert snapshot["console"] == "At XMB"
    assert sorted(r["title"] for r in snapshot["songs"]) == ["Track 0", "Track 1", "Track 2"]
    assert all(r["state"] == "Installed" for r in snapshot["songs"])
    assert len(reads) == 3 and all(p.endswith("/songs/songs.dta") for p in reads)
    assert config.load_json(path)[0]["mid"] == "track0.mid"
    assert console.http_log == ["/cpursx.ps3"]
    assert not consolelock.install_lock_path().exists()            # the scan held and released the lock
    previous = path.read_bytes()
    monkeypatch.setattr(console, "read", lambda p: b"")
    with pytest.raises(ps3.DeployError):
        ps3.refresh_songbook(console)
    assert path.read_bytes() == previous
    monkeypatch.setattr(console, "read", lambda p: read(p) if "PACK1" in p else b"")
    assert ps3.refresh_songbook(console) == 1
    assert len(config.load_json(path)) == 3


@pytest.mark.parametrize("holder", ["lock", "flag"])
def test_scan_skips_while_another_job_has_the_console(home, monkeypatch, holder):
    tab, _, console = home
    fill_console(console)
    clock = SimpleNamespace(monotonic=lambda: 1000)
    monkeypatch.setattr(connected, "time", clock)
    held = consolelock.take(wait=0) if holder == "lock" else None
    if holder == "flag":
        consolelock.pause_flag_path().parent.mkdir(parents=True, exist_ok=True)
        consolelock.pause_flag_path().touch()
    calls = []
    real = ps3.refresh_songbook
    monkeypatch.setattr(ps3, "refresh_songbook", lambda con: calls.append(1) or real(con))
    started = time.monotonic()
    report = tab.get("/api/link", headers=AUTH).json
    assert "busy" in report["inventory"] and report["busy"] is (holder == "lock")
    assert time.monotonic() - started < 2                           # never waits inside the web request
    assert not calls and not (config.CORPUS / "library.json").exists()
    # still busy two minutes later: skipped again
    clock.monotonic = lambda: 1130
    assert "busy" in tab.get("/api/link", headers=AUTH).json["inventory"] and not calls
    if held:
        held.release()
    consolelock.pause_flag_path().unlink(missing_ok=True)
    clock.monotonic = lambda: 1300
    assert len(wait_for_songs(tab, 3)["songs"]) == 3 and calls      # the next round scans


def test_scan_excludes_readers_and_takes_over_only_dead_locks(home, monkeypatch):
    tab, _, console = home
    monkeypatch.setattr(consolelock, "HEARTBEAT", 0.05)
    # scripts/ps3_scan_endings.py honours only the pause flag: the scan raises it and waits
    # until that reader's download folder is quiet, like an installer does
    with consolelock.polite_read(quiet_seconds=0, give_up_after=1, poll=0.01):
        assert consolelock.ftp_paused() and consolelock.install_locked()
    assert not consolelock.ftp_paused() and not consolelock.install_lock_path().exists()
    downloads = consolelock.scan_tmp_path()
    downloads.mkdir(parents=True)
    (downloads / "SONG__song.mogg").touch()                          # a reader mid-transfer
    with pytest.raises(consolelock.ConsoleBusy):
        with consolelock.polite_read(quiet_seconds=0, give_up_after=0.1, poll=0.01):
            pytest.fail("must not scan while another reader transfers")
    assert not consolelock.ftp_paused() and not consolelock.install_lock_path().exists()
    (downloads / "SONG__song.mogg").unlink()
    # a live holder's lock is never taken; one whose holder died (no heartbeat for 20 min) is
    with consolelock.install_lock(wait=0, export=False):
        with pytest.raises(consolelock.ConsoleBusy):
            with consolelock.polite_read(quiet_seconds=0):
                pass
    consolelock.install_lock_path().mkdir()
    old = time.time() - consolelock.STALE_AFTER - 60
    os.utime(consolelock.install_lock_path(), (old, old))
    with consolelock.polite_read(quiet_seconds=0):
        assert consolelock.owner()["pid"] == os.getpid()
        # a long scan keeps its lock fresh (heartbeat)
        os.utime(consolelock.install_lock_path(), (old, old))
        consolelock.PoliteConsole(console).listdir("/dev_hdd0")
        for _ in range(100):
            if consolelock.install_locked():
                break
            time.sleep(0.02)
        assert consolelock.install_locked()
    assert not consolelock.install_lock_path().exists()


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
    started = threading.Event()
    finish = threading.Event()
    holds = []

    def scan(con):
        holds.append(consolelock.install_lock_path().is_dir() and consolelock.ftp_paused())
        started.set()
        assert finish.wait(5)
        return 3

    monkeypatch.setattr(ps3, "refresh_songbook", scan)
    try:
        snapshot = tab.get("/api/link", headers=AUTH).json
        assert started.wait(2)
        assert "Reading PS3" in snapshot["inventory"] and holds == [True]
        # another process wanting the console sees the lock and waits for the scan
        assert consolelock.take(wait=0) is None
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


def test_phone_media_uses_only_indexed_project_files(home, monkeypatch):
    from mutagen.mp3 import MP3
    from PIL import Image
    from rb3f.model import Chart, DrumPart, DrumGem

    tab, _, _ = home
    monkeypatch.setattr(connected, "probe", lambda: "Not reachable")
    root = config.song_dir("privateslug")
    config.save_song("privateslug", {"title": "Signal", "artist": "Sun"})
    config.save_json(root / "dist/build.json", {"folder": "PACK", "shortname": "demo"})
    (root / "audio").mkdir()
    (root / "onyx").mkdir()
    Image.new("RGB", (640, 640), "blue").save(root / "onyx/cover.png")
    Chart(parts={"drums": DrumPart(diffs={"X": [DrumGem(0, "KR")]})}).save(root / "chart/chart.json")
    path = root / "audio/decoded.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", ""))
        out.writeframes(bytes(16000*60))
    response = tab.get("/api/link?library=1", headers=AUTH)
    song, = response.json["songs"]
    assert song["pace"]["drums"]["X"]["burst"] == 1 and "privateslug" not in response.text
    assert song["cover"] != song["preview"]
    for kind in ("cover", "preview"):
        token = song[kind]
        assert connected.PLAY_ID.fullmatch(token)
        url = "/api/link/media/" + kind + "/" + token
        assert tab.get(url).status_code == 401
        r = tab.get(url, headers=AUTH)
        assert r.status_code == 200
        assert tab.get(url.replace("/link",""), headers=AUTH).data == r.data
        if kind == "cover":
            assert r.mimetype == "image/jpeg" and Image.open(io.BytesIO(r.data)).size == (320, 320)
        else:
            assert r.mimetype == "audio/mpeg" and 14.9 < MP3(io.BytesIO(r.data)).info.length < 15.2
        assert tab.get(url.replace(token, "privateslug"), headers=AUTH).status_code == 404
    # Enough information to play one fixed excerpt, never a user-selectable seek or source path.
    assert tab.get(url+"?start=1&duration=500", headers=AUTH).data == r.data
    assert tab.get(url.replace("preview","cover"), headers=AUTH).status_code == 404
    path.write_bytes(b"updated")
    assert tab.get(url, headers=AUTH).status_code == 404
    assert connected.hosted_song({"cover": "x", "preview": "../x"})["preview"] is None
    assert connected.hosted_song({"cover": "x"})["cover"] is None


def test_embedded_cover_fallback_and_no_unrelated_images(home):
    from PIL import Image
    from mutagen.id3 import APIC
    from mutagen.wave import WAVE
    from rb3f.song_media import LibraryMedia

    index = LibraryMedia()
    config.save_song("test", {"title": "Signal"})
    root = config.song_dir("test")
    (root / "audio").mkdir()
    (root / "onyx").mkdir()
    src = root / "audio/source.wav"
    wav(src)
    img = io.BytesIO()
    Image.new("RGB", (12, 12), "red").save(img, "PNG")
    track = WAVE(src)
    track.add_tags()
    track.tags.add(APIC(mime="image/png", type=3, data=img.getvalue()))
    track.save()
    Image.new("RGB", (16, 16), "blue").save(root / "onyx/cover.png")
    Image.new("RGB", (24, 24), "green").save(root / "cover.jpg")
    item = {"play_id": "d"*24}
    index.describe({"slug": "test"}, item)
    assert "preview" not in item
    assert Image.open(io.BytesIO(index.read("cover", item["cover"]))).size == (12, 12)
    config.save_song("test", {"title": "Signal", "cover": "cover.png"})
    index.describe({"slug": "test"}, item)
    assert Image.open(io.BytesIO(index.read("cover", item["cover"]))).size == (16, 16)
    assert index.read("cover", "../cover.jpg") is None
