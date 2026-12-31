"""Offline vocal package rehearsal with original test signals. No remote console access."""
import csv
import os
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from rb3f import build, catalog, config, consolelock, installcheck, playtests, ps3
from rb3f.chart.pipeline import build_chart
from rb3f.cli import main
from rb3f.model import Chart, Span, VocalNote, VocalPart
from rb3f.vocals import ab, check, pipeline
import test_pipeline_fixture as fixture


def test_moved_factory_ignores_another_waldo_on_short_drive(tmp_path):
    current, old = tmp_path / "moved", tmp_path / "old"
    for project in (current, old):
        (project / "rb3f").mkdir(parents=True)
        (project / "docs").mkdir()
    assert config._project_root(current, old) == current
    assert config._project_root(current, tmp_path / "absent") == current
    alias = old / ".." / "moved"
    assert config._project_root(current, alias) == alias


def source(slug, title):
    root = fixture.make_song(config.SONGS, slug)
    song = config.load_song(slug)
    song.update(title=title, song_id=1950000000 + len(list(config.SONGS.iterdir())))
    config.save_song(slug, song)
    build_chart(slug, log=lambda *a: None)
    chart = Chart.load(root / ab.CHART)
    phrase = Span(4500, 3100)
    chart.parts["vocals"] = VocalPart(notes=[VocalNote(4800, 1000, 57, "la")],
                                    phrases=[phrase], overdrive=[phrase])
    chart.save(root / ab.CHART)
    (root / "stems").mkdir()
    t = np.arange(18 * 16000) / 16000
    wave = (t >= 5) * (t < 6) * np.sin(2*np.pi*220*t) * .3
    sf.write(root / "stems/vocals.wav", wave, 16000)
    (root / "lyrics.txt").write_text("private", encoding="utf8")
    return root


def synthetic_analysis(slug, out_path, update_song, **options):
    assert not update_song and slug.startswith("vtmp")
    assert options["note_model"] == "game" and options["harmony_routing"] == "joint"
    if config.load_song(slug)["title"] == "Where You Are":
        assert options["ensemble"] is False
    pitch = 58 if options["pitch_tracker"] == "fcpe" else 59
    syl = dict(t0=5., t1=6., text="la", pitch=pitch, voiced=True)
    w = dict(t0=5., t1=6., text="la", syllables=[syl])
    phrase = dict(t0=5., t1=6., words=[w], spoken=False)
    vj = dict(lead={"phrases": [phrase]}, backing={"notes": []}, summary=options)
    config.save_json(out_path, vj)
    return vj


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for key in ("SONGS", "DIST", "CORPUS"):
        monkeypatch.setattr(config, key, tmp_path / key.lower())
    monkeypatch.setattr(fixture, "FORM", [("verse", 2, 1, .65), ("chorus", 2, 2, .9)])
    monkeypatch.setattr(pipeline, "analyse", synthetic_analysis)
    def judge(wave):
        midi = np.full(len(wave) // 160, np.nan)
        midi[500:600] = 57
        return {"midi": midi, "voiced": np.isfinite(midi)}
    monkeypatch.setattr(check, "crepe_track", judge)
    monkeypatch.setattr(ab, "find_spec", lambda name: True)
    monkeypatch.setattr(ab.model_files, "require", lambda name: None)
    return [source("little_talks", "Little Talks"), source("whereyouare_cast", "Where You Are")]


def test_projects_and_model_controls(home, monkeypatch, capsys):
    def snapshot():
        return {p: build.sha256_file(p) for root in home for p in root.rglob("*") if p.is_file()}
    before = snapshot()
    assert main(["vocals-ab", "--plan"]) == 0
    assert main(["vocals-ab", "--project-only"]) == 0
    assert "private" not in capsys.readouterr().out
    assert snapshot() == before
    summary = (config.DIST / "vocal-tests/comparison.csv").read_text(encoding="utf-8-sig")
    assert "private" not in summary and len(list(csv.DictReader(summary.splitlines()))) == 6
    sheet = (config.DIST / "vocal-tests/comparison.html").read_text(encoding="utf-8")
    assert sheet.count("<table>") == 2 and "private" not in sheet
    assert all(("<h2>" + title + "</h2>") in sheet for title in ("Little Talks", "Where You Are"))
    assert "0:00" in sheet and "100.0%" in sheet
    projects = list(config.SONGS.glob("vab*/song.json"))
    ids = set()
    for path in projects:
        folder = path.parent
        data = config.load_json(path)
        ids.add(data["song_id"])
        root = config.song_dir(data["vocal_test"]["source"])
        assert (folder / "onyx/notes.mid").is_file() and (folder / "onyx/song.yml").is_file()
        assert config.load_json(folder / "qa/report.json")["ok"]
        assert not (folder / "dist/build.json").exists()
        chart = Chart.load(folder / ab.CHART)
        original = Chart.load(root / ab.CHART)
        assert chart.parts["guitar"] == original.parts["guitar"]
        assert build.sha256_file(folder / "stems/vocals.wav") == build.sha256_file(root / "stems/vocals.wav")
        assert chart.parts["vocals"].notes[0].pitch == 57 + ab.LABELS.index(data["vocal_test"]["label"])
        assert playtests.phone_fields({"slug":folder.name})["quality"]["review_times"][0] == 0
    assert len(ids) == 6 and min(ids) > 1950000002
    monkeypatch.setattr(pipeline, "analyse", lambda *a, **kw: pytest.fail("should resume"))
    assert main(["vocals-ab", "--project-only"]) == 0
    assert len(list(config.SONGS.glob("vab*"))) == 6
    assert snapshot() == before


def test_skip_identical_and_reject_changes(home, monkeypatch):
    def identical(*a, **kw):
        kw["pitch_tracker"] = "fcpe"
        return synthetic_analysis(*a, **kw)
    monkeypatch.setattr(pipeline, "analyse", identical)
    rows, packages = ab.compare(home[:1], project_only=True)
    assert not packages and rows[-1]["same_as"] == "B Experimental"
    rows[0]["song"] = "<script>bad</script>"
    rows[0]["recall"] = None
    sheet = ab.listening_sheet(rows)
    assert "Same as B" in sheet and "&lt;script&gt;" in sheet and "<script>" not in sheet
    folder = config.song_dir(rows[0]["slug"])
    (folder / ab.CHART).write_text("{}")
    with pytest.raises(ab.ComparisonError, match="conflicts"):
        ab.compare(home[:1], project_only=True)


def test_refuse_ambiguous_titles_and_invalid_charts(home, monkeypatch):
    config.save_song("alt", dict(title="Where You Are", artist="Alternate"))
    with pytest.raises(ab.ComparisonError, match="specify a folder"):
        ab.resolve("where_you_are")
    with pytest.raises(ab.ComparisonError):
        ab.resolve("../little_talks")
    monkeypatch.setattr(build, "build", lambda *a, **kw: pytest.fail("must stop before building"))
    chart = Chart.load(home[0] / ab.CHART)
    chart.parts.pop("drums")
    chart.save(home[0] / ab.CHART)
    with pytest.raises(ab.ComparisonError, match="part_missing"):
        ab.compare(home[:1], project_only=True)


def test_listen_times_distinguish_parts():
    a = Chart(parts={"vocals": VocalPart(notes=[VocalNote(23040, 1000, 57, "la")])})
    a.parts["harm1"] = VocalPart(notes=[VocalNote(23040, 1000, 57, "la")])
    b = a.copy()
    b.parts["vocals"].notes = [VocalNote(23040, 1000, 58, "la")]
    c = b.copy()
    c.parts["harm2"] = VocalPart(notes=[VocalNote(47040, 700, 60, "la")])
    assert ab.listen_times([a, b, c]) == {"solo": [20], "harmonies": [40]}


class FixturePackage:
    """A test DTA and four inert files in the same folders as an Onyx package."""
    def __init__(self, path):
        self.f = path.open("rb")
        self.folder = "O" + path.stem.upper()
        self.content_id = "UP8802-BLUS30463_00-" + self.folder
        base = f"USRDIR/{self.folder}/songs/{path.stem}"
        self.data = {f"USRDIR/{self.folder}/songs/songs.dta": self.f.read(),
                     f"{base}/{path.stem}.mid.edat": b"chart", f"{base}/{path.stem}.mogg": b"audio",
                     f"{base}/gen/{path.stem}.milo_ps3": b"anim",
                     f"{base}/gen/{path.stem}_keep.png_ps3": b"cover", "ICON0.PNG": b"package icon"}

    def items(self):
        return [dict(name=name, offset=i, size=len(data), overwrite=False, is_dir=False)
                for i, (name, data) in enumerate(self.data.items())]

    def read_data(self, offset, length):
        return list(self.data.values())[offset][:length]


def fake_build(slug, **options):
    assert options == {"project_only":False, "magma":"require", "copy_to_dist":False}
    song = config.load_song(slug)
    folder = "O" + slug.upper()
    dta = f'({slug} (name "{song["title"]}") (artist "Test Band") (song_id {song["song_id"]}) (rank (vocals 150)))'
    out = config.song_dir(slug) / "dist"
    out.mkdir()
    pkg = out / f"{slug}.pkg"
    pkg.write_bytes(dta.encode())
    bundle = FixturePackage(pkg)
    files = {i["name"]: i["size"] for i in bundle.items()}
    bundle.f.close()
    mid = config.song_dir(slug) / "onyx/notes.mid"          # the chart the package is built from
    mid.parent.mkdir(exist_ok=True)
    mid.write_bytes(b"MThd " + slug.encode())
    config.save_json(out / "build.json", dict(slug=slug, folder=folder, shortname=slug,
                     files=files,
                     pkg_file=pkg.name, pkg_size=pkg.stat().st_size, sha256=build.sha256_file(pkg),
                     magma="require", song_id=song["song_id"], roundtrip_tracks=["PART VOCALS"],
                     dta=dict(name=song["title"],rank=dict(vocals=150)), notes_mid_sha256=build.sha256_file(mid)))
    config.mark_stage(slug, "build")


@pytest.fixture
def simulated(home, monkeypatch):
    monkeypatch.setattr(build, "build", fake_build)
    monkeypatch.setattr(build, "inspect_pkg", lambda p: config.load_json(config.song_dir(p.stem) / "dist/build.json"))
    monkeypatch.setattr(ps3, "_pkg_module", lambda: SimpleNamespace(Pkg=FixturePackage))
    monkeypatch.setattr(ps3.time, "sleep", lambda n: None)
    monkeypatch.setattr(ab, "LOCK_WAIT", 0)
    monkeypatch.setattr(ab, "READERS_QUIET", 0)
    # the end-of-song check needs Onyx; its verdict is simulated, the rest of installcheck runs
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None: (True, "OK"))
    console = ps3.LocalConsole(config.ROOT / "fake")
    original = console.root / "dev_hdd0/game/BLUS30463/USRDIR/MAIN/songs/songs.dta"
    original.parent.mkdir(parents=True)
    original.write_bytes(b'(main (name "Existing") (song_id 1950000001))')
    return console, original


def test_install_on_simulator_and_keep_feedback_separate(home, simulated, capsys):
    con, old = simulated
    before = old.read_bytes()
    rows, packages = ab.compare(home)
    assert len(packages) == 6 and len({i["song_id"] for i in packages}) == 6
    ab.install(packages, lambda: con)
    assert old.read_bytes() == before
    records = [r for r in catalog.records() if r.get("slug")]
    assert len(records) == 6 and all(r["state"] == "Installed" for r in records)
    assert {r["title"] for r in rows} == {r["title"] for r in records}
    fields = [playtests.phone_fields(r) for r in records]
    assert len({f["play_id"] for f in fields}) == 6
    playtests.add([dict(song=fields[1]["play_id"], revision=fields[1]["revision"], part="vocals",
                        issue="handoff", at_s=5)])
    assert not playtests.for_song(config.song_dir(records[0]["slug"]))
    capsys.readouterr()
    ab.results(home)
    assert capsys.readouterr().out.count("0:05  vocals  handoff") == 1
    _, resumed = ab.compare(home)
    ab.install(resumed, lambda: con)
    assert len([url for url in con.http_log if url.startswith("/install.ps3/")]) == 6


def test_preflight_checks_last_item_before_first_upload(home, simulated):
    con, old = simulated
    _, packages = ab.compare(home[:1])
    last = packages[-1]
    before = old.read_bytes()
    old.write_bytes(f'(other (name "Other") (song_id {last["song_id"]}))'.encode())
    with pytest.raises(ab.ComparisonError, match="already used"):
        ab.install(packages, lambda: con)
    old.write_bytes(before)
    folder = config.song_dir(last["slug"])
    config.save_json(folder / "qa/report.json", {"ok":False,"errors":["problem"]})
    with pytest.raises(ab.ComparisonError, match="validation"):
        ab.install(packages, lambda: con)
    config.save_json(folder / "qa/report.json", {"ok":True,"errors":[]})
    (folder / "dist" / last["pkg_file"]).write_bytes(b"changed")
    with pytest.raises(ab.ComparisonError, match="package changed"):
        ab.install(packages, lambda: con)
    assert not any(path.startswith("/install") for path in con.http_log)
    assert not list((con.root / "dev_hdd0/packages").iterdir())


@pytest.mark.parametrize("key", ["folder", "shortname", "song_id"])
def test_each_id_is_independently_checked(key):
    p = dict(slug="test", song_id=1950000042, folder="O123", shortname="s123")
    with pytest.raises(ab.ComparisonError, match=key):
        ab.check_collisions([p], [{key:str(p[key]).lower()}])


def test_guided_decline_never_opens_console_and_checks_worker_lock(home, simulated, monkeypatch):
    from filelock import FileLock
    monkeypatch.setattr(config, "ONYX", home[0] / "song.json")
    monkeypatch.setattr(ab.model_files, "install", lambda name: None)
    monkeypatch.setattr(ps3, "open_console", lambda *a: pytest.fail("unexpected connection"))
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    with FileLock(str(config.ROOT / "queue.worker.lock")):
        assert main(["vocals-ab", "--guided", "little_talks"]) == 1
        assert not list(config.SONGS.glob("vab*"))
    assert main(["vocals-ab", "--guided", "little_talks"]) == 0
    output = config.DIST / "vocal-tests/comparison.csv"
    assert output.is_file() and len(list(config.SONGS.glob("vab*/dist/*.pkg"))) == 3
    con, _ = simulated
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    monkeypatch.setattr("builtins.input", lambda prompt: "INSTALL")
    assert main(["vocals-ab", "--guided", "little_talks"]) == 0
    assert len([url for url in con.http_log if url.startswith("/install.ps3/")]) == 3


def test_fail_if_packaged_midi_lost_vocals(home, simulated, monkeypatch):
    def missing(slug, **options):
        fake_build(slug, **options)
        path = config.song_dir(slug) / "dist/build.json"
        config.save_json(path, dict(config.load_json(path), roundtrip_tracks=["EVENTS"]))
    monkeypatch.setattr(build, "build", missing)
    with pytest.raises(ab.ComparisonError, match="track is missing"):
        ab.compare(home[:1])


def test_mirrored_harm1_required_in_package(home):
    root = home[0]
    chart = Chart.load(root / ab.CHART)
    chart.parts["harm2"] = chart.parts["vocals"]
    chart.save(root / ab.CHART)
    fake_build(root.name, project_only=False, magma="require", copy_to_dist=False)
    receipt = root / "dist/build.json"
    config.save_json(receipt, dict(config.load_json(receipt), roundtrip_tracks=["PART VOCALS", "HARM2"]))
    config.save_json(root / "qa/report.json", {"ok": True, "errors": []})
    with pytest.raises(ab.ComparisonError, match="track is missing"):
        ab.package(root, False)


RB3_PAGE = "[ Exit ] BLUS30463 Rock Band 3 01.05 &nbsp; pid=01090200 CPU: 52C HDD: 70 GB free"


def test_resume_six_in_deluxe_without_models_or_rebuild(home, simulated, monkeypatch, capsys):
    con, old = simulated
    roots = old.parents[2]
    icon = roots.parent / "ICON0.PNG"
    icon.write_bytes(b"deluxe icon")
    before = old.read_bytes()
    _, packages = ab.compare(home)
    (con.root / "cpursx.html").write_text(RB3_PAGE)
    with pytest.raises(ps3.DeployError, match="game is running"):
        ps3.check_xmb(con)
    def forbidden(*a, **kw):
        pytest.fail("resume must not analyze, rebuild, or install models")
    for obj, name in ((build, "build"), (ab.model_files, "install"), (pipeline, "analyse"), (check, "run")):
        monkeypatch.setattr(obj, name, forbidden)
    monkeypatch.setattr(ab, "find_spec", lambda name: None)
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    monkeypatch.setattr("builtins.input", lambda prompt: "INSTALL")
    writes = []
    def upload(local, remote):
        assert remote.startswith("/dev_hdd0/packages/waldo-")
        assert "ICON0.PNG" not in remote
        writes.append(remote)
        ps3.LocalConsole.upload(con, local, remote)
    monkeypatch.setattr(con, "upload", upload)
    assert main(["vocals-ab", "--install-only"]) == 0
    assert "Refresh Library" in capsys.readouterr().out
    assert len(writes) == 30 and not list((con.root / "dev_hdd0/packages").iterdir())
    assert old.read_bytes() == before and icon.read_bytes() == b"deluxe icon"
    assert all((roots / i["folder"] / "songs/songs.dta").is_file() for i in packages)
    assert len([r for r in catalog.records() if r.get("slug") and r["state"] == "Installed"]) == 6
    assert main(["vocals-ab", "--install-only"]) == 0
    assert len(writes) == 30
    assert set(con.http_log) == {"/cpursx.ps3"}


def test_playtest_only_preserves_abc_and_resumes_in_deluxe(home, simulated, monkeypatch, capsys):
    from importlib.util import find_spec
    from rb3f.midi_io import write_midi

    con, old = simulated
    old_data = old.read_bytes()
    (con.root / "cpursx.html").write_text(RB3_PAGE)
    pkg = con.root / "dev_hdd0/packages/Beatles-test.pkg"
    pkg.write_bytes(b"opaque")
    assert ab.beatles_locations(con) == ["/dev_hdd0/packages/Beatles-test.pkg"]
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    monkeypatch.setattr("builtins.input", lambda prompt: "INSTALL")
    before = [ab.inputs(root)[3] for root in home]
    sheet = config.SONGS / "Waldo-Cues.json"
    uncued = [ab.inputs(root, revision=True)[3] for root in home]
    config.save_json(sheet, {"littletalks": [{"match": "private sample", "share": True}]})
    assert ab.inputs(home[0], revision=True)[3] != uncued[0]
    assert ab.inputs(home[1], revision=True)[3] == uncued[1]
    write_midi(Chart.load(home[0] / ab.CHART), home[0] / "reference.mid")
    rows, packages = ab.compare(home, revision=True)
    assert len(packages) == len(home) == 2
    assert [ab.inputs(root)[3] for root in home] == before
    assert all(row["version"] == "D Playtest" for row in rows)
    assert bool(rows[0]["chart_scores"]) == (find_spec("mir_eval") is not None)
    assert not rows[1]["chart_scores"]
    assert "private sample" not in str(rows)
    assert all("private sample" not in str(config.load_song(r["slug"])) for r in rows)
    ab.report(rows)
    reports = config.DIST / "vocal-tests"
    assert not (reports / "comparison.csv").exists()
    assert "D Playtest" in (reports / "playtest.html").read_text(encoding="utf-8")
    assert main(["vocals-ab", "--revision", "--install-only"]) == 0
    assert old.read_bytes() == old_data and pkg.read_bytes() == b"opaque"
    output = capsys.readouterr().out
    assert "Skipping twist_and_shout" in output and "Skipping jersey_giant" in output
    assert "Beatles-test.pkg" in output and "Transfers complete" in output
    assert main(["vocals-ab", "--revision", "--plan", "absent"]) != 0


def _shifted_start(slug, out_path, **options):
    vj = synthetic_analysis(slug, out_path, **options)
    ph = vj["lead"]["phrases"][0]
    w = ph["words"][0]
    ph["t0"] = w["t0"] = w["syllables"][0]["t0"] = 4.88
    config.save_json(out_path, vj)
    return vj


def _second_opinion(path):
    from test_vocal_handoffs import voice
    return voice((5., 6., -12., 57)), None


def test_handoffs_reuses_untouched_d_and_installs_only_changed_e(home, simulated, monkeypatch, capsys):
    con, old = simulated
    before = old.read_bytes()
    (con.root / "cpursx.html").write_text(RB3_PAGE)
    monkeypatch.setattr(pipeline, "analyse", _shifted_start)
    monkeypatch.setattr(ab.handoffs, "tracks", _second_opinion)
    d, _ = ab.compare(home[:1], revision=True)
    folder = config.song_dir(d[0]["slug"])

    def hashes():
        return {p: build.sha256_file(p) for root in (home[0], folder) for p in root.rglob("*") if p.is_file()}

    initial = hashes()
    monkeypatch.setattr(pipeline, "analyse", lambda *a, **kw: pytest.fail("re-analyzed D"))
    monkeypatch.setattr(ab.model_files, "require", lambda name: pytest.fail("looked for GAME on a reused D"))
    monkeypatch.setattr(ab.model_files, "install", lambda name: pytest.fail("downloaded GAME again"))
    rows, packages = ab.compare(home[:1], paired=True)
    assert [r["status"] for r in rows] == ["Reference", "Candidate"]
    assert len(packages) == 1 and packages[0]["slug"] == rows[-1]["slug"]
    assert rows[-1]["unvoiced_s"] < rows[0]["unvoiced_s"] and rows[-1]["edits_onsets"] == 1
    ab.report(rows)
    base = config.DIST / "vocal-tests"
    assert "Complete replies" in (base / "handoffs.html").read_text(encoding="utf-8")
    summary = config.load_json(base / "handoffs-summary.json")
    assert len(summary) == 2 and "private" not in str(summary) and "vab" not in str(summary)
    assert "slug" not in summary[0] and "song_id" not in summary[0] and "package" not in summary[0]
    assert (base / "handoffs.csv").is_file() and not (base / "playtest.csv").exists()
    monkeypatch.setattr(ab.handoffs, "tracks", lambda *a: pytest.fail("ran tracker again"))
    monkeypatch.setattr(build, "build", lambda *a, **kw: pytest.fail("rebuilt"))
    monkeypatch.setattr(ab, "find_spec", lambda name: None)
    assert main(["vocals-ab", "--handoffs", "--project-only", home[0].name]) == 0
    monkeypatch.setattr(ps3, "open_console", lambda args: con)
    monkeypatch.setattr("builtins.input", lambda prompt: "INSTALL")
    assert main(["vocals-ab", "--handoffs", "--install-only", home[0].name]) == 0
    assert "Transfers complete" in capsys.readouterr().out
    assert {d.name for d in old.parents[2].iterdir()} == {"MAIN", packages[0]["folder"]}
    assert old.read_bytes() == before and initial == hashes()


@pytest.mark.parametrize("scenario", ["identical", "silent", "lost_reply", "lost_lead", "changed_word"])
def test_handoffs_skip_or_hold_regressions(home, monkeypatch, scenario):
    monkeypatch.setattr(ab.handoffs, "tracks", _second_opinion)
    monkeypatch.setattr(build, "build", lambda *a, **kw: pytest.fail("must skip package"))
    if scenario != "identical":
        monkeypatch.setattr(pipeline, "analyse", _shifted_start)
    if scenario == "silent":
        real = check.run
        def flag(folder, **kwargs):
            real(folder, **kwargs)
            if config.load_song(folder.name)["vocal_test"]["label"] == ab.CANDIDATE:
                path = folder / "qa/vocals/check.json"
                data = config.load_json(path)
                data["notes"]["silent"] += 1
                config.save_json(path, data)
        monkeypatch.setattr(check, "run", flag)
    elif scenario == "lost_lead":
        monkeypatch.setattr(ab.handoffs, "retention", lambda *a: dict(d_s=9., e_s=10., longest_loss_s=.24))
    elif scenario == "lost_reply":
        outcomes = iter([({1}, 2), ({2}, 2)])
        monkeypatch.setattr(ab.handoffs, "replies", lambda *a: next(outcomes))
    elif scenario == "changed_word":
        def edit(vj, *args):
            vj["lead"]["phrases"][0]["words"][0]["syllables"][0]["text"] = "other"
        monkeypatch.setattr(ab.handoffs, "refine", edit)
        with pytest.raises(ab.ComparisonError, match="Solo lyric sequence"):
            ab.compare(home[:1], paired=True)
        return
    rows, packages = ab.compare(home[:1], paired=True)
    assert not packages
    assert rows[-1]["status"] == ("Unchanged" if scenario == "identical" else "Review")


def test_deluxe_refuses_other_games_and_stops_before_first_upload(home, simulated):
    con, old = simulated
    _, packages = ab.compare(home[:1])
    page = con.root / "cpursx.html"
    for text in ["Unrecognized", RB3_PAGE.replace("BLUS30463", "BLES00000"),
                 RB3_PAGE.replace("BLUS30463", "Other"), RB3_PAGE.replace("70 GB", "1 MB")]:
        page.write_text(text)
        with pytest.raises(ps3.DeployError):
            ab.install(packages, lambda: con)
    page.write_text(RB3_PAGE)
    last = packages[-1]
    last["files"]["USRDIR/../PARAM.SFO"] = 4
    config.save_json(config.song_dir(last["slug"]) / "dist/build.json", last)
    with pytest.raises(ps3.DeployError, match="unexpected song files"):
        ab.install(packages, lambda: con)
    assert not list((con.root / "dev_hdd0/packages").iterdir())
    assert {f.name for f in old.parents[2].iterdir()} == {"MAIN"}


def test_deluxe_incomplete_staging_never_publishes(home, simulated, monkeypatch):
    con, old = simulated
    _, packages = ab.compare(home[:1])
    page = con.root / "cpursx.html"
    page.write_text(RB3_PAGE)
    with monkeypatch.context() as m:
        m.setattr(con, "sha256", lambda remote: "bad")
        with pytest.raises(ps3.DeployError, match="verification failed"):
            ab.install(packages, lambda: con)
    with monkeypatch.context() as m:
        def exit_game(local, remote):
            ps3.LocalConsole.upload(con, local, remote)
            page.write_text(con.XMB_PAGE)
        m.setattr(con, "upload", exit_game)
        with pytest.raises(ps3.DeployError, match="closed"):
            ab.install(packages, lambda: con)
    assert {f.name for f in old.parents[2].iterdir()} == {"MAIN"}
    assert not (config.CORPUS / "library.json").exists()


def test_install_only_without_saved_build_does_not_create_copies(home, simulated):
    assert main(["vocals-ab", "--install-only"]) == 1
    assert not list(config.SONGS.glob("vab*"))
    assert not simulated[0].http_log


# ----------------------------------------------------------------------------- console rules
def closing_console(con, monkeypatch):
    """`con` that records when it is opened and closed."""
    events = []
    monkeypatch.setattr(con, "close", lambda: events.append("close"))
    return events, lambda: events.append("open") or con


@pytest.mark.parametrize("page", ["xmb", "deluxe"])
def test_install_holds_the_console_lock_for_the_whole_batch(home, simulated, monkeypatch, page):
    con, _ = simulated
    _, packages = ab.compare(home[:1])
    if page == "deluxe":
        (con.root / "cpursx.html").write_text(RB3_PAGE)
    held = []
    scan = ps3.scan_library
    def locked(name, real):
        def call(*a, **kw):
            held.append((name, consolelock.install_lock_path().is_dir() and consolelock.ftp_paused()))
            return real(*a, **kw)
        return call
    monkeypatch.setattr(ps3, "scan_library", locked("scan", scan))
    monkeypatch.setattr(ps3, "deploy", locked("deploy", ps3.deploy))
    monkeypatch.setattr(ps3, "deploy_rb3_folder", locked("folder", ps3.deploy_rb3_folder))
    checks = []
    monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None:
                        checks.append((slug, consolelock.install_lock_path().is_dir())) or (True, "OK"))
    events, opener = closing_console(con, monkeypatch)
    ab.install(packages, opener)
    kind = "folder" if page == "deluxe" else "deploy"
    assert held == [("scan", True)] + [(kind, True)] * 3
    assert checks == [(p["slug"], True) for p in packages]           # every package checked under the lock
    assert events == ["open", "close"]
    assert not consolelock.install_lock_path().exists() and not consolelock.ftp_paused()


def test_install_refuses_while_another_job_holds_the_console(home, simulated, monkeypatch, capsys):
    con, _ = simulated
    ab.compare(home[:1])
    monkeypatch.setattr(ps3, "open_console", lambda args: pytest.fail("console opened while the link is busy"))
    monkeypatch.setattr("builtins.input", lambda prompt: "INSTALL")
    other = consolelock.take(wait=0)                                 # e.g. scripts/batch_songs.py --install
    try:
        assert main(["vocals-ab", "--install-only", "little_talks"]) == 1
    finally:
        other.release()
    out = capsys.readouterr().out
    assert "another job is using the PS3 link" in out and f"pid {os.getpid()}" in out   # names the holder
    assert con.http_log == [] and not list((con.root / "dev_hdd0/packages").iterdir())


@pytest.mark.parametrize("problem", ["end check", "chart changed", "hard errors"])
def test_install_refuses_a_package_that_fails_the_checks(home, simulated, monkeypatch, problem):
    con, old = simulated
    _, packages = ab.compare(home[:1])
    last = config.song_dir(packages[-1]["slug"])
    if problem == "end check":
        monkeypatch.setattr(installcheck, "end_of_song", lambda slug, pkg=None, mid=None:
                            (False, "DEFECT: audio stops early") if slug == last.name else (True, "OK"))
    if problem == "chart changed":
        (last / "onyx/notes.mid").write_bytes(b"MThd edited after the build")
    if problem == "hard errors":
        config.save_json(last / "qa/report.json", {"ok": True, "errors": [], "warnings": [],
                                                   "hard_errors": ["no_vocals"]})
        monkeypatch.setattr(build, "qa_hard_errors", lambda report: report.get("hard_errors", []))
    events, opener = closing_console(con, monkeypatch)
    with pytest.raises(ab.ComparisonError, match=last.name):
        ab.install(packages, opener)
    assert events == [] and con.http_log == []                       # refused before the console
    assert not list((con.root / "dev_hdd0/packages").iterdir())
    assert {f.name for f in old.parents[2].iterdir()} == {"MAIN"}
    assert not consolelock.install_lock_path().exists()


def test_install_stops_between_files_when_the_lock_is_lost(home, simulated, monkeypatch):
    con, old = simulated
    _, packages = ab.compare(home[:1])
    (con.root / "cpursx.html").write_text(RB3_PAGE)
    lock = consolelock.install_lock_path()
    uploads, taken = [], []
    def upload(local, remote):
        ps3.LocalConsole.upload(con, local, remote)                  # a whole file, never cut short
        uploads.append(remote)
        if len(uploads) == 2:                                        # another job takes the link over
            lock.rename(lock.with_name("lost"))
            taken.append(consolelock.take(wait=0))
    monkeypatch.setattr(con, "upload", upload)
    events, opener = closing_console(con, monkeypatch)
    try:
        with pytest.raises(consolelock.ConsoleBusy, match="between files"):
            ab.install(packages, opener)
    finally:
        for other in taken:
            other.release()
    assert len(uploads) == 2                                          # stopped before the third file
    assert events == ["open", "close"]
    assert {f.name for f in old.parents[2].iterdir()} == {"MAIN"}  # nothing published in the library
    assert not (config.CORPUS / "library.json").exists()
