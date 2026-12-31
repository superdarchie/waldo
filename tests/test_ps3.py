"""Deploy / library / build-helper tests against a simulated console (never the real PS3).

Run: R:\\.venv\\Scripts\\python.exe -I -m pytest R:\\tests\\test_ps3.py -q
The deploy tests need a pkg built by `rb3f build _buildtest_song1` (skipped otherwise).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rb3f import build, config, ps3

BUILT = config.SONGS / "_buildtest_song1"


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    songs = tmp_path / "songs"
    corpus = tmp_path / "corpus"
    songs.mkdir()
    corpus.mkdir()
    monkeypatch.setattr(config, "SONGS", songs)
    monkeypatch.setattr(config, "CORPUS", corpus)
    return tmp_path


def _install_built_song(sandbox) -> str:
    if not (BUILT / "dist" / "build.json").exists():
        pytest.skip("run `rb3f build _buildtest_song1` first")
    dst = config.SONGS / "s1"
    (dst / "dist").mkdir(parents=True)
    info = json.loads((BUILT / "dist" / "build.json").read_text(encoding="utf-8"))
    shutil.copy(BUILT / "dist" / info["pkg_file"], dst / "dist" / info["pkg_file"])
    shutil.copy(BUILT / "dist" / "build.json", dst / "dist" / "build.json")
    shutil.copy(BUILT / "song.json", dst / "song.json")
    return "s1"


# ----------------------------------------------------------------------------- song ids
def test_allocate_song_id(sandbox):
    assert ps3.allocate_song_id() == 1950000000
    config.save_json(config.CORPUS / "library.json", [{"song_id": 1950000004}, {"song_id": "abc"},
                                                        {"song_id": 123}])
    assert ps3.allocate_song_id() == 1950000005
    config.save_json(config.SONGS / "x" / "song.json", {"song_id": 1950000010})
    assert ps3.allocate_song_id() == 1950000011
    assert ps3.allocate_song_id(exclude_slug="x") == 1950000005


# ----------------------------------------------------------------------------- cpursx
HOME = """<b>webMAN MOD</b> Refresh Eject Insert Restart Shutdown
<a href="/cpursx.ps3?up">CPU: 59°C (MAX: 68°C)<br>RSX: 67°C</a><hr>
<a href="/cpursx.ps3?dn">CPU: 138°F (MAX: 154°F)<br>RSX: 152°F</a>
<br>GPU: 500 Mhz &bull; VRAM: 650/650 Mhz<hr>
<a href="/games.ps3">MEM: 1,580 KB (XMB)</a><br>
<a href="/dev_hdd0">HDD: 9.5 GB free</a><hr>"""


def test_home_screen_without_exit_button(tmp_path):
    con = ps3.LocalConsole(tmp_path)
    (tmp_path / "cpursx.html").write_text(HOME, encoding="utf-8")
    state = ps3.check_xmb(con)
    assert state["parsed"] and state["running"] is None and state["running_text"] == ""
    assert state["hdd_free_mb"] == 9728
    with pytest.raises(ps3.DeployError, match="only 9728 MB"):
        ps3.check_xmb(con, need_mb=10000)
    assert ps3.parse_cpursx(HOME.replace("1,580 KB", "1580&nbsp;KB"))["parsed"]
    assert ps3.parse_cpursx(HOME + "<a>Mounted /dev_bdvd/BLUS30463</a>")["parsed"]


@pytest.mark.parametrize("page", [
    HOME.replace("(XMB)", ""),
    HOME.replace("(XMB)", "") + "<script>MEM: 1,580 KB (XMB)</script>",
    HOME.replace("RSX:", "other:"),
    HOME.replace("MEM: 1,580 KB", "Mode:"),
    HOME.replace("(XMB)", "") + "Back to (XMB)",
    "BLUS30463 Rock Band 3 " + HOME,
    "[ Exit ] BLES00000 Other Game " + HOME,
    "<a href='/xmb.ps3$exit'>Exit</a> " + HOME,
    "pid=01090200 " + HOME,
    "[<a href='/xmb.ps3$exit'>Exit</a>] CPU: 55°C RSX: 53°C",
])
def test_incomplete_or_conflicting_home_page_never_allows_install(tmp_path, page):
    con = ps3.LocalConsole(tmp_path)
    (tmp_path / "cpursx.html").write_text(page, encoding="utf-8")
    with pytest.raises(ps3.DeployError):
        ps3.check_xmb(con)
    with pytest.raises(ps3.DeployError):
        ps3.check_install_target(con, allow_rb3=True)


def test_parse_cpursx():
    xmb = "<b>webMAN</b> <a>[ Exit ]</a> <br>CPU: 55°C RSX: 50°C HDD: 123.4 GB free"
    st = ps3.parse_cpursx(xmb)
    assert st["parsed"] and st["running"] is None and st["running_text"] == ""
    assert abs(st["hdd_free_mb"] - 123.4 * 1024) < 1
    game = "[ Exit ] <a href='/dev_hdd0/game/BLUS30463'>BLUS30463 Rock Band 3</a> CPU: 60°C"
    st = ps3.parse_cpursx(game)
    assert st["running"] == "BLUS30463"
    assert ps3.parse_cpursx("<html>something else</html>")["parsed"] is False


# ----------------------------------------------------------------------------- library
def test_merge_library_keeps_extra_keys():
    old = [{"folder": "F", "shortname": "a", "title": "old", "mid": "corpus/mid/x.mid"},
           {"folder": "G", "shortname": "b", "title": "gone"}]
    new = [{"folder": "F", "shortname": "a", "title": "new"}]
    out = ps3.merge_library(old, new, replace_all=True)
    assert out == [{"folder": "F", "shortname": "a", "title": "new", "mid": "corpus/mid/x.mid"}]
    out = ps3.merge_library(old, [{"folder": "H", "shortname": "c"}], replace_all=False)
    assert len(out) == 3


@pytest.mark.real_data   # reads the factory's real files (read-only)
def test_library_scan_local_corpus(tmp_path):
    usr = config.ROOT / "corpus" / "ps3_raw" / "USRDIR"
    if not usr.exists():
        pytest.skip("no local mirror")
    rows = []
    for d in sorted(usr.iterdir())[:20]:
        f = d / "songs" / "songs.dta"
        if f.exists():
            rows += ps3.rows_from_dta_bytes(f.read_bytes(), d.name)
    assert rows and all("tiers" in r and r["folder"] for r in rows)
    ps3.write_library(rows, tmp_path / "l.json", tmp_path / "l.csv")
    head = (tmp_path / "l.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert head.startswith("title,artist,shortname,song_id,G,B,D,K,vocal_parts")


def test_rank_tier_roundtrip():
    for part, table in build.TIER_RANKS.items():
        key = "drum" if part == "drums" else part
        for t, r in enumerate(table, start=1):
            assert ps3.rank_to_tier(key, r) == t
            assert build._rank_to_tier(part, r) == t


# ----------------------------------------------------------------------------- build helpers
def test_qa_hard_errors_shapes():
    assert build.qa_hard_errors({"hard_errors": ["x"]}) == ["x"]
    assert build.qa_hard_errors({"errors": [{"rule": "r"}]})
    assert build.qa_hard_errors({"summary": {"hard": 2}})
    assert build.qa_hard_errors({"issues": [{"level": "hard", "message": "m"}, {"level": "warn"}]}) == ["m"]
    assert build.qa_hard_errors({"hard_errors": [], "warnings": ["w"]}) == []
    assert build.qa_hard_errors({"ok": False})


def test_make_song_yml_routing():
    mid = {"parts": {"drums": {"nps": 4.0}, "bass": {"nps": 2.0}, "vocals": {"nps": 1.0}}, "harmonies": 3}
    stems = {s: {"channels": 2} for s in ("drums", "bass", "guitar", "vocals", "backing")}
    song = {"title": "T", "artist": "A", "song_id": 1950000001, "difficulty": {"bass": {"rank": 200}}}
    y, notes = build.make_song_yml(song, mid, stems, "cover.png")
    plan = y["plans"]["main"]
    assert plan["parts"] == {"drums": "drums", "bass": "bass", "vocal": "vocals"}
    assert plan["song"] == {"mix": ["backing", "guitar"]}          # uncharted guitar -> backing
    assert y["parts"]["vocal"]["vocal"]["count"] == 3
    assert y["parts"]["bass"]["grybo"]["difficulty"] == {"rank": 200}
    assert y["targets"]["rb3"]["song-id"] == 1950000001
    assert "guitar" not in y["parts"]


def test_cover(tmp_path):
    p = build.make_cover("A Fairly Long Song Title Here", "Some Artist", tmp_path / "c.png")
    from PIL import Image

    assert Image.open(p).size == (512, 512)


# ----------------------------------------------------------------------------- deploy (fake)
def test_deploy_dry_run(sandbox):
    slug = _install_built_song(sandbox)
    plan = ps3.deploy(slug, con=None, dry_run=True)
    assert plan["expect"].endswith(f"USRDIR/{plan['folder']}/songs/songs.dta")
    assert plan["install_url"] == f"/install.ps3/dev_hdd0/packages/{slug}.pkg" or plan["install_url"].startswith("/install.ps3/")


def test_deploy_fake_console(sandbox):
    slug = _install_built_song(sandbox)
    con = ps3.LocalConsole(sandbox / "ps3", install_delay_polls=3)
    res = ps3.deploy(slug, con=con, poll=0.01, timeout=10)
    assert res["installed"] and not res["pkg_left_on_console"]
    assert "/cpursx.ps3" in con.http_log and any(h.startswith("/install.ps3/") for h in con.http_log)
    lib = json.loads((config.CORPUS / "library.json").read_text(encoding="utf-8"))
    assert lib[-1]["folder"] == res["folder"] and lib[-1]["origin"] == "rb3f"
    assert (config.CORPUS / "library.csv").exists()
    with pytest.raises(ps3.DeployError, match="already exists"):
        ps3.deploy(slug, con=con, poll=0.01, timeout=10)
    # the fake console can then be scanned like the real one
    rows, errors = ps3.scan_library(con, "/dev_hdd0/game/BLUS30463/USRDIR")
    assert not errors and rows[0]["folder"] == res["folder"]


def test_deploy_refuses_when_game_running(sandbox):
    slug = _install_built_song(sandbox)
    con = ps3.LocalConsole(sandbox / "ps3")
    (sandbox / "ps3" / "cpursx.html").write_text("[ Exit ] BLUS30463 Rock Band 3 CPU: 60C", encoding="utf-8")
    with pytest.raises(ps3.DeployError, match="game is running"):
        ps3.deploy(slug, con=con, poll=0.01, timeout=1)
    assert not list((sandbox / "ps3" / "dev_hdd0" / "packages").iterdir())   # nothing uploaded


def test_deploy_detects_bad_readback(sandbox):
    slug = _install_built_song(sandbox)

    class Corrupting(ps3.LocalConsole):
        def upload(self, local, remote):
            super().upload(local, remote)
            p = self._p(remote)
            b = bytearray(p.read_bytes())
            b[1000] ^= 0xFF
            p.write_bytes(bytes(b))

    con = Corrupting(sandbox / "ps3")
    with pytest.raises(ps3.DeployError, match="SHA-256 mismatch"):
        ps3.deploy(slug, con=con, poll=0.01, timeout=1)
    assert not con.http_log or all(not h.startswith("/install.ps3/") for h in con.http_log)


def test_deploy_refuses_song_id_clash(sandbox):
    slug = _install_built_song(sandbox)
    info = json.loads((config.SONGS / slug / "dist" / "build.json").read_text(encoding="utf-8"))
    config.save_json(config.CORPUS / "library.json", [{"song_id": info["song_id"], "folder": "OTHER",
                                                        "title": "x", "shortname": "x"}])
    with pytest.raises(ps3.DeployError, match="already used"):
        ps3.deploy(slug, con=ps3.LocalConsole(sandbox / "ps3"), poll=0.01, timeout=1)
