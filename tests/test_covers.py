"""rb3f.covers without a GPU: prompts, content rules, file layout, song.json update."""
import json

import pytest
from PIL import Image

from rb3f import config, covers
from rb3f.cover_concepts import CONCEPTS


def _song(tmp_path, slug, **extra):
    d = tmp_path / slug
    d.mkdir(parents=True)
    song = {"slug": slug, "title": "Some Song", "artist": "Some Band", "genre": "rock", "cover": None,
            "stages": {"separate": {"done": True}}}
    song.update(extra)
    (d / "song.json").write_text(json.dumps(song, indent=1), encoding="utf-8")
    return d


class FakeRenderer:
    def __init__(self):
        self.encoded, self.rendered, self.closed = [], [], False
        self.unet_mode = "fake"

    def encode(self, prompts):
        self.encoded += prompts
        return [("emb", p) for p in prompts]

    def render(self, emb, seed, steps):
        self.rendered.append((emb[1], seed, steps))
        return Image.new("RGB", (covers.SIZE, covers.SIZE), (seed % 256, 10, 20))

    def close(self):
        self.closed = True


@pytest.fixture
def songs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SONGS", tmp_path)
    return tmp_path


def test_every_concept_passes_the_rules_and_fits_clip():
    for slug, c in CONCEPTS.items():
        assert c["concept"] and c["prompt"], slug
        spec = covers.build_prompt(slug, {"title": "x", "artist": "Nobody Real", "genre": "rock"})
        assert spec["source"] == "concepts"
        assert len(spec["prompt"].split()) < 60, slug          # CLIP reads ~75 tokens


def test_artist_names_split():
    assert covers.artist_names("Opetaia Foa'i & Lin-Manuel Miranda") == ["Opetaia Foa'i", "Lin-Manuel Miranda"]
    assert covers.artist_names("The Lion King Cast") == ["Lion King"]
    assert covers.artist_names("Idina Menzel & Michael Bublé") == ["Idina Menzel", "Michael Bublé"]


@pytest.mark.parametrize("bad", [
    "a portrait of Kurt Cobain on a stage", "a cat in the likeness of a pop star", "neon sign with text",
    "Simba on a rock", "a lion cub at sunrise", "a band logo in chrome", "a nude statue", "a knife fight",
    "michael buble in snow",                                   # accents and case are folded
])
def test_deny_list(bad):
    with pytest.raises(covers.CoverError):
        covers.check_prompt(bad)


def test_artist_from_song_is_denied_but_common_words_are_not():
    song = {"title": "Song", "artist": "Queen", "genre": "classicrock"}
    with pytest.raises(covers.CoverError):
        covers.build_prompt("xx", song, override="a queen bee wearing a crown")
    assert covers.build_prompt("xx", song, override="a bee wearing a crown")["source"] == "override"


def test_whole_word_matching():
    covers.check_prompt("a scarf and a signal flare over a swordfish")   # scar/sign/sword are not whole words
    with pytest.raises(covers.CoverError):
        covers.check_prompt("a sword")


def test_fallback_uses_title_and_genre_without_names():
    spec = covers.build_prompt("unknown", {"title": "Twist and Shout (Remastered)", "artist": "Some Band",
                                           "genre": "classicrock"})
    assert spec["source"] == "fallback"
    assert "twist and shout" in spec["prompt"] and "remastered" not in spec["prompt"].lower()
    assert covers.GENRE_MOTIFS["classicrock"] in spec["prompt"]
    # a title that would name the artist falls back to the genre scene only
    spec = covers.build_prompt("unknown", {"title": "Ballad of Some Band", "artist": "Some Band", "genre": "zzz"})
    assert "some band" not in spec["prompt"].lower()


def test_generate_layout_and_song_json(songs):
    d = _song(songs, "s1")
    fake = FakeRenderer()
    res = covers.generate(["s1", "missing"], candidates=3, steps=2, renderer_factory=lambda: fake, log=lambda *a: None)
    assert res["skipped"] == ["missing"] and not res["failed"]
    cd = d / "cover"
    assert sorted(p.name for p in cd.iterdir()) == ["candidate_1.png", "candidate_2.png", "candidate_3.png",
                                                     "cover.png", "meta.json", "prompt.txt"]
    meta = json.loads((cd / "meta.json").read_text(encoding="utf-8"))
    assert [c["n"] for c in meta["candidates"]] == [1, 2, 3] and meta["picked"] == 1
    seeds = [c["seed"] for c in meta["candidates"]]
    assert seeds == [covers.default_seed("s1") + k for k in range(3)]
    assert all(c["steps"] == 2 and c["guidance_scale"] == 0.0 for c in meta["candidates"])
    assert meta["model"] == "stabilityai/sdxl-turbo"
    assert fake.closed and len(fake.encoded) == 1 and len(fake.rendered) == 3
    song = json.loads((d / "song.json").read_text(encoding="utf-8"))
    assert song["cover"] == "cover/cover.png"
    assert song["stages"] == {"separate": {"done": True}}           # other keys untouched
    assert Image.open(cd / "cover.png").size == (512, 512)
    assert Image.open(cd / "cover.png").tobytes() == Image.open(cd / "candidate_1.png").tobytes()
    assert not list(d.glob("*.tmp")) and not list(cd.glob("*.tmp"))


def test_rerun_appends_candidates_and_pick(songs):
    d = _song(songs, "s1")
    covers.generate(["s1"], candidates=2, renderer_factory=FakeRenderer, log=lambda *a: None)
    covers.generate(["s1"], candidates=2, seed=1000, renderer_factory=FakeRenderer, log=lambda *a: None)
    meta = json.loads((d / "cover" / "meta.json").read_text(encoding="utf-8"))
    assert [c["n"] for c in meta["candidates"]] == [1, 2, 3, 4]
    assert [c["seed"] for c in meta["candidates"]][2:] == [1000, 1001]
    assert meta["picked"] == 3
    covers.pick("s1", 2)
    meta = json.loads((d / "cover" / "meta.json").read_text(encoding="utf-8"))
    assert meta["picked"] == 2
    assert Image.open(d / "cover" / "cover.png").tobytes() == Image.open(d / "cover" / "candidate_2.png").tobytes()
    with pytest.raises(covers.CoverError):
        covers.pick("s1", 9)


def test_custom_cover_is_not_clobbered(songs):
    d = _song(songs, "s1", cover="art/mine.jpg")
    res = covers.generate(["s1"], candidates=1, renderer_factory=FakeRenderer, log=lambda *a: None)
    assert "s1" in res["failed"]
    assert json.loads((d / "song.json").read_text(encoding="utf-8"))["cover"] == "art/mine.jpg"
    covers.pick("s1", 1, force=True)
    assert json.loads((d / "song.json").read_text(encoding="utf-8"))["cover"] == "cover/cover.png"


def test_set_song_cover_rereads_file(songs, monkeypatch):
    d = _song(songs, "s1")
    p = d / "song.json"
    real_read = type(p).read_text
    calls = {"n": 0}

    def racing_read(self, *a, **k):
        txt = real_read(self, *a, **k)
        if self.name == "song.json":
            calls["n"] += 1
            if calls["n"] == 2:          # another job writes a stage record between our read and replace
                s = json.loads(txt)
                s["stages"]["chart"] = {"done": True}
                self.write_text(json.dumps(s, indent=1), encoding="utf-8")
                txt = real_read(self, *a, **k)
        return txt

    monkeypatch.setattr(type(p), "read_text", racing_read)
    assert covers.set_song_cover("s1") is True
    monkeypatch.undo()
    song = json.loads(p.read_text(encoding="utf-8"))
    assert song["cover"] == "cover/cover.png" and song["stages"]["chart"] == {"done": True}


def test_rejected_prompt_never_reaches_renderer(songs):
    _song(songs, "s1")
    fake = FakeRenderer()
    with pytest.raises(covers.CoverError):
        covers.generate(["s1"], prompt="a sketch of Freddie Mercury", renderer_factory=lambda: fake,
                        log=lambda *a: None)
    assert fake.encoded == []


def test_bad_steps():
    with pytest.raises(covers.CoverError):
        covers.generate([], steps=8)


def test_contact_sheet(songs, tmp_path):
    for s in ("a1", "a2", "a3"):
        _song(songs, s)
    covers.generate(["a1", "a3"], candidates=1, renderer_factory=FakeRenderer, log=lambda *a: None)
    out = covers.contact_sheet(["a1", "a2", "a3"], tmp_path / "sheet.png", cols=2, tile=64)
    im = Image.open(out)
    assert im.width == 12 + 2 * (64 + 12)          # two covers -> one row of two


def test_build_accepts_generated_cover(songs):
    """The build's cover step (rb3f.build) resolves the relative path against the song folder."""
    from pathlib import Path

    d = _song(songs, "s1")
    covers.generate(["s1"], candidates=1, renderer_factory=FakeRenderer, log=lambda *a: None)
    song = json.loads((d / "song.json").read_text(encoding="utf-8"))
    src = Path(song["cover"])
    assert not src.is_absolute() and (d / src).exists()


def test_iter_safetensors_matches_reference(tmp_path):
    import torch
    from safetensors.torch import save_file

    ref = {"a.weight": torch.randn(3, 4).half(), "b.bias": torch.arange(5, dtype=torch.float32),
           "c.idx": torch.tensor([1, 2], dtype=torch.int64), "d.empty": torch.zeros(0)}
    p = tmp_path / "w.safetensors"
    save_file(ref, str(p))
    got = dict(covers.iter_safetensors(p))
    assert set(got) == set(ref)
    for k, v in ref.items():
        assert got[k].dtype == v.dtype and torch.equal(got[k], v), k


def test_cli_registered():
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers()
    covers.register(sub)
    a = ap.parse_args(["cover", "x", "--seed", "5", "--candidates", "2", "--prompt", "a cat"])
    assert a.slugs == ["x"] and a.seed == 5 and a.candidates == 2 and a.func is covers._cmd
    assert ap.parse_args(["cover", "a", "b"]).slugs == ["a", "b"]
    a = ap.parse_args(["cover", "--all"])
    assert a.all and a.steps == covers.DEFAULT_STEPS
