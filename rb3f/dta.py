"""Minimal reader for Rock Band `songs.dta` files (Harmonix DTA s-expressions).

Only what the factory needs: parse to nested Python lists, then flatten each
top-level song entry into a plain dict. Handles quoted strings, 'quoted
symbols', bare symbols, ints/floats and `;` comments (Onyx/C3 write their
provenance block as comments, which we keep separately).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class Sym(str):
    """A DTA symbol (as opposed to a "quoted string")."""

    def __repr__(self) -> str:  # pragma: no cover - debug only
        return f"Sym({str.__repr__(self)})"


@dataclass
class ParsedDta:
    entries: list          # list of top-level lists
    comments: list[str]    # every ';' comment line, in order


def _decode(raw: bytes) -> str:
    # RB3 dtas are latin-1 unless they carry ('encoding' 'utf8'); a BOM also means utf-8.
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    head = raw[:200000]
    if b"utf8" in head or b"utf-8" in head:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def tokenize(text: str):
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == ";":
            j = text.find("\n", i)
            j = n if j < 0 else j
            yield ("comment", text[i + 1:j].rstrip("\r"))
            i = j
        elif c in "()":
            yield (c, c)
            i += 1
        elif c in "{}[]":
            # command / macro brackets: treat like parens so structure stays balanced
            yield ("(" if c in "{[" else ")", c)
            i += 1
        elif c == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n and text[j + 1] in '"qn\\':
                    nxt = text[j + 1]
                    buf.append({"q": '"', "n": "\n"}.get(nxt, nxt))
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            yield ("str", "".join(buf))
            i = j + 1
        elif c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            yield ("sym", text[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()\"';{}[]":
                j += 1
            yield ("atom", text[i:j])
            i = j


def _atom(tok: str) -> Any:
    try:
        return int(tok)
    except ValueError:
        pass
    try:
        return float(tok)
    except ValueError:
        return Sym(tok)


def parse(text: str) -> ParsedDta:
    root: list = []
    stack = [root]
    comments: list[str] = []
    for kind, val in tokenize(text):
        if kind == "comment":
            comments.append(val)
        elif kind == "(":
            new: list = []
            stack[-1].append(new)
            stack.append(new)
        elif kind == ")":
            if len(stack) > 1:
                stack.pop()
        elif kind == "str":
            stack[-1].append(val)
        elif kind == "sym":
            stack[-1].append(Sym(val))
        else:
            stack[-1].append(_atom(val))
    return ParsedDta(entries=[e for e in root if isinstance(e, list)], comments=comments)


def parse_file(path: str | Path) -> ParsedDta:
    return parse(_decode(Path(path).read_bytes()))


def _to_obj(node: Any) -> Any:
    """Turn a (key value...) list tree into dict/list/scalars where it is unambiguous."""
    if not isinstance(node, list):
        return str(node) if isinstance(node, Sym) else node
    if node and all(isinstance(x, list) and x and isinstance(x[0], Sym) for x in node):
        out = {}
        for x in node:
            out[str(x[0])] = _value(x[1:])
        return out
    return [_to_obj(x) for x in node]


def _value(rest: list) -> Any:
    if len(rest) == 0:
        return None
    if len(rest) == 1:
        return _to_obj(rest[0])
    # (key (a 1) (b 2)) -> dict ; (key 1 2 3) -> list
    if all(isinstance(x, list) and x and isinstance(x[0], Sym) for x in rest):
        return {str(x[0]): _value(x[1:]) for x in rest}
    return [_to_obj(x) for x in rest]


def song_entries(parsed: ParsedDta) -> list[dict]:
    """One dict per song. `shortname` is the entry's root symbol."""
    songs = []
    for e in parsed.entries:
        if not e or isinstance(e[0], list):
            continue
        d: dict[str, Any] = {"shortname": str(e[0])}
        for item in e[1:]:
            if isinstance(item, list) and item and isinstance(item[0], (Sym, str)):
                d[str(item[0])] = _value(item[1:])
        songs.append(d)
    return songs


def load_songs(path: str | Path) -> list[dict]:
    p = parse_file(path)
    songs = song_entries(p)
    meta = {}
    for c in p.comments:
        if "=" in c:
            k, _, v = c.partition("=")
            meta[k.strip()] = v.strip()
        elif "Onyx Music Game Toolkit version" in c:
            meta["onyx_version"] = c.rsplit(" ", 1)[-1]
        elif "Magma" in c:
            meta.setdefault("magma", c.strip())
    for s in songs:
        s["_comments"] = meta
    return songs


def summarize(song: dict) -> dict:
    """Flat library row for one parsed song."""
    rank = song.get("rank") or {}
    if not isinstance(rank, dict):
        rank = {}
    inner = song.get("song") or {}
    if not isinstance(inner, dict):
        inner = {}

    def r(k):
        v = rank.get(k, 0)
        return int(v) if isinstance(v, (int, float)) else 0

    vp = inner.get("vocal_parts")
    if vp is None:
        vp = 1 if r("vocals") > 0 else 0
    if r("vocals") <= 0:
        vp = 0
    return {
        "shortname": song.get("shortname"),
        "title": song.get("name"),
        "artist": song.get("artist"),
        "album": song.get("album_name"),
        "year": song.get("year_released"),
        "genre": song.get("genre"),
        "song_id": song.get("song_id"),
        "song_length_ms": song.get("song_length"),
        "vocal_parts": int(vp),
        "vocal_gender": song.get("vocal_gender"),
        "rank": {k: r(k) for k in ("guitar", "bass", "drum", "keys", "vocals", "band", "real_keys",
                                    "real_guitar", "real_bass")},
        "author": song.get("author") or song.get("_comments", {}).get("Song authored by"),
        "onyx_version": song.get("_comments", {}).get("onyx_version"),
        "midi_path": inner.get("name"),
        "tracks": inner.get("tracks"),
        "game_origin": song.get("game_origin"),
        "encoding": song.get("encoding"),
    }
