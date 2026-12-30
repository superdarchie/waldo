"""Optional metadata-only YouTube references for requests missing local audio."""
from __future__ import annotations

import html
import json
import os
import re
import urllib.parse
import urllib.request
from functools import lru_cache


def _words(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", html.unescape(value).casefold()))


def choose_reference(title: str, artist: str, results: list[dict]) -> str:
    """Prefer an exact Topic track or official audio on the artist's own named channel.

    Channel names are hints, not verification. Never open the returned watch URL.
    """
    title, artist = _words(title), _words(artist)
    if not title or not artist:
        return ""
    candidates = []
    for item in results:
        video_id = item.get("id", {}).get("videoId", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            continue
        info = item.get("snippet", {})
        channel = _words(info.get("channelTitle", ""))
        name = _words(info.get("title", ""))
        if info.get("liveBroadcastContent", "none") != "none":
            continue
        if channel == artist + " topic" and name == title:
            score = 3
        elif channel.replace(" ", "") in {artist.replace(" ", "") + suffix for suffix in ("", "vevo", "official")}:
            name = name.removeprefix(artist + " ")
            if name == title + " official audio":
                score = 2
            elif name in (title, title + " audio"):
                score = 1
            else:
                continue
        else:
            continue
        candidates.append((score, video_id))
    if not candidates:
        return ""
    return "https://www.youtube.com/watch?v=" + max(candidates, key=lambda c: c[0])[1]


@lru_cache(maxsize=512)
def lookup(title: str, artist: str) -> str:
    """One search per missing song per worker session, only with an opt-in API key."""
    key = os.environ.get("WALDO_YOUTUBE_API_KEY")
    if not key or not artist:
        return ""
    params = urllib.parse.urlencode({"part": "snippet", "type": "video", "maxResults": 10,
                                     "q": f"{artist} {title} official audio"})
    req = urllib.request.Request("https://www.googleapis.com/youtube/v3/search?" + params,
                                 headers={"X-Goog-Api-Key": key})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return choose_reference(title, artist, json.load(response)["items"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Nothing about the HTTP request (including credentials) belongs in a shared sheet.
        return ""
