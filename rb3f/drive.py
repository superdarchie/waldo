"""Read-only import of exact matches from one shared Google Drive folder."""
from __future__ import annotations

import re
import tempfile
import unicodedata
from pathlib import Path

from rb3f import config, intake

API = "https://www.googleapis.com/drive/v3/files"


def _key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def select(files, title, artist):
    """No fuzzy matching across artists, versions, or duplicate filenames."""
    wanted = {_key(f"{artist} - {title}"), _key(f"{title} - {artist}")} if artist else {_key(title)}
    matches = []
    for item in files:
        path = Path(item["name"])
        if path.suffix.lower() not in intake.AUDIO_EXTS:
            continue
        name = _key(path.stem)
        if name in wanted or (not artist and name.endswith(" - " + _key(title))):
            matches.append(item)
    if len(matches) != 1:
        return []
    media = matches[0]
    stem = _key(Path(media["name"]).stem)
    result = [(media, "track" + Path(media["name"]).suffix.lower())]
    # The track's own lyrics file only. Images are album artwork and are never imported:
    # covers are generated locally (rb3f cover) unless the owner passes one explicitly.
    for suffix in (".lyrics.txt", ".txt"):
        group = [item for item in files if _key(item["name"]) == stem + suffix]
        if len(group) == 1:
            result.append((group[0], "lyrics.txt"))
            break
    return result


def fetch(title, artist, cfg, session=None):
    folder = cfg.get("drive_folder_id")
    if not folder:
        return None
    if not re.fullmatch(r"[\w-]+", folder):
        raise ValueError("Expected a Google Drive folder ID")
    if session is None:
        from google.oauth2.service_account import Credentials
        from google.auth.transport.requests import AuthorizedSession

        path = config.ROOT / cfg["google_sheets"]["credentials_file"]
        credentials = Credentials.from_service_account_file(path, scopes=["https://www.googleapis.com/auth/drive.readonly"])
        with AuthorizedSession(credentials) as service:
            return fetch(title, artist, cfg, service)
    params = {"q": f"'{folder}' in parents and trashed = false", "pageSize": 1000,
              "fields": "nextPageToken,files(id,name)", "supportsAllDrives": "true",
              "includeItemsFromAllDrives": "true"}
    files = []
    while True:
        page = session.get(API, params=params, timeout=30)
        page.raise_for_status()
        data = page.json()
        files.extend(data.get("files", []))
        if not data.get("nextPageToken"):
            break
        params["pageToken"] = data["nextPageToken"]
    chosen = select(files, title, artist)
    if not chosen:
        return None
    if not all(re.fullmatch(r"[\w-]+", item["id"]) for item, _ in chosen):
        raise ValueError("Invalid file ID")
    dest = config.INPUT / "drive" / chosen[0][0]["id"]
    media = dest / chosen[0][1]
    if media.is_file():
        return media
    staging = config.ROOT / "tmp"
    staging.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging) as tmp:
        ready = Path(tmp) / "files"
        ready.mkdir()
        config.save_json(ready / "drive.json", {"name": chosen[0][0]["name"]})
        for item, filename in chosen:
            with session.get(f"{API}/{item['id']}", params={"alt": "media", "supportsAllDrives": "true"},
                             timeout=90, stream=True) as response:
                response.raise_for_status()
                with (ready / filename).open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
        dest.parent.mkdir(parents=True, exist_ok=True)
        ready.rename(dest)
    return media
