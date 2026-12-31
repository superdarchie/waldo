"""Phone-friendly access to the existing queue. Optional owner link to hosted Songbook."""
from __future__ import annotations

import hmac
import io
import ipaddress
import json
import secrets
import shutil
import socket
import tempfile
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from PIL import Image
from werkzeug.exceptions import HTTPException

from rb3f import catalog, config, intake, playtests, sheets
from rb3f.song_media import LibraryMedia

MAX_UPLOAD = 300 * 1024 * 1024    # whole request (local service); the hosted site caps at 24 MB
PUBLIC_FIELDS = ("title", "artist", "album", "year", "genre", "state", "author", "vocal_parts", "harmony",
                 "busiest", "solo_parts", "seconds", "difficulty", "sections", "stats", "pace", "lyrics_source")
QUEUE_FIELDS = ("row_id", "title", "artist", "status", "updated", "mode", "qa_summary", "shortname")


def _items():
    try:
        rows = json.loads(request.form.get("items", "[]"))
    except ValueError:
        abort(400, "Invalid request list.")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
        abort(400, "Add between 1 and 50 requests at once.")
    for row in rows:
        if not isinstance(row, dict) or set(row) - {"title", "artist", "mode", "genre", "target_vocals", "vocal_gender"}:
            abort(400, "Invalid request fields.")
        for key, value in row.items():
            if not isinstance(value, str) or len(value) > 180 or not value.isprintable():
                abort(400, "Use plain text up to 180 characters per field.")
            row[key] = value.strip()
            if row[key].startswith(("=", "+", "-", "@")):
                abort(400, "Spreadsheet formula prefixes are not allowed.")
        if not row.get("title"):
            abort(400, "Enter a title for every request.")
        row.setdefault("artist", "")
        if (row.get("mode", "Song") not in intake.MODES or row.get("target_vocals", "Auto") not in sheets.TARGET_VOCALS
                or row.get("vocal_gender", "") not in sheets.VOCAL_GENDERS):
            abort(400, "Check the mode and vocal settings.")
    return rows


def _upload(row, folder):
    """Stage one request's files. Uploads are untrusted: an uploaded name is never a path (only
    an allow-listed extension is kept), the request size is capped (MAX_UPLOAD here, 24 MB on the
    hosted site), lyrics must be small UTF-8 text, a cover is decoded by Pillow (PNG/JPEG/WebP
    only, pixel cap) and re-encoded, and audio is later decoded only by ffmpeg restricted to the
    file protocol. Nothing in an upload folder is executed."""
    media = request.files.get("audio")
    if not media:
        abort(400, "Attach the recording along with its lyrics or artwork.")
    ext = Path(media.filename).suffix.lower()
    if ext not in sheets.AUDIO_EXTS:
        abort(400, "Choose a supported audio or video file.")
    # Never use an uploaded filename as a path. Stage outside the search tree.
    src = folder / ("track" + ext)
    media.save(src)
    if not src.stat().st_size:
        abort(400, "The recording is empty.")
    lyrics = request.files.get("lyrics")
    cover = request.files.get("cover")
    if row.get("mode") == "Media" and (lyrics or cover):
        abort(400, "Media exports take only an audio or video file.")
    if lyrics:
        data = lyrics.read(512 * 1024 + 1)
        if len(data) > 512 * 1024 or b"\0" in data:
            abort(400, "Choose a UTF-8 lyrics file under 512 KB.")
        try:
            (folder / "lyrics.txt").write_text(data.decode("utf-8-sig"), encoding="utf-8")
        except UnicodeError:
            abort(400, "Lyrics must be UTF-8 text.")
    if cover:
        try:
            with Image.open(cover.stream, formats=("PNG", "JPEG", "WEBP")) as im:
                if im.width * im.height > 24000000:
                    abort(400, "Choose a cover under 24 megapixels.")
                im.thumbnail((1600, 1600))
                im.convert("RGB").save(folder / "cover.png")
        except (OSError, Image.DecompressionBombError):
            abort(400, "Choose a JPEG, PNG or WebP cover.")
        # The requester chose this image as the cover; images are never picked up otherwise.
        config.save_json(folder / intake.UPLOAD_MANIFEST, {"cover": "cover.png"})
    destination = config.INPUT / "mobile" / secrets.token_hex(10)
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(destination)
    row["audio_file"] = (destination / src.name).relative_to(config.INPUT).as_posix()
    return destination


def create_app(client, token: str, worker: bool, connect=False):
    app = Flask(__name__, static_folder="web", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD

    @app.before_request
    def check_key():
        if request.method == "OPTIONS":
            # Cross-origin use is allowed for the paired hosted tab on /api/link* only; every other
            # route answers no preflight and sends no CORS headers (browsers then refuse it).
            from rb3f.connected import ORIGIN

            if connect and request.path.startswith("/api/link") and request.headers.get("Origin") == ORIGIN:
                return "", 204
            abort(403, "Cross-origin requests are not accepted here.")
        if request.path.startswith("/api/") and not hmac.compare_digest(
                request.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
            abort(401, "Open the private link or scan the current QR code on the factory computer.")

    @app.after_request
    def headers(response):
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "Referrer-Policy": "no-referrer",
                                 "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; "
                                                            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"})
        return response

    @app.errorhandler(400)
    @app.errorhandler(401)
    @app.errorhandler(403)
    @app.errorhandler(409)
    @app.errorhandler(413)
    def problem(error):
        return jsonify(error="Upload limit is 300 MB." if error.code == 413 else error.description), error.code

    # Fixed texts: an unexpected error never sends a path or exception text to a browser.
    @app.errorhandler(404)
    def missing(error):
        return jsonify(error="Not found."), 404

    @app.errorhandler(405)
    def method(error):
        return jsonify(error="Method not allowed."), 405

    @app.errorhandler(500)
    def failed(error):
        return jsonify(error="The factory could not finish this request. Check the factory window."), 500

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    media = LibraryMedia()

    def songs_for_phone():
        nonlocal media
        index = LibraryMedia()
        songs = []
        for record in catalog.records():
            item = {key: record.get(key) for key in PUBLIC_FIELDS}
            item.update(playtests.phone_fields(record))
            index.describe(record, item)
            songs.append(item)
        media = index
        return songs

    @app.get("/api/media/<kind>/<token>")
    def asset(kind, token):
        data = media.read(kind, token)
        if not data:
            abort(404)
        return app.response_class(data, mimetype="image/jpeg" if kind == "cover" else "audio/mpeg")

    @app.get("/api/library")
    def library():
        return jsonify(songs=songs_for_phone(), mode=client.mode, worker=worker)

    @app.route("/api/playtests/<play_id>", methods=["GET", "POST"])
    def playtest(play_id):
        """A song's playtest flags, filed under its opaque play id (rb3f.playtests.identity)."""
        if request.method == "POST":
            row = request.get_json(force=True, silent=True)
            song = next((r for r in songs_for_phone() if r["play_id"] == play_id), None)
            if not song or not playtests.valid(row, song.get("seconds")) or row["song"] != play_id:
                abort(400, "Check the song, time and vocal part.")
            if row["revision"] != song.get("revision", ""):
                abort(409, "Chart changed. Refresh the library.")
            try:
                playtests.add([row])
            except ValueError:
                abort(400, "Invalid playtest fields.")
        return jsonify(playtests.history(play_id))

    @app.get("/api/cover/<slug>")
    def artwork(slug):
        root = config.SONGS.resolve()
        path = (root / slug / "onyx/cover.png").resolve()
        if not path.is_relative_to(root) or not path.is_file():
            abort(404)
        buf = io.BytesIO()
        with Image.open(path) as im:
            im.thumbnail((240, 240))
            im.convert("RGB").save(buf, "JPEG", quality=86)
        buf.seek(0)
        return send_file(buf, mimetype="image/jpeg")

    @app.get("/api/queue")
    def queue():
        return jsonify([{k: r[k] for k in QUEUE_FIELDS} for r in client.read_queue()])

    if connect:
        from rb3f import connected

        connected.register(app, client, songs_for_phone)
        app.add_url_rule("/api/link/media/<kind>/<token>", "linked_media", asset)

        @app.post("/api/link/import")
        def receive():
            cloud_id = request.form.get("cloud_id", "")
            if not connected.ID.fullmatch(cloud_id):
                abort(400, "Invalid request identifier.")
            with client.lock:
                existing = {r["cloud_id"]: r for r in client.read_queue() if r["cloud_id"]}
                if cloud_id in existing or cloud_id in connected.rejected():
                    return jsonify(added=0)
                try:
                    return submit(cloud_id=cloud_id, previous=existing.get(request.form.get("previous")))
                except HTTPException as e:
                    if e.code not in (400, 409, 413):
                        raise
                    # Answer the hosted side with an Error status so it drops its copy of the upload.
                    print(f"[songbook] refused a hosted request: {e.description}", flush=True)
                    connected.reject(cloud_id)
                    return jsonify(added=0, rejected=True)

    @app.post("/api/queue")
    @app.post("/api/queue/<int:row_id>/retry")
    def submit(row_id=None, cloud_id=None, previous=None):
        rows = _items()
        if len(rows) > 1 and (row_id is not None or request.files or cloud_id):
            abort(400, "Attach files to one request at a time.")
        row = rows[0]
        if cloud_id:
            row["cloud_id"] = cloud_id
            if previous:
                row_id = previous["row_id"]
        upload = None
        if request.files:
            staging = config.ROOT / "tmp"
            staging.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=staging) as tmp:
                folder = Path(tmp) / "files"
                folder.mkdir()
                upload = _upload(row, folder)
        try:
            if row_id is None:
                client.add_requests(rows)
            else:
                client.retry(row_id, row["title"], row.get("artist", ""), row.get("audio_file"), cloud_id=cloud_id)
        except ValueError as e:
            if upload:
                shutil.rmtree(upload)
            abort(409, str(e))
        return jsonify(added=len(rows)), 201

    return app


def serve(client, args):
    import qrcode
    import waitress

    token = secrets.token_urlsafe(24)
    if getattr(args, "allow_install", False):
        raise SystemExit("--allow-install was removed. Installs asked for on Songbook now wait for your approval "
                         "on this PC: run `rb3f sheets approve`.")
    if args.open_browser and not args.connect:
        raise SystemExit("--open-browser requires --connect")
    if args.connect and (args.lan or args.no_worker):
        raise SystemExit("--connect needs the local worker and runs on loopback only")
    app = create_app(client, token, worker=not args.no_worker, connect=args.connect)
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    server = waitress.create_server(app, host=host, port=args.port, max_request_body_size=MAX_UPLOAD)
    print(f"Open Waldo on this computer: http://127.0.0.1:{args.port}/#{token}")
    if args.connect:
        from rb3f.connected import ORIGIN
        if not config.ONYX.is_file():
            print("Onyx wasn't found. Install it before building PS3 packages. See docs/BUILD_NOTES.md.")
        print("The 127.0.0.1 address above is for the local queue. To sync with phones, use the HTTPS link below.")
        print("Open this private pairing link on this computer only, in a NEW tab signed in as the owner:")
        link = f"{ORIGIN}/#factory={args.port}.{token}"
        print(link, flush=True)
        print("Keep that tab open. The browser hides #factory= after reading it. Leave the PS3 at the XMB to scan.")
        print("PS3 installs: Songbook can only ask. Each install waits for your approval on this PC:\n"
              "  run `rb3f sheets approve` (or Approve Songbook installs.cmd) in another window.", flush=True)
        if args.open_browser:
            import webbrowser

            webbrowser.open_new_tab(link)
    if args.lan:
        print("Private link grants queue and upload access. Use only on trusted Wi-Fi (HTTP).")
        try:
            addresses = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
        except socket.gaierror:
            addresses = set()
        for address in sorted(addresses):
            ip = ipaddress.ip_address(address)
            if ip.is_private and not ip.is_loopback:
                link = f"http://{address}:{args.port}/#{token}"
                print(link)
                code = qrcode.QRCode(border=2)
                code.add_data(link)
                try:
                    code.print_ascii(invert=True)
                except UnicodeEncodeError:
                    print("This terminal cannot print the QR code. Use the private link above.")
        print("If no QR appears, replace 127.0.0.1 in the private link with this computer's Wi-Fi IP.")
    if not args.no_worker:
        threading.Thread(target=sheets.poll, args=(client, args), daemon=True, name="song-worker").start()
    server.run()
