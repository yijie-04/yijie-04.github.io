"""Private notes editor. Run `python3 tools/write.py`, then write in the browser.

It listens on this computer only. It edits the Markdown files in `_notes/` and the main Writing page.
"""
import hashlib
import json
import logging
import mimetypes
import os
import re
import unicodedata
import webbrowser
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Optional
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "_notes"
MAIN_PAGE = ROOT / "writing" / "index.md"
TOPIC_LIST = ROOT / "_layouts" / "notes.html"
PORT = 4111
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
NOTE_PATH = re.compile(r"/api/notes/([A-Za-z0-9][A-Za-z0-9_-]*)")
MAX_BYTES = 5_000_000
save_lock = Lock()
NEW_NOTE = """---
# Nothing between these dashes is shown on the page.
# To put this page on the site, delete the next line.
published: false
title: {title}
summary: ""
topic: {topic}
updated: {today}
---

"""


def version_of(data: bytes) -> str:
    """Identify file contents, so a save never replaces changes it has not seen."""
    return hashlib.sha256(data).hexdigest()


def editable_files() -> dict[str, Path]:
    """Name every file the editor may open, with the main page first."""
    return {"main-page": MAIN_PAGE, **{p.stem: p for p in sorted(NOTES.glob("*.md"))}}


def topics() -> list[str]:
    """List the topics to suggest: the main Writing page's own, then any others already in use."""
    listed = re.search(r'assign topics = "([^"]*)"', TOPIC_LIST.read_text(encoding="utf-8"))
    used = [re.search(r"^topic: *[\"']?(.+?)[\"']? *$", path.read_text(encoding="utf-8"), re.MULTILINE)
            for path in sorted(NOTES.glob("*.md"))]
    return list(dict.fromkeys([*(listed[1].split(",") if listed else []), *(match[1] for match in used if match)]))


def file_name_for(title: str) -> str:
    """Turn a title into the file name, which is also the web address."""
    plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


class Handler(BaseHTTPRequestHandler):
    """Serves the editor page and reads and saves notes."""

    def do_GET(self) -> None:
        if not self._is_local():
            return
        path = unquote(urlsplit(self.path).path)
        note = self._note_file(path)
        if path == "/":
            self._send_file(ROOT / "tools" / "write.html")
        elif path == "/notes.css":
            self._send_file(ROOT / "notes.css")
        elif path == "/api/notes":
            self._send_json(200, list(editable_files()))
        elif path == "/api/topics":
            self._send_json(200, topics())
        elif note:
            data = note.read_bytes()
            self._send_json(200, {"text": data.decode("utf-8"), "version": version_of(data)})
        else:
            self._send_image(path)

    def do_POST(self) -> None:
        """Create an unpublished page from a title and a topic."""
        body = self._read_json("title", "topic")
        if body is None:
            return
        if self.path != "/api/notes":
            self._send_json(404, {"error": "Not found"})
            return
        title, topic = " ".join(body["title"].split()), " ".join(body["topic"].split())
        name = file_name_for(title)
        if not name:
            self._send_json(400, {"error": "The title needs at least one English letter or number."})
            return
        if not topic:
            self._send_json(400, {"error": "Add a topic."})
            return
        # The site groups by exact spelling, so "vlas" joins "VLAs" instead of starting a second group.
        topic = next((known for known in topics() if known.lower() == topic.lower()), topic)
        text = NEW_NOTE.format(title=json.dumps(title, ensure_ascii=False),
                               topic=json.dumps(topic, ensure_ascii=False), today=date.today())
        try:
            if name in editable_files():
                raise FileExistsError(name)
            with open(NOTES / f"{name}.md", "x", encoding="utf-8") as file:
                file.write(text)
        except FileExistsError:
            self._send_json(409, {"error": f"A page called {name} already exists."})
            return
        except OSError:
            logger.exception("Could not create %s", name)
            self._send_json(400, {"error": "Could not create the page. Try a shorter title."})
            return
        self._send_json(201, {"name": name})

    def do_PUT(self) -> None:
        body = self._read_json("text", "version")
        if body is None:
            return
        note = self._note_file(self.path)
        if not note:
            self._send_json(404, {"error": "No such note"})
            return
        data, seen = body["text"].encode("utf-8"), body["version"]
        with save_lock:
            if version_of(note.read_bytes()) != seen:
                self._send_json(409, {"error": "The file changed since it was loaded"})
                return
            # Write beside the note and swap it in, so a crash cannot leave half a file.
            temporary = note.with_suffix(".md.tmp")
            temporary.write_bytes(data)
            os.replace(temporary, note)
        self._send_json(200, {"version": version_of(data)})

    def _read_json(self, *fields: str) -> Optional[dict[str, str]]:
        """Return the named text fields of a request, or answer with an error and return None."""
        # Browsers cannot send JSON cross-site without permission, which is never granted here.
        if not self._is_local():
            return None
        if self.headers.get("Content-Type") != "application/json":
            self._send_json(415, {"error": "Expected JSON"})
            return None
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("bad length")
            body = json.loads(self.rfile.read(length))
            values = {field: body[field] for field in fields}
            for value in values.values():
                value.encode("utf-8")
            return values
        except (ValueError, KeyError, TypeError, AttributeError):
            self.close_connection = True
            self._send_json(400, {"error": "Bad request"})
            return None

    def _is_local(self) -> bool:
        """Reject requests another website sends by pointing its own name at this computer."""
        if self.headers.get("Host") in HOSTS:
            return True
        self._send_json(403, {"error": "Forbidden"})
        return False

    def _note_file(self, path: str) -> Optional[Path]:
        match = NOTE_PATH.fullmatch(path)
        return editable_files().get(match[1]) if match else None

    def _send_image(self, path: str) -> None:
        image = (ROOT / path.lstrip("/")).resolve()
        if ROOT in image.parents and image.suffix.lower() in IMAGE_TYPES and image.is_file():
            self._send_file(image)
        else:
            self._send_json(404, {"error": "Not found"})

    def _send_file(self, path: Path) -> None:
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(200, path.read_bytes(), kind + ("; charset=utf-8" if kind.startswith("text/") else ""))

    def _send_json(self, status: int, value: object) -> None:
        self._send(status, json.dumps(value).encode("utf-8"), "application/json")

    def _send(self, status: int, data: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        logger.debug(format, *args)


def main() -> None:
    """Start the editor and open it in the default browser."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    url = f"http://localhost:{PORT}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        logger.error("Port %s is busy. The editor is probably already open at %s", PORT, url)
        raise SystemExit(1)
    logger.info("Editing notes in %s\nOpen %s (press Control-C here to stop)", NOTES, url)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopped.")


if __name__ == "__main__":
    main()
