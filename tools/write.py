"""Private notes editor. Run `python3 tools/write.py`, then write in the browser.

It listens on this computer only. It edits the Markdown files in `_notes/` and the main Notes page.
"""
import hashlib
import json
import logging
import mimetypes
import os
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Optional
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "_notes"
MAIN_PAGE = ROOT / "notes" / "index.md"
PORT = 4111
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
NOTE_PATH = re.compile(r"/api/notes/([A-Za-z0-9][A-Za-z0-9_-]*)")
MAX_BYTES = 5_000_000
save_lock = Lock()


def version_of(data: bytes) -> str:
    """Identify file contents, so a save never replaces changes it has not seen."""
    return hashlib.sha256(data).hexdigest()


def editable_files() -> dict[str, Path]:
    """Name every file the editor may open, with the main page first."""
    return {"main-page": MAIN_PAGE, **{p.stem: p for p in sorted(NOTES.glob("*.md"))}}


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
        elif note:
            data = note.read_bytes()
            self._send_json(200, {"text": data.decode("utf-8"), "version": version_of(data)})
        else:
            self._send_image(path)

    def do_PUT(self) -> None:
        # Browsers cannot send JSON cross-site without permission, which is never granted here.
        if not self._is_local():
            return
        if self.headers.get("Content-Type") != "application/json":
            self._send_json(415, {"error": "Expected JSON"})
            return
        note = self._note_file(self.path)
        if not note:
            self._send_json(404, {"error": "No such note"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("bad length")
            body = json.loads(self.rfile.read(length))
            data, seen = body["text"].encode("utf-8"), body["version"]
        except (ValueError, KeyError, TypeError, AttributeError):
            self.close_connection = True
            self._send_json(400, {"error": "Bad request"})
            return
        with save_lock:
            if version_of(note.read_bytes()) != seen:
                self._send_json(409, {"error": "The file changed since it was loaded"})
                return
            # Write beside the note and swap it in, so a crash cannot leave half a file.
            temporary = note.with_suffix(".md.tmp")
            temporary.write_bytes(data)
            os.replace(temporary, note)
        self._send_json(200, {"version": version_of(data)})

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
