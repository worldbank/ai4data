"""A local web server for the stages.

A stage loads the kit, the brand tokens, the logos and the data from outside
git by fixed addresses, so that a piece folder can be in any place:

    /kit/           kit/ of the tool: the shared CSS and JavaScript of the stages
    /brand/         studio/shared/brand: tokens.css
    /img/           the logos (website/static/img, or "img" in the settings)
    /external/      data that is not in git (local/ of the repository, or "external" in the settings)
    /pieces/<id>/   the folder of a piece; a stage loads its own files by relative path

The server listens on 127.0.0.1 on a free port for the time of one command.
"""
import contextlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import settings as recording
from paths import BRAND, KIT


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, mounts, **kwargs):
        self.mounts = mounts
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        parts = [p for p in unquote(urlsplit(path).path).split("/") if p]
        if not parts or ".." in parts:
            return ""
        folder = self.mounts.get(parts[0])
        if callable(folder):
            folder = folder(parts[1]) if len(parts) > 1 else None
            parts = parts[1:]
        if folder is None:
            return ""
        return str(Path(folder).joinpath(*parts[1:]))

    def end_headers(self):
        # A stage that is edited between two commands is read again.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def mounts(pieces):
    folders = recording.folders()
    by_id = {p.id: p.folder for p in pieces}
    return {"kit": KIT, "brand": BRAND, "img": folders["img"], "external": folders["external"],
            "pieces": by_id.get}


@contextlib.contextmanager
def serving(pieces):
    """Serve the fixed addresses and the folders of these pieces; yields the base address."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, mounts=mounts(pieces)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def page_url(base, piece, url):
    """The address of a step: a web address passes through, another one is a file of the piece."""
    if "://" in url:
        return url
    return f"{base}/pieces/{piece.id}/{url}"
