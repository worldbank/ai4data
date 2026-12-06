"""Render the thumbnail page of a piece (thumbnail.html) to a 1280x720 PNG for YouTube.

The page is laid out at 1280x720 like a stage. YouTube accepts thumbnails
of 1280x720 up to 2 MB.

    .venv/bin/python video.py thumbnail pcn-explainer-v2
Output: out/<id>-thumbnail.png
"""
import sys

from playwright.sync_api import sync_playwright

import pieces
from paths import OUT, shown
from serve import page_url, serving


def render(piece):
    if not piece.file("thumbnail.html"):
        sys.exit(f"{piece.id} has no thumbnail.html")
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{piece.id}-thumbnail.png"
    with serving([piece]) as base, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(page_url(base, piece, "thumbnail.html"), wait_until="networkidle")
        page.wait_for_timeout(500)
        page.screenshot(path=str(out))
        browser.close()
    print(f"{shown(out)} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.exit("usage: video.py thumbnail PIECE")
    render(pieces.find(args[0]))


if __name__ == "__main__":
    main()
