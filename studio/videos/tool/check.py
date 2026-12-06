"""Check that this computer can record the videos. See README.md, section 2.

The script first checks the environment: the Python packages, ffmpeg and
ffprobe on the PATH, the Kokoro model files, and Chromium. It then checks the
record of each piece (piece.json), reports the texts of the templates that
its files still have (templates/placeholders.txt), plays the steps of its
script in Chromium without narration, and lists the files that the stage
could not load, the errors that its page raised while loading, and the steps
that could not run. For a site walkthrough it reports whether the site
answers. The layout and the animations are checked with video.py review.

A stage whose missing files are all under /external/ needs the data of its
example first. Such a piece is listed as "data" with the "needs" field of
its piece.json, which gives the commands. It counts as a problem only when
the piece was asked for by its id, so the check of every piece passes in a
clone that has no data from outside git.

Usage: .venv/bin/python video.py check              # every piece
       .venv/bin/python video.py check pcn-explainer  # one piece
"""
import argparse
import importlib.util
import shutil
import sys
import time

import pieces
from paths import HOME
from serve import page_url, serving

PACKAGES = ["playwright", "kokoro_onnx", "soundfile", "numpy", "PIL"]
KOKORO = ["voices/kokoro/kokoro-v1.0.onnx", "voices/kokoro/voices-v1.0.bin"]


def environment():
    problems = []
    for name in PACKAGES:
        if importlib.util.find_spec(name) is None:
            problems.append(f"Python package {name} is not installed (pip install -r requirements.txt)")
    uses = {"ffmpeg": "record, review and levels", "ffprobe": "review --recording and publish"}
    for tool, commands in uses.items():
        if shutil.which(tool) is None:
            problems.append(f"{tool} was not found (used by {commands}; README.md, section 2, "
                            "gives three ways to install it, two of them without root)")
    for f in KOKORO:
        if not (HOME / f).exists():
            problems.append(f"{f} is missing (download commands in README.md, section 2)")
    return problems


def record_problems(piece):
    """Problems of piece.json and of the files of the piece folder."""
    problems = []
    meta = piece.meta()
    if meta.get("kind") not in pieces.KINDS:
        problems.append(f"piece.json: \"kind\" is {meta.get('kind')!r} (kinds: {', '.join(pieces.KINDS)})")
    if meta.get("status") not in pieces.STATUSES:
        problems.append(f"piece.json: \"status\" is {meta.get('status')!r} (statuses: {', '.join(pieces.STATUSES)})")
    if not piece.script.exists():
        problems.append("script.json is missing")
    for path in [piece.record, piece.script, *sorted(piece.folder.glob("*.html"))]:
        if path.exists():
            problems += [f"{path.name}: template text \"{mark}\"" for mark in pieces.template_text(path)]
    return problems


def play(browser, base, piece, wait):
    """Play the steps of a script; return the files not loaded and the page errors."""
    from playwright.sync_api import Error as PlaywrightError
    missing, errors = [], []
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    page.on("requestfailed", lambda r: missing.append(r.url.removeprefix(base)))
    page.on("response", lambda r: r.status >= 400 and missing.append(f"{r.url.removeprefix(base)} ({r.status})"))
    # The steps are played faster than their animations, so a timer of one beat can
    # act after the next beat has started. Page errors therefore count only while
    # the stage loads; video.py review shows the errors of a beat at its own pace.
    loading = [True]
    page.on("pageerror", lambda e: loading[0] and errors.append(str(e).splitlines()[0]))
    for step in piece.spec()["steps"]:
        if step["do"] == "goto":
            loading[0] = True
            page.goto(page_url(base, piece, step["url"]), wait_until="load")
            time.sleep(1.0)
            loading[0] = False
        elif step["do"] == "eval":
            try:
                page.evaluate(step["js"])
            except PlaywrightError as e:
                errors.append(str(e).splitlines()[0])
            time.sleep(wait)
    page.close()
    return sorted(set(missing)), sorted(set(errors))


def site(browser, url):
    """A site walkthrough needs the site; report whether its first address answers."""
    from playwright.sync_api import Error as PlaywrightError
    page = browser.new_page()
    try:
        response = page.goto(url, wait_until="load", timeout=30000)
        ok = response is not None and response.status < 400
    except PlaywrightError:
        ok = False
    page.close()
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py check")
    ap.add_argument("pieces", nargs="*", help="pieces to check; every piece when none is given")
    ap.add_argument("--wait", type=float, default=0.3, help="seconds to wait after each step")
    args = ap.parse_args(argv)
    # Each line is printed as it is found; the check of every piece takes a few minutes.
    sys.stdout.reconfigure(line_buffering=True)

    print("Environment")
    problems = environment()
    for line in problems or ["packages, ffmpeg, ffprobe and the Kokoro files are in place"]:
        print(f"  {'FAIL' if problems else 'ok  '}  {line}")
    if importlib.util.find_spec("playwright") is None:
        sys.exit(1)

    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright
    chosen = [pieces.find(name) for name in args.pieces] or pieces.find_all()
    failed = waiting = 0
    print("Pieces")
    with serving(chosen) as base, sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except PlaywrightError:
            print("  FAIL  Chromium does not start (.venv/bin/python -m playwright install chromium)")
            sys.exit(1)
        for piece in chosen:
            found = record_problems(piece)
            if not piece.script.exists():
                failed += 1
                print(f"  FAIL  {piece.id}", *found, sep="\n        ")
                continue
            first = piece.first_url()
            if first.startswith("http"):
                ok = site(browser, first)
                if not ok:
                    found.append("the site does not answer")
                print(f"  {'FAIL' if found else 'ok  '}  {piece.id}: site walkthrough of {first}")
            else:
                missing, errors = play(browser, base, piece, args.wait)
                # Data from outside git: the record and the template texts are in order, and
                # the files not loaded are all under /external/.
                if missing and not found and all(m.startswith("/external/") for m in missing):
                    waiting += 1
                    print(f"  data  {piece.id}: {first} needs data from outside git")
                    print(f"        {len(missing)} file(s) not loaded, the first: {missing[0]}")
                    needs = piece.meta().get("needs") or "piece.json has no \"needs\" field that says how the data is obtained"
                    print(f"        {needs}")
                    continue
                found += [f"not loaded: {m}" for m in missing] + [f"page error: {e}" for e in errors]
                print(f"  {'FAIL' if found else 'ok  '}  {piece.id}: {first}")
            for line in found:
                print(f"        {line}")
            failed += bool(found)
        browser.close()
    print(f"{len(chosen)} piece(s): {len(chosen) - failed - waiting} ready, "
          f"{waiting} that need data from outside git, {failed} with problems")
    if waiting and not args.pieces:
        print("A piece that needs data is checked again by its id after the data is built (README.md, section 2).")
    sys.exit(1 if problems or failed or (waiting and args.pieces) else 0)


if __name__ == "__main__":
    main()
