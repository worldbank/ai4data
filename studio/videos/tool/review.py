"""Contact sheets for reviewing a piece before and after recording.

  Without --recording, the script plays the eval steps of the piece in
  Chromium without narration and screenshots the stage after each step, so
  that layout problems show up before a five-minute recording.

  With --recording, it takes a frame from the finished MP4 at the end of each
  narration line (times from the .vtt). This frame is the state that the
  viewer sees while the line is read.

  The sheets of a recording start with a frame of the title card and end
  with a frame of the end screen, which have no narration line.

Each sheet holds nine frames at half size. Read the sheets, fix the stage,
and repeat. Small text and the edges of cards are hard to judge at half
size, so two options give frames at 1280x720:

  --full saves the frame of each step of the stage in out/<id>/stage/ and
  prints, for each step, the elements that cross the edge of the frame and
  the pairs of elements whose boxes overlap. An overlap is a place to look
  at; a card that moves onto another card is listed too.

  --at takes frames of the recording at the given seconds, for example in
  the middle of a movement, and saves them as out/<id>/frame-<seconds>.png.

Usage: .venv/bin/python video.py review pcn-explainer [--wait 3] [--full]
       .venv/bin/python video.py review pcn-explainer --recording
       .venv/bin/python video.py review pcn-explainer --at 12.5 40
Output: out/<id>/review-stage-N.png or out/<id>/review-video-N.png
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time

from PIL import Image

import pieces
from paths import OUT, shown
from serve import page_url, serving


def sheets(frames, prefix):
    paths = []
    for g in range(0, len(frames), 9):
        sheet = Image.new("RGB", (1920, 1080), "white")
        for i, f in enumerate(frames[g:g + 9]):
            sheet.paste(Image.open(f).resize((640, 360)), ((i % 3) * 640, (i // 3) * 360))
        path = f"{prefix}-{g // 9}.png"
        sheet.save(path)
        paths.append(path)
    return paths


# The boxes of the visible headings, cards and logos of the scene on screen.
BOXES = """() => {
  const scene = document.querySelector('.scene.on');
  if (!scene) return [];
  const shown = (e) => { for (let n = e; n && n !== scene.parentElement; n = n.parentElement) {
    const s = getComputedStyle(n); if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity) < 0.5) return false; } return true; };
  const found = [...scene.querySelectorAll('h1, h2, .eyebrow, .kicker, .sub, .series, .part, .next, .links, .source, .card, .node, .logo, .mark-logo')];
  // A heading is a block as wide as the scene, so its box is taken from its text.
  const box = (e) => { if (e.matches('.card, .node, img, .links, .next')) return e.getBoundingClientRect();
    const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect(); };
  return found.filter(shown).map((e, i) => { const r = box(e);
    const text = (e.id ? '#' + e.id : e.tagName.toLowerCase() + (e.classList[0] ? '.' + e.classList[0] : ''));
    return { i, name: text, inside: found.filter((o) => o !== e && o.contains(e)).map((o) => found.indexOf(o)),
             at: found.indexOf(e), x: r.left, y: r.top, r: r.right, b: r.bottom }; })
    .filter((o) => o.r - o.x > 1 && o.b - o.y > 1);
}"""


def layout(boxes):
    """Elements over the edge of the 1280x720 frame, and pairs of elements that overlap by more than 4 pixels."""
    notes = []
    for a in boxes:
        if a["x"] < -1 or a["y"] < -1 or a["r"] > 1281 or a["b"] > 721:
            notes.append(f"{a['name']} crosses the edge of the frame "
                         f"({a['x']:.0f},{a['y']:.0f} to {a['r']:.0f},{a['b']:.0f})")
    for n, a in enumerate(boxes):
        for c in boxes[n + 1:]:
            if a["at"] in c["inside"] or c["at"] in a["inside"]:
                continue
            w = min(a["r"], c["r"]) - max(a["x"], c["x"])
            h = min(a["b"], c["b"]) - max(a["y"], c["y"])
            if w > 4 and h > 4:
                notes.append(f"{a['name']} and {c['name']} overlap by {w:.0f}x{h:.0f} pixels")
    return notes


def stage(piece, work, tmp, wait, full=False):
    from playwright.sync_api import sync_playwright
    frames = []
    if full:
        shutil.rmtree(work / "stage", ignore_errors=True)
        (work / "stage").mkdir()
    with serving([piece]) as base, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for i, step in enumerate(piece.spec()["steps"]):
            if step["do"] == "goto":
                page.goto(page_url(base, piece, step["url"]), wait_until="load")
                time.sleep(1.5)
                continue
            if step["do"] != "eval":
                continue
            page.evaluate(step["js"])
            # Long animations carry a "min"; the others settle within a few seconds.
            time.sleep(max(step.get("min", 0), wait))
            frames.append(f"{tmp}/s{i:03d}.png")
            page.screenshot(path=frames[-1])
            if full:
                tag = re.sub(r"[^0-9a-z]+", "-", step["js"].lower()).strip("-")[:30]
                kept = work / "stage" / f"{i:03d}-{tag}.png"
                shutil.copy(frames[-1], kept)
                print(f"step {i}  {step['js']}  {shown(kept)}")
                for note in layout(page.evaluate(BOXES)):
                    print(f"    {note}")
        browser.close()
    if errors:
        print("page errors:", *errors, sep="\n  ")
    return sheets(frames, work / "review-stage")


def length(mp4):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                                capture_output=True, text=True, check=True).stdout)


def frame(mp4, t, path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(mp4),
                    "-frames:v", "1", str(path)], check=True)
    return str(path)


def video(name, work, tmp):
    vtt = (OUT / f"{name}.vtt").read_text()
    cues = [[int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in re.findall(r"(\d\d):(\d\d):(\d\d\.\d+)", line)]
            for line in vtt.splitlines() if "-->" in line]
    mp4 = OUT / f"{name}.mp4"
    # The last cue can end at the last frame; a seek there returns no frame.
    duration = length(mp4)
    times = [min(end - 0.2, duration - 0.5) for _, end in cues]
    # The title card and the end screen have no narration line, so no cue ends on them.
    # The scene after the title card comes in shortly before the first cue, so the
    # frame of the title card is taken halfway to that cue.
    if cues and cues[0][0] > 1.0:
        times.insert(0, cues[0][0] / 2)
    if cues and duration - cues[-1][1] > 1.5:
        times.append(duration - 0.5)
    frames = [frame(mp4, t, f"{tmp}/v{i:03d}.png") for i, t in enumerate(times)]
    return sheets(frames, work / "review-video")


def moments(name, work, times):
    mp4 = OUT / f"{name}.mp4"
    duration = length(mp4)
    return [frame(mp4, min(t, duration - 0.1), work / f"frame-{t:07.2f}.png") for t in times]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py review")
    ap.add_argument("piece", help="id of the piece, or the path of its folder")
    ap.add_argument("--recording", action="store_true", help="sheets of the finished video; without it, sheets of the stage")
    ap.add_argument("--wait", type=float, default=3.0, help="seconds to wait after each step of the stage")
    ap.add_argument("--full", action="store_true", help="also save each step of the stage at 1280x720 and print the elements that overlap or cross the edge")
    ap.add_argument("--at", type=float, nargs="+", metavar="SECONDS", help="frames of the recording at these times, at 1280x720")
    args = ap.parse_args(argv)
    piece = pieces.find(args.piece)
    name = piece.id
    work = OUT / name
    work.mkdir(parents=True, exist_ok=True)
    if (args.recording or args.at) and not (OUT / f"{name}.mp4").exists():
        raise SystemExit(f"no recording out/{name}.mp4 (video.py record {name})")
    if args.at:
        print(*map(shown, moments(name, work, args.at)), sep="\n")
        return
    with tempfile.TemporaryDirectory() as tmp:
        paths = video(name, work, tmp) if args.recording else stage(piece, work, tmp, args.wait, args.full)
    if not args.recording:
        # video.py steps compares this hash with the script and the stage as they are now.
        (work / "review-stage.json").write_text(json.dumps({"inputs": piece.digest()}) + "\n")
    print(*map(shown, paths), sep="\n")


if __name__ == "__main__":
    main()
