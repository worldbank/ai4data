"""Contact sheets for reviewing a piece before and after recording.

  Without --recording, the script plays the eval steps of the piece in
  Chromium without sound and screenshots the stage at the end of each step.
  A step stays on screen for the time that it has in the recording: the
  voice of its narration line, the pause after it, and its "min". The frame
  of a step is therefore the picture at the end of its line, and an
  animation that is unfinished in the frame is unfinished in the video. The
  review takes about as long as the video. --wait SECONDS gives each step a
  fixed time, for a fast pass on the layout.

  With --recording, it takes a frame from the finished MP4 shortly before the
  end of each subtitle cue (times from the .vtt). A narration line of two
  cues has two frames, and the second is the picture at the end of the line.

  The sheets of a recording start with a frame of the title card and end
  with a frame of the end screen, which have no narration line.

Each sheet has nine frames at half size, with a label under each frame: the
step of the script, and for a recording the second of the video. The command
prints the same labels with the text of the line or the cue. Small text and
the edges of cards are hard to judge at half size, so two options give
frames at 1280x720:

  --full saves the frame of each step of the stage in out/<id>/stage/ and
  prints, for each step, the elements that cross the edge of the frame and
  the pairs of elements whose boxes overlap. An overlap is a place to look
  at; a card that moves onto another card is listed too.

  --at takes frames of the recording at the given seconds, for example in
  the middle of a movement, and saves them as out/<id>/frame-<seconds>.png.
  `video.py record` prints the seconds of each narration line, and
  `video.py timing` gives them before a recording.

Usage: .venv/bin/python video.py review pcn-explainer [--full] [--wait 3]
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

from PIL import Image, ImageDraw, ImageFont

import pieces
import settings as recording
from paths import OUT, shown
from serve import page_url, serving


STRIP = 24  # pixels under each frame for its label


def sheets(frames, prefix, labels):
    """Sheets of nine frames at 640x360, each with its label in a strip under it."""
    paths = []
    font = ImageFont.load_default(size=15)
    for g in range(0, len(frames), 9):
        sheet = Image.new("RGB", (1920, 3 * (360 + STRIP)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, f in enumerate(frames[g:g + 9]):
            x, y = (i % 3) * 640, (i // 3) * (360 + STRIP)
            sheet.paste(Image.open(f).resize((640, 360)), (x, y))
            draw.rectangle((x, y + 360, x + 639, y + 360 + STRIP - 1), fill=(32, 36, 44))
            draw.text((x + 8, y + 363), labels[g + i][:78], fill="white", font=font)
        path = f"{prefix}-{g // 9}.png"
        sheet.save(path)
        paths.append(path)
    return paths


def short(text, limit=60):
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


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
    spec = piece.spec()
    if wait is None:
        # The time of each step in the recording, from the voice of its line.
        import narration
        used, _ = recording.resolve(spec, {k: None for k in recording.KEYS})
        narration.prepare(spec, used, work)
        total = sum(s["stay"] for s in spec["steps"] if s["do"] == "eval")
        print(f"each step stays for the time of its narration line, {total:.0f} s in all (--wait 3 gives a fast pass on the layout)")
    frames, labels, noted = [], [], 0
    if full:
        shutil.rmtree(work / "stage", ignore_errors=True)
        (work / "stage").mkdir()
    with serving([piece]) as base, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for i, step in enumerate(spec["steps"]):
            if step["do"] == "goto":
                page.goto(page_url(base, piece, step["url"]), wait_until="load")
                time.sleep(1.5)
                continue
            if step["do"] != "eval":
                continue
            page.evaluate(step["js"])
            stay = step.get("settle", 0.4) + step["stay"] if wait is None else max(step.get("min", 0), wait)
            time.sleep(stay)
            frames.append(f"{tmp}/s{i:03d}.png")
            page.screenshot(path=frames[-1])
            labels.append(f"step {i}  {step['js']}  after {stay:.1f} s")
            if full:
                tag = re.sub(r"[^0-9a-z]+", "-", step["js"].lower()).strip("-")[:30]
                kept = work / "stage" / f"{i:03d}-{tag}.png"
                shutil.copy(frames[-1], kept)
                print(f"step {i}  {step['js']}  after {stay:.1f} s  {shown(kept)}")
                if step.get("say"):
                    print(f"    line: {short(step['say'], 90)}")
                for note in layout(page.evaluate(BOXES)):
                    print(f"    {note}")
                    noted += 1
        browser.close()
    if errors:
        print("page errors:", *errors, sep="\n  ")
    if full:
        # A run without a note also says that the layout was compared.
        print(f"layout: {noted} note(s) on overlaps and edges in {len(frames)} step(s); the sheets and the frames are read for the rest")
    return sheets(frames, work / "review-stage", labels)


def length(mp4):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                                capture_output=True, text=True, check=True).stdout)


def frame(mp4, t, path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(mp4),
                    "-frames:v", "1", str(path)], check=True)
    return str(path)


def video(name, work, tmp):
    import captions
    cues = captions.read(OUT / f"{name}.vtt")
    mp4 = OUT / f"{name}.mp4"
    record = work / "recording.json"
    lines = json.loads(record.read_text()).get("lines", []) if record.exists() else []
    # The last cue can end at the last frame; a seek there returns no frame.
    duration = length(mp4)
    times, labels, texts = [], [], []
    for n, (start, end, rows) in enumerate(cues):
        times.append(min(end - 0.2, duration - 0.5))
        # The narration line of the cue, from the times that the recorder wrote.
        line = next((row for row in lines if row["start"] - 0.05 <= start < row["end"]), None)
        where = ""
        if line:
            last = n + 1 == len(cues) or cues[n + 1][0] >= line["end"] - 0.05
            where = f"step {line['step']}, " + ("end of the line" if last else "within the line")
        labels.append(f"{times[-1]:.1f} s  {where}")
        texts.append(short(" ".join(rows)))
        # A step that its "min" keeps after the pause of its line: the animation may end there.
        if line and last and line.get("until", 0) - line["end"] > 0.5:
            times.append(min(line["until"] - 0.1, duration - 0.5))
            labels.append(f"{times[-1]:.1f} s  step {line['step']}, end of the step (min)")
            texts.append("")
    # The title card and the end screen have no narration line, so no cue ends on them.
    # The scene after the title card comes in shortly before the first cue, so the
    # frame of the title card is taken halfway to that cue.
    if cues and cues[0][0] > 1.0:
        times.insert(0, cues[0][0] / 2)
        labels.insert(0, f"{times[0]:.1f} s  title card")
        texts.insert(0, "")
    if cues and duration - cues[-1][1] > 1.5:
        times.append(duration - 0.5)
        labels.append(f"{times[-1]:.1f} s  end screen")
        texts.append("")
    labels = [f"frame {i + 1}  {label}" for i, label in enumerate(labels)]
    for label, text in zip(labels, texts):
        print(f"{label:<46} {text}")
    frames = [frame(mp4, t, f"{tmp}/v{i:03d}.png") for i, t in enumerate(times)]
    return sheets(frames, work / "review-video", labels)


def moments(name, work, times):
    mp4 = OUT / f"{name}.mp4"
    duration = length(mp4)
    return [frame(mp4, min(t, duration - 0.1), work / f"frame-{t:07.2f}.png") for t in times]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py review")
    ap.add_argument("piece", help="id of the piece, or the path of its folder")
    ap.add_argument("--recording", action="store_true", help="sheets of the finished video; without it, sheets of the stage")
    ap.add_argument("--wait", type=float, help="seconds that each step of the stage stays, for a fast pass; without it, the time of its narration line")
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
        # It also reads "wait": the sheets of a fast pass are not the review of step 5.
        (work / "review-stage.json").write_text(json.dumps({"inputs": piece.digest(), "wait": args.wait}) + "\n")
    print(*map(shown, paths), sep="\n")


if __name__ == "__main__":
    main()
