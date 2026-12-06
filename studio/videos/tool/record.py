"""Record the video of a piece from its script. See README.md before making a video.

The script of a piece (script.json) has a title and a list of steps. Each step
names an action on the page (goto, click, highlight, scroll, card), a short
caption shown on screen, and a narration line read by Piper. The recorder
synthesises the narration first, so that each step stays on screen for as long
as its narration takes, then plays the steps in Chromium with Playwright while
recording the browser. ffmpeg combines the recording and the narration into an
MP4, and the narration lines are written to a WebVTT subtitle file, divided by
captions.py into cues of at most two lines of 37 characters.

A step may carry "speak", the text read aloud when it differs from the caption
in "say", for example numbers written out in words.

Voices: a Kokoro voice (af_heart, am_michael, ...) from the model files in
voices/kokoro, or a Piper model name from voices/ (en_US-lessac-medium).

The voice, the speaking rate and the music come from settings.json. A
"settings" object in the script replaces them for that video, and the
flags below replace them for one recording (settings.py).

A stage address in a goto step ("url": "stage.html") is a file of the piece
folder. The recorder serves the piece, the kit, the brand tokens, the logos
and the data from outside git on a local address while it records (serve.py).

Explainer stages (scripts whose steps are all goto and eval) are recorded at
1920x1080: the page is laid out at 1280x720 and zoomed by 1.5, and the frames
are captured from Chromium's screencast as high-quality JPEG. Site walkthroughs
are recorded at 1280x720 with Playwright's video recorder.

Usage: .venv/bin/python video.py record pcn-explainer [--voice NAME] [--no-music] [--trial]
Output: out/<id>.mp4 and out/<id>.vtt; out/<id>/settings.json has the settings of
the recording. The date and the length are written into the "recorded" field
of piece.json, which the list of pieces shows. --trial leaves piece.json
unchanged, for a recording that tests a change of the tool.
"""
import argparse
import base64
import contextlib
import datetime
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

import captions
import pieces
import settings as recording
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from paths import HOME, OUT, TOOL
from serve import page_url, serving
WIDTH, HEIGHT = 1280, 720
ZOOM = 1.5  # stages are recorded at 1920x1080
RATE = 24000

# Zooms a stage and keeps its geometry in layout pixels: with CSS zoom, Chromium
# reports element boxes in zoomed pixels, while the stages position elements and
# draw connectors in layout pixels.
ZOOM_JS = """z => {
  document.documentElement.style.zoom = String(z);
  // The screencast sends a frame only when the page repaints, and can hold back
  // the last change before a pause. A 1-pixel element that changes colour
  // without end keeps frames coming at the display rate.
  const tick = document.createElement('div');
  tick.style.cssText = 'position:fixed;right:0;bottom:0;width:1px;height:1px;z-index:99;pointer-events:none;animation:rec-tick 1s steps(60) infinite';
  const style = document.createElement('style');
  style.textContent = '@keyframes rec-tick { from { background: rgba(255,255,255,0.01); } to { background: rgba(255,255,255,0.02); } }';
  document.head.appendChild(style);
  document.body.appendChild(tick);
  const r = document.body.getBoundingClientRect().width / document.body.offsetWidth;
  if (Math.abs(r - 1) > 0.01) {
    const box = Element.prototype.getBoundingClientRect;
    Element.prototype.getBoundingClientRect = function () {
      const b = box.call(this);
      return new DOMRect(b.x / r, b.y / r, b.width / r, b.height / r);
    };
  }
}"""

OVERLAY_JS = (TOOL / "overlay.js").read_text()


_kokoro = None


def synthesise(text, voice, path, speed=1.0):
    """Writes the narration for one step as 16-bit mono at RATE; returns its length in seconds."""
    global _kokoro
    if (HOME / "voices" / f"{voice}.onnx").exists():
        raw = path.with_suffix(".piper.wav")
        subprocess.run(
            [str(HOME / ".venv/bin/piper"), "-m", str(HOME / "voices" / f"{voice}.onnx"),
             "--length-scale", f"{1.05 / speed:.3f}", "-f", str(raw)],
            input=text.encode(), check=True, capture_output=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ar", str(RATE), "-ac", "1", str(path)], check=True)
    else:
        import soundfile
        from kokoro_onnx import Kokoro
        if _kokoro is None:
            _kokoro = Kokoro(str(HOME / "voices/kokoro/kokoro-v1.0.onnx"), str(HOME / "voices/kokoro/voices-v1.0.bin"))
        audio, sr = _kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        assert sr == RATE
        soundfile.write(str(path), audio, sr, subtype="PCM_16")
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def wait(page, seconds):
    """Waits while Playwright keeps handling page events, so that screencast frames keep arriving."""
    page.wait_for_timeout(seconds * 1000)


def run_step(page, step, narrate, address, zoom=1.0):
    """Play one step. narrate() starts the narration and waits until it ends; address() gives the address of a goto step."""
    kind = step["do"]
    if kind == "goto":
        page.goto(address(step["url"]), wait_until="load")
        if zoom != 1.0:
            page.evaluate(ZOOM_JS, zoom)
        wait(page, 1.0)
    if kind == "eval":
        # Explainer stages: the step runs page code, such as go(scene, beat).
        page.evaluate(step["js"])
        wait(page, step.get("settle", 0.4))
        narrate()
        return
    if kind == "card":
        page.evaluate("o => window.howto.card(o)", step)
        wait(page, 0.5)
        narrate()
        return
    page.evaluate("() => window.howto.card(null)")
    page.evaluate("() => window.howto.ring(null)")
    page.evaluate("o => window.howto.caption(o)", step.get("caption", ""))
    page.evaluate("on => window.howto.url(on)", bool(step.get("show_url")))
    if not step.get("spotlight"):
        page.evaluate("() => window.howto.spot(null)")
    if kind in ("goto", "wait"):
        narrate()
        return
    target = page.locator(step["target"]).first
    if kind == "scroll":
        target.evaluate("el => el.scrollIntoView({behavior: 'smooth', block: 'center'})")
        wait(page, 1.0)
    else:
        target.scroll_into_view_if_needed()
    if step.get("run"):
        target.evaluate(step["run"])
    if step.get("spotlight"):
        page.evaluate("s => window.howto.spot(s)", target.get_attribute("src"))
        wait(page, 0.4)
        target = page.locator("#howto-spot img")
    page.evaluate("b => window.howto.point(b)", target.bounding_box())
    wait(page, 0.8)
    if kind == "hover":
        target.hover()
        wait(page, 0.3)
    ring = page.locator(step["ring"]).first if step.get("ring") else target
    page.evaluate("b => window.howto.ring(b)", ring.bounding_box())
    if kind != "click":
        narrate()
        return
    # A click is narrated while the target is highlighted, then performed.
    narrate()
    page.evaluate("() => window.howto.press()")
    target.click()
    page.wait_for_load_state("load")
    wait(page, 0.9)
    page.evaluate("() => window.howto.ring(null)")
    if step.get("then_show"):
        page.locator(step["then_show"]).first.evaluate(
            "el => window.scrollTo({top: el.getBoundingClientRect().top + window.scrollY - 90, behavior: 'smooth'})")
        wait(page, 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py record")
    ap.add_argument("piece", help="id of the piece, or the path of its folder")
    # A flag that is not given leaves the value of settings.json or of the step script.
    ap.add_argument("--voice", help="Kokoro voice or Piper model name")
    ap.add_argument("--speed", type=float, help="speaking rate; 1.1 reads 10 percent faster")
    ap.add_argument("--music", action=argparse.BooleanOptionalAction, help="add quiet background music from music.py")
    ap.add_argument("--music-level", type=float, help="music gain before ducking; 0.10 with the default ducking keeps the music about 25 dB under the voice while it speaks and about 21 dB under it in pauses")
    ap.add_argument("--duck-threshold", type=float, help="voice level at which the music starts to duck")
    ap.add_argument("--duck-ratio", type=float, help="how strongly the music ducks under the voice")
    ap.add_argument("--trial", action="store_true", help="leave the \"recorded\" field of piece.json unchanged")
    args = ap.parse_args(argv)

    piece = pieces.find(args.piece)
    spec = piece.spec()
    flags = {k: getattr(args, k) for k in recording.KEYS}
    used, source = recording.resolve(spec, flags)
    print("Settings\n" + recording.describe(used, source))
    name = piece.id
    work = OUT / name
    work.mkdir(parents=True, exist_ok=True)
    (work / "settings.json").write_text(json.dumps(used, indent=2) + "\n")

    # Narration first: its length sets the time each step stays on screen.
    # A line that the voice reads faster than the subtitle limit is held longer
    # after it, so that its cues stay on screen long enough to be read.
    for i, step in enumerate(spec["steps"]):
        step["audio"], step["length"] = None, 0.0
        step["hold"] = step.get("pause", 0.6)
        if step.get("say"):
            step["audio"] = work / f"step{i:02d}.wav"
            step["length"] = synthesise(step.get("speak", step["say"]), used["voice"], step["audio"], used["speed"])
            step["hold"] = captions.hold(step["say"], step["length"], step["hold"])
            if step["hold"] > step.get("pause", 0.6) + 0.005:
                print(f"step {i}: pause {step.get('pause', 0.6):.2f} s held for {step['hold']:.2f} s, "
                      f"so that the subtitles stay under {captions.SPEED:.0f} characters per second")

    stage = all(step["do"] in ("goto", "eval") for step in spec["steps"])
    frames = work / "frames"
    if stage:
        frames.mkdir(exist_ok=True)
        for f in frames.glob("*.jpg"):
            f.unlink()
    shots = []

    with serving([piece]) as base, sync_playwright() as p:
        browser = p.chromium.launch()
        if stage:
            context = browser.new_context(
                viewport={"width": round(WIDTH * ZOOM), "height": round(HEIGHT * ZOOM)},
                color_scheme=spec.get("theme", "light"))
        else:
            context = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT},
                record_video_dir=str(work), record_video_size={"width": WIDTH, "height": HEIGHT},
                color_scheme=spec.get("theme", "light"))
        context.add_init_script(OVERLAY_JS)
        page = context.new_page()
        if stage:
            cdp = context.new_cdp_session(page)

            def on_frame(f):
                path = frames / f"{len(shots):06d}.jpg"
                path.write_bytes(base64.b64decode(f["data"]))
                shots.append((f["metadata"]["timestamp"], path))
                # A frame can arrive while the browser closes; its acknowledgement then fails.
                with contextlib.suppress(PlaywrightError):
                    cdp.send("Page.screencastFrameAck", {"sessionId": f["sessionId"]})

            cdp.on("Page.screencastFrame", on_frame)
            cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92,
                                              "maxWidth": round(WIDTH * ZOOM), "maxHeight": round(HEIGHT * ZOOM),
                                              "everyNthFrame": 2})
        start = time.time()
        for step in spec["steps"]:
            def narrate(step=step):
                step["at"] = time.time() - start
                # "min" holds a step for a set time, for example to match an animation.
                wait(page, max(step["length"] + step["hold"], step.get("min", 0)))
            run_step(page, step, narrate, lambda url: page_url(base, piece, url), ZOOM if stage else 1.0)
        end = time.time() - start
        if stage:
            cdp.send("Page.stopScreencast")
            video = work / "frames.txt"
            # The screencast sends a frame only when the page changes; each frame is
            # held until the next one.
            times = [t - start for t, _ in shots] + [end]
            lines = []
            for (_, path), t0, t1 in zip(shots, times, times[1:]):
                lines += [f"file '{path}'", f"duration {max(t1 - t0, 0.001):.4f}"]
            lines.append(f"file '{shots[-1][1]}'")
            video.write_text("\n".join(lines) + "\n")
            video_offset = times[0]
        else:
            video = Path(page.video.path())
            video_offset = 0.0
        context.close()
        browser.close()

    # The first step loads the start page; the video begins once it has loaded.
    trim = max(spec["steps"][0]["at"] - 0.3, 0)
    samples = int((end - trim) * RATE) + RATE
    track = bytearray(samples * 2)
    for step in spec["steps"]:
        if not step["audio"]:
            continue
        with wave.open(str(step["audio"])) as w:
            data = w.readframes(w.getnframes())
        offset = int((step["at"] - trim) * RATE) * 2
        track[offset:offset + len(data)] = data
    audio = work / "narration.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(track))

    out = OUT / f"{name}.mp4"
    if stage:
        # The frame list starts at the first screencast frame, video_offset seconds after start.
        inputs = ["-f", "concat", "-safe", "0", "-ss", f"{max(trim - video_offset, 0):.3f}", "-i", str(video), "-i", str(audio)]
    else:
        inputs = ["-ss", f"{trim:.3f}", "-i", str(video), "-i", str(audio)]
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    # Piper and Kokoro voices differ in level; loudnorm brings both to -16 LUFS.
    voice = f"[1:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,{fmt}"
    if used["music"]:
        # The music ducks under the narration: about 25 dB under the voice while a line is read, rising a little in the pauses (README section 7).
        music = work / "music.wav"
        subprocess.run([sys.executable, str(TOOL / "music.py"), str(music), f"{end - trim:.3f}"], check=True)
        inputs += ["-i", str(music)]
        graph = (f"{voice},asplit=2[v1][v2];[2:a]{fmt},volume={used['music_level']}[m];"
                 f"[m][v1]sidechaincompress=threshold={used['duck_threshold']}:ratio={used['duck_ratio']}:attack=60:release=700[md];"
                 "[v2][md]amix=inputs=2:normalize=0[a]")
    else:
        graph = f"{voice}[a]"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph,
         "-map", "0:v", "-map", "[a]", "-t", f"{end - trim:.3f}",
         "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
         "-r", "30", "-c:a", "aac", "-ar", "48000", "-b:a", "160k", "-movflags", "+faststart", str(out)],
        check=True)

    if stage:
        for f in frames.glob("*.jpg"):
            f.unlink()

    cues = []
    for step in spec["steps"]:
        if step.get("say"):
            a = step["at"] - trim
            cues += captions.cues(a, a + step["length"] + step["hold"], step["say"])
    (OUT / f"{name}.vtt").write_text(captions.vtt(cues))
    print("subtitles:", *captions.report(cues), sep="\n  ")
    # "inputs" lets video.py steps tell whether the script or the stage changed after the recording.
    recorded = {"date": datetime.date.today().isoformat(), "seconds": round(end - trim), "trial": args.trial,
                "inputs": piece.digest()}
    (work / "recording.json").write_text(json.dumps(recorded, indent=2) + "\n")
    if not args.trial:
        pieces.update(piece, recorded={"date": recorded["date"], "seconds": recorded["seconds"]})
    print(f"{out} ({end - trim:.1f} s)")


if __name__ == "__main__":
    sys.exit(main())
