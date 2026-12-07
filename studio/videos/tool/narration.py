"""The narration of a piece: one audio file per narration line, and the time of each step.

record.py and review.py call prepare(), and so does `video.py timing`. It reads each narration
line with the voice of the settings and writes the time of each step: the
length of the voice, the pause after it, and the time at which the step
starts in the video. A line that the voice reads faster than the subtitle
limit gets a longer pause (captions.hold).

The audio files are kept in out/<id>/voice/ under a hash of the voice, the
speaking rate and the text, because the voice gives the same audio for the
same text. A line that did not change is read once, so `video.py timing`,
the review of the stage and a recording share the files.

`video.py timing <piece>` prints the times before a recording:

    .venv/bin/python video.py timing land-tenure

The start times of a stage video are those of the recording to within a few
tenths of a second. For a site walkthrough they are estimates, because the
pages of the live site load at their own speed.
"""
import argparse
import hashlib
import subprocess
import sys
import wave

import captions
import listing
import pieces
import settings as recording
from paths import HOME, OUT

RATE = 24000
PAUSE = captions.HOLD  # seconds after a narration line whose step has no "pause"
LEAD = 0.3  # the video starts this long before the first step is narrated
SECONDS = {"explainer": (180, 300), "short": (60, 90)}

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
        raw.unlink()
    else:
        import soundfile
        from kokoro_onnx import Kokoro
        if _kokoro is None:
            _kokoro = Kokoro(str(HOME / "voices/kokoro/kokoro-v1.0.onnx"), str(HOME / "voices/kokoro/voices-v1.0.bin"))
        audio, sr = _kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        assert sr == RATE
        soundfile.write(str(path), audio, sr, subtype="PCM_16")
    return seconds(path)


def seconds(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def before(step):
    """Seconds between the start of a step and its narration, as record.run_step waits."""
    kind = step["do"]
    if kind == "eval":
        return step.get("settle", 0.4)
    if kind == "card":
        return 0.5
    if kind in ("goto", "wait"):
        return 1.0 if kind == "goto" else 0.0
    return (1.0 if kind == "scroll" else 0.0) + (0.4 if step.get("spotlight") else 0.0) + 0.8 + (0.3 if kind == "hover" else 0.0)


def after(step):
    """Seconds between the end of the narration of a step and the next step."""
    if step["do"] != "click":
        return 0.0
    return 0.9 + (1.0 if step.get("then_show") else 0.0)


def prepare(spec, used, work):
    """Read the narration lines and write the times into the steps. Returns the notes on extended pauses.

    Each step gets "audio" (a path or None), "length" (the voice, in seconds),
    "hold" (the pause after it), "stay" (the time from the start of the
    narration to the next step) and "start" (the expected second of the video
    at which the narration of the step starts).
    """
    voice = work / "voice"
    voice.mkdir(parents=True, exist_ok=True)
    notes, kept = [], set()
    for i, step in enumerate(spec["steps"]):
        pause = step.get("pause", PAUSE)
        step["audio"], step["length"], step["hold"] = None, 0.0, pause
        if step.get("say"):
            text = step.get("speak", step["say"])
            key = hashlib.sha256(f"{used['voice']}\0{used['speed']}\0{text}".encode()).hexdigest()[:20]
            step["audio"] = voice / f"{key}.wav"
            kept.add(step["audio"])
            step["length"] = seconds(step["audio"]) if step["audio"].exists() else \
                synthesise(text, used["voice"], step["audio"], used["speed"])
            step["hold"] = captions.hold(step["say"], step["length"], pause)
            if step["hold"] > pause + 0.005:
                notes.append(f"step {i}: pause {pause:.2f} s held for {step['hold']:.2f} s, "
                             f"so that the subtitles stay under {captions.SPEED:.0f} characters per second")
        # "min" holds a step for a set time, for example to match an animation.
        step["stay"] = max(step["length"] + step["hold"], step.get("min", 0))
    for path in voice.glob("*.wav"):
        if path not in kept:
            path.unlink()
    t = LEAD
    for i, step in enumerate(spec["steps"]):
        t += before(step) if i else 0.0
        step["start"] = t
        t += step["stay"] + after(step)
    return notes


def length(spec):
    """The expected length of the video in seconds, after prepare()."""
    last = spec["steps"][-1]
    return last["start"] + last["stay"] + after(last)


def cues(spec, start="start"):
    """The subtitle cues of the prepared steps, from the times in the field `start`."""
    out = []
    for step in spec["steps"]:
        if step.get("say"):
            out += captions.cues(step[start], step[start] + step["length"] + step["hold"], step["say"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py timing",
                                 description="Read the narration of a piece and print the time of each step, before a recording.")
    ap.add_argument("piece", help="id of the piece, or the path of its folder")
    ap.add_argument("--cues", action="store_true", help="also print the subtitle cues, to read their division before a recording")
    args = ap.parse_args(argv)
    piece = pieces.find(args.piece)
    spec, meta = piece.spec(), piece.meta()
    used, _ = recording.resolve(spec, {k: None for k in recording.KEYS})
    notes = prepare(spec, used, OUT / piece.id)
    said = [s for s in spec["steps"] if s.get("say")]
    words = sum(len(s["say"].split()) for s in said)
    print(f"{piece.id}: voice {used['voice']} at speed {used['speed']}, {words} words in {len(said)} lines")
    print("  step   start   voice   pause   stays   line")
    for i, step in enumerate(spec["steps"]):
        if not step.get("say") and not step.get("min"):
            continue
        text = step.get("say") or "(no narration)"
        text = text if len(text) <= 58 else text[:55].rstrip() + "..."
        print(f"  {i:>4}  {step['start']:>6.1f}  {step['length']:>6.1f}  {step['hold']:>6.2f}  {step['stay']:>6.1f}   {text}")
    total = length(spec)
    low, high = SECONDS.get(meta.get("kind"), (0, 10 ** 6))
    line = f"Expected length: {listing.clock(round(total))} ({total:.1f} s)"
    if meta.get("kind") in SECONDS:
        line += f"; the guide gives {listing.clock(low)} to {listing.clock(high)} for this kind"
        line += "" if low <= total <= high else ", so the narration needs a change before the recording"
    print(line)
    items = cues(spec)
    print("Subtitles:", *captions.report(items), sep="\n  ")
    if args.cues:
        for a, _, lines in items:
            print(f"  {a:>6.1f}   {' / '.join(lines)}")
    for i, step in enumerate(spec["steps"]):
        if step.get("say") and step.get("min", 0) > step["length"] + step["hold"] + 0.05:
            notes.append(f"step {i}: \"min\" keeps the step for {step['min']:.1f} s, "
                         f"{step['min'] - step['length'] - step['hold']:.1f} s after the pause of its line")
    notes += [f"subtitles, {note}" for note in captions.uneven(items)]
    if notes:
        print("Notes:", *notes, sep="\n  ")
    print("An animation of a step has the time in \"stays\" to finish. The review of the stage "
          f"(video.py review {piece.id} --full) takes its frame of each step after that time.")
    if not args.cues:
        print(f"`video.py timing {piece.id} --cues` also prints the subtitle cues. A cue that divides a name, "
              "or an adjective from its noun, is found by reading them.")
    return 0 if low <= total <= high + 15 else 1


if __name__ == "__main__":
    sys.exit(main())
