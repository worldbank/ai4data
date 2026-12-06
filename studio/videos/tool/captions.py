"""Divide narration lines into WebVTT cues that follow subtitle guidelines.

record.py calls cues() to write the subtitle file of a video. Each narration
line is divided at sentence ends and between words into cues of at most two
lines of 37 characters, the limits of the BBC Subtitle Guidelines that the
explainer videos cookbook checks with check_captions.py. The time of the
narration line, with the pause after it, is shared between its cues by
character count, so the cues of a line have one reading speed. record.py
calls hold() before it records: a line that the voice reads faster than 20
characters per second gets a longer pause, and the recorder prints the
change. problems() checks a list of cues against the three limits.

Run as a script, it rewraps a subtitle file that record.py wrote before this
division existed, with one cue per narration line ending when the voice stops:

    python tool/captions.py out/pcn-explainer.vtt out/pcn-explainer.vtt

Each line is then held for the pause after it, or until the next line starts.
With one file, the script checks its cues and prints those over a limit:

    python tool/captions.py out/pcn-explainer.vtt

Standard library only.
"""
import re
import sys
from pathlib import Path

WIDTH, HEIGHT = 37, 2
SPEED = 20.0  # characters per second, the reading speed limit of the guidelines
TARGET = 19.5  # hold() aims under the limit, because cue times are rounded to milliseconds
HOLD = 0.6  # the default pause of record.py after each narration line
TIMING = re.compile(r"^((?:\d+:)?\d{2}:\d{2}\.\d{3})\s+-->\s+((?:\d+:)?\d{2}:\d{2}\.\d{3})")


def stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def seconds(text):
    parts = [float(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def wrap(text, width=WIDTH):
    lines = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def split_sentence(sentence, width=WIDTH, height=HEIGHT):
    """Fill lines word by word; a last cue of one short line shares words with the cue before it."""
    lines = wrap(sentence, width)
    chunks = [lines[i:i + height] for i in range(0, len(lines), height)]
    if len(chunks) > 1 and len(chunks[-1]) == 1 and len(chunks[-1][0]) < width / 2:
        words = " ".join(chunks[-2] + chunks[-1]).split()
        half = len(" ".join(words)) / 2
        used = 0
        for cut, word in enumerate(words, 1):
            used += len(word) + 1
            if used >= half:
                break
        first, second = wrap(" ".join(words[:cut]), width), wrap(" ".join(words[cut:]), width)
        if len(first) <= height and len(second) <= height and second:
            chunks[-2:] = [first, second]
    return chunks


def chunks_of(text):
    chunks = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        chunks += split_sentence(sentence)
    return chunks


def hold(text, length, pause):
    """The pause after a narration line of this length in seconds, extended when its cues would be read too fast."""
    total = sum(len(" ".join(c)) for c in chunks_of(text))
    return max(pause, total / TARGET - length)


def cues(start, end, text):
    """Return (start, end, lines) cues for one narration line read from start to end."""
    chunks = chunks_of(text)
    total = sum(len(" ".join(c)) for c in chunks) or 1
    out, t = [], start
    for chunk in chunks:
        share = (end - start) * len(" ".join(chunk)) / total
        out.append((t, t + share, chunk))
        t += share
    return out


def vtt(items):
    """Write WebVTT text from (start, end, lines) cues."""
    body = ["WEBVTT", ""]
    for a, b, lines in items:
        body += [f"{stamp(a)} --> {stamp(b)}", *lines, ""]
    return "\n".join(body)


def speed(item):
    """Reading speed of a cue in characters per second, counted as check_captions.py of the cookbook counts it."""
    a, b, lines = item
    return len(" ".join(lines)) / max(b - a, 0.001)


def problems(items):
    """The cues over a limit: line length, lines per cue, reading speed."""
    found = []
    for item in items:
        a, _, lines = item
        where = f"cue at {stamp(a)}"
        if len(lines) > HEIGHT:
            found.append(f"{where}: {len(lines)} lines (limit {HEIGHT})")
        for line in lines:
            if len(line) > WIDTH:
                found.append(f"{where}: a line of {len(line)} characters (limit {WIDTH})")
        if speed(item) > SPEED:
            found.append(f"{where}: {speed(item):.1f} characters per second (limit {SPEED:.0f})")
    return found


def report(items):
    """One line on the cues of a subtitle file, followed by the cues over a limit."""
    found = problems(items)
    fastest = max((speed(i) for i in items), default=0.0)
    head = f"{len(items)} cues, at most {fastest:.1f} characters per second"
    return [head + (f"; {len(found)} over a limit" if found else "; within the limits")] + found


def read(path):
    """(start, end, lines) cues of a WebVTT file."""
    items = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8"))[1:]:
        rows = block.strip("\n").split("\n")
        m = TIMING.match(rows[0]) if rows else None
        if m:
            items.append((seconds(m.group(1)), seconds(m.group(2)), rows[1:]))
    return items


def rewrap(path, out):
    lines = [[a, b, " ".join(rows)] for a, b, rows in read(path)]
    for this, after in zip(lines, lines[1:] + [None]):
        this[1] = min(this[1] + HOLD, after[0]) if after else this[1] + HOLD
    items = []
    for a, b, text in lines:
        items += cues(a, b, text)
    Path(out).write_text(vtt(items), encoding="utf-8")
    print(f"{out}: {len(items)} cues")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        lines = report(read(sys.argv[1]))
        print(f"{sys.argv[1]}: {lines[0]}", *lines[1:], sep="\n  ")
        sys.exit(1 if lines[1:] else 0)
    rewrap(*sys.argv[1:3])
