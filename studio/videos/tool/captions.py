"""Divide narration lines into WebVTT cues that follow subtitle guidelines.

record.py calls cues() to write the subtitle file of a video. Each narration
line is divided at sentence ends and between words into cues of at most two
lines of 37 characters, the limits that the explainer videos cookbook checks
with check_captions.py. A sentence that needs more than one cue is divided
into cues of similar length, and a cue of two lines into lines of similar
length. A division after a comma is preferred, and a division after a word
that belongs to the next one (an article, a preposition, a conjunction) is
avoided. The time of the narration line, with the pause after it, is shared
between its cues by character count, so the cues of a line have one reading
speed. narration.py calls hold() before a recording: a line that the voice
reads faster than 20 characters per second gets a longer pause, and the
recorder prints the change. problems() checks a list of cues against the
three limits, and uneven() lists the cues that a reader would find badly
divided.

Run as a script, it rewraps a subtitle file that record.py wrote before this
division existed, with one cue per narration line ending when the voice stops:

    python tool/captions.py out/pcn-explainer.vtt out/pcn-explainer.vtt

Each line is then held for the pause after it, or until the next line starts.
With one file, the script checks its cues and prints those over a limit:

    python tool/captions.py out/pcn-explainer.vtt

Standard library only.
"""
import math
import re
import sys
from pathlib import Path

WIDTH, HEIGHT = 37, 2
SPEED = 20.0  # characters per second, the reading speed limit of the guidelines
TARGET = 19.5  # hold() aims under the limit, because cue times are rounded to milliseconds
HOLD = 0.6  # the pause after a narration line whose step has no "pause"
SHORT = 20  # characters; a sentence under this length shares its cues with the sentence before it
# A line that ends on one of these words separates it from the word that it belongs to.
LEADING = frozenset("""a an the of to in on at by for with from into over under between and or but nor as than
    that which who whose is are was were be been its their this these those each every no not
    can could will would shall should may might must has have had do does did
    without within about after before through during against across toward towards upon via per onto since until among around
    if when while because so where whether some any all both another other such own more less
    one two three four five six seven eight nine ten""".split())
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


def after(word):
    """The cost of a division after this word; under zero where a division reads well."""
    if word[-1] in ".!?":
        return -12
    if word[-1] in ",;:":
        return -8
    bare = word.lower().strip("\"'()")
    if bare in LEADING:
        return 10
    if bare[:1].isdigit():
        return 4  # a number stays with its unit
    return 0


def two_lines(words, width=WIDTH):
    """The lines of one cue and their cost, or None when the words need more than two lines."""
    text = " ".join(words)
    if len(text) <= width:
        return [text], 0.0
    best = None
    for k in range(1, len(words)):
        a, b = " ".join(words[:k]), " ".join(words[k:])
        if len(a) <= width and len(b) <= width:
            cost = abs(len(a) - len(b)) / 2 + after(words[k - 1])
            if best is None or cost < best[1]:
                best = ([a, b], cost)
    return best


def split_sentence(sentence, width=WIDTH, height=HEIGHT):
    """The cues of one sentence: as few as hold it, of similar length, each with lines of similar length."""
    words = sentence.split()
    total = len(" ".join(words))
    for count in range(max(1, math.ceil(total / (width * height))), len(words) + 1):
        target = total / count
        # best[c][j]: the lowest cost of dividing the first j words into c cues, with the cues.
        best = [{0: (0.0, [])}] + [{} for _ in range(count)]
        for c in range(1, count + 1):
            for j in range(c, len(words) + 1):
                for i in best[c - 1]:
                    laid = two_lines(words[i:j], width) if i < j else None
                    if laid is None:
                        continue
                    cost = best[c - 1][i][0] + laid[1] + abs(len(" ".join(words[i:j])) - target)
                    if j < len(words):
                        cost += after(words[j - 1])
                    if j not in best[c] or cost < best[c][j][0]:
                        best[c][j] = (cost, best[c - 1][i][1] + [laid[0]])
        if len(words) in best[count]:
            return best[count][len(words)][1]
    # A word longer than a line: the lines are filled word by word.
    lines = wrap(sentence, width)
    return [lines[i:i + height] for i in range(0, len(lines), height)]


def chunks_of(text):
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sentences and len(sentence) < SHORT:
            sentences[-1] += " " + sentence
        elif len(sentences) == 1 and len(sentences[0]) < SHORT:
            sentences[0] += " " + sentence
        else:
            sentences.append(sentence)
    chunks = []
    for sentence in sentences:
        if sentence:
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


def uneven(items):
    """The cues that keep the limits and still read badly: a line of one word beside a longer line, or a line that ends on a leading word."""
    found = []
    for a, _, lines in items:
        where = f"cue at {stamp(a)}"
        text = " / ".join(lines)
        if len(lines) == 2 and min(len(line.split()) for line in lines) == 1 and abs(len(lines[0]) - len(lines[1])) > WIDTH / 2:
            found.append(f"{where}: a line of one word ({text})")
        elif any(line.split()[-1].lower().strip("\"'()") in LEADING for line in lines[:-1]):
            found.append(f"{where}: a line ends on a word that belongs to the next line ({text})")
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
