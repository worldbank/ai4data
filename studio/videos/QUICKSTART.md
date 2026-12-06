# A first video with the tool

This document goes through a first video on a computer where the tool is
not set up: the setup, a recording of an existing piece, a new piece, and
the eight steps from its source to the handover. Each part gives the
commands and the result that shows the part is complete. The rules behind
the steps are in `README.md` (the guide) and `PROCESS.md`, and the rules
for all materials are in `../GUIDELINES.md`. A writer reads those three
documents before the first piece of their own; this document gives the
order of the work.

The writer can be a person or an AI coding agent. The steps are the same
for both, and section 5 has the points that differ.

The commands run from `studio/videos/` unless a line says otherwise.

## 1. Setup

The setup needs Python 3.10, a network connection and about 1.8 GB of
disk. No command needs root.

```
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install static-ffmpeg     # for a computer without ffmpeg
.venv/bin/python -m playwright install chromium
mkdir -p voices/kokoro
curl -L -o voices/kokoro/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o voices/kokoro/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
.venv/bin/python video.py check
```

The third line is for a computer where `ffmpeg -version` reports no
program. The guide lists two other ways to install it (section 2, "ffmpeg
and ffprobe").

`video.py check` takes about two minutes. The setup is complete when its
output has these two parts:

```
Environment
  ok    packages, ffmpeg, ffprobe and the Kokoro files are in place
...
16 piece(s): 12 ready, 4 that need data from outside git, 0 with problems
```

The four pieces with the mark `data` show pages of published reports,
which are not in git. They are not needed for a new piece.

## 2. A recording of an existing piece

A recording of an existing short shows that the whole chain works: the
browser, the voice, the music and the subtitles.

```
.venv/bin/python video.py record how-search-ranks-passages --trial
.venv/bin/python video.py levels how-search-ranks-passages
```

The recording takes about as long as the video and ends with the path of
`out/how-search-ranks-passages.mp4`, which is about 87 seconds long.
`video.py levels` reports the music about 24 dB under the voice. The flag
`--trial` leaves the record of the piece unchanged. Playing the MP4 gives
the look and the sound that a new short is compared with. The reference
for a long explainer is `pieces/pcn-explainer/`.

## 3. A new piece

The kind of the video decides the template.

| Kind | Use | Length |
|---|---|---|
| `short` | One idea, on one example | 60 to 90 seconds, 150 to 230 words |
| `explainer` | A method: its definition, its mechanism and its use | 3 to 5 minutes |
| `howto` | A procedure from a guide, shown step by step in a tool | Agreed with the author |
| `walkthrough` | A feature of the site, recorded on the live site | Agreed with the author |

A stand-alone short is the smallest piece and a good first one. The id of
a piece has lower-case letters, digits and hyphens.

```
python3 video.py new land-tenure --kind short
python3 video.py steps land-tenure
```

`video.py new` writes the folder `pieces/land-tenure/` with five files:

| File | Content |
|---|---|
| `piece.json` | The record: kind, status and source |
| `outline.md` | The outline, to be filled and sent to the author |
| `script.json` | The step script: one step per beat, with the narration line in `say` |
| `stage.html` | The stage: one `<section>` per scene |
| `rounds.md` | The review rounds |

The files contain the texts of the template, such as "Title of the short".
`video.py steps` and `video.py check` report those that are left, so a
piece cannot be recorded as a template by oversight.

## 4. The eight steps

`video.py steps <name>` prints one line per step with the mark `done`,
`next` or `open`, followed by the commands of the next step. It reads the
files of the piece, so the writer runs it again after each step. The
eight numbered steps are the first pass, and the review rounds follow the
handover.

| Step | Work | Complete when |
|---|---|---|
| 1. Source and fact sheet | Read the source. Write it into `"source"` of `piece.json`. Write `facts.csv` with one row per fact that the video shows or says | `piece.json` has the source and `facts.csv` exists |
| 2. Outline | Fill `outline.md`: audience, idea, worked example with real values, one row per scene. Send it to the author | The last line reads "Author: confirmed, DATE" or "Author: not available, DATE" |
| 3. Narration | Write the `say` lines in `script.json`, one step per beat (guide, section 6) | No template text is left, and a short has 150 to 230 words |
| 4. Stage | Build the scenes in `stage.html` (guide, sections 4 and 5) | No template text is left |
| 5. Checks and stage review | Run the style check, the facts check and `video.py check <name>`. Run `video.py review <name> --full` and read the sheets | The checks report no error, and the sheets show no overlap, no wrapped identifier and no empty area |
| 6. Recording | `video.py record <name>` | `out/<name>.mp4` exists, and the subtitle line reports no cue over a limit |
| 7. Video review | `video.py review <name> --recording` and `video.py levels <name>` | Each animation has finished by the end of its line; length and music level are within the ranges of the guide |
| 8. Handover | Set the status to `recorded`, fill the first row of `rounds.md`, run `video.py list --write`, send the MP4 and the VTT with a note | The author has the files |
| Rounds and acceptance | Handle each round of feedback as `PROCESS.md` describes | The author has accepted the piece |

The notes below add what a first piece needs for each step.

**Fact sheet.** `facts.csv` has the header
`Fact,Value,Source,Place,Checked by` and one row per fact. A value is
written as the source gives it, before rounding. A piece that shows no
figure keeps the header row only. `../shared/facts/README.md` describes the
columns.

**Outline.** The outline is short: a few lines and a table of scenes. The
author's answer to it can change the example or the audience, and a change
at this point costs no stage. The last line of the file starts as "Author:
not confirmed".

**Narration.** A step of `script.json` has the action in `js`, the
narration line in `say`, and the spoken form in `speak` where it differs
(numbers written out in words). The call `go(2, 1)` shows beat 1 of the
scene with the id `s2`. The fields `settle`, `pause` and `min` set the
timing of a step (guide, section 7). The style check reads the `say` lines
and the text of the stage; it runs from the root of the repository:

```
python3 studio/shared/style/check_style.py studio/videos/pieces/land-tenure
python3 studio/shared/facts/check_facts.py studio/videos/pieces/land-tenure/facts.csv
```

**Stage.** The template has the title card, one scene and the end screen.
A new scene is a `<section>` with the next id and an entry in `HOOKS` for
its animated beats. The functions for motion are in `kit/stage.js`, and
the table in section 5 of the guide lists them with their use. Copying a
scene of a recorded piece with a similar picture is the fastest start;
`pieces/README.md` lists the pieces.

**Stage review.** `video.py review <name> --full` writes the sheets
`out/<name>/review-stage-N.png` with all beats, saves each beat at
1280x720 in `out/<name>/stage/`, and prints the elements that overlap or
cross the edge of the frame. Changes to the stage are cheap at this point,
because no recording exists yet.

**Recording and video review.** `video.py record <name>` writes
`out/<name>.mp4` and `out/<name>.vtt`. The sheets of
`video.py review <name> --recording` show the frame at the end of each
narration line, with the title card and the end screen.
`video.py review <name> --at 12.5 13.0` saves single frames, for a value
or a card in the middle of a movement.

**Handover.** The note to the author gives the length, the music level,
the subtitle line of the recorder, and the open points of the checklist in
section 8 of the guide. It also says whether the outline was confirmed.
Files in `out/` are not committed. The piece folder and the list of pieces
(`pieces/README.md`) are committed together.

## 5. Points for a person and for an agent

A person who works with an agent gives it the topic, the source, the
audience and the kind of video, and answers the outline. A request can
have this form:

```
Make a short video (60 to 90 seconds) on <topic> with the video tool in studio/videos.
Source: <document, dataset or notebook>. Audience: <the viewers and their prior knowledge of the topic>.
Read studio/GUIDELINES.md, studio/videos/README.md and studio/videos/PROCESS.md first,
then follow studio/videos/QUICKSTART.md. Send me the outline before you write the narration.
```

An agent works with these points:

- `video.py steps <name>` is run after each step and at the start of a
  session that takes over a piece.
- `video.py check` for all pieces and `video.py record` take longer than a
  short foreground command. They run as background tasks with their output
  in a log file, and the agent waits for the end.
- The review sheets are PNG files. The agent opens each sheet as an image
  and reads it against the checklist; the layout notes of `--full` do not
  replace this reading.
- The work stops once, after the outline. When no person can answer during
  the session, the agent writes "Author: not available, DATE" as the last
  line of `outline.md`, continues, and reports this at the handover.
- `video.py publish --upload` is not run. Publication is done by the owner
  of the channel after the author has accepted the piece.

## 6. Faults and their causes

| Fault | Cause | Correction |
|---|---|---|
| `video.py check` reports that `ffmpeg` or `ffprobe` was not found | The computer has neither program | `.venv/bin/pip install static-ffmpeg`, or one of the other ways in section 2 of the guide |
| `video.py check` reports template text | A file of the piece still has a text of the template | Replace the text; `templates/placeholders.txt` lists the texts |
| A piece has the mark `data` in `video.py check` | Its stage shows files from outside git | The `needs` field of its `piece.json` says how the files are built. A new piece does not depend on them |
| A wire between two elements is not drawn | Both elements are inside one card, which covers the wire layer | Place the elements outside the card (guide, section 5) |
| The recorder prints that it held a pause | The voice reads the line faster than 20 characters per second, and the subtitles need the time | No action is needed. A shorter line removes the longer pause |
| A moving value passes its target in the recording but not in the stage review | The target was measured with `getClientRects()`, which the recorder does not correct for its zoom | Measure with `rectOf()` or `getBoundingClientRect()` (guide, section 7) |
| `video.py steps` shows the recording as open after a change | The script or the stage changed after the recording | Run the checks and record again |
| `git status` shows `pieces/README.md` as changed after `video.py list --write` | The list of pieces is a tracked file written from the records | Commit it with the piece |
