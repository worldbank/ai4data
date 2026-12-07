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
`video.py levels` reports the music 24 to 25 dB under the voice, which is
the level of section 7 of the guide. The flag
`--trial` leaves the record of the piece unchanged. Playing the MP4 gives
the look and the sound that a new short is compared with. An agent reads
the sheets of `video.py review how-search-ranks-passages --recording` for
the look, since it cannot play the file. The reference for a long
explainer is `pieces/pcn-explainer/`.

`PRIMER.md` is an optional practice between this section and a piece of
the writer's own. It takes a finished short through the stage review, the
recording and the handover, and it gives the result of each command, so a
first run can be compared with known values.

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
| `piece.json` | The record: kind, status and source. `video.py record` adds the date and the length of the recording |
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
| 3. Narration | Write the `say` lines in `script.json`, one step per beat (guide, section 6). Run `video.py timing <name>` | No template text is left, a short has 150 to 230 words, and the expected length is within the range of the kind |
| 4. Stage | Build the scenes in `stage.html` (guide, sections 4 and 5) | No template text is left |
| 5. Checks and stage review | Run the style check, the facts check and `video.py check <name>`. Run `video.py timing <name>`, then `video.py review <name> --full`, and read the sheets | The checks report no error, and the sheets show no overlap, no wrapped identifier, no empty area and no unfinished animation |
| 6. Recording | `video.py record <name>` | `out/<name>.mp4` exists, and the subtitle line reports no cue over a limit |
| 7. Video review | `video.py review <name> --recording` and `video.py levels <name>` | Each animation has finished in the frame at the end of its line; length and music level are within the ranges of the guide |
| 8. Handover | Set the status to `recorded`, fill the first row of `rounds.md`, run `video.py list --write`, send the MP4 and the VTT with a note | `video.py steps` shows the step as done, and the author has the files |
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
scene with the id `s2`. The commands count the steps from 0 in the order
of the file: step 0 is the `goto` that opens the stage and step 1 the
silent title card, so the first narration line is step 2. The fields `settle`, `pause` and `min` set the
timing of a step (guide, section 7). The style check reads the `say` lines
and the text of the stage; it runs from the root of the repository:

```
python3 studio/shared/style/check_style.py studio/videos/pieces/land-tenure
python3 studio/shared/facts/check_facts.py studio/videos/pieces/land-tenure/facts.csv
```

`video.py timing land-tenure` reads the lines with the voice, which takes
about 20 seconds for a short. It prints the second at which each step
starts, the time that the step stays on screen, the expected length of the
video and the subtitle report. A narration outside the range of its kind is
changed at this point, before the stage is built. The recorder divides each
sentence into subtitle cues of two lines; a sentence under 60 characters
stays in one cue, and a longer sentence is divided at a comma where it has
one (guide, section 6). `video.py timing land-tenure --cues` also prints
the text of each cue. The writer reads the cues at this point, because a
cue that divides a name or an adjective from its noun is corrected by a
small change of the sentence, and the recording is not needed to see it.

**Stage.** The template has the title card, one scene and the end screen.
A new scene is a `<section>` with the next id and an entry in `HOOKS` for
its animated beats. The functions for motion are in `kit/stage.js`, and
the table in section 5 of the guide lists them with their use. Copying a
scene of a recorded piece with a similar picture is the fastest start;
`pieces/README.md` lists the pieces. The shorts in that list are parts of
a series. `primer/practice-short/` is a stand-alone short with six scenes
that passes the checks, and no author has reviewed it.

**Stage review.** `video.py review <name> --full` writes the sheets
`out/<name>/review-stage-N.png` with all beats, saves each beat at
1280x720 in `out/<name>/stage/`, and prints the elements that overlap or
cross the edge of the frame. Each beat stays on screen for the time of its
narration line, so the review takes about as long as the video, and the
frame of a beat is the picture at the end of its line. An animation that
is unfinished in the frame gets a shorter run, or the step gets a `min`.
While the stage is built, `--wait 3` gives a fast pass on the layout;
`video.py steps` keeps step 5 open until a review without `--wait` has
run. A tile of a sheet is half the size of the frame, so small text such
as a line of code is read in the frames of `out/<name>/stage/`. The last
line of the output gives the number of layout notes, which is 0 when the
command found no overlap and no element over the edge. Changes to the
stage are cheap at this point, because no recording exists yet.

**Recording and video review.** `video.py record <name>` writes
`out/<name>.mp4` and `out/<name>.vtt`, and prints the seconds of each
narration line. The sheets of `video.py review <name> --recording` have
one frame per subtitle cue, with the title card and the end screen. The
label under a frame gives the second of the video, the step, and whether
the frame is at the end of the narration line. A step with a `min` longer
than its line has one more frame at the end of the step.
`video.py review <name> --at 12.5 13.0` saves single frames, for a value
or a card in the middle of a movement, and for a number that counts up
beside a bar.

**Handover.** The first row of `rounds.md` gets the length, the music
level and the subtitle line of the recorder in its second column, and the
open points of the checklist in its third. The note to the author gives the
same values and the open points of the checklist in section 8 of the guide.
It also says whether the outline was confirmed, and whether a person has
listened to the narration and watched the video at full speed. An agent
without a person at hand gives the note as its closing report; the row of
`rounds.md` keeps the open points for the person who takes over. A
stand-alone short has no series plan, so `video.py series` is not part of
its checks.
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
- `video.py review <name> --full` without `--wait` takes about as long as
  the video and runs as a background task too. `video.py timing <name>`
  takes about 20 seconds for a short.
- The review sheets are PNG files. The agent opens each sheet as an image
  and reads it against the checklist; the layout notes of `--full` do not
  replace this reading.
- An agent cannot hear the narration and does not see the video at its
  pace. The handover note lists these two checks as open, so that a person
  listens for the pronunciation of names and numbers and watches the video
  once with the subtitles on.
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
| `video.py steps` shows the stage review as open after `video.py review <name> --wait 3` | A fast pass does not keep a beat for the time of its line | Run `video.py review <name> --full` without `--wait` |
| `video.py check` counts one piece more than section 1 gives | The practice copy of `PRIMER.md` exists in `practice/` | `python3 video.py primer --remove` removes the copy and its outputs |
| `video.py timing` gives an expected length outside the range of the kind | The narration has too many or too few words for the kind, or a `min` keeps steps longer than their lines | Change the narration, or the `min` that the notes of the command list |
| A frame of the stage review shows an unfinished animation | The animation runs longer than the narration line of its beat | Shorten the animation, or give the step a `min` (guide, section 7) |
| `video.py steps` shows the handover as open with the status `recorded` | The row of the first recording in `rounds.md` is empty, or the list of pieces was not written again | Fill the row, and run `video.py list --write` |
| `git status` shows `pieces/README.md` as changed after `video.py list --write` | The list of pieces is a tracked file written from the records | Commit it with the piece |
