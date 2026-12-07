# A practice on a finished short

This document is a practice for a writer who has completed the setup of
`QUICKSTART.md`, section 1. It takes a finished short through the stage
review, the recording, the video review and the handover, and gives the
output of each command. A writer compares a first run with these values,
so a difference points to the setup before a piece of their own depends
on it. Section 7 then lists six small changes to the piece, each with the
check that reports it.

The practice short is `primer/practice-short/`. It is a stand-alone short
of about 80 seconds on the time of a step, and its fact sheet, outline,
narration and stage are complete. The practice therefore starts at step 5
of the process. Steps 1 to 4 are read in the files of the piece, and
`QUICKSTART.md`, sections 3 and 4, describes how they are written for a
new piece.

The commands run from `studio/videos/` unless a line says otherwise. The
output below is from a run on 2026-12-07 with the standard voice, speed
and music. The run times are from one computer, and they are given so
that a writer knows which commands to wait for.

| Command | Run time | Result |
|---|---|---|
| `video.py check practice-short` | about 6 s | 1 piece ready |
| `video.py timing practice-short --cues` | about 18 s | expected length 1:20 (79.6 s), 21 cues |
| `video.py review practice-short --full --wait 3` | about 45 s | sheets of a fast pass; step 5 stays open |
| `video.py review practice-short --full` | about 85 s | 2 sheets, 12 frames, 0 layout notes |
| `video.py record practice-short` | about 95 s | `out/practice-short.mp4`, 79.7 s |
| `video.py review practice-short --recording` | about 7 s | 3 sheets with 24 frames |
| `video.py levels practice-short` | about 1 s | music 24.9 dB under the voice |

## 1. The copy of the practice short

`video.py primer` copies the practice short to `practice/practice-short/`.
The folder `practice/` is not in git, and the tool reads it as a pieces
folder while it exists. The commands of the tool therefore accept the
name `practice-short`, and the practice changes no tracked file.

```
python3 video.py primer
.venv/bin/python video.py steps practice-short
```

The first command prints the copied files, and the second prints the
state of the piece:

```
practice-short: Short, stand-alone, status "draft" (practice/practice-short)
  done  1. Source and fact sheet: facts.csv has 18 row(s), 0 without "Checked by"
  done  2. Outline:               outline.md; author: confirmed for the practice piece
  done  3. Narration:             201 words in 10 lines
  done  4. Stage:                 stage.html
  next  5. Stage review:          no review sheets of the stage
  open  6. Recording:             no recording
  open  7. Video review:          no review sheets of the last recording
  open  8. Handover:              the status in piece.json is "draft"
  open     Rounds and acceptance: the author has not accepted the piece
```

Below this list the command prints the commands of the next step. It is
run again after each section of this document.

While the copy exists, `video.py check` without a name counts one piece
more than `QUICKSTART.md` gives, and `python3 video.py primer --remove`
removes the copy with its outputs (section 8).

## 2. The files of the piece

The six files of `practice/practice-short/` are the result of steps 1 to
4, and reading them in this order shows how one step leads to the next.

| File | Step | Content |
|---|---|---|
| `piece.json` | 1 | The kind (`short`), the status (`draft`) and the source |
| `facts.csv` | 1 | 18 rows, one for each number and term of the narration and the stage, with the place in the source |
| `outline.md` | 2 | The audience, the idea, the worked example and the six scenes; its last line records the confirmation of the author |
| `script.json` | 3 | Step 0 opens the stage, steps 1 and 12 are the title card and the end screen, and steps 2 to 11 have the ten narration lines |
| `stage.html` | 4 | The six scenes; each `go(scene, beat)` of the script shows one beat |
| `rounds.md` | 8 | The table of recordings, with an empty row for the first one |

The step numbers of every command count from 0. The `goto` is step 0, the
title card is step 1, and the first narration line is step 2.

Two fields of `script.json` are the subject of the video and of two
exercises. Three narration lines have a `speak` field, which gives the
voice the spoken form of a number ("zero point eight seconds") while the
subtitle shows `0.8 seconds`. Step 9 has `"min": 7.5`, because the
terminal of scene 5 prints its table for about 7 seconds and the
narration line of the step lasts 5.1 seconds.

## 3. The checks and the timing

The style check and the facts check run from the root of the repository,
and the other two commands from `studio/videos/`:

```
python3 studio/shared/style/check_style.py studio/videos/practice/practice-short
python3 studio/shared/facts/check_facts.py studio/videos/practice/practice-short/facts.csv
.venv/bin/python video.py check practice-short
.venv/bin/python video.py timing practice-short --cues
```

The style check and the facts check report 0 errors and 0 warnings.
`video.py check` ends with these lines:

```
Pieces
  ok    practice-short: stage.html
1 piece(s): 1 ready, 0 that need data from outside git, 0 with problems
```

`video.py timing` reads each line with the voice and prints the time of
each step:

```
practice-short: voice af_heart at speed 1.1, 201 words in 10 lines
  step   start   voice   pause   stays   line
     1     0.8     0.0    0.20     3.0   (no narration)
     2     4.6     6.1    0.35     6.5   A video of the tool is recorded from a step script. Eac...
     3    11.5     6.0    0.35     6.3   The action shows the next beat of a scene. The voice re...
     4    18.6     6.8    0.35     7.2   The time of a step has three parts. The first is the se...
     5    26.2     4.8    0.35     5.2   The second part is the voice, which reads the line of t...
     6    31.7     5.4    0.35     5.8   The third part is the pause after the line. It gives th...
     7    38.3     7.5    0.35     7.9   An animation sometimes needs more time than its narrati...
     8    46.6     6.7    0.35     7.1   The field min gives the step a least time after the set...
     9    54.4     5.1    0.35     7.5   The timing command reads each line with the voice and p...
    10    62.3     5.6    0.35     5.9   Its last line gives the expected length of the video, w...
    11    68.7     5.3    0.70     6.0   A narration outside the range is changed at this point,...
    12    75.6     0.0    1.00     4.0   (no narration)
Expected length: 1:20 (79.6 s); the guide gives 1:00 to 1:30 for this kind
Subtitles:
  21 cues, at most 17.9 characters per second; within the limits
```

The column "stays" is the time after the settle in which the step stays
on screen, so an animation of the step has to end within it. For step 9
the value is the `min` of 7.5 seconds, and a note under the table says
that the step stays 2.0 seconds after the pause of its line.

With `--cues` the command also prints the 21 subtitle cues with their
start, and a slash marks the line break of a cue. The division avoids a
line that ends on an article, a preposition or a similar word, but it
cannot know which words belong together. This cue of step 10 is an
example:

```
    62.3   Its last line gives the expected / length of the video,
```

The line break divides the adjective "expected" from its noun. No check
reports such a cue, so the writer reads the list and changes the
sentence. Exercise 1 in section 7 makes that change.

## 4. The stage review

The stage review writes a picture of each beat before anything is
recorded. A fast pass keeps each beat for a fixed time and is used while
a stage is built:

```
.venv/bin/python video.py review practice-short --full --wait 3
.venv/bin/python video.py steps practice-short
```

After it `video.py steps` still gives step 5 as the next step:

```
  next  5. Stage review:          the review sheets are from a fast pass (--wait), which does not keep a step for the time of its line
```

The review of step 5 keeps each beat for the time of its narration line,
which the fast pass does not do. Its frame of a beat is therefore the
picture at the end of the line, and an animation that is not finished in
the frame would be cut by the next step in the recording.

```
.venv/bin/python video.py review practice-short --full
```

The command prints one entry for each of the 12 steps and ends with
these lines:

```
layout: 0 note(s) on overlaps and edges in 12 step(s); the sheets and the frames are read for the rest
out/practice-short/review-stage-0.png
out/practice-short/review-stage-1.png
```

The two sheets show the frames at half size with the step, the action
and the time under each one. The frames at full size are in
`out/practice-short/stage/`, and small text is read there. Three frames
are worth a comparison with the script:

- Step 3 (`go(2,2)`) shows the subtitle cue "A video of the tool / is
  recorded from a step script." on the stage. The text equals the first
  cue of the list in section 3.
- Step 6 (`go(3,3)`) shows the three parts 0.8 s, 6.1 s and 0.35 s and
  their sum of 7.3 s. The voice and the pause are the values of step 2
  in the timing table, and the settle is the `settle` of that step in
  `script.json`.
- Step 9 (`go(5,1)`) is taken after 8.3 seconds, and the terminal has
  printed all 12 rows of the table. Exercise 2 shows the same frame
  without the `min`.

`video.py steps` now marks step 5 as done and gives the recording as the
next step.

## 5. The recording

The recording takes about 15 seconds longer than the video, so an agent
runs it as a background task.

```
.venv/bin/python video.py record practice-short
```

Its last lines give the file, the seconds of each narration line and the
subtitle report:

```
out/practice-short.mp4 (79.7 s)
...
21 cues, at most 17.9 characters per second; within the limits
```

The length is within 0.1 seconds of the expected length of section 3.

## 6. The video review and the handover

```
.venv/bin/python video.py review practice-short --recording
.venv/bin/python video.py levels practice-short
```

The review of the recording writes three sheets,
`out/practice-short/review-video-0.png` to `-2.png`, with 24 frames. The title card and the end screen have one
frame each, and each of the 21 subtitle cues has one, taken near the end
of the cue. The label under a frame gives the second, the step, and
whether the cue is within the line or at its end. Frame 19 has the
label "61.9 s  step 9, end of the step (min)". It is the additional
frame of a step that its `min` keeps after the line, and it shows the
finished table in the terminal. Frame 18, at the end of the line of step
9, shows the table while it is still printed.

`video.py levels` reports the voice at -16.5 dB while speaking and the
music at -41.4 dB under speech, which is 24.9 dB under the voice. The
pieces recorded with the standard settings measure between 24 and 25 dB
(guide, section 8).

The handover closes the first pass. The status in
`practice/practice-short/piece.json` changes from `draft` to `recorded`,
the row "First recording" of `rounds.md` gets the result (79.7 s, music
24.9 dB under the voice, 21 cues within the limits) and the open points,
and the list of the folder is written again:

```
.venv/bin/python video.py list --write
.venv/bin/python video.py steps practice-short
```

`video.py steps` then marks the eight steps as done:

```
  done  6. Recording:             out/practice-short.mp4, 1:20, 2026-12-07; subtitles: 21 cues, at most 17.9 characters per second; within the limits
  done  7. Video review:          3 review sheet(s) of the recording; music 24.9 dB under the voice
  done  8. Handover:              status "recorded"
  next     Rounds and acceptance: the author has not accepted the piece
```

Two checks of the review checklist need a person: listening to the
narration and watching the video at full speed. An agent that makes the
practice writes them as open points into the row of `rounds.md`. No
person has reviewed the practice short itself, so it is an example of
the process and of the files of a piece. The accepted reference for the
look of a video is `pieces/pcn-explainer/`.

## 7. Six changes with a known effect

Each exercise changes one text of the copy, runs one or two commands and
compares the output. `python3 video.py primer --reset` restores the copy
between exercises; it also removes the recording and the sheets, which
the exercises do not need. The first two exercises change the timing,
and the other four each cause a finding of one check.

| # | Change | Commands | Result |
|---|---|---|---|
| 1 | `script.json`, step 10: "the expected length of the video, which" becomes "the expected length, which" | `video.py timing practice-short --cues` | 198 words; expected length 1:19 (79.0 s); the cue of section 3 becomes "Its last line gives / the expected length," |
| 2 | `script.json`, step 9: `"min": 7.5,` is removed | `video.py timing practice-short`, then `video.py review practice-short --full` | Step 9 stays 5.5 s and the expected length is 1:18 (77.6 s); the frame of step 9 is taken after 6.3 s and the terminal has printed 10 of the 12 rows |
| 3 | `stage.html`: `<h1>The time of a step</h1>` becomes `<h1>Title of the short</h1>` | `video.py check practice-short` | `FAIL  practice-short: stage.html`, with `template text "Title of the short"`; `video.py steps` gives step 4 as the next step |
| 4 | `script.json`, step 6: "The third part is the pause" becomes "The third part is simply the pause" | `check_style.py studio/videos/practice/practice-short`, from the root | `error: intensifier: "simply"`, and the command ends with status 1 |
| 5 | `script.json`, step 4, field `say`: "here 0.8 seconds" becomes "here 0.9 seconds" | `check_facts.py studio/videos/practice/practice-short/facts.csv`, from the root | `warning: 0.9 is in no row of facts.csv` |
| 6 | `stage.html`, rule `.vo2`: `top: 346px` becomes `top: 250px` | `video.py review practice-short --full --wait 3` | Under step 3: `#st2 and #vo2 overlap by 360x59 pixels`; the last lines start with `layout: 1 note(s)` |

After exercise 1, `video.py steps` gives step 5 as the next step with the
detail "the script or the stage changed after the review sheets were
made", and it marks an existing recording as older than the script. A
change of the narration therefore opens the stage review and the
recording again. In the practice short the change has a second
consequence: the terminal of scene 5 shows the output of the timing
command, so its 201 words and 79.6 seconds would no longer be the values
of the script. In a real piece the fact sheet and the stage text are
corrected with the narration.

Exercise 2 is a fault that the stage review finds and the other checks
do not report. The timing output has no error without the `min`, and the
layout has no note, but the frame of step 9 shows a table that the next
step would cut after its tenth row.

## 8. After the practice

```
python3 video.py primer --remove
```

The command removes `practice/practice-short/`, the list of the practice
folder, and the recording and sheets in `out/`. `video.py check` then
counts the pieces of `pieces/` again.

A piece of the writer's own starts with `video.py new <name> --kind
<kind>` (`QUICKSTART.md`, section 3). The files of
`primer/practice-short/` stay available as an example of a stand-alone
short with six scenes.
