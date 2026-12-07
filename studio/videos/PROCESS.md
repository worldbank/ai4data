# Production process and review rounds

This file describes how the videos in this folder were produced. It covers
the first pass from a source to a recorded video, and the review rounds that
followed each recording. It is read together with two other files:
`README.md` is the production guide, with the rules for scenes, visuals,
narration and audio, and `pieces/README.md` lists the videos with their
status, their sources and the data that they need from outside git.

A person or an AI agent who is asked for a new video reads the production
guide first, because the first recording follows its rules. This file then
explains the work after that recording. None of the videos that were
accepted, published or prepared for publication kept its first recording:
the GISTEmbed explainer was rebuilt once, and one published short changed in
four rounds.

## Roles

| Role | Work |
|---|---|
| Author | Requests the video, chooses the source and the audience, watches each recording, and accepts the video |
| Agent | An AI coding agent with access to this folder and a terminal. It reads the sources, writes the step script and the stage, records the video, runs the checks, and writes the note of each round |
| Reviewer | A person who watches a recording and gives feedback |

In the rounds recorded so far, all feedback reached the agent through the
author. When a second person reviews a video, the agent also writes their
feedback into `rounds.md` of the piece.

## First pass

The first pass follows the eight steps of section 3 of the production guide.
For each of them, the table below adds the file that the step leaves behind
and the check that closes it. `video.py steps <name>` reads these files and
prints the steps that are done with the commands of the next one, and
`QUICKSTART.md` goes through the first pass for a first video, and
`PRIMER.md` is a practice of steps 5 to 8 on a finished short.

| Step | Output | Check |
|---|---|---|
| 1. Study the source | `source` in `piece.json`, and the fact sheet `pieces/<name>/facts.csv`: one row per fact with its place in the source | Values come from recorded outputs of the source. A claim about a library is compared with its code |
| 2. Outline | `pieces/<name>/outline.md`: the audience, the idea, the worked example, and the scenes in the sequence of section 4 | The author reads the outline, and its last line has the answer (see below) |
| 3. Narration | `pieces/<name>/script.json` | The narration is read as a whole. `check_style.py` runs on the step script and on the stage. `video.py timing <name>` gives an expected length within the range of the form. `video.py series` runs for a short in a series |
| 4. Stage | `pieces/<name>/stage.html` | `video.py check <name>` reports the piece as ready, with no template text left |
| 5. Stage review | `out/<name>/review-stage-N.png`, and the beats at full size in `out/<name>/stage/` | The agent reads each sheet and each layout note of `video.py review <name> --full`, run without `--wait`, so that each frame is the picture at the end of its narration line. Each animation has finished in its frame. The command prints no page errors |
| 6. Recording | `out/<name>.mp4`, `out/<name>.vtt` | The subtitle line of `video.py record` reports no cue over a limit |
| 7. Video review | `out/<name>/review-video-N.png`, with the second and the step under each frame | Each animation has finished in the frame at the end of its line. The title card and the end screen are read. A motion to a computed position, and a number that counts beside a bar, are looked at with `video.py review <name> --at <seconds>`. The length is within the range of the form. `video.py levels` reports the music level |
| 8. Handover | MP4, VTT, and a note. The status `recorded` in `piece.json`, the first row of `rounds.md` (length, music level and subtitle line; open points of the checklist), and the list of pieces written again | The checklist of section 8. The note says whether a person has listened to the narration and watched the video at full speed |

For the videos listed below, the agent ran the first pass without a stop and
the author saw the recording first. Three videos were then rebuilt: a method
explainer for its worked example, the data-modelling how-to for the place of
the reason and the steps, and the GISTEmbed explainer for the level of its
audience. These three choices are already visible in an outline, before a
stage is built, so a new video has one stop in the first pass. After step 2
the agent sends the outline with the worked example and the audience, and it
continues when the author has answered. The outline is the file
`outline.md` in the piece folder. Its last line is "Author: not confirmed"
until the author answers, and the agent then changes it to "Author:
confirmed, DATE".

An agent that runs without a person at hand cannot wait for this answer.
It then writes "Author: not available, DATE" as the last line, continues
with step 3, and says in the note of the handover that the outline was not
confirmed. The author reads the outline with the first recording in this
case, and the acceptance before publication is still required.

For the videos made so far, the facts of step 1 were not kept as a file.
Their sources are recorded in the commit messages and in the `data/`
folders of the pieces, and the `source` field of each `piece.json` collects
them. This is enough to find a source but not to check a figure quickly, so
a new video keeps its fact sheet in its piece folder as `facts.csv`. It has the columns of recipe 2.2 of the
explainer videos cookbook (fact, value, source, place, and checked by), and
a reviewer can compare its rows with the source without reading the stage.
`../shared/facts/check_facts.py` checks the columns of the sheet. It also
lists each number of the narration and of the stage text that is in no row
of the sheet.

The column "Checked by" has the role of the one who compared the row with
the source. A writer who works alone enters their own role, for example
"Agent that wrote the piece". This entry records the first comparison. The
comparison by a person who did not write the piece is still required
before publication (`../GUIDELINES.md`, rule 4).

## A review round

A round starts when the author has watched a recording and ends when the
next recording is sent. It has seven steps.

1. **Record the feedback.** The agent writes each point of the feedback as a
   row of `rounds.md` in the piece folder, in the author's meaning and
   without softening it. When a point can be read in two
   ways, the agent asks before it changes anything.
2. **Classify each point** with the table below. The class decides the files
   that change and the step of the first pass from which the work is done
   again.
3. **Make the change** in the place of its class. A point about one scene can
   show a fault of the kit or of the guide, and the fix then belongs there.
4. **Run the checks again** from the step of the class to step 7.
5. **Decide whether the point becomes a rule** (next section).
6. **Commit the round** as one commit. Its message describes the change and
   gives the word count and the length of the new recording.
7. **Send the recording** with the VTT and a note. The note lists the change
   made for each point, the length, the checks that ran with their results,
   and anything that was not verified.

| Class of feedback | Example from the record | Change is made in | Work starts again at |
|---|---|---|---|
| Content: a fact, the worked example, a missing step or reason | "Asked for a real example of an answer with and without the method" | Sources, outline, step script, stage | Step 1 or 2. The video is often rebuilt |
| Audience and density | "Too technical and dense" | Outline, or the form of the video | Step 2 |
| Wording of the narration | Matched pairs and an aphorism heading in a first narration | `say` and `speak` lines | Step 3 |
| Layout and legibility | A stretched shape when passages moved | Stage, or `kit/` when other stages share the fault | Step 4 |
| Motion | "Asked for a smoother fill of the frame" | Hooks of the stage, or `stage.js` | Step 4, and the motion is watched in the recording |
| Audio: voice, music, levels | "Music too loud in pauses" | `settings.json` and the flags of `video.py record` | Step 6, with `video.py levels` |
| Format: resolution, subtitles, files | "At least 1080p" | `tool/record.py`, `tool/captions.py` | Step 6, for each affected video |

A round is limited to the points of the feedback and their consequences.
When the agent changes anything else, the note says so, because the author
compares the new recording with the feedback.

Some checks run again in each round, whatever the class of the feedback:

- `../shared/style/check_style.py`, on the step scripts and stages that
  changed;
- `video.py review <name>` for the scenes that changed, and the same
  command with `--recording` for the whole recording;
- `video.py timing <name>` after a change of the narration, for the
  length against the range of the form, and `video.py series` for a
  short in a series;
- the subtitles, because a changed line moves the cues after it;
- each changed figure against its source.

In addition, a motion that computes a position is checked in the recording
as well as on the stage. The recorder zooms the page by 1.5, and one motion
of a short was correct on the stage and wrong in the video because it measured
its target with `getClientRects()`, which the recorder does not correct for
the zoom.

## From a finding to a rule

After each round the agent asks whether the same finding could occur in the
next video. If it could, the finding becomes a rule in the production guide,
a helper in the kit, or a check in a script. Where a check is possible it is
preferred, because it does not depend on the rule being read. The decision
goes into the history table of the production guide (section 11), with the
finding in the words of the review. These are examples from the record:

| Finding | Resulting helper, check or rule |
|---|---|
| Connectors pointed a few pixels off when drawn during a slide-in | `rectOf()` in the kit, which measures the resting position |
| One subtitle cue per narration line exceeded the subtitle limits | `tool/captions.py`, which divides the lines into cues of two lines of 37 characters |
| A first narration had matched pairs and an aphorism heading | The style check on the `say` lines before recording (step 3 and the checklist), now `check_style.py` |
| The music level was set by ear and changed in five rounds | `video.py levels` and a target in decibels under the voice |
| Long explainers were too dense for the audience | The short form, its template, and `video.py series` |
| The reviewer could not tell what the source documents looked like | Real pages rendered by `render_pages.py`, and the rule of one focal object per beat |
| An agent that worked from the guide alone listed the points where the guide gave no answer | New rules in sections 4 to 6, added after each such test |

The last row describes a test of the guide itself. Three explainers were
made by an agent that worked from the production guide, and the first of
them had no other instruction. Each agent reported the points where the
guide gave no answer, and the guide was revised before the next test. After
a large change to the guide, this test is repeated with another agent.

## Versions and file names

- Before a video is accepted, each round changes the same files, and the git
  history is the record of the rounds.
- After a video is accepted or published, a new version gets a new piece
  folder with a suffix (`pcn-explainer-v2`). The folder of the earlier
  version stays, because the published video was recorded from it.
- When two recordings are to be compared, the earlier one is copied in `out/`
  under a version name before the new recording replaces it
  (`<name>-v1.mp4`).
- A change of `settings.json` applies to later recordings only, and
  `video.py record` writes the settings of each recording to
  `out/<name>/settings.json`. The `recorded` field of `piece.json` gives the
  date of the last recording, and the history table gives the settings in
  force on that date.

## Acceptance and publication

A video is accepted when the author says so. The agent then adds the
acceptance as a row to `rounds.md` and changes the status in `piece.json`. Publication follows section 10 of the production guide: the
upload file, the thumbnail, the check by `video.py publish`, the upload, and the
catalogue entry of the site.

After acceptance, a video is recorded again only for a change of its source
or for a fault in the video. If the rules change later (for example the
music level), the change is applied when the video is next recorded.

## When rounds lead to another form

Two series of rounds ended with a different kind or form of video.

- The first PCN video was a walkthrough of the notebook page. It showed the
  page but did not explain the method, and the concept explainer replaced it.
- The long explainer on retrieval-augmented generation over published
  reports was found too technical and dense. It was replaced by a series of
  shorts of 60 to 90 seconds with one idea each.

In both cases the feedback was about the whole video and no change to a scene
answered it. When feedback of the classes "content" or "audience and
density" applies to most scenes, the agent proposes another form or a new
outline before it changes the scenes.

## Rounds of the videos made so far

The rounds of a video are kept in `rounds.md` in its piece folder, and a
series has one file for its shorts. Each file has a table with the feedback
of a round and the change that answered it. `video.py new` starts the file
with the row of the first recording. The agent adds the rows of a round in
its first step and completes them when the change is made. A finding that
changes the tool or a rule also gets a row in the history table of the
production guide.

The files of the videos made before December 2026 were written from that
history table and from the commit messages. Where the feedback was not
recorded, the file says so and gives the change from the commit.

### Music level

The music level changed in five rounds across these videos. It is now
measured with `video.py levels` against a target in decibels.

| Date | Feedback | Setting |
|---|---|---|
| 2026-10-24 | Inaudible | Gain 0.3 with a 112 BPM track |
| 2026-10-26 | Too quiet under the narration | Gain 0.45 |
| 2026-11-21 | Too loud (12.6 dB under the voice) | Gain 0.40 with stronger ducking; target of 18 to 20 dB under the voice |
| 2026-11-23 | Too loud in pauses | Gain 0.18 with ducking ratio 1.5 (20 dB under the voice in speech) |
| 2026-11-23 | Still too loud | Gain 0.10 (about 25 dB under the voice in speech, about 21 dB in pauses) |

## Test from a clean clone

On 25 November 2026 the setup of the production guide and the steps for
recording a piece again were followed in a new clone of the repository, on a
Linux server without a graphics card in use. The commands had other names
at that date: the setup check was the script `check_setup.py` and is now
`video.py check`, and the review of a recording is now
`video.py review <name> --recording`.

| Step | Result |
|---|---|
| Setup of section 2 of the production guide (Python 3.10) | 18 seconds with the packages and Chromium already downloaded on the machine; the two Kokoro files are 354 MB together |
| Setup check after the setup | 14 of 18 step scripts ready; the 4 stages with report pages failed on `local/rag-public/pages/pages.js` |
| Build of the report pages | About 3.5 minutes: 164 seconds for the packages (the environment takes 5.9 GB), 30 seconds for the text and the embeddings on the processor, 9 seconds for the pages. The 13 PDFs matched their checksums. `local/rag-public` takes 139 MB |
| Setup check after the build | 18 of 18 step scripts ready |
| Recording of a stand-alone short | 90.87 seconds in 125 seconds of work. The subtitle text is identical to that of the earlier recording, and the cue times differ by at most 5 ms. Music 24.8 dB under the voice in speech |
| Recording of `steps-of-rag` | 104.9 seconds, against 105.0 for the earlier recording, with identical subtitle text. A frame of the report collage was compared with the same frame of the earlier recording and showed the same pages |

Two points of the test concern the machine. The package installation for
the report pages failed at first because the system disk was full, and it
succeeded with the temporary folder and the cache of `pip` on another disk
(`TMPDIR`, `PIP_CACHE_DIR`). The machine had no `ffprobe` at the time, so
the review of the recording was not run there, and the frame comparison
above was made with `ffmpeg`. `ffprobe` was installed later from conda-forge
in a user environment, without root.

The test covered two of the eighteen videos of that date. The other sixteen
passed the setup check, which shows that their stages load and that their
steps run. It does not show that their recordings match the earlier ones.

## Differences from the cookbook

The explainer videos cookbook (`cookbook/explainer-videos`) describes the
process for a team that starts from nothing, with four review points and a
second person who checks the figures. The practice recorded here differs in
three ways, and each is a rule for new videos:

- The fact sheet was not kept as a file, so a new video keeps it (see "First
  pass").
- The author saw the recording before the outline, so a new video stops
  after the outline.
- The author was the only reviewer. Before a new video is published, a
  person who did not work on the narration compares the figures on screen
  and in the voice with the fact sheet (recipe 6.1 of the cookbook).
