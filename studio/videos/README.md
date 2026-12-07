# Guide to producing explainer videos

This guide records how the Proof-Carrying Numbers explainer (4 min 40 s,
accepted on 2026-10-24) was produced,
and the rules that a new video must follow to look and sound the same. It is
written for a person or an AI agent who is given a new topic. The PCN
explainer is the reference: open `pieces/pcn-explainer/stage.html` and
`pieces/pcn-explainer/script.json`, record the video with the command in
section 2, and match them.

The rules that apply to every kind of material, such as the fact sheet and
the writing rules, are in `../GUIDELINES.md`. That document also lists the
rules of this guide that are defaults (the voice, the music level, the
lengths, the scene sequence and the brand) with the file in which a team
changes each one. `../CONTRIBUTING.md` describes how a change to this tool or
to its rules is proposed.

The repository has the tool and one folder per video, with the stage and
the step script of the video. The Python
environment, the voice models and the recordings stay out of git
(`.gitignore` in this folder); section 2 describes how to set them up.

`QUICKSTART.md` goes through a first video from the setup to the handover,
for a person and for an agent. `video.py steps <name>` prints the steps of
the process for a piece: those that are done, and the commands of the next
one. `PRIMER.md` is a practice on a finished short. `video.py primer`
copies the short into `practice/`, and the document gives the result of
each command for it, so a new writer can compare a first run with known
values before starting a piece.

## 1. Kinds of video

| Kind | Use for | Built from | Example |
|---|---|---|---|
| Concept explainer | A method or idea: its definition, its mechanism and its use | A stage page of animated scenes (`pieces/<name>/stage.html`) | `pcn-explainer` |
| Site walkthrough | How to use a feature of the AI for Data site | The live site, driven by Playwright with an overlay pointer and captions | `document-collection` |
| How-to on a guide | A procedure from a guide or manual: a short reason, then each step as it is carried out in a tool | A stage page that shows the tool (for example a spreadsheet) changing step by step, with the command for each action | `data-modelling` |
| Short explainer | One idea on one example, in 60 to 90 seconds, alone or as a part of a series | A stage page of a few scenes, with a silent title card and end screen (section 4, "Short explainers in a series") | `how-search-ranks-passages` |

The program team's direction for methods and notebooks is a concept explainer with
its own visuals. A walkthrough of a notebook page was tried for PCN and
rejected: it showed the page but did not explain the method. This guide is
mainly about concept explainers; section 9 covers walkthroughs.

Concept explainers are generic. They do not name a training session, a
notebook, or a workshop, in the narration or on screen. The site page that
embeds the video carries those links.

## 2. Files and tools

```
studio/videos/
  README.md               this guide
  QUICKSTART.md           a first video, from the setup to the handover
  PRIMER.md               a practice on a finished short, with the result of each command
  PROCESS.md              the first pass, the review rounds, acceptance and publication
  video.py                the command of the tool (see "Commands" below)
  settings.json           voice, speed and music settings of the standard recording
  requirements.txt        Python packages of the recording environment
  requirements-publish.txt  packages for the upload to YouTube
  tool/                   the modules that the commands run
    record.py             plays a step script, records the browser, adds voice and music
    review.py             contact sheets of the stage (before recording) and of the video (after)
    check.py              checks the environment and plays each piece without narration
    steps.py              the steps of the process for a piece, with the commands of the next one
    levels.py             music level against the voice, under speech and in pauses
    captions.py           divides the narration into subtitle cues for the .vtt file
    music.py              synthesises the background track (no licence needed)
    overlay.js            pointer, ring, caption and title cards for site walkthroughs
    serve.py              the local web server that the stages are loaded from
    settings.py           reads the settings of a recording and the folders of the tool
    primer.py             copies the practice short into practice/
    pieces.py, listing.py, newpiece.py, series.py, thumbnail.py, publish.py, authorize.py
  kit/stage.css           shared components for every stage; imports the colours from studio/shared/brand/tokens.css
  kit/stage.js            go(), later(), wire(), flow(), carry(), fly(), typeText(), stream(), mapAt(), moveCard()
  kit/collection.*        ragMap() for the map of the steps of RAG, report covers and pages, vectors, countUp()
  templates/              one folder per kind of video: explainer, short, howto, walkthrough
    outline.md            the outline that video.py new copies into a piece folder
    placeholders.txt      the texts of the templates that a finished piece does not contain
  primer/practice-short/  the practice short of PRIMER.md, complete up to the stage
  practice/               the copy that video.py primer makes (not in git); a pieces folder while it exists
  pieces/                 the videos, one folder each
    README.md             the list of the pieces, written by video.py list --write
    pcn-explainer/        the reference piece
      piece.json          the record: kind, status, source, data from outside git, last recording
      script.json         the step script: steps and narration
      stage.html          the stage
      rounds.md           the review rounds of the video
    <name>/outline.md     the outline, with the answer of the author in its last line
    <name>/facts.csv      the fact sheet, when the video shows figures
    <name>/youtube.json   the upload file of a published video
    <name>/thumbnail.html the thumbnail page of a published video
    <name>/data/          files that the values of the video were taken from
    ai-applications/      a series: series.json (the plan), one folder per short, rag-public/ (its document collection)
  voices/                 Piper voices (*.onnx) and Kokoro model files (voices/kokoro/)
  .ffmpeg/bin/            optional: ffmpeg and ffprobe for this folder (not in git)
  out/<name>.mp4, .vtt    results; out/<name>/ has the narration clips, the review sheets and settings.json
```

A piece is one video. Its id is the name of its folder, and two pieces
cannot have the same id. The four example pieces that were made to test
this guide are `preparing-knowledge`, `model-to-application`,
`retrieval-augmented-generation` and `rag-public-reports`;
`document-collection` is a site walkthrough.

### Setup

The commands run from `studio/videos/`, and no step needs root. The setup
needs Python 3.10, a network connection for the downloads, and about 1.8 GB
of disk. In a clean clone on a Linux computer the environment took 440 MB,
the voice model 340 MB, the browser 660 MB (in `~/.cache/ms-playwright`)
and `ffmpeg` from the Python package 380 MB.

```
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install static-ffmpeg     # for a computer without ffmpeg; see "ffmpeg and ffprobe"
.venv/bin/python -m playwright install chromium
mkdir -p voices/kokoro
curl -L -o voices/kokoro/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o voices/kokoro/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
.venv/bin/python video.py check
```

`video.py check` reports missing packages, tools and model files. It then
plays the steps of each piece in the browser without narration and lists
the files that a stage could not load. This takes about two minutes for
the pieces of the repository, so an agent runs it as a background task. In
a clean clone four pieces have the mark `data`, because their stages show
report pages from outside git (see "Data from outside git"). The setup is
complete when the environment line says `ok` and the last line reports no
piece with problems. `video.py check <name>` plays one piece, and it also
lists the texts of the template that the piece still has.

**ffmpeg and ffprobe.** The recorder, the review of a recording and the
level measurement need both programs. `video.py` takes them from the
folder `.ffmpeg/bin` next to it when the folder exists, then from the PATH,
and then from the Python package `static-ffmpeg` when the environment has
it. A computer without the programs gets them in one of three ways:

| Way | Command | Notes |
|---|---|---|
| Python package | `.venv/bin/pip install static-ffmpeg` | No root. The package downloads both programs the first time a command needs them. Tested on Linux |
| Package manager of the system | For example `apt install ffmpeg` on Debian or Ubuntu, `brew install ffmpeg` on macOS | `apt` needs root |
| conda-forge | `conda create -p <folder> -c conda-forge ffmpeg`, then `mkdir -p .ffmpeg/bin` and `ln -s <folder>/bin/ffmpeg <folder>/bin/ffprobe .ffmpeg/bin/` | No root. conda adds the path of the new environment to `~/.conda/environments.txt` |

Kokoro is released under the Apache 2.0 licence. Piper voices (`*.onnx`
files in `voices/`) are optional; each voice has its own licence on its
model card. The music is synthesised by `tool/music.py`, so no licence
applies.

### Commands

```
.venv/bin/python video.py list                       # the pieces with their words, length, date and status
.venv/bin/python video.py new <name> --kind short    # a new piece, copied from templates/short/
.venv/bin/python video.py steps <name>               # the steps that are done, and the commands of the next one
.venv/bin/python video.py check <name>               # template text that is left, and files that the stage cannot load
.venv/bin/python video.py timing <name>              # the narration read by the voice: time of each step, expected length, subtitles
.venv/bin/python video.py timing <name> --cues       # the same, with the text of each subtitle cue
.venv/bin/python video.py review <name> --full       # sheets of every beat of the stage, no audio, with layout notes
.venv/bin/python video.py record <name>              # standard settings from settings.json
.venv/bin/python video.py review <name> --recording  # sheets of the finished video, one frame per subtitle cue
.venv/bin/python video.py review <name> --at 12.5    # one frame of the finished video at 1280x720
.venv/bin/python video.py levels <name>              # music level against the voice
```

The other commands are `primer` (`PRIMER.md`), `series` (section 4),
`thumbnail`, `publish` and `authorize` (section 10), and `settings`.
`video.py <command> --help` lists the options of a command. The commands
`primer`, `list`, `new`, `steps` and `series` need the Python standard library only,
so they also run with `python3` before the recording environment exists.

`video.py record` reads the voice, the speed and the music settings from
`settings.json`. A value can be changed in three places, and a later place
overrides an earlier one:

1. `settings.local.json` in this folder, for one computer. The file is not in git.
2. A `"settings"` object in a step script, for one video.
3. A flag of `video.py record` (`--voice`, `--speed`, `--no-music`,
   `--music-level`, `--duck-threshold`, `--duck-ratio`), for one recording.

`video.py settings <name>` prints the values for a piece with the source of
each, and the folders in use. The recorder writes the values of a recording
to `out/<name>/settings.json`, and `video.py levels` reads them from that
file.

A recording takes about as long as the video. Run it in the foreground or as
a background task and wait for it; it does not need tmux.

### The record of a piece

`piece.json` is the record of a video. The list of pieces is written from
these files, so a new video needs no row in a list kept by hand.

| Field | Content |
|---|---|
| `kind` | `explainer`, `short`, `howto` or `walkthrough` |
| `status` | `draft` before the first recording. `recorded` when a recording exists and neither an acceptance nor a rejection by the author is on record. `pilot` for a trial of a form with an open verdict. `accepted` and `published` as `PROCESS.md` describes |
| `source` | The dataset, document or recorded run that the values on screen and in the narration come from |
| `needs` | Data that the stage needs from outside git, with the place of the commands that build it |
| `note` | One sentence on the state of the piece |
| `reference` | `true` for the reference piece |
| `youtube`, `published` | The id of the video on YouTube and the month of publication, written by `video.py publish` |
| `recorded` | The date, the length in seconds and the music level of the last recording |

`video.py record` writes the date and the length into `recorded`, and
`video.py levels` adds the music level in decibels under the voice. A
recording made with `--trial`, or measured with a level flag, leaves the
record unchanged. `video.py list --write` then writes `README.md` in each
pieces folder, and `video.py list --check` fails when that file differs
from the pieces. The workflow of the shared checks runs this check.

### Served addresses and pieces folders

The tool starts a local web server for the time of one command, and a stage
loads its shared files from fixed addresses of that server:

| Address | Folder |
|---|---|
| `/kit/` | `kit/` of this folder |
| `/brand/` | `studio/shared/brand/`, for the colour tokens |
| `/img/` | `website/static/img/` of the repository, for the logos |
| `/external/` | Data that is not in git: `local/` at the root of the repository |
| `/pieces/<id>/` | The folder of the piece `<id>` |

A `goto` step with `"url": "stage.html"` opens `/pieces/<id>/stage.html`,
and a stage loads the files of its own folder by relative path. With these
addresses a piece folder works in any place on the disk. A team can
therefore keep videos that are not public in a folder outside this
repository and record them with the tool of this folder.
`settings.local.json` lists such folders under `"pieces"`, and it can set
other folders for `/external/` and `/img/`:

```json
{
  "pieces": ["~/video-pieces"],
  "external": "~/video-data"
}
```

A relative folder is read from `studio/videos/`. The environment variable
`STUDIO_VIDEO_PIECES` adds pieces folders for one command, and
`video.py new <name> --kind <kind> --pieces <folder>` starts a piece in
one of them. `video.py list --write` writes a separate `README.md` in each
pieces folder.

### Recording an existing piece again

The recordings are not in git. A person without a copy of a video records
it again:

1. Set up the environment as above.
2. Run `video.py check <name>`. If the list of pieces shows data from
   outside git for the piece, build it first (next heading).
3. Run `video.py record <name>`, then `video.py review <name> --recording`
   and `video.py levels <name>`.

The options of the recordings made before December 2026 were not stored. A
new recording uses the standard settings in `settings.json`, and the music
gain was lowered several times (see "Music level" in `PROCESS.md`). A new
recording of a video from October 2026 therefore has quieter music than
the earlier one. The narration is synthesised again at each recording, so
the times of the subtitle cues can differ by a few milliseconds between two
recordings of one step script.

### Data from outside git

**Report pages.** Four stages show pages of published reports as images
(`gist-explainer`, `steps-of-rag`, `text-from-documents` and
`answering-from-a-document-collection`). The images are copies of the
reports, so they are not in git.
`pieces/ai-applications/rag-public/README.md` gives the commands that build
them into `local/rag-public/pages/` at the root of the repository, and the
stages load them from `/external/rag-public/pages/`. The environment of
that build is separate from the recording environment. It installs
`sentence-transformers` and with it PyTorch, which needs several gigabytes
of disk.

**Program logos.** The stages load the logos from `/img/`.

**The site.** `document-collection` drives the published site. A new
recording shows the site as it is on that day, and the step script has to
be checked against the page first.

**Recording files.** `out/` is not in git. `video.py review --recording`
and `video.py levels` read the files of the last recording in
`out/<name>/`, so they describe a recording made on the same machine.

## 3. Process

`video.py new <name> --kind <kind>` starts the piece folder from a
template, with `piece.json`, `outline.md`, `script.json`, the stage and
`rounds.md`. At any later point `video.py steps <name>` shows the steps
below that are done and prints the commands of the next one. It reads the
files of the piece and of its recording, so it also tells a writer who
takes over a piece where the work stopped.

1. **Study the source.** Read the notebook, documentation, library code and
   paper behind the method. Write the source into `piece.json`, and the
   facts the video will state into `facts.csv` in the piece folder, with
   where each one comes from (`../shared/facts/README.md`). A piece that
   shows no figure keeps the header row only. Prefer values recorded in the source (a
   notebook's saved outputs). When a value has to be computed again, use a
   separate environment built from the source's own requirements file (for
   a training notebook, its `requirements.txt`); the video environment
   holds only the recording tools. Use real values from the source data for the
   worked example (PCN used internet use in Kenya and Rwanda from World
   Development Indicators, with the values that notebook 06 returns). Check
   any claim about the library against its code; for example, PCN claim ids
   can be any string, which the PCN docs show with `clm 7ef6`.
2. **Write the outline** in `outline.md` of the piece folder: the
   audience, the idea, the worked example with real values, and one row
   per scene in the sequence of section 4 with its heading and the motion
   on screen. The outline goes to the author before the narration is
   written, because a change of the example after the stage is built costs
   a new stage. The last line of the file records the answer: "Author:
   confirmed, DATE". When the author cannot answer during the work, the
   writer puts "Author: not available, DATE", continues, and says so in
   the note of step 8. The author's acceptance before publication is
   required in both cases.
3. **Write the narration** in `script.json` of the piece folder, one step
   per beat, under the rules of section 6. Read it through as a whole
   before building.
   Then run `../shared/style/check_style.py` on the step script and on the
   stage. It reads the `say` lines and the stage text. A narration recorded
   without this check had a matched pair and an aphorism heading.
   `video.py timing <name>` then reads the lines with the voice. It prints
   the second at which each step starts, the time that the step stays on
   screen, the expected length of the video and the subtitle report, so a
   narration that is too long is shortened before a stage exists. The
   audio of a line is kept in `out/<name>/voice/`, and the review and the
   recording use the same files.
4. **Build the stage** in `pieces/<name>/stage.html`: add one `<section>`
   per scene and one hook per animated beat (section 5).
5. **Review the stage.** Run the style check and the facts check from the
   root of the repository and `video.py check <name>` from this folder;
   `video.py steps <name>` prints the three commands. Then run
   `video.py review <name> --full` and read every sheet. The review keeps
   each beat on screen for the time that it has in the recording (the
   voice of its line, the pause and its `min`), so it takes about as long
   as the video, and its frame of a beat is the picture at the end of the
   line. An animation that is unfinished in that frame is unfinished in
   the video; it gets a shorter run or a `min` before the recording.
   `--wait 3` gives each beat three seconds, for a fast pass on the layout
   while the stage is built. `video.py steps` keeps this step open after a
   fast pass, because its frames do not show whether an animation ends
   within its line. A sheet shows each beat at 640x360 with the
   step and its call under the frame. With `--full` the command also saves
   each beat at 1280x720 in `out/<name>/stage/`, where small text such as
   a line of code is read, and prints the elements that overlap or cross
   the edge of the frame. Its last line gives the number of these notes,
   which is 0 for a layout without such a fault. Fix overlaps, wrapped
   identifiers, empty areas and text that crosses other text before
   recording.
6. **Record** with `video.py record <name>`.
7. **Review the video** with `video.py review <name> --recording`. The
   sheets have one frame per subtitle cue, taken shortly before the cue
   ends. The label under a frame gives the second of the video, the step,
   and whether the frame is at the end of the narration line or within
   it; the command prints the same labels with the text of each cue. In
   the frames at the end of a line, check that the animation of the line
   has finished. A step that its `min` keeps on screen after the pause of
   its line has a second frame with the label "end of the step (min)",
   and the animation has to be finished in that one. The sheets also have
   one frame of the title card and one of the end screen. A frame in the
   middle of a movement comes from
   `video.py review <name> --at <seconds>`, which is the way to look at a
   value or a card on its way to a computed position; the recorder prints
   the seconds of each narration line. Check the length, the subtitle
   line that the recorder printed, and the levels (section 7). The sheets
   show no sound and no pace. A person listens to the narration once for
   the pronunciation of names and numbers and watches the video once at
   full speed, with the subtitles on.
8. **Hand over.** Set `"status"` to `"recorded"` in `piece.json`, fill the
   row of the first recording in `rounds.md`, and run
   `video.py list --write`. The row has the length, the music level and
   the subtitle line of the recorder under "Feedback or finding", and the
   open points of the checklist under "Change". Send the MP4 and the VTT
   for review, with the length, the music level, the open points of the
   checklist in section 8 and a short note of what changed. When an agent
   made the video and no person has listened to it or watched it at full
   speed, the note says so, because these two checks need a person. When
   no person is at hand to receive the note, it is the closing report of
   the session, and the row of `rounds.md` keeps the same open points for
   the person who takes the piece over.
   Feedback goes into `rounds.md`. A
   decision that changes the tool or a rule also gets a row in the history
   of section 11.

The eight steps are the first pass. Each video made so far changed after its
first recording, and `PROCESS.md` describes that work: the review round, the
class of each point of feedback with the place of its change, the checks that
run again, and the rule for turning a finding into a rule of this guide or a
check in a script.

## 4. Scene sequence

The PCN explainer follows this sequence. A new explainer keeps the order and
the kinds of scene; the number of method steps changes with the method.

| # | Scene | Eyebrow | Purpose | PCN example |
|---|---|---|---|---|
| 1 | Title (dark) | none; kicker "AI for Data – Data for AI · AREA" | Name the method and describe its function in one sentence | "Proof-Carrying Numbers" |
| 2 | Context diagram | Context | Where the method applies, as a flow of three nodes | Statistics → AI chatbot → People |
| 3 | Context example | Context | A concrete instance, animated (streaming, typing) | A question typed, an answer streamed word by word |
| 4 | The problem | The problem | What goes wrong without the method, shown as motion | Three origins sending values into one figure |
| 5–8 | Method steps | `Step k of N · Name` with the progress bar | One scene per step: inputs, format, mechanism | Data with claim ids; instructions; claim tag; verifier |
| 9 | Result for the user | In the chatbot (or the equivalent) | What a person sees when the method runs | Marks and hover popovers |
| 10 | Scope and judgement | Scope of the check | What the method checks, what remains a human judgement, and how the method helps that judgement | "The reader makes the final judgement" |
| 11 | Closing (dark) | none | Code, paper, program addresses | github.com/worldbank/pcn, arXiv, worldbank.github.io/ai4data |

Scene ids follow the PCN stage: `s1` is the title, `s2` the context
diagram, `s2b` the context example, then `s3`, `s4`, … in the order of the
table, and the closing is the last id. The step script calls `go(n, beat)`
with the part of the id after `s`: `go(3, 1)` for `s3`, and `go('2b', 1)`
for `s2b`, with `HOOKS['2b']` for its hooks. Copy the numbering of
`pieces/pcn-explainer/stage.html` or
`pieces/preparing-knowledge/stage.html`.

The kicker on the title and closing names one of the six areas of the
program hub (`website/src/content/tools.js`), in noun form: Assessment,
Documentation, Access, Verification, Implementation, or Adoption. Pick the
area where the method's tools are listed; PCN is Verification, and the
preparation of a document collection for retrieval is Implementation. A
topic from a cookbook that is not a tool of the hub is Implementation,
because that area lists the cookbooks.

The closing lists addresses that the program maintains. A method with its
own program library and paper lists Code, Paper and Program, as PCN does.
A topic built on general third-party tools (LangChain, an embedding model),
or a general method with no program library (the parts of a prompt), shows
the Program address only. Third-party projects can be named in the
narration where the method uses them.

The narration does not read out or point to the addresses. A closing with a
program library has one line that mentions the library; a closing with the
Program address only has no narration and stays on screen for four seconds
(`"min": 4.0`) under the music.

Rules that came from review feedback on PCN:

- Show how the method is produced, starting from its inputs. For PCN this
  meant the data carrying claim ids and the instructions that require the
  tag format, before the tag and the verifier.
- Describe each mechanism precisely. The verifier scene shows that the
  verifier reads the model's response as it streams, parses each tag in the
  PCN format, and checks the extracted value mechanically against the data
  that the application added to the context.
- Note real variants that a viewer might need. The claim id was shown both
  as a readable key and as a hash.
- An example inside an instruction or template differs from the values that
  the video later checks. PCN used `{claim_id}` and `12.3` in the instruction
  example.
- Close the argument on the human role. A method that automates a check
  still leaves a judgement to the reader; say so, and say how the method
  makes that judgement easier.
- Failure cases go into the mechanism scene as further beats. They do not
  need scenes of their own. PCN shows verified, flagged and unmarked in one
  verifier scene. A method whose failure cases each have their own fix can
  give each failure a method step, with the failure and its fix as beats of
  that scene; `retrieval-augmented-generation` does this for two-part
  questions, dates, and questions outside the collection.
- A method that can be tested on its own (retrieval without the model) may
  add one scene between the result scene and the scope scene, with the
  eyebrow naming the test ("Testing retrieval").

### Short explainers in a series

A long explainer covers a method in 3 to 5 minutes. A reviewer found the
long version of retrieval-augmented generation on published reports too
dense: 664 words, about 40 spoken figures, and five ideas. A series divides
a topic into shorts of 60 to 90 seconds, each with one idea, in an order
where each short builds on the one before it. A series is a folder in a pieces folder, with
its plan (`series.json`) and one folder per short.
`pieces/ai-applications/series.json` lists 29 shorts in six parts, from a model with no context to the verification of
figures, all on one example: published World Bank material on Kenya and
Uganda.

A short follows the rules of this guide, with these changes:

| Item | Long explainer | Short in a series |
|---|---|---|
| Length | 3 to 5 minutes | 60 to 90 seconds, 150 to 230 words |
| Ideas | One method with its steps and failure cases | The one idea in the plan entry |
| Title | Dark title scene with a narrated first line | Dark title card with the series title, the area, the title of the short and its place in the part; silent, `"min": 3.0` |
| Scenes | The sequence in the table above | Three to five light scenes: the example, the mechanism or failure, the result; a scope or judgement scene where the idea needs one |
| Figures | Where the method needs them | At most one spoken figure per narration line. Scores, ranks and counts stay on screen when they are not the idea of the short |
| Terms | The method's own terms | Plain words: "closest in meaning" for similarity scores, "the passages kept for the prompt" for top k. A technical term is named only when the short is about it |
| Closing | Addresses, with one line naming a program library | Silent end screen, `"min": 4.0`: series title, area, "Next in the series" with the title of the next short, the Program address, and the source line |

A short stands on its own, because the site embeds it in the page about its
idea. The narration does not refer to an earlier or a later video. The
first scene may open with one sentence that gives the idea of the previous
short as a fact ("The search returns the passages closest in meaning to the
question.").

Every short in a series uses the same example material, so that a viewer
of several shorts sees one application grow. The shorts on documents use
the document collection of `pieces/ai-applications/rag-public/`; its runs and recorded answers are
the source of every figure on screen.

A short outside a series is started without `--series`. Its stage comes
from `templates/short/stage-standalone.html`. The title card has the
kicker with the area and the title of the short. The end screen has the
kicker, the Program address and the source line. The series title, the
part line and the "Next in the series" box are left out, the step script
has no `series` and `next` fields, and `video.py series` does not read
the piece. The other rows of the table apply.

Files: `video.py new <short id> --kind short --series ai-applications`
copies `templates/short/` into the folder of the series and writes the id
of the series into the step script. The folder has the name of the short
in the plan. The step script has the title and the next id of the plan
(`"next": null` for the last short of the series). `video.py series`
checks every short of a plan: the fields, the end screen, the word count,
and lines that speak more than one figure.

```
.venv/bin/python video.py series ai-applications
```

## 5. Visual rules

### Theme

The stage follows the site theme in `website/src/css/custom.css`. The tokens
are in `studio/shared/brand/tokens.css`, which `kit/stage.css` imports;
do not introduce new colours. `studio/shared/brand/check_brand.py` compares
the tokens with the site theme and lists the colours written as literals in a
stage.

| Token | Value | Use |
|---|---|---|
| `--canvas` | #ffffff | Scene background, with a dot grid (26 px) |
| `--ink` | #16191d | Text |
| `--muted`, `--subtle` | #565f68, #8a929a | Secondary text, labels |
| `--hairline` | #e2e5e8 | Card borders |
| `--primary` | #1558d6 | Main flow, highlights, eyebrow, step bar |
| `--primary-subtle` | #eaf0fd | Highlighted cells and words |
| `--teal` | #12a08a | Data in context, people, second flow |
| `--ok`, `--bad` | #1f7a4d, #b42318 | Verified and flagged results only |
| purple #6d4bd8 | | The model's memory or training data |
| `--block` | #12151a | Title and closing scenes, code panels, the model node |

- Type: Inter for text (headings 700, 40 px, letter-spacing -0.025em);
  JetBrains Mono for code, identifiers and values from data. Prose on
  screen (sentences in cards and chat bubbles) is at least 16 px. Data
  lines, identifiers, table cells and chart labels in JetBrains Mono are
  12–15 px, as in PCN. Labels are at least 11.5 px uppercase with letter
  spacing.
- Surfaces are flat: white cards with 1 px hairline borders and 10 px radius,
  no drop shadows. Emphasis comes from a coloured top border, a coloured
  ring (`box-shadow: 0 0 0 3px var(--primary-subtle)`), or a tinted
  background.
- Frame: 1280×720. Scene padding 52 px top, 80 px sides. Every light scene
  has an eyebrow line and an `h2` heading at the top left. The program logo
  (`program-logo.png`) sits at the top right of context scenes;
  `program-logo-dark.png` is on the title and closing scenes.
- Icons are inline SVG line drawings (stroke 1.6–2), in the colour of their
  role. No emoji.
- Decorative elements (the drifting code on the title) stay faint and do not
  cross text.
- Values come from the source data. A visual that cannot be real, such as
  positions on a map of meaning drawn in two dimensions, has a label on
  screen that says so ("positions drawn for illustration").
- Published material from outside the program (report text, figures,
  passages) has a source line in 12 px at the bottom of every scene
  that shows it, with the publisher, series, years, repository and
  licence, and the closing repeats it under the addresses. Model answers
  recorded for the video are named on the closing with the model and the
  temperature. `kit/collection.js` has the line (`SRC`) and fills
  every `.srcline` element.
- Show the real source. A viewer understands a document collection from
  its covers and pages, and a citation from the page that it leads to.
  `pieces/ai-applications/rag-public/render_pages.py` renders covers, inside pages and
  cited pages from the downloaded PDFs into `local/rag-public/pages/`
  (outside git, with the PDFs), with the position of each passage and of
  each marked phrase. `pageView()` shows a page and zooms to a region;
  `pageBox()` marks a passage or a phrase on it. A page is shown at a size
  where its text can be read, or as a recognisable page in a collage.
- One focal object per beat. A scene of two or three panels of small
  monospaced text cannot be read on a phone, and the eye has no place to
  start. Prose on screen is at least 16 px and, in the main object of a
  scene, 18 to 21 px.
- Shorts on retrieval-augmented generation show the map of its steps
  (`ragMap()` in `kit/collection.js` and `mapAt()` in `kit/stage.js`) under the
  heading of every light scene, with the current step marked: Documents,
  Text, Passages, Vectors and Store, prepared once; Question, Search,
  Prompt and Answer, for each question.
- A store of thousands of chunks is drawn as one small square per chunk,
  grouped by document in store order, so that the retrieved and the needed
  chunks can be marked at their real positions (`rag-public-reports`,
  3,440 squares). One tile per chunk with a label works up to a few dozen.
- Empty space: early beats of a scene may leave part of the frame empty,
  because later beats fill it. In the final state of every scene, the
  content spans the frame; no half of the frame (left, right, top or
  bottom) is empty.

### Motion

Every scene has something that moves; a scene in which elements only fade in
is not finished. The kit provides the motions used in PCN:

| Helper | Motion | Use in PCN |
|---|---|---|
| `data-b="k"` | Element slides up and fades in at beat k | Every card |
| `wire(svg, a, b, opts)` | A curved connector draws itself between two elements | Flows, annotations |
| `flow(svg, path, colour)` | Dots travel along a connector in a loop | Data moving to the model |
| `carry(path, html, colour, ms, onStep, onEnd)` | A labelled value travels along a connector once and can change on the way | 34.9762 becoming 35.0; a digit flipping |
| `fly(from, to, html, ms)` | A chip moves from one element to another | A tag moving to the parser; a value moving from the data table |
| `typeText(el, text, cps)` | Typing with a caret | The user's question |
| `stream(el, tokens, ms, onToken)` | Tokens appended one at a time with a caret | Model output, in a chat bubble or a code panel |
| `.model.busy` | Spinning gradient ring | The model while it writes |
| `.pm.stamp` | A mark stamps onto a figure | Verification marks |

The `svg.wires` element of a scene comes before its cards in the markup,
so a card with a background covers the wires behind it. A wire between
two elements inside one card is hidden for this reason, and the command
reports no error. The two elements are placed outside the card when a wire
has to join them.

An element that moves between two places keeps its size: `moveCard()`
in `kit/stage.js` moves a copy of a card from one element to
another. Scaling a small element to the box of a large one, as an earlier
helper did with a 6 px square sent to a list row, draws a stretched blue
lens across the frame.

A stage can add its own motion code where the kit has no helper; keep it in
the stage's script, use `later()` for its timers and `rectOf()` for
positions. `pieces/preparing-knowledge/stage.html` moves clones of whole elements
(tiles flying into a store) and draws straight dashed lines on a chart; a
helper used by a second stage moves into the kit.

The progress bar in the eyebrow (`.steps4`) takes one `<i>` per method
step, so it works for any number of steps; `model-to-application` has five.

`stream()` appends each token with `insertAdjacentHTML`, so every token must
be complete HTML. A table streamed as an opening `<table>` token followed by
row tokens is closed by the browser after the first token, and the rows land
outside it as plain text. Stream rows as complete elements (for example one
`<div>` grid row per token).

Beats are driven from the step script: `go(scene, beat)` reveals elements
with `data-b ≤ beat` and runs `HOOKS[scene][beat]`. Timers must use
`later(ms, fn)` so that they stop when the scene changes. Keep each
animation shorter than the narration of its beat, or give the step a `min`
so that the recorder waits for it.

A hook that uses an element written by `stream()` in an earlier beat
(a citation to point at, for example) finds nothing if the stream has not
finished. Give the streaming beat a `min` longer than the stream, including
the 1.6× delay after tokens longer than 30 characters, and let the later
hook return when the element is missing. `video.py review <name> --full`
keeps each beat for the time of its line, as the recording does, so it
shows such a race as a missing popover or pointer.

A number that counts up beside a bar, a gauge or a moving element shows
the same quantity as that element, so both are driven from one timer and
one easing. In one short the bar grew with a CSS transition while
`countUp()` ran on its own timer, and a frame from the middle of the
movement showed 8.3 beside a bar at about 12.8.

Model output streams. When the method involves an AI system, show its answer
arriving token by token, in the chat window for what a user sees and in a
dark code panel for the raw response. Use answers recorded from a real
model where the method has one (`pieces/ai-applications/rag-public/answers.json`). A long
recorded answer may be shortened with "…" on screen; the figures and
citations that remain are copied unchanged.

## 6. Narration rules

The narration is read by a voice and shown as subtitles, so it follows the
writing rules of `../GUIDELINES.md`, section 2. For narration they mean:

- One idea per sentence, with a named subject and a verb. Two sentences per
  beat at most.
- No antithesis ("X, not Y", "rather than", "instead of", "not just"), no
  rhetorical questions, no signposting ("there are three steps"), no
  aphorisms or punchline closers, no lists kept for rhythm, no "you".
- Consecutive beats do not open on the same frame. "The model can also ..."
  twice in a row was rewritten.
- Each step of a method gets one line on why it is needed: the problem
  that the step solves, with the example on screen ("A PDF records where
  text sits on the page, so the application first restores the reading
  order of columns and tables"). A reviewer found the first RAG shorts
  clear on what each step does and silent on why.
- Leave out counts and measurements that carry no idea of the short (the
  number of pages, passages, or vector dimensions, similarity scores).
  Keep a count only where the short is about it.
- State facts that the source supports. "Data producers now commonly offer
  AI chatbots" was the framing requested in review for the context scene.
- Describe what is on screen as it appears; the narration and the animation
  of a beat refer to the same thing.
- In a how-to on a guide, the reason for the procedure takes one or two
  scenes. Each step after it is an instruction in the imperative ("Delete
  the blank rows between the blocks of the table") that gives the command
  in the tool, and the stage shows the same command and its effect. Step
  titles follow the guide, so a viewer can find each step in it.
- No reference to a session or notebook. The closing mentions the library, if
  there is one, and says nothing about the addresses shown.

Text for the voice: put the caption in `say` and, where it differs, the
spoken form in `speak`. Write numbers out in words in `speak` ("thirty-four
point nine seven six two", "twenty twenty-four") and space out acronyms that
are read as letters ("P C N").

Subtitles: the recorder divides each sentence of a narration line into
subtitle cues of at most two lines of 37 characters. A sentence that fits
on two lines is one cue, and in the existing pieces this is the case for
each sentence under 60 characters. A longer sentence is divided into
cues of similar length, at a comma where it has one, and a sentence under
20 characters shares a cue with the sentence before it. A writer who
wants a clause to stay together on screen therefore keeps it under 60
characters and sets it off with a comma. The division avoids a line that
ends on an article, a preposition, a conjunction, an auxiliary verb or a
number word, because such a word belongs to the word after it.
`video.py timing <name>` lists the cues in which a line still ends on one
of these words ("the number of / cues"). A list of words cannot find a
divided name or an adjective divided from its noun ("an old / link"), so
the writer reads the cues that `video.py timing <name> --cues` prints
before the recording. A small change of the sentence moves the division.

Length: Kokoro `af_heart` at speed 1.1 reads about 3.1 words per second.
Each step also adds about 1 second of settle and pause. PCN has 763 spoken
words in 34 steps and lasts 4 min 40 s. A long explainer aims for 3 to 5
minutes and a short for 60 to 90 seconds, which is 150 to 230 words
(section 4). The length of a how-to or of a walkthrough follows from its
steps and is agreed with the author in the outline. `video.py timing
<name>` gives the expected length of a piece from the voice itself. For
the two shorts on which it was measured, the expected length was 0.1 s
under the recorded one (86.6 and 86.7 s, 84.3 and 84.4 s). For a site
walkthrough the value is an estimate, because the pages of the live site
load at their own speed.

## 7. Voice, music, and timing

- Voice: Kokoro `af_heart` at speed 1.1 (`voice` and `speed` in
  `settings.json`), the voice of the accepted PCN version. It replaced Piper after the reviewer asked for a livelier voice. Five
  other Kokoro voices were sampled (`af_bella`, `am_michael`, `am_puck`,
  `bf_emma`, `bm_george`) and have not been compared in review, so keep
  `af_heart` unless asked.
- Narration is normalised to -16 LUFS (`loudnorm`) in `tool/record.py`.
- Music: `"music": true` in `settings.json` adds the track from `tool/music.py`
  (`--no-music` records without it): 112 BPM, C–G–Am–F, soft
  kick, off-beat hat, bass, plucked chords. A reviewer found the first, slow
  and quiet pad inaudible and asked for "a little upbeat".
- Music level. The voice is the reference: narration is normalised to
  -16 LUFS, and the music is set relative to it. While a line is read, the
  music sits about 25 dB under the voice, where it is felt more than
  heard and does not compete with the words. The music rises a little in
  pauses, on the title and on the closing, to about 21 dB under the voice.
  The author found the music too loud in pauses at 10 dB and again at 16 dB
  under the voice. This is the common practice for narrated tutorials,
  documentaries and podcasts (a music bed
  15 to 20 dB under speech); loudness standards such as EBU R128 set the
  overall programme loudness and say nothing about this ratio. `tool/record.py`
  reaches it with a gain of 0.10 and light ducking under the voice
  (`music_level` 0.10, `duck_threshold` 0.03 and `duck_ratio` 1.5 in
  `settings.json`). A fixed gain alone cannot meet
  both kinds of review feedback below: a level quiet enough under speech is
  too quiet in the pauses.
- Check the level with `video.py levels <name>`, which reports the music
  under speech and in pauses for the recorded narration and music. Measured
  on one long explainer, in RMS over half-second windows:

  | Setting | Music under speech | Music in pauses |
  |---|---|---|
  | gain 0.45, light ducking (26 Oct to 21 Nov) | 12.6 dB under the voice | -23.5 dB |
  | gain 0.30, light ducking (accepted PCN version) | 16.1 dB under | -27.1 dB |
  | gain 0.40, `--duck-threshold 0.03 --duck-ratio 4` (22 to 23 Nov) | 18.1 dB under | -25.8 dB |
  | gain 0.18, `--duck-threshold 0.03 --duck-ratio 1.5` (23 Nov) | 20.0 dB under | -32.1 dB |
  | gain 0.10, `--duck-threshold 0.03 --duck-ratio 1.5` (default) | 24.6 dB under | -37.3 dB |

  Listen once on a laptop or phone speaker as well: small speakers make the
  music seem louder against the voice. The overall mean volume
  (`ffmpeg -i out/<name>.mp4 -af volumedetect -f null -`) is about -20 dB
  and does not show the balance.
- Video: stages are recorded at 1920x1080. The page keeps its 1280x720
  layout and is zoomed by 1.5; `tool/record.py` corrects element boxes for the
  zoom and captures Chromium's screencast as JPEG frames at about 30 per
  second. The correction applies to `getBoundingClientRect()`, so a stage
  measures positions with it or with `rectOf()`; `getClientRects()` returns
  zoomed pixels in a recording. Site walkthroughs stay at 1280x720.
- Audio is AAC at 48 kHz stereo. A 22 kHz mono track played silent on a
  reviewer's device.
- Subtitles: `tool/record.py` divides each narration line with `tool/captions.py` into
  cues of at most two lines of 37 characters, and shares the time of the
  line and its pause between them. The division works sentence by
  sentence. It uses the smallest number of cues for a sentence, gives the
  cues and the two lines of a cue similar lengths, and prefers a division
  after a comma to one after a word of the list `LEADING` in
  `tool/captions.py` (articles, prepositions, conjunctions, auxiliary
  verbs and number words). An earlier
  version filled each line word by word, which left a single word on the
  second line of about one cue in four. The limits are those of
  `check_captions.py` in the explainer videos cookbook: 37 characters, two
  lines, 20 characters per second. A line that the voice reads faster than
  this gets a longer pause, and the recorder prints each extended pause.
  The last line of its output reports the cues, with the highest reading
  speed and the cues over a limit.
  `.venv/bin/python tool/captions.py out/<name>.vtt` runs the same check
  on a subtitle file. A `.vtt` file written before this division existed
  is rewrapped with
  `.venv/bin/python tool/captions.py out/<name>.vtt out/<name>.vtt`.
- Step timing fields: `settle` (seconds after the beat starts before the
  narration, default 0.4; use 0.8–1.0 on a new scene), `pause` (after the
  narration; 0.35 within a scene, 2.0 on the closing; a step without the
  field gets 0.6), `min` (the least time on the beat, for animations
  longer than the line). `video.py timing <name>` prints the resulting
  times of each step, and it notes each step whose `min` is longer than
  its line and each pause that the recorder will extend.

## 8. Review checklist

Before sending a video, confirm each item:

- [ ] `video.py check <name>` reports no template text and no file that
      the stage could not load.
- [ ] `video.py timing <name>` gives an expected length within the range
      of the kind, and each of its notes has been read.
- [ ] `video.py review <name> --full` sheets read, from a run without
      `--wait`: no overlapping text, no identifier wrapped mid-token, no
      element off the frame, no large empty area, and each animation
      finished in the frame of its beat. Each layout note of the command
      has been read.
- [ ] Every scene has motion; connectors attach to the edges of their cards.
- [ ] `video.py review <name> --recording` sheets read: each animation has finished by the end
      of its line, and the title card and the end screen show the title,
      the area and the addresses of the piece.
- [ ] A value or a card that moves to a computed position has been looked
      at in the recording with `video.py review <name> --at <seconds>`. A
      frame from the middle of the movement of a bar or a gauge shows the
      value of the bar in the number that counts up beside it.
- [ ] The subtitle line of `video.py record` reports no cue over a limit.
- [ ] No page errors printed by `video.py review`.
- [ ] Title and closing name no session or notebook.
- [ ] `../shared/style/check_style.py` reports no error on the step script
      and the stage (antithesis, second person, intensifiers), and each of
      its warnings (hedges, cadence shapes, verbs) has been read.
- [ ] Every figure and claim matches the source.
- [ ] Length 3–5 minutes (a short: 60–90 seconds). For a short of a
      series, `video.py series` reports no errors; a stand-alone short has
      no series plan, and the command is not run for it.
- [ ] Voice and music levels as in section 7 (`video.py levels`: music
      about 25 dB under the voice while it speaks; the pieces recorded
      with the standard settings measure between 24 and 25 dB).
- [ ] A person has listened to the narration and watched the video at
      full speed with the subtitles on, or the note to the author says
      that these two checks are open.
- [ ] The MP4 and the VTT are sent together.

## 9. Site walkthroughs

A walkthrough script uses the step kinds `goto`, `click`, `hover`, `scroll`,
`highlight`, `wait` and `card` against the live site, with `caption`,
`show_url`, `then_show` and `spotlight` options (see `tool/record.py` and
`pieces/document-collection/script.json`). `tool/overlay.js` draws the pointer, the
highlight ring, the caption bar, the address pill and title cards in the
same palette. The narration rules of section 6 and the audio settings of
section 7 apply unchanged.

## 10. Publishing

Videos are published on YouTube and listed on the site's `/videos` page
(`website/src/content/videos.js`). Each published video has an upload file,
`youtube.json`, in its piece folder:

| Field | Content |
|---|---|
| `title` | At most 100 characters, with no `<` or `>` |
| `description` | Paragraphs that say what the video explains, in the neutral register of section 6 |
| `chapters` | `[title, phrase]` pairs; each chapter starts at the first subtitle cue that begins with its phrase |
| `links`, `about` | Lines under "Links" and "About this video": sources, licences, the synthetic voice |
| `tags`, `category`, `playlist`, `privacy`, `license`, `made_for_kids`, `synthetic_media` | YouTube settings; category 28 is Science & Technology |
| `catalogue` | The site entry: id, title, kind (`concepts`, `methods`, `walkthroughs`), hub area, voice, summary, links |

`pieces/pcn-explainer-v2/youtube.json` and `pieces/gist-explainer/youtube.json`
are complete examples. The thumbnail is the page `thumbnail.html` in the
piece folder. It is laid out at 1280x720 like a stage, and
`video.py thumbnail <name>` renders it to `out/<name>-thumbnail.png`.

```
.venv/bin/python video.py publish <name>             # checks only; writes out/<name>.youtube.txt
.venv/bin/python video.py publish <name> --upload    # sends the video, subtitles, thumbnail, playlist
.venv/bin/python video.py publish <name> --catalogue ../../website/src/content/videos.js
```

With `--upload`, the command writes the YouTube id, the month and the
status `published` into `piece.json`. The check takes chapter times from the subtitles. YouTube shows chapters
when the first starts at 0:00, there are at least three, and each lasts ten
seconds or more; a closing card shorter than that is merged into the last
chapter.

Setup for uploading (`requirements-publish.txt` in the video environment):

1. A Google Cloud project, owned by the account of the channel, with the
   YouTube Data API v3 enabled, an OAuth consent screen with the channel
   account as a test user, and an OAuth client of the type "Desktop app".
2. `video.py authorize client_secret.json youtube-token.json`, run once on a
   computer with a browser and signed in to the channel account. Copy the
   token to `~/.config/ai4data/youtube-token.json` on the server with mode
   600. The token stays out of git.

Limits: a video uploaded through a project that has not passed the YouTube
API audit is locked as private, and YouTube Studio cannot change that. Until
the audit, upload by hand in YouTube Studio with the files and the text that
the check prepares, and record the link with
`video.py publish <name> --youtube-id <id>`. The default quota is 10,000 units a
day and an upload costs 1,600. Custom thumbnails need a channel verified by
phone.

## 11. History of decisions

| Date | Feedback or finding | Change |
|---|---|---|
| 2026-10-24 | First video silent on a reviewer's device | 48 kHz stereo AAC |
| 2026-10-24 | Notebook walkthrough not wanted for methods | Concept explainers with own visuals |
| 2026-10-24 | Explainer skipped how PCN is produced | Scenes for data with claim ids and for the instructions |
| 2026-10-24 | Music inaudible; asked for upbeat | 112 BPM track at gain 0.3 |
| 2026-10-24 | Needed: chatbots as a data channel, a more dynamic origins scene, streaming, site theme, hash claim ids, a different instruction example, a precise verifier, judgement with PCN's help, livelier voice | Current stage and Kokoro voice |
| 2026-10-24 | Intro and outro too tied to the session | Generic title and closing |
| 2026-10-24 | Connectors drawn during a card's slide-in pointed a few pixels off | `rectOf()` in the kit measures the resting position |
| 2026-10-24 | A second explainer (preparing documents for retrieval) made by an agent from this guide alone matched the reference; the agent listed gaps | Rules for scene ids, the kicker area, closing addresses, type sizes, illustrative visuals, empty space, stage-local motion, and the environment for checking values |
| 2026-10-24 | Closing of that video listed third-party projects | Program address only for topics built on third-party tools |
| 2026-10-24 | One cue per narration line exceeded the subtitle limits of the explainer videos cookbook | `captions.py` divides the lines into cues of two lines of 37 characters |
| 2026-10-25 | A third explainer (instructions and context in a prompt) made from this guide; the agent found no location for the caption checker, no rule for a general method without a library, and a streamed table that broke apart | Checker location, closing rule for general methods, five-step progress bar, complete-HTML tokens for `stream()` |
| 2026-10-25 | Reviewer saw no reason for a line saying that the addresses are on screen | Closing narration mentions the library only; Program-only closings are silent |
| 2026-10-25 | A fourth explainer (retrieval-augmented generation) made from this guide; it needed a step per failure case, a scene for testing retrieval alone, and found a pointer hook that ran before its target stream had finished | Rules for failure steps and a test scene; timing note for hooks that use streamed elements |
| 2026-10-25 | A second RAG explainer built on 13 published World Bank reports (`rag-public-reports`); the guide had no rule for attributing licensed report material, and one tile per chunk does not scale to 3,440 chunks | Source line on scenes with report material and on the closing; one square per chunk for a large store |
| 2026-10-25 | Reviewer found the long RAG explainer on published reports too technical and dense | Series of shorts of 60 to 90 seconds with one idea each; plan in `videos/series/`, templates for shorts, `series.py` |
| 2026-10-26 | Reviewer could not tell what the document source looked like, saw a stretched blue shape when passages moved, and asked whether the RAG shorts were a serious explanation of its steps | Real covers and pages from `render_pages.py`, a map of the steps of RAG in every scene, one focal object per beat, `moveCard()` without scaling; "document collection" in place of "archive"; a first short on the steps |
| 2026-10-26 | Reviewer found the RAG shorts lacking the reason for each step and carrying unneeded counts, and asked where parsing is explained | One why line per step; counts removed; Text step in the map of RAG; short "Getting text out of documents" first in part 2 |
| 2026-10-26 | Reviewer asked for at least 1080p and found the music too quiet under the narration | Stages recorded at 1920x1080 from the screencast; music gain 0.45 |
| 2026-11-21 | Reviewer found the music of a long explainer too loud (gain 0.45, 12.6 dB under the voice while it speaks) | Rule of 18 to 20 dB under speech; gain 0.40 with stronger ducking; `levels.py` to measure |
| 2026-10-26 | Reviewer expects more videos and asked for publication from the server | `publish.py` with upload files per video, `authorize.py` for the channel token, catalogue entries written from the step script |
| 2026-10-26 | Reviewer found matched pairs and an aphorism heading in the first narration of the data-modelling how-to, and asked for a video that teaches the steps after the reason | Greps on the `say` lines before recording; how-to kind with one spreadsheet per step of the guide and the command for each action |
| 2026-11-23 | Author found the music still too loud | Music gain 0.10 as the default (about 25 dB under the voice in speech, about 21 dB in pauses, 5 dB quieter again) |
| 2026-11-23 | Author asked for a smoother fill of the empty slots of a sentence in a short | The records of the slots are shown under the sentence. For each slot a pill with the value or the computation travels from its record into the slot, and the slot is then written word by word |
| 2026-11-23 | Author asked for a real example of an answer with and without the method of an explainer, a reason for the method, and a length of 3 to 5 minutes | Explainer rebuilt on one recorded question, answered by a model with and without the method from the same records; scene on the reason for the method with published error rates; 299.5 s |
| 2026-11-23 | Author found the music too loud in pauses and a short too long on examples, and asked to see the sentence of the model filled in on screen | Music gain 0.18 with `--duck-ratio 1.5` as the default (20 dB under the voice in speech, about 16 dB in pauses, 6 dB quieter than before); the short keeps one example and shows the sentence with each slot filled in place; 194 words, 83.4 s |
| 2026-11-23 | Author found a constructed example of an error too benign | Scene of three errors recorded from a current model with the records in its context, in place of the constructed example; 298.4 s |
| 2026-11-23 | Author asked for a version of about 1 to 1.5 minutes on the risk and the solution, besides the technical explainer | A stand-alone short under the short-explainer rules, with recorded answers, the method in one picture, and the reader's part; 216 words, 89.3 s, music gain 0.34 (18.6 dB under the voice) |
| 2026-11-23 | In the recording of the short a value travelling to its slot passed the slot, although the stage review was correct: the target came from `getClientRects()`, which `record.py` does not correct for its 1.5 zoom | Target measured with `getBoundingClientRect()`; a motion that computes a position is checked in the recording as well as on the stage (`PROCESS.md`) |
| 2026-11-25 | The rounds of the videos existed only as rows of this table and as commit messages; a clean clone recorded a stand-alone short after the setup above, while four stages needed report pages from outside git and `review.py video` needed `ffprobe` | `PROCESS.md` (first pass, review rounds, findings that become rules), `VIDEOS.md` (sources, data, status and commands for each video), `check_setup.py`, and `ffprobe` in the setup |
| 2026-12-02 | First video made with `PROCESS.md`, a how-to on preparing data for a tool. The fact sheet showed that the first example was already prepared, so the video could not show the state before the procedure. In the recording a code travelled to the corner of the frame, because its target row had `display: none` and no position | Example changed to one that is not prepared; a target of `fly()` has to be laid out before the motion starts (an empty row is opened first); 464 words, 186 s |
| 2026-12-05 | A new video added files in four folders and a row in a list kept by hand. The stages opened as local files with paths relative to the tool folder, so a video could not be kept in another folder or repository | One folder per piece under `pieces/`, with its record in `piece.json` and its rounds in `rounds.md`. The scripts in the rows above are now commands of `video.py` and modules in `tool/`, and `stages/kit/` is `kit/`. The list of pieces is written from the records. The tool serves the kit, the tokens, the logos and the piece folders from fixed addresses, and `settings.local.json` can list pieces folders outside the repository |
| 2026-12-05 | Three videos on a method that has no public repository had their scripts, stages and figures in the pieces folder of this repository | The three pieces moved to a pieces folder outside the repository, together with their review rounds. The rows above keep their findings in general terms. The regression piece of `CONTRIBUTING.md` is now the short `how-search-ranks-passages` |
| 2026-12-06 | An agent without knowledge of the tool made a stand-alone short from a clean clone with these documents and recorded 21 points of friction. The setup gave no way to get `ffmpeg` without root. A short outside a series had no template, and the outline had no file and no rule for an author who cannot answer. The subtitles of fast lines were over the reading speed. The review sheets were too small to judge a layout and left out the title card and the end screen. The style and facts checks passed on a piece that was still the template. The guide gave the wrong file for `mapAt()` and `moveCard()`, and the row of 2026-11-25 mentions `VIDEOS.md` and `check_setup.py`, which are now `pieces/README.md` and `video.py check` | `QUICKSTART.md` and `video.py steps`; `ffmpeg` from `.ffmpeg/bin` or from the package `static-ffmpeg`; `outline.md` in each new piece, with the answer of the author in its last line; a template for the stand-alone short; `templates/placeholders.txt`, which `video.py check` and `video.py steps` compare a piece with; a longer pause for a fast line and a subtitle report in `video.py record`; `review --full` and `review --at`; frames of the title card and the end screen in `review --recording`; a hash of the script and the stage in the record of a review and of a recording, so that `steps` can tell whether they are current |
| 2026-12-06 | A second agent without knowledge of the tool made a stand-alone short from a clean clone after the changes of the row above, with no blocker, and recorded 18 points. The subtitle division left a single word on the second line of a cue in 227 of the 968 cues of the existing pieces. The stage review waited three seconds per beat, so an animation longer than its line was found after the recording. The length of a piece was known after the recording only. The frames of the recording review had no time and no step. `video.py steps` showed the video review as done for a recording older than the script, and the handover as done with an empty row in `rounds.md` | A division of each sentence into cues and lines of similar length, with no single word on a second line in the 969 cues of the same pieces; `video.py timing`, which reads the narration with the voice and prints the time of each step and the expected length; a stage review that keeps each beat for the time of its line, with `--wait` for a fast pass; labels under each frame of the review sheets, and the seconds of each narration line in the output of the recorder; the two marks of `video.py steps` corrected; the checks that need a person (listening, watching at full speed) written into the handover |
| 2026-12-07 | A third agent without knowledge of the tool made a stand-alone short from a clean clone after the changes of the row above. It went through the eight steps with one recording in 29 minutes and recorded 12 points. `video.py steps` showed the stage review as done after a fast pass with `--wait 3`. In 7 of the 21 cues of its video a line ended on a word that belongs to the next one, `video.py timing` listed none of them, and no command printed the cues before the recording. A stage review without a layout note printed no line on the layout. Section 1 of this guide listed three kinds of video and the quickstart four. A new writer had no finished piece to take through the steps with known results | The record of a stage review has its wait, and `video.py steps` keeps step 5 open after a fast pass; a longer list of words that a subtitle line does not end on (auxiliary verbs, conjunctions, further prepositions and number words), with which 34 lines end on such a word in the 971 cues of 435 narration lines, against 68 before, and no cue is over a limit; `video.py timing --cues`, which prints the cues before a recording; a closing line of `review --full` with the number of layout notes; in `review --recording`, a frame at the end of a step that its `min` keeps after its line; the short explainer in the table of section 1; `PRIMER.md` with `video.py primer` and the practice short in `primer/` |
