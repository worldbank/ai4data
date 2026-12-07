---
name: studio-video
description: Produce, change or record again an explainer video, a how-to video, a short explainer or a site walkthrough with the video tool in studio/videos. Use when the user asks for a video on a method, a guide or a feature of the site, or asks to review, re-record or publish one.
---

# Video production with studio/videos

The rules and the process are in the repository. Read these documents
before any other step, in this order, and follow them:

1. `studio/GUIDELINES.md`: the rules for every piece (facts, sources,
   writing, review) and the defaults that a team may change.
2. `studio/videos/README.md`: the production guide. Section 1 has the kinds
   of video, section 2 the setup and the commands, sections 4 to 7 the
   rules for scenes, visuals, narration and audio, and section 8 the review
   checklist.
3. `studio/videos/PROCESS.md`: the first pass, the review rounds and the
   acceptance.

`studio/videos/QUICKSTART.md` goes through a first video on a computer
where the tool is not set up yet. Read it when `studio/videos/.venv` does
not exist. `studio/videos/PRIMER.md` is a practice on a finished short
with the result of each command. Use it to test a new setup, or when the
user asks to try the tool before a piece of their own.

A video is one folder under `studio/videos/pieces/`, and
`studio/videos/pieces/README.md` lists the videos made so far with their
sources and status. The reference piece is `pieces/pcn-explainer/`
(`stage.html` and `script.json`). The commands below run from
`studio/videos/`, and `.venv/bin/python video.py --help` lists them.

## Order of the work for a new video

1. Start the piece folder. The kinds are `explainer`, `short`, `howto`
   and `walkthrough`, and a short of a series also takes `--series <id>`.

   ```
   .venv/bin/python video.py new <name> --kind explainer
   .venv/bin/python video.py steps <name>
   ```

   `video.py steps <name>` prints the steps that are done and the commands
   of the next one. Run it after each step below, and when a piece is
   taken over from an earlier session.
2. Read the source and write the fact sheet `pieces/<name>/facts.csv`
   before any narration. Write the source into `piece.json`.
3. Fill `pieces/<name>/outline.md` with the audience, the idea, the worked
   example and the scenes. Send it to the author and continue after the
   author has answered, then change its last line to "Author: confirmed,
   DATE". When no person can answer during the session, write "Author: not
   available, DATE", continue, and say so in the report of step 7.
4. Write the narration in `pieces/<name>/script.json`, and run
   `.venv/bin/python video.py timing <name>`, which reads the lines with
   the voice and prints the time of each step and the expected length.
   Change the narration until the length is within the range of the kind.
   Read the subtitle cues that `video.py timing <name> --cues` prints, and
   change a sentence whose cue divides a name or an adjective from its
   noun. Then build the stage in `pieces/<name>/stage.html`.
5. Run the checks before recording. The first two run from the root of the
   repository:

   ```
   python3 studio/shared/style/check_style.py studio/videos/pieces/<name>
   python3 studio/shared/facts/check_facts.py studio/videos/pieces/<name>/facts.csv
   .venv/bin/python video.py check <name>
   ```

6. Review the stage, record, and review the recording:

   ```
   .venv/bin/python video.py review <name> --full
   .venv/bin/python video.py record <name>
   .venv/bin/python video.py review <name> --recording
   .venv/bin/python video.py levels <name>
   ```

   Look at the review sheets and read the layout notes of `--full`. The
   stage review keeps each beat for the time of its narration line, so
   its frame of a beat is the picture at the end of the line, and each
   animation has to be finished in it (`--wait 3` gives a fast pass on
   the layout while the stage is built, and `video.py steps` keeps the
   stage review open after it). The stage review and the
   recording take about as long as the video, so wait for them as
   background tasks. The recording prints the seconds of each narration
   line and one line on the subtitles, which has to report no cue over a
   limit. The sheets of the recording have the second and the step under
   each frame. `video.py review <name> --at <seconds>` gives one frame
   of the recording, for a value or a card in motion.
7. Set the status in `piece.json`, fill the row of the first recording
   in `rounds.md`, and run `.venv/bin/python video.py list --write`,
   which writes the list of pieces again. Report the length, the music
   level and the open points of the review checklist to the author. Say
   in the report that no person has listened to the narration or watched
   the video at full speed, because these two checks need a person.

## After feedback

Classify each point of the feedback as `PROCESS.md` describes, change the
files, run the checks of step 5 again and record again. Add the round to
`rounds.md` in the piece folder. When a finding could occur in a
later video, propose a check, a helper or a rule as
`studio/CONTRIBUTING.md` describes.

## Limits

- Do not upload or publish a video. `video.py publish --upload` is run only when
  the owner of the channel asks for it.
- Do not change `settings.json`, `shared/brand/tokens.css` or a required
  rule for the sake of one video. Use the `"settings"` object of the step
  script or a flag of `video.py record`.
- Recordings and other files in `out/` are not committed.
