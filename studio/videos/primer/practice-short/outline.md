# Outline: The time of a step

Kind: stand-alone short, 60 to 90 seconds

Area on the title card: Implementation

Audience: A writer who makes a first video with the tool and has not written a step script yet.

Idea: A step of a video script stays on screen for its settle, its narration line and its pause, and `video.py timing` prints these times before a recording.

Source: Section 7 of the guide (`README.md`), `tool/narration.py`, and the output of `video.py timing practice-short`.

Worked example: The step script of this video. Step 2 has a settle of 0.8 s, a voice of 6.1 s and a pause of 0.35 s, which gives 7.3 s. Step 9 has a line of 5.1 s and an animation of about 7 s, and its `min` of 7.5 keeps the step for 8.3 s.

| # | Scene | Heading | Motion |
|---|---|---|---|
| 1 | Title card | | Silent |
| 2 | Context | A step has an action and a narration line | The lines of a step appear; the action travels to the stage, and the line to the voice and the subtitles |
| 3 | Mechanism | The time of a step has three parts | A time bar grows by the settle, the voice and the pause, with the time counted beside it |
| 4 | Mechanism | A step with a long animation | The bar of an animation passes the start of the next step; `min` moves that start to the right |
| 5 | Judgement | The timing command prints the time of each step | The output of the command fills a terminal; a marker moves to the expected length |
| 6 | Closing | | Silent |

Author: confirmed for the practice piece
