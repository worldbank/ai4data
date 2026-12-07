# Studio

This folder has the utilities for producing training and knowledge
materials with an AI coding agent. A utility is the tool for one kind of
material, with its guide, its process document and its checks. The folder
`shared/` has the parts used by more than one utility. Two documents apply
to all of them: `GUIDELINES.md` and `CONTRIBUTING.md`.

## Contents

| Path | Content |
|---|---|
| `GUIDELINES.md` | The rules for all materials. Each rule is marked as required or as a default |
| `CONTRIBUTING.md` | The route from a review finding to a rule or a check, and the steps before a pull request |
| `videos/` | Video production: concept explainers, how-to videos, short explainers in a series, and site walkthroughs |
| `shared/brand/` | The colours, corner radii and font stacks as CSS tokens, with their check |
| `shared/style/` | The check of the writing rules |
| `shared/facts/` | The format of the fact sheet and its check |
| `shared/cost/` | The token usage and list-price cost of the agent sessions |

## Producing a piece

A person or an agent who is asked for a piece reads three documents before
starting, in this order:

1. `GUIDELINES.md`, for the rules that apply to every piece.
2. The guide of the utility (`videos/README.md`), for the setup, the rules
   of the format and the review checklist.
3. The process document of the utility (`videos/PROCESS.md`), for the first
   pass, the review rounds and the acceptance.

The list of pieces of the utility (`videos/pieces/README.md`) then gives
the reference piece, and the guide gives the command that builds it. A new piece is compared
with the reference piece for look and sound.

For a first video, `videos/QUICKSTART.md` goes through the setup and the
steps in order, with the commands and the expected result of each one.
The command `video.py steps <name>` of the video tool prints the steps of
a piece that are done and the commands of the next one. `videos/PRIMER.md`
is a practice on a finished short, with the result of each command.

For Claude Code, the skill in `.claude/skills/studio-video/` lists the same
documents and the order of the work. An agent without skills is given the
three documents above.

## Checks

The shared checks need the Python standard library only and run from the
root of the repository:

```
python3 studio/shared/style/check_style.py
python3 studio/shared/facts/check_facts.py
python3 studio/shared/brand/check_brand.py
```

The workflow `.github/workflows/studio-checks.yml` runs them on a pull
request that changes this folder. A utility also has checks that need its
own environment. For the video tool these are the commands `check`,
`review` and `levels` of `videos/video.py`. They need a browser, the voice model and `ffmpeg`, so they
run on the computer of the person who records and are not part of the
workflow.

A second workflow, `.github/workflows/studio-rates.yml`, compares the rates
of the cost report with their public sources once a week. It needs network
access, and `shared/cost/README.md` describes it.

## Parts of a utility

A utility is a folder `studio/<name>/` with the parts below. A new utility
is complete when it has each of them and one accepted reference piece.

| Part | Content | In `videos/` |
|---|---|---|
| Guide | The kinds of piece, the setup, the rules of the format and the review checklist | `README.md` |
| Process document | The roles, the first pass, the review rounds, the acceptance, and the rounds of the earlier pieces | `PROCESS.md` |
| Pieces | One folder per piece, with a record of its kind, its source, its status and the data that it needs from outside git. One piece is the reference | `pieces/<name>/` with `piece.json`; the reference is `pcn-explainer` |
| List of pieces | A table written from the records of the pieces by a command, with a check that fails when the table is out of date | `pieces/README.md`, written by `video.py list --write` |
| Templates | One complete piece folder for each kind of piece, copied by a command | `templates/`, copied by `video.py new` |
| Settings | A file with the default values, a local file outside git for one computer, and a place for the values of one piece | `settings.json`, `settings.local.json`, the `"settings"` object of a step script |
| Setup check | A command that tests the environment and builds each piece without its slow step | `video.py check` |
| Output checks | Commands that measure a finished piece against the targets of the guide | `video.py review`, `video.py levels` |
| Skill | A short file that tells an agent which documents to read and in which order | `.claude/skills/studio-video/SKILL.md` |

A utility takes the following from `shared/`:

- Its pages import `shared/brand/tokens.css` and take their colours from
  the tokens.
- Its text files are read by `shared/style/check_style.py`. A new file
  format needs a reader in that script.
- A piece with figures has a fact sheet in the format of `shared/facts/`.

The outputs of a utility (recordings, rendered pages, exports) stay out of
git. The list of pieces records how each output is built again.
