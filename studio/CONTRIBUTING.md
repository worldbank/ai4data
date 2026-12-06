# Contributing to the studio utilities

The repository's `CONTRIBUTING.md` describes how to clone the repository
and open a pull request. This document adds the steps for a change under
`studio/`: which kinds of change exist, how a review finding becomes a
change, and what a pull request shows.

## Kinds of change

| Change | Files | What the pull request shows |
|---|---|---|
| A new piece | One folder under the pieces folder of the utility, and the list of pieces written again | The source, the fact sheet if the piece has figures, and the result of the checks |
| A value for one computer or one piece | `settings.local.json`, or the settings of the piece | No pull request is needed for a local file. The settings of a piece come with the piece |
| A default | `settings.json`, `shared/brand/tokens.css`, or a rule in the guide of a utility | The finding behind the change, the regression piece before and after, and a row in the history table |
| A check or a helper | `shared/`, or the tool of a utility | The findings of the check on the existing pieces, with the number that are false |
| A required rule | `GUIDELINES.md`, section 1 | The reason, and the pieces that the rule would change |
| A new utility | `studio/<name>/` | The parts listed in `README.md`, and one accepted reference piece |

## From a finding to a change

A finding is a fault that a reviewer or a check found in a piece. The
process document of a utility describes how the finding is handled in the
piece. The steps below apply when the finding should also change the tool
or the rules.

1. Write the finding into the history table of the utility, with the date
   and in the words of the review. The table has no names of people.
2. Decide whether the finding could occur again in a later piece. If it
   could not, the correction of the piece is the whole change.
3. Choose the form of the change. A check is preferred, because it does
   not depend on a rule being read. A helper in the tool comes next, since
   it removes the step in which the fault was made. A rule in the guide is
   the form for a finding that neither can express.
4. Make the change and describe it in the document that a later writer
   will read: the guide for a rule, the README of the shared part for a
   check.

## Before a pull request

The shared checks run from the root of the repository:

```
python3 studio/shared/style/check_style.py
python3 studio/shared/facts/check_facts.py
python3 studio/shared/brand/check_brand.py
```

The style check has to report no error. A new warning in a changed file is
read, and the text is rewritten unless the form is intended.

A change of the video tool (the recorder, the stage kit, the settings or
the brand tokens) is also tested with the regression piece. The short
`how-search-ranks-passages` has this role because it is 87 seconds long and
needs no data from outside git. The commands run from `studio/videos/`:

```
.venv/bin/python video.py check
.venv/bin/python video.py record how-search-ranks-passages --trial
.venv/bin/python video.py levels how-search-ranks-passages
.venv/bin/python video.py review how-search-ranks-passages --recording
```

The `--trial` flag leaves the record of the piece unchanged. With the
standard settings the recording is about 87 seconds long and
`video.py levels` reports the music 24 to 25 dB under the voice in speech. The
pull request gives both numbers before and after the change. A change that
is meant to alter the picture also attaches the review sheets of the
scenes that changed.

## The pull request

- A pull request has one change. Its text gives the finding, the change
  and the evidence from the checks.
- Recordings and other outputs are not committed. A piece is built again
  from its folder with the commands of the guide.
- A change of the documents follows the writing rules of `GUIDELINES.md`,
  section 2.
- Files that their owner does not allow to be redistributed, and keys or
  tokens, are not committed.

## Owners

A change of a required rule needs the agreement of the maintainers of this
folder, because it applies to every team that uses the utilities. A change
of a default needs the evidence above. Publication on a shared channel,
such as the YouTube channel and the videos page of the site, stays with
the owner of that channel, and a pull request for a new piece does not
publish it.
