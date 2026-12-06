# Style check

`check_style.py` reads the text of a piece and reports the sentence forms
that the writing rules of `studio/GUIDELINES.md` exclude. It covers the forms
that a pattern can match. The other rules of the guidelines still need a
reader.

```
python3 studio/shared/style/check_style.py                      # everything under studio/
python3 studio/shared/style/check_style.py FILE_OR_FOLDER ...
python3 studio/shared/style/check_style.py --voice presenter training/session-02/slides
python3 studio/shared/style/check_style.py --strict FILE        # warnings fail as well
```

The script needs the Python standard library only. Its exit status is 1
when it finds an error outside the baseline.

## Text that is read

| File | Text |
|---|---|
| `.md`, `.mdx` | Prose and headings, and the `title`, `sidebar_label`, `description` and `summary` of the front matter. Code, comments and text in double quotes are left out |
| `.ipynb` | The Markdown cells |
| `.html` | The text of the page. Scripts and styles are left out, so text written by a script is not checked |
| `.json` | Files of the video tool: the narration in `say`, and titles, captions and descriptions |
| `.txt` | Each line, when the file is given by name |

A folder is read without `.venv`, `voices`, `out`, `node_modules`,
`examples` and `kit`.

## Rules

| Rule | Level | Forms |
|---|---|---|
| `antithesis` | error | `, not`, `rather than`, `instead of`, `not just`, `not merely`, `not simply`, `not only`, and a sentence that ends in `isn't.` or `doesn't.` |
| `intensifier` | error | `actually`, `simply`, `merely` |
| `second-person` | error | `you`, `your`, `yours`. The rule is off with `--voice presenter`, because a deck is written in the voice of its presenter |
| `pitch` | error | Openers and closers of promotional copy, such as `one place` and `so you can`, in headings and in description, summary and subtitle fields |
| `heading-tag` | error | A heading that is a statement with a tag after a comma, or that ends in `and what`, `with how` and similar. A serial list passes |
| `hedge` | warning | `say,` and `just` |
| `cadence` | warning | Forms of compressed prose, such as `what it`, `on the page`, `in its own way`, and `most of` |
| `verb` | warning | `names`, `holds`, `carries`, `declares` and `states` before a determiner |
| `em-dash` | warning | An em-dash |

An error is a form that the rules exclude. A warning is a candidate,
because its pattern also matches ordinary sentences, and the writer reads
each one. `--errors-only` hides the warnings and `--strict` makes them fail
the check.

## Baseline

`baseline.txt` lists the errors that were read and kept, one per line with
the file, the rule and the text. The entries so far are prompt text shown
on a stage, where the second person is the form of the prompt.
`--write-baseline` writes the current errors to the file. An entry is added
by hand or with that flag after the text has been read, and it is removed
when the text is rewritten.

## Changing a rule

The patterns are in the `RULES` list of the script. A new pattern is first
run on `studio/` and on one other folder of materials. The number of new
findings and the share that are false go into the pull request, so that a
reviewer can judge whether the pattern is an error or a warning.
