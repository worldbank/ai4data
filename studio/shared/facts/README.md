# Fact sheet check

A piece that shows figures keeps a fact sheet: a CSV file with one row per
fact, written before the piece and kept next to it. A reviewer compares the
rows with the source and does not need to read the piece to do so. The sheet
of a video is the file `facts.csv` in its piece folder,
`studio/videos/pieces/<name>/`.

| Column | Content |
|---|---|
| `Fact` | The statement as the piece will make it |
| `Value` | The figure with its unit and reference period, where the fact has one, as the source gives it before rounding |
| `Source` | The identifier of the dataset or document, or the command whose output has the value |
| `Place` | The table row, the paragraph, the page or the line of output where the fact appears |
| `Checked by` | The role of the person or agent who compared the row with the source. A writer who works alone enters their own role, for example "Agent that wrote the piece" |

The columns are those of recipe 2.2 of the explainer videos cookbook
(`cookbook/explainer-videos`).

`check_facts.py` reads the sheets and compares the figures of each piece
with its sheet.

```
python3 studio/shared/facts/check_facts.py                  # every facts.csv under studio/
python3 studio/shared/facts/check_facts.py SHEET
python3 studio/shared/facts/check_facts.py SHEET --text FILE   # compare another file
```

The script needs the Python standard library only. Its exit status is 1
when it finds an error.

| Finding | Level |
|---|---|
| The header differs from the five columns above | error |
| A row has an empty fact, source or place | error |
| Two rows have the same fact | error |
| A row has an empty `Checked by` cell | warning |
| A number of the piece is in no row of the sheet | warning |

For a video, the numbers of the piece are those of the narration and of the
text of its stage pages. A number passes when a row has it, or has a value
that rounds to it: 7.0 passes with 7.023 in the sheet. Counters such as
"Step 2 of 4" are left out. The remaining warnings need a reader, because a
year or a count in a sentence is sometimes no fact of the source.

The check has two limits. It does not read text that a script of a stage
page writes, so a figure drawn by a script is compared by the reviewer. It
also cannot tell whether a value in the sheet agrees with the source. That
comparison is the task recorded in `Checked by`.

The entry of a writer in `Checked by` records the first comparison. Rule 4
of `../../GUIDELINES.md` still asks for a comparison by a person who did
not write the piece before it is published.
