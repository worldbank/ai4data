# Cost report

`cost_report.py` adds up the tokens of the Claude Code sessions that worked
on a piece and prices them. Claude Code writes a transcript of each session
under `~/.claude/projects/`, and each model response in a transcript has the
model and the token counts returned by the API. The script reads these
counts for the sessions whose working directory is inside the repository,
with their subagents.

```
python3 studio/shared/cost/cost_report.py                    # totals by model
python3 studio/shared/cost/cost_report.py --turns            # also one row per prompt
python3 studio/shared/cost/cost_report.py --since 2026-12-03T14:00 --until 2026-12-03T18:00
python3 studio/shared/cost/cost_report.py --dir /path/of/another/folder
```

The script needs the Python standard library only. It reads the transcripts
on the local computer, so each person reports the sessions of their own
account. A session started in another folder, such as a second worktree of
the repository, is counted with `--dir` and the path of that folder.

## Reading the report

The report has one row per model with the uncached input, the cache writes
with a lifetime of 5 minutes and of 1 hour, the cache reads, the output, and
the cost in US dollars.

- The cost is a list price. An account billed through the API is charged
  this amount at standard rates. A subscription account is not charged per
  token, so the figure is an equivalent for it.
- A model that is not in `prices.json` and a response in fast mode are
  counted but not priced, and the report marks the total with `*`.
- Work that runs on the computer uses no tokens. For a video this is the
  narration, the music, the recording and the encoding.
- `--since` and `--until` restrict the report to a period, so the cost of
  one piece is the cost of the period in which the sessions worked on it.
  A session that worked on two pieces in the same period is not divided.

## Rates

`prices.json` has the rates in US dollars per million tokens. The file is a
snapshot, so the report prices the same sessions at the same cost until the
file is written again. Each model in the file has a `read_on` date, which is
the day of the last reading of its rates, and the report prints this date
with the source of the rates.

`update_prices.py` reads the current rates and compares them with the file.

```
python3 studio/shared/cost/update_prices.py            # compare, no file is changed
python3 studio/shared/cost/update_prices.py --write    # compare and write prices.json
```

The Claude API has no endpoint for prices. The script therefore reads two
public sources that need no key. The first is the
[pricing page](https://platform.claude.com/docs/en/about-claude/pricing) of
the Claude documentation, which is also served as Markdown. The second is
the [model list of OpenRouter](https://openrouter.ai/api/v1/models), a JSON
API that has the same five rates for each Claude model. The script takes the
rates of a model when both sources have the model and the five rates are
equal. This comparison catches a change in the format of the page, because
a table that is read wrongly no longer agrees with the list.

- When the two sources differ on a model, the script prints both values and
  the model keeps the rates already in the file. The pricing page is the
  reference in this case.
- A model whose rate depends on the size of the prompt is left out, because
  the report prices a model with one set of rates. Its responses are
  counted without a price.
- The rates are the standard rates. Fast mode and batch processing have
  other rates, and the file does not have them.
- A model that is no longer in the sources stays in the file with its
  earlier rates and its earlier date.
- The comparison ends with exit code 0 when the file has the current rates,
  1 when a rate differs, a model is new or the two sources differ on a
  model, and 2 when a source cannot be read.

The workflow `.github/workflows/studio-rates.yml` runs the comparison once a
week and on a pull request that changes this folder. A failed run means that
the file is behind the sources or that a source could not be read, and the
summary of the run has the table of the comparison. The file is then written
again with `--write` and the change goes into a pull request. The workflow
does not write the file, so a change of rates is read by a person before it
is committed.
