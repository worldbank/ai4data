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

`prices.json` has the rates in US dollars per million tokens and a `source`
line with the pricing page and the date on which the rates were read. The
rates are not updated by the script. When a model is added or a rate
changes, the rates are read again from the pricing page, and the date in
the `source` line is changed with them.
