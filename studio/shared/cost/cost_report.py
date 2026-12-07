"""Token usage and list-price cost of the Claude Code sessions run in this repository.

Claude Code writes a transcript of each session under ~/.claude/projects/. Each
model response in a transcript has the model id and the token counts that the
API reported: uncached input, cache writes (5-minute and 1-hour), cache reads
and output. This script adds these counts up for the sessions whose working
directory is inside the repository, including their subagents, and prices them
with the rates in prices.json.

The result is the list price of the tokens. An account billed through the API
is charged this amount at standard rates. A subscription account is not
charged per token, so for it the figure is an equivalent.

Usage: python3 studio/shared/cost/cost_report.py                  # totals by model
       python3 studio/shared/cost/cost_report.py --turns          # also one row per user prompt
       python3 studio/shared/cost/cost_report.py --since 2026-12-03T14:00
       python3 studio/shared/cost/cost_report.py --dir /path/of/another/project
"""
import argparse
import bisect
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ["input", "cache_write_5m", "cache_write_1h", "cache_read", "output"]
# Text that Claude Code stores as a user line but that the user did not type.
NOT_A_PROMPT = ("<task-notification", "<system-reminder", "<local-command", "<command-", "Caveat:",
                "This session is being continued")


def config_dir():
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def session_files(root):
    """Main transcripts whose working directory is inside root."""
    found = []
    for f in sorted((config_dir() / "projects").glob("*/*.jsonl")):
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"cwd"' not in line:
                    continue
                try:
                    cwd = json.loads(line).get("cwd")
                except ValueError:
                    continue
                if cwd:
                    if inside(cwd, root):
                        found.append(f)
                    break
    return found


def read(session):
    """Responses (by message id) and user prompts of a session and its subagents."""
    responses, prompts = {}, []
    files = [(session, False)] + [(f, True) for f in sorted(session.with_suffix("").rglob("*.jsonl"))]
    for f, sub in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"usage"' not in line and '"type":"user"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                m = d.get("message") or {}
                ts = d.get("timestamp", "")
                if d.get("type") == "assistant" and isinstance(m.get("usage"), dict):
                    u = m["usage"]
                    if m.get("model", "").startswith("<"):   # placeholder lines, no API call
                        continue
                    write = u.get("cache_creation_input_tokens") or 0
                    w1h = (u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0
                    # A response is written once per content block with the same usage.
                    responses[m.get("id") or d.get("uuid")] = dict(
                        ts=ts, model=m.get("model", "unknown"), sub=sub, speed=u.get("speed") or "standard",
                        input=u.get("input_tokens") or 0, cache_write_5m=write - w1h, cache_write_1h=w1h,
                        cache_read=u.get("cache_read_input_tokens") or 0, output=u.get("output_tokens") or 0,
                        searches=(u.get("server_tool_use") or {}).get("web_search_requests") or 0)
                elif (d.get("type") == "user" and not sub and not d.get("isMeta") and not d.get("isSidechain")
                      and "toolUseResult" not in d):
                    c = m.get("content")
                    if isinstance(c, list):
                        c = " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                    text = " ".join((c or "").split()) if isinstance(c, str) else ""
                    if text and not text.startswith(NOT_A_PROMPT):
                        prompts.append((ts, text))
    return responses, prompts


def rates_for(model, prices):
    """Rates of a model id; an id may end in a date or a bracketed option."""
    best = None
    for name in prices:
        rest = model[len(name):]
        if model.startswith(name) and re.fullmatch(r"(-\d{8})?(\[.*\])?", rest):
            if best is None or len(name) > len(best):
                best = name
    return prices.get(best)


def usd(r, prices):
    p = rates_for(r["model"], prices)
    if p is None or r["speed"] != "standard":
        return None
    return sum(r[k] * p[k] for k in FIELDS) / 1e6


def add(total, r, cost):
    total["n"] += 1
    for k in FIELDS:
        total[k] += r[k]
    if cost is None:
        total["unpriced"] += 1
    else:
        total["usd"] += cost


def new_total():
    return dict(n=0, usd=0.0, unpriced=0, **{k: 0 for k in FIELDS})


def row(label, t, width):
    money = f"{t['usd']:10.2f}" + (" *" if t["unpriced"] else "")
    return (f"{label:<{width}} {t['n']:6d} {t['input']:10,d} {t['cache_write_5m']:11,d} {t['cache_write_1h']:11,d} "
            f"{t['cache_read']:13,d} {t['output']:10,d} {money}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(HERE.parents[2]), help="project folder of the sessions (default: this repository)")
    ap.add_argument("--since", default="", help="count responses from this UTC time on, for example 2026-12-03T14:00")
    ap.add_argument("--until", default="", help="count responses before this UTC time")
    ap.add_argument("--turns", action="store_true", help="also print one row per user prompt")
    ap.add_argument("--prices", default=str(HERE / "prices.json"))
    args = ap.parse_args()

    price_file = json.loads(Path(args.prices).read_text())
    prices = price_file["models"]
    sessions = session_files(args.dir)
    if not sessions:
        sys.exit(f"No Claude Code transcript with a working directory inside {args.dir} under {config_dir() / 'projects'}.")

    responses, prompts = {}, []
    for s in sessions:
        r, p = read(s)
        responses.update(r)
        prompts += p
    rs = sorted((r for r in responses.values()
                 if r["ts"] >= args.since and (not args.until or r["ts"] < args.until)), key=lambda r: r["ts"])
    if not rs:
        sys.exit("The transcripts have no model response in this period.")
    prompts.sort()

    by_model, by_turn, total = {}, {}, new_total()
    starts = [p[0] for p in prompts]
    for r in rs:
        cost = usd(r, prices)
        label = r["model"] + ("" if r["speed"] == "standard" else f" ({r['speed']})")
        add(by_model.setdefault(label, new_total()), r, cost)
        add(by_turn.setdefault(bisect.bisect_right(starts, r["ts"]) - 1, new_total()), r, cost)
        add(total, r, cost)

    print(f"Project folder   {os.path.realpath(args.dir)}")
    print(f"Sessions         {len(sessions)}")
    print(f"Responses        {total['n']} ({sum(r['sub'] for r in rs)} by subagents), "
          f"{rs[0]['ts'][:16]} to {rs[-1]['ts'][:16]} UTC")
    days = sorted({(rates_for(r["model"], prices) or {}).get("read_on", "") for r in rs} - {""})
    read_on = f", read on {' and '.join(days)}" if days else ""
    print(f"Rates            USD per million tokens, {price_file['source']}{read_on}\n")
    width = max(len(m) for m in list(by_model) + ["Model"])
    head = (f"{'Model':<{width}} {'calls':>6} {'input':>10} {'write 5m':>11} {'write 1h':>11} "
            f"{'cache read':>13} {'output':>10} {'USD':>10}")
    print(head)
    for m in sorted(by_model):
        print(row(m, by_model[m], width))
    print(row("Total", total, width))
    if total["unpriced"]:
        print(f"\n* {total['unpriced']} response(s) have no price: the model is not in {Path(args.prices).name}, "
              "or the response ran in fast mode, which has other rates. update_prices.py reads the current rates.")
    searches = sum(r["searches"] for r in rs)
    if searches:
        print(f"\nWeb searches by the API: {searches}. They are billed per search and are not in the total.")

    if args.turns:
        print(f"\n{'#':>3} {'start (UTC)':<16} {'calls':>6} {'writes':>10} {'cache read':>12} {'output':>9} {'USD':>8}  prompt")
        for i in sorted(by_turn):
            t = by_turn[i]
            ts, text = prompts[i] if i >= 0 else ("", "(before the first prompt)")
            print(f"{i + 1:3d} {ts[:16]:<16} {t['n']:6d} {t['cache_write_5m'] + t['cache_write_1h']:10,d} "
                  f"{t['cache_read']:12,d} {t['output']:9,d} {t['usd']:8.2f}  {text[:60]}")


if __name__ == "__main__":
    main()
