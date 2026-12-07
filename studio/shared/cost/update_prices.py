"""Compare the rates in prices.json with two public sources, and write the current rates.

The Claude API has no endpoint for prices, so the script reads two public
sources that need no key:

  1. the pricing page of the Claude documentation, which is served as Markdown;
  2. the model list of OpenRouter, a JSON API with the rates of each model.

A rate is taken only when both sources have the model with one set of standard
rates and the five rates are equal. This guards against a change in the format
of the page and against a rate that the second source lists differently. A
model with rate tiers by prompt size is left out, because cost_report.py
prices a model with one set of rates.

Without --write the script prints the comparison and changes no file. It
exits with 0 when prices.json has the current rates, with 1 when a rate
differs or a model is new, and with 2 when a source cannot be read.

Usage: python3 studio/shared/cost/update_prices.py            # compare
       python3 studio/shared/cost/update_prices.py --write    # compare and write prices.json
"""
import argparse
import email.utils
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ["input", "cache_write_5m", "cache_write_1h", "cache_read", "output"]
PAGE = "https://platform.claude.com/docs/en/about-claude/pricing.md"
LIST = "https://openrouter.ai/api/v1/models"
SOURCE = "standard rates of platform.claude.com/docs/en/about-claude/pricing, equal to openrouter.ai/api/v1/models"
# Words of the column headers of the pricing table, in the order of FIELDS.
COLUMNS = ["base input", "5m cache", "1h cache", "cache hit", "output"]
# Keys of the OpenRouter pricing object, in the order of FIELDS (USD per token).
LIST_KEYS = ["prompt", "input_cache_write", "input_cache_write_1h", "input_cache_read", "completion"]


def fetch(source):
    """Text of a URL or a saved file, with the UTC date of the reading ('' for a file)."""
    if not source.startswith("https://"):
        return Path(source).read_text(encoding="utf-8"), ""
    request = urllib.request.Request(source, headers={"User-Agent": "studio-cost-update/1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8")
        stamp = response.headers.get("Date", "")
    day = email.utils.parsedate_to_datetime(stamp).strftime("%Y-%m-%d") if stamp else ""
    return text, day


def number(value):
    value = round(float(value), 6)
    return int(value) if value == int(value) else value


def page_rates(text):
    """Rates of the first pricing table of the page: {model id: [rates of each row]}."""
    rows, cols = {}, None
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cols is None:
            head = [c.lower() for c in cells]
            if line.startswith("|") and all(any(w in c for c in head) for w in COLUMNS):
                cols = [next(i for i, c in enumerate(head) if w in c) for w in COLUMNS]
            continue
        if not line.startswith("|"):
            break
        name = re.match(r"Claude ([A-Za-z]+) ([0-9.]+)", cells[0])
        if not name:
            continue
        values = [re.search(r"\$([0-9.]+)", re.sub(r"<sup>.*?</sup>", "", cells[i])) for i in cols]
        if all(values):
            model = f"claude-{name.group(1).lower()}-{name.group(2).replace('.', '-')}"
            rows.setdefault(model, []).append({k: number(v.group(1)) for k, v in zip(FIELDS, values)})
    if cols is None:
        raise ValueError("the pricing table was not found on the page; its format may have changed")
    return rows


def list_rates(text):
    """Rates of the Claude models in the model list: {model id: rates, or None for rate tiers}."""
    rows = {}
    for m in json.loads(text)["data"]:
        if not m["id"].startswith("anthropic/claude-") or ":" in m["id"]:
            continue
        p = m.get("pricing", {})
        model = m["id"].split("/", 1)[1].replace(".", "-")
        if p.get("overrides") or any(k not in p for k in LIST_KEYS):
            rows[model] = None
        else:
            rows[model] = {k: number(float(p[key]) * 1e6) for k, key in zip(FIELDS, LIST_KEYS)}
    return rows


def compare(page, listed):
    """Models with equal rates in both sources, and the reason for each model left out."""
    agreed, left_out = {}, {}
    for model in sorted(set(page) | set(listed)):
        if model not in listed:
            left_out[model] = "on the pricing page only"
        elif model not in page:
            left_out[model] = "in the model list only"
        elif len(page[model]) > 1 or listed[model] is None:
            left_out[model] = "rate tiers by prompt size"
        elif page[model][0] != listed[model]:
            both = ", ".join(f"{k} {page[model][0][k]} and {listed[model][k]}" for k in FIELDS
                             if page[model][0][k] != listed[model][k])
            left_out[model] = f"THE SOURCES DIFFER (page and list): {both}"
        else:
            agreed[model] = listed[model]
    return agreed, left_out


def write(path, models):
    lines = [f"    {json.dumps(m)}: {json.dumps(models[m])}" for m in models]
    path.write_text('{\n  "source": ' + json.dumps(SOURCE) + ',\n  "models": {\n'
                    + ",\n".join(lines) + "\n  }\n}\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="write the rates that both sources agree on")
    ap.add_argument("--prices", default=str(HERE / "prices.json"))
    ap.add_argument("--page", default=PAGE, help="pricing page as Markdown: a URL or a saved file")
    ap.add_argument("--list", default=LIST, help="model list as JSON: a URL or a saved file")
    args = ap.parse_args()

    try:
        page_text, day = fetch(args.page)
        list_text, list_day = fetch(args.list)
        agreed, left_out = compare(page_rates(page_text), list_rates(list_text))
    except (OSError, ValueError, KeyError) as error:
        print(f"The rates could not be read: {error}\nNo file was changed.")
        sys.exit(2)
    day = day or list_day
    if not agreed:
        print("The two sources have no model with equal rates. No file was changed.")
        sys.exit(2)

    path = Path(args.prices)
    current = json.loads(path.read_text())["models"] if path.exists() else {}
    width = max(len(m) for m in list(agreed) + list(current) + list(left_out))
    print(f"{'Model':<{width}} {'input':>7} {'write 5m':>9} {'write 1h':>9} {'cache read':>11} {'output':>7}  prices.json")
    changes = 0
    result = {}
    for model, rates in agreed.items():
        old = current.get(model)
        if old is None:
            note = "new"
        elif any(old.get(k) != rates[k] for k in FIELDS):
            note = "changed: " + ", ".join(f"{k} was {old.get(k)}" for k in FIELDS if old.get(k) != rates[k])
        else:
            note = "same"
        changes += note != "same"
        print(f"{model:<{width}} " + " ".join(f"{rates[k]:>{w}}" for k, w in zip(FIELDS, [7, 9, 9, 11, 7])) + f"  {note}")
        read_on = day if day or note != "same" else old.get("read_on", "")
        result[model] = dict(rates, read_on=read_on) if read_on else dict(rates)
    kept = [m for m in current if m not in agreed]
    for model in kept:
        result[model] = current[model]

    differ = [m for m in left_out if "DIFFER" in left_out[m]]
    if left_out:
        print("\nModels without a rate from this reading:")
        for model, reason in left_out.items():
            tail = "; prices.json keeps its earlier rates" if model in current else ""
            print(f"  {model:<{width}} {reason}{tail}")
    for model in kept:
        if model not in left_out:
            print(f"  {model:<{width}} in neither source; prices.json keeps its earlier rates")

    print()
    if args.write:
        write(path, result)
        print(f"{path.name} written: {len(agreed)} model(s) read on {day or 'an unknown date'}, {changes} new or changed, "
              f"{len(kept)} kept from an earlier reading.")
    elif changes:
        print(f"{changes} model(s) are new or have other rates than {path.name}. Run the script with --write to write them.")
    else:
        print(f"{path.name} has the current rates of the {len(agreed)} model(s) that both sources agree on.")
    if differ:
        print(f"{len(differ)} model(s) have different rates in the two sources. The pricing page is the reference; "
              "read it before pricing a session of such a model.")
    sys.exit(1 if differ or (changes and not args.write) else 0)


if __name__ == "__main__":
    main()
