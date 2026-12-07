"""Check the fact sheet of a piece and compare the figures of the piece with it.

A fact sheet is a CSV file with one row per fact and the columns

    Fact, Value, Source, Place, Checked by

"Place" is where the fact is in the source (a page, a table cell, a command
and its output line), and "Checked by" is who compared the row with the
source. A sheet is kept in the folder of its piece: the sheet of
the video pieces/<name>/script.json is pieces/<name>/facts.csv.

The script reports as an error a wrong header, a row without a fact, a
source or a place, and two rows with the same fact. It reports as
a warning a row with an empty "Checked by" cell, and each number of the piece
that is in no row of the sheet, also after rounding. For a video, the piece is
the narration ("say" lines of script.json next to the sheet) and the text
of the stage pages that the script opens. Counters such as "Step 2 of 4" are left
out. A warning needs a reader, because a number can be a count or a year that
is no fact of the source. Text that a script of a stage page writes is not
read.

Usage: python3 studio/shared/facts/check_facts.py                  # every facts.csv under studio/
       python3 studio/shared/facts/check_facts.py studio/videos/pieces/<name>/facts.csv
       python3 studio/shared/facts/check_facts.py SHEET --text FILE   # compare another file

Exit status: 1 when there is an error, otherwise 0.
"""
import argparse
import csv
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COLUMNS = ["Fact", "Value", "Source", "Place", "Checked by"]
# A fact without a figure has no value, so the value cell may be empty.
REQUIRED = ["Fact", "Source", "Place"]
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w]|\.\d)")
COUNTER = re.compile(r"\b(?:step|part|scene|chapter)\s+\d+(?:\s+of\s+\d+)?", re.IGNORECASE)


class PageText(HTMLParser):
    """Text of a page by line, without scripts and styles."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style")

    def handle_data(self, data):
        text = " ".join(data.split())
        if text and not self.skip:
            self.lines.append((str(self.getpos()[0]), text))


def numbers(text):
    """Numbers of a text as strings without thousands separators."""
    found = []
    for raw in NUMBER.findall(COUNTER.sub(" ", text)):
        value = raw.replace(",", "").rstrip(".")
        if value:
            found.append(value)
    return found


def supported(value, sheet_numbers):
    """A narration number is supported by the same number or by a sheet number that rounds to it."""
    if value in sheet_numbers:
        return True
    decimals = len(value.split(".")[1]) if "." in value else 0
    target = float(value)
    for other in sheet_numbers:
        if "." in other and len(other.split(".")[1]) > decimals:
            if abs(round(float(other), decimals) - target) < 10 ** -(decimals + 3):
                return True
    return False


def page_text(path):
    parser = PageText()
    parser.feed(path.read_text(encoding="utf-8"))
    return [(path, place, text) for place, text in parser.lines]


def piece_text(path):
    """(file, place, text) of a step script with its stage pages, of a page, or of a text file."""
    if path.suffix == ".json":
        steps = json.loads(path.read_text(encoding="utf-8")).get("steps", [])
        found = [(path, f"steps[{n}].say", step["say"]) for n, step in enumerate(steps) if step.get("say")]
        pages = []
        for step in steps:
            url = str(step.get("url", "")).split("#")[0].split("?")[0]
            # A stage path is relative to the folder of the piece.
            page = path.parent / url
            if url.endswith(".html") and page.is_file() and page not in pages:
                pages.append(page)
                found += page_text(page)
        return found
    if path.suffix == ".html":
        return page_text(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    return [(path, str(n), line) for n, line in enumerate(lines, 1) if line.strip()]


def shown(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def check(sheet, text):
    errors = warnings = 0
    with open(sheet, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    name = shown(sheet)
    if not rows or [c.strip() for c in rows[0]] != COLUMNS:
        print(f"{name}:1: error: the header is not {', '.join(COLUMNS)}")
        return 1, 0
    seen, sheet_numbers = {}, set()
    for n, row in enumerate(rows[1:], 2):
        if not any(c.strip() for c in row):
            continue
        if len(row) != len(COLUMNS):
            print(f"{name}:{n}: error: {len(row)} cells in a row of {len(COLUMNS)} columns")
            errors += 1
            continue
        cells = dict(zip(COLUMNS, (c.strip() for c in row)))
        for column in REQUIRED:
            if not cells[column]:
                print(f"{name}:{n}: error: no {column.lower()} for \"{cells['Fact'] or 'this row'}\"")
                errors += 1
        if not cells["Checked by"]:
            print(f"{name}:{n}: warning: \"{cells['Fact']}\" has not been compared with its source")
            warnings += 1
        if cells["Fact"] in seen:
            print(f"{name}:{n}: error: the fact \"{cells['Fact']}\" is also in row {seen[cells['Fact']]}")
            errors += 1
        seen.setdefault(cells["Fact"], n)
        sheet_numbers.update(numbers(" ".join(row)))
    if text is None:
        # facts.csv belongs to script.json in the same folder; <name>.facts.csv to <name>.json.
        candidate = sheet.with_name("script.json" if sheet.name == "facts.csv" else sheet.name.replace(".facts.csv", ".json"))
        text = candidate if candidate.exists() and candidate != sheet else None
    figures = 0
    if text is not None:
        for source, place, line in piece_text(text):
            for value in numbers(line):
                figures += 1
                if not supported(value, sheet_numbers):
                    print(f"{shown(source)}:{place}: warning: {value} is in no row of {sheet.name}: \"{line[:90]}\"")
                    warnings += 1
    compared = ""
    if text is not None:
        where = "the narration and the stage text" if text.suffix == ".json" else shown(text)
        compared = f"; {figures} number(s) in {where} compared with the sheet"
    print(f"{name}: {len(seen)} fact(s), {errors} error(s), {warnings} warning(s){compared}")
    return errors, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sheets", nargs="*", help="fact sheets (default: every facts.csv under studio/)")
    ap.add_argument("--text", help="step script, page or text file to compare with one sheet")
    args = ap.parse_args()
    sheets = [Path(s) for s in args.sheets] or sorted((ROOT / "studio").rglob("*facts.csv"))
    if args.text and len(sheets) != 1:
        sys.exit("--text needs one fact sheet")
    errors = 0
    for sheet in sheets:
        errors += check(sheet, Path(args.text) if args.text else None)[0]
    if not sheets:
        print("no fact sheet found")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
