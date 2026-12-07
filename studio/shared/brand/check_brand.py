"""Compare the brand tokens with the theme of the site.

tokens.css follows the light theme in website/src/css/custom.css. This script
reads both files and reports each shared token whose value differs. It also
lists the colours written as literals in the files given on the command line,
since a utility is expected to take its colours from the tokens.

Usage: python3 studio/shared/brand/check_brand.py                  # tokens against the site
       python3 studio/shared/brand/check_brand.py studio/videos/pieces/pcn-explainer/stage.html
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SITE = ROOT / "website/src/css/custom.css"
# Token in tokens.css -> name of the same value in the site theme.
SAME = {
    "canvas": "canvas", "surface-1": "surface-1", "surface-2": "surface-2", "band": "band",
    "ink": "ink", "muted": "ink-muted", "subtle": "ink-subtle", "hairline": "hairline",
    "primary": "primary", "primary-subtle": "primary-subtle", "radius": "radius",
    "block": "ink-block", "block-text": "ink-block-text", "block-soft": "ink-block-text-soft",
}
DECL = re.compile(r"--([a-z0-9-]+)\s*:\s*([^;]+);")
HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")


def first_values(text):
    """First declaration of each custom property: the light theme comes first in both files."""
    values = {}
    for name, value in DECL.findall(text):
        values.setdefault(name, value.strip().lower())
    return values


def literals(path, tokens):
    """Hex colours in a file, with the token of the same value when there is one."""
    by_value = {}
    for name, value in tokens.items():
        by_value.setdefault(value, name)
    found = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for colour in HEX.findall(line):
            colour = colour.lower()
            if len(colour) == 4:  # #fff is #ffffff
                colour = "#" + "".join(c * 2 for c in colour[1:])
            found.setdefault(colour, []).append(n)
    return [(c, by_value.get(c), lines) for c, lines in sorted(found.items())]


def main():
    tokens = first_values((HERE / "tokens.css").read_text(encoding="utf-8"))
    site = first_values(SITE.read_text(encoding="utf-8"))
    problems = 0
    for name, other in SAME.items():
        if name not in tokens:
            print(f"error  tokens.css has no --{name}")
            problems += 1
        elif other not in site:
            print(f"error  {SITE.relative_to(ROOT)} has no --{other} (tokens.css --{name})")
            problems += 1
        elif tokens[name] != site[other]:
            print(f"error  --{name} is {tokens[name]} in tokens.css and --{other} is {site[other]} in the site theme")
            problems += 1
    print(f"{len(SAME)} shared tokens compared with the site theme: {problems} difference(s)")
    for arg in sys.argv[1:]:
        path = Path(arg)
        rows = literals(path, tokens)
        print(f"\n{path}: {len(rows)} colour(s) written as literals")
        for colour, token, lines in rows:
            where = ", ".join(str(n) for n in lines[:6]) + (" ..." if len(lines) > 6 else "")
            hint = f"same value as --{token}" if token else "no token has this value"
            print(f"  {colour}  line {where}  ({hint})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
