"""Check the text of training and knowledge materials against the writing rules.

The rules are in studio/GUIDELINES.md, section "Writing". This script finds
the sentence forms that can be matched by a pattern. It reads:

  .md, .mdx    prose and headings; code, front matter keys other than title
               and description, and text in double quotes are left out
  .ipynb       the Markdown cells, read as .md
  .html        the text of the page (a stage, a thumbnail); scripts and styles
               are left out, so text that a script writes is not checked
  .json        scripts, piece records, upload files and series plans of the
               video tool: the narration in "say", titles, captions,
               descriptions and notes
  .txt         every line, when the file is given by name

An error is a form that the rules exclude. A warning is a candidate that
needs a reader: the cadence patterns and the verbs also match ordinary
sentences. A line that keeps a form on purpose can be listed in a baseline
file (--baseline), one entry per line as printed by --write-baseline.

Usage: python3 studio/shared/style/check_style.py                 # everything under studio/
       python3 studio/shared/style/check_style.py studio/videos/pieces/pcn-explainer
       python3 studio/shared/style/check_style.py --voice presenter training/session-02/slides
       python3 studio/shared/style/check_style.py --strict FILE    # warnings fail as well

Exit status: 1 when there is an error outside the baseline, otherwise 0.
"""
import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASELINE = HERE / "baseline.txt"
# "data" and "rag-public" are the example data and scripts inside the pieces of the video tool.
SKIP_DIRS = {".venv", "voices", "out", "node_modules", "__pycache__", "data", "rag-public", "kit", ".git"}
# Suffixes read in a folder. A .txt file is read when it is given by name.
SUFFIXES = {".md", ".mdx", ".ipynb", ".html", ".json"}
# Keys of the video tool's JSON files whose value is not prose.
SKIP_KEYS = {"js", "url", "target", "speak", "run", "ring", "then_show", "thumbnail", "playlist",
             "published", "tags", "links", "settings", "do", "file", "video", "id", "next", "series"}
# JSON files of the video tool without "steps" or "parts" that have prose.
MATERIAL_FILES = {"piece.json", "youtube.json"}
HEADING_KEYS = {"title", "kicker", "label", "chapters"}
LEDE_KEYS = {"description", "about", "summary", "subtitle", "tagline", "lede", "idea"}

I = re.IGNORECASE
# (rule, level, scope, pattern, what to do). A unit of text is a heading, a lede (a description,
# summary or subtitle) or body text. Scope "heading" applies to headings, and scope "lede" to
# ledes and headings: "one place below the cut" is an ordinary phrase in body text.
RULES = [
    ("antithesis", "error", "all",
     re.compile(r", not |\brather than\b|\binstead of\b|\bnot just\b|\bnot merely\b|\bnot simply\b|\bnot only\b"
                r"|\bisn.t\.|\bdoesn.t\.", I),
     "state what the thing is or does"),
    ("intensifier", "error", "all", re.compile(r"\bactually\b|\bsimply\b|\bmerely\b", I),
     "remove the word"),
    ("hedge", "warning", "all", re.compile(r"\bsay,|\bjust\b", I),
     "remove the word unless it is a statement of time or fairness"),
    ("second-person", "error", "all", re.compile(r"\b(you|your|yours)\b", I),
     "name the actor or use the imperative"),
    ("pitch", "error", "lede",
     re.compile(r"\bone place\b|\beverything you\b|\beverything an\b|\byour starting point\b|\ball in one\b"
                r"|\bevery \S+(?: \S+){0,3} carries\b|\bso that you\b|\bso you can\b|\bnever needs?\b|\bin minutes\b", I),
     "say what the page or piece contains"),
    ("heading-tag", "error", "heading",
     re.compile(r", (and|with|but|so|then|because) |\b(and|with) (what|who|how|where|why|when|whether)\b", I),
     "a title names the thing; a serial list is fine"),
    ("cadence", "warning", "all",
     re.compile(r"\b(?:the|a|an) [a-z]+ (?:it|they) [a-z]+(?:s|ed)?\b|\bwhat (?:it|they) |\bthe same (?:way|on)\b"
                r"|\blooks? the same\b|\b(?:both|either case)\.|\bfollow\.|\brests on (?:two|three|four)\b"
                r"|\bin its own way\b|\btrades \S+(?: \S+){0,4} against\b|\bfor real\b|\bon the page\b"
                r"|\bsomething must\b|\b(?:most|many) (?:of|applications|people)\b|, [a-z]+ included\.", I),
     "write the sentence with a named subject and one idea"),
    ("verb", "warning", "all",
     re.compile(r"\b(?:names|holds|carries|declares|states) (?:the|a|an|its|their|each|every|that|which|what|how|where|whether)\b", I),
     "use the ordinary verb (lists, has, contains, sets, says)"),
    ("em-dash", "warning", "all", re.compile(r"—"),
     "use a period, colon or semicolon unless it is an aside"),
]


def is_serial_list(text, match):
    """'A, B, and C' is a list; 'A thing, with a tag' is not."""
    return match.group(0).startswith(",") and "," in text[:match.start()]


QUOTED = re.compile(r'"[^"\n]{0,300}"|“[^”\n]{0,300}”')
INLINE = re.compile(r"`[^`\n]*`")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def markdown_units(text, where=""):
    """(place, scope, text) for the prose lines and headings of a Markdown text."""
    lines = text.splitlines()
    i = 0
    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            m = re.match(r"^(title|sidebar_label|description|summary)\s*:\s*(.+)$", lines[i])
            if m:
                scope = "lede" if m.group(1) in ("description", "summary") else "heading"
                yield f"{where}{i + 1}", scope, m.group(2).strip().strip("\"'")
            i += 1
        i += 1
    fence = None
    comment = False
    block, first = [], 0

    def unit():
        """The lines of a paragraph, joined, so that a quotation or a phrase can cross a line break."""
        text = " ".join(block)
        del block[:]
        text = re.sub(r"<!--.*?-->|\{/\*.*?\*/\}", "", text)
        text = QUOTED.sub("QUOTE", INLINE.sub("CODE", LINK.sub(r"\1", text)))
        text = re.sub(r"</?[A-Za-z][^>]*>", "", text).strip()
        if not text:
            return None
        h = re.match(r"^#{1,6}\s+(.*)$", text)
        return (f"{where}{first}", "heading", h.group(1)) if h else (f"{where}{first}", "all", text)

    for n in range(i, len(lines)):
        s = lines[n].strip()
        code = False
        if fence:
            if s.startswith(fence):
                fence = None
            code = True
        elif re.match(r"^(```|~~~)", s):
            fence = s[:3]
            code = True
        elif comment:
            comment = "-->" not in s and "*/}" not in s
            code = True
        elif (s.startswith("<!--") and "-->" not in s) or (s.startswith("{/*") and "*/}" not in s):
            comment = True
            code = True
        elif lines[n].startswith("    ") and not block and not re.match(r"^\s*(?:[-*+]|\d+\.)\s", lines[n]):
            code = True  # an indented code block
        # A blank line, code, a heading, a table row or a list item ends the paragraph before it.
        starts = bool(re.match(r"^(#{1,6}\s|\||[-*+]\s|\d+\.\s|>)", s))
        if block and (code or not s or starts or block[0].startswith("#")):
            found = unit()
            if found:
                yield found
        if code or not s:
            continue
        if not block:
            first = n + 1
        block.append(s)
    if block:
        found = unit()
        if found:
            yield found


class PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.units, self.stack = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in ("br", "img", "meta", "link", "input", "hr"):
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass

    def handle_data(self, data):
        text = " ".join(data.split())
        if not text or "script" in self.stack or "style" in self.stack:
            return
        heading = any(t in ("h1", "h2", "h3", "h4", "title") for t in self.stack)
        self.units.append((str(self.getpos()[0]), "heading" if heading else "all", text))


def json_units(data, path=""):
    if isinstance(data, dict):
        for key, value in data.items():
            if key not in SKIP_KEYS:
                yield from json_units(value, f"{path}.{key}" if path else key)
    elif isinstance(data, list):
        for n, value in enumerate(data):
            yield from json_units(value, f"{path}[{n}]")
    elif isinstance(data, str) and " " in data:
        key = re.sub(r"\[\d+\]", "", path).rsplit(".", 1)[-1]
        yield path, "heading" if key in HEADING_KEYS else "lede" if key in LEDE_KEYS else "all", data


def units(path):
    """(place, scope, text) for the text of a file; None for a file that is not a material."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".md", ".mdx"):
        return list(markdown_units(text))
    if suffix == ".txt":
        return [(str(n), "all", line.strip()) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
    if suffix == ".html":
        parser = PageText()
        parser.feed(text)
        return parser.units
    if suffix == ".ipynb":
        found = []
        for n, cell in enumerate(json.loads(text).get("cells", []), 1):
            if cell.get("cell_type") == "markdown":
                found += markdown_units("".join(cell.get("source", [])), f"cell {n}, line ")
        return found
    if suffix == ".json":
        try:
            data = json.loads(text)
        except ValueError:
            return None
        material = isinstance(data, dict) and ("steps" in data or "parts" in data or path.name in MATERIAL_FILES)
        return list(json_units(data)) if material else None
    return None


def files(targets):
    for target in targets:
        target = Path(target)
        if target.is_file():
            yield target
            continue
        for path in sorted(target.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUFFIXES and not SKIP_DIRS & set(path.relative_to(target).parts[:-1]):
                yield path


def shown(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("targets", nargs="*", help="files or folders (default: studio/)")
    ap.add_argument("--voice", choices=["document", "presenter"], default="document",
                    help="presenter allows the second person, for slides and talks")
    ap.add_argument("--strict", action="store_true", help="a warning fails the check as well")
    ap.add_argument("--errors-only", action="store_true", help="do not print warnings")
    ap.add_argument("--baseline", default=str(BASELINE), help="file of accepted findings")
    ap.add_argument("--write-baseline", action="store_true", help="write the current errors to the baseline file")
    args = ap.parse_args()

    baseline_path = Path(args.baseline)
    accepted = set()
    if baseline_path.exists() and not args.write_baseline:
        accepted = {line.strip() for line in baseline_path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")}
    count = {"error": 0, "warning": 0, "accepted": 0}
    checked, entries, used = 0, [], set()
    for path in files(args.targets or [ROOT / "studio"]):
        found = units(path)
        if found is None:
            continue
        checked += 1
        for place, scope, text in found:
            for rule, level, rule_scope, pattern, advice in RULES:
                if rule_scope == "heading" and scope != "heading":
                    continue
                if rule_scope == "lede" and scope == "all":
                    continue
                if rule == "second-person" and args.voice == "presenter":
                    continue
                m = pattern.search(text)
                if not m or (rule == "heading-tag" and is_serial_list(text, m)):
                    continue
                # An entry is the file, the rule and the text, so it survives a change of line numbers.
                entry = f"{shown(path)}\t{rule}\t{text}"
                if level == "error":
                    entries.append(entry)
                if entry in accepted:
                    used.add(entry)
                    count["accepted"] += 1
                    continue
                count[level] += 1
                if level == "warning" and args.errors_only:
                    continue
                a = max(m.start() - 45, 0)
                excerpt = ("..." if a else "") + text[a:m.end() + 45] + ("..." if m.end() + 45 < len(text) else "")
                print(f"{shown(path)}:{place}: {level}: {rule}: \"{m.group(0).strip()}\" in \"{excerpt}\" ({advice})")
    if args.write_baseline:
        head = ("# Findings of check_style.py that were read and kept. One entry per line:\n"
                "# file, rule and text, separated by tabs. Remove an entry when its text is rewritten.\n")
        baseline_path.write_text(head + "\n".join(sorted(set(entries))) + "\n", encoding="utf-8")
        print(f"{len(set(entries))} entr(ies) written to {shown(baseline_path)}")
        return 0
    stale = accepted - used
    if stale and not args.targets:
        print(f"note: {len(stale)} baseline entr(ies) match no text any more and can be removed")
    print(f"{checked} file(s): {count['error']} error(s), {count['warning']} warning(s), "
          f"{count['accepted']} accepted in the baseline")
    return 1 if count["error"] or (args.strict and count["warning"]) else 0


if __name__ == "__main__":
    sys.exit(main())
