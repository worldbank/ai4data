"""Start a piece from a template folder.

    python video.py new land-tenure --kind explainer
    python video.py new chunk-size --kind short --series ai-applications
    python video.py new land-tenure --kind howto --pieces ~/team-videos

The command copies templates/<kind>/ to <pieces folder>/<name>/ (or to the
folder of the series), so the new piece has a record (piece.json), a script
(script.json), an outline (outline.md) and, for a stage video, a stage
(stage.html). The name is the id of the piece and the name of its recording,
out/<name>.mp4.

A short has two stages in its template. With --series the piece gets the
stage of a short in a series, and the command fills the series title, the
area, the part line, the title and the next short from series.json when the
plan has a short with this id. Without --series the piece gets the stage of
a stand-alone short, which has no series line and no next short.

Standard library only.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import listing
import pieces
import settings as recording
from paths import TEMPLATES, shown

LENGTH = {"explainer": "3 to 5 minutes", "short": "60 to 90 seconds, 150 to 230 words of narration"}


def edit(path, changes):
    text = path.read_text(encoding="utf-8")
    for old, new in changes.items():
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


def place(plan, name):
    """(part, k, short, next short) of a short in a series plan, or None when the plan does not have it."""
    order = [(part, k, short) for part in plan["parts"] for k, short in enumerate(part["shorts"], 1)]
    for i, (part, k, short) in enumerate(order):
        if short["id"] == name:
            return part, k, short, order[i + 1][2] if i + 1 < len(order) else None
    return None


def main(argv=None):
    kinds = sorted(p.name for p in TEMPLATES.iterdir() if p.is_dir())
    ap = argparse.ArgumentParser(prog="video.py new")
    ap.add_argument("name", help="id of the piece: lower-case letters, digits and hyphens")
    ap.add_argument("--kind", required=True, choices=kinds)
    ap.add_argument("--series", help="id of the series that a short belongs to")
    ap.add_argument("--pieces", type=Path, help="pieces folder for the new piece (default: pieces/ of the tool)")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", args.name):
        sys.exit(f"\"{args.name}\" is not a piece id: use lower-case letters, digits and hyphens")
    if any(p.id == args.name for p in pieces.find_all()):
        sys.exit(f"a piece \"{args.name}\" exists: {shown(pieces.find(args.name).folder)}")
    if args.series:
        plans = pieces.series_plans()
        if args.series not in plans:
            sys.exit(f"no series \"{args.series}\" (series: {', '.join(plans) or 'none'})")
        parent = plans[args.series].parent
    else:
        parent = args.pieces.expanduser().resolve() if args.pieces else recording.folders()["pieces"][0]
        if parent not in recording.folders()["pieces"]:
            print(f"note: {parent} is not a pieces folder of the settings yet; add it to \"pieces\" in settings.local.json")
    folder = parent / args.name
    if folder.exists():
        sys.exit(f"{shown(folder)} exists")
    parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(TEMPLATES / args.kind, folder)
    shutil.copy(TEMPLATES / "outline.md", folder / "outline.md")
    script, stage, outline = folder / "script.json", folder / "stage.html", folder / "outline.md"
    spec = json.loads(script.read_text(encoding="utf-8"))
    kind, notes = listing.KIND[args.kind].lower(), []
    if (folder / "stage-standalone.html").exists():
        if args.series:
            (folder / "stage-standalone.html").unlink()
        else:
            (folder / "stage-standalone.html").replace(stage)
    if args.series:
        plan = json.loads(plans[args.series].read_text(encoding="utf-8"))
        spec["series"] = args.series
        kind = f"short in the series \"{plan['title']}\""
        found = place(plan, args.name)
        if found:
            part, k, short, after = found
            spec["title"] = short["title"]
            texts = {"SERIES TITLE": plan["title"], "· AREA": f"· {part['area']}",
                     "TITLE OF THE SHORT": short["title"], "Title of the short": short["title"],
                     "Part N · PART TITLE · K of M": f"Part {part['part']} · {part['title']} · {k} of {len(part['shorts'])}"}
            if after:
                spec["next"] = after["id"]
                texts["TITLE OF THE NEXT SHORT"] = after["title"]
            else:
                # The last short of a series has no next short on its end screen.
                del spec["next"]
                texts['  <div class="next"><span>Next in the series</span><b>TITLE OF THE NEXT SHORT</b></div>\n'] = ""
            edit(stage, texts)
            edit(outline, {"TITLE OF THE VIDEO": short["title"], "AREA OF THE HUB": part["area"],
                           "THE ONE IDEA OF THE VIDEO, in one sentence.": short["idea"]})
            notes.append(f"series.json has this short: part {part['part']}, {k} of {len(part['shorts'])}, \"{short['title']}\"")
        else:
            notes.append(f"series.json of {args.series} has no short \"{args.name}\": add it to the plan, "
                         "then fill the series texts of the stage by hand")
    elif "series" in spec:
        # A short outside a series has no "series" and "next" fields.
        del spec["series"], spec["next"]
        kind = "short, stand-alone"
    script.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    edit(outline, {"KIND LINE": f"{kind}, {LENGTH.get(args.kind, 'length agreed with the author')}"})
    print(f"{shown(folder)}: {', '.join(sorted(p.name for p in folder.iterdir()))}")
    for note in notes:
        print(f"note: {note}")
    print(f"next: `python3 video.py steps {args.name}` shows the steps of the process and the next one "
          "(QUICKSTART.md goes through a first video)")


if __name__ == "__main__":
    main()
