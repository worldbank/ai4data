"""Start a piece from a template folder.

    python video.py new land-tenure --kind explainer
    python video.py new chunk-size --kind short --series ai-applications
    python video.py new land-tenure --kind howto --pieces ~/team-videos

The command copies templates/<kind>/ to <pieces folder>/<name>/ (or to the
folder of the series), so the new piece has a record (piece.json), a script
(script.json) and, for a stage video, a stage (stage.html). A short in a
series gets the id of the series in its script. The name is the id of the
piece and the name of its recording, out/<name>.mp4.

Standard library only.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pieces
import settings as recording
from paths import TEMPLATES, shown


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
    script = folder / "script.json"
    spec = json.loads(script.read_text(encoding="utf-8"))
    if "series" in spec:
        # A short outside a series has no end screen for the next short and no "series" and "next" fields.
        if args.series:
            spec["series"] = args.series
        else:
            del spec["series"], spec["next"]
        script.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{shown(folder)}: {', '.join(sorted(p.name for p in folder.iterdir()))}")
    print(f"next: the facts and the outline (PROCESS.md), then video.py check {args.name}")


if __name__ == "__main__":
    main()
