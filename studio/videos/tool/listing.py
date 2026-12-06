"""List the pieces, from the record and the script of each one.

    python video.py list            # the pieces of every pieces folder
    python video.py list --write    # write README.md in each pieces folder
    python video.py list --check    # fail when a README.md differs from the pieces

The kind, the status, the source and the data from outside git come from
piece.json. The words are counted in the narration of script.json. The
length, the date and the music level are the values that video.py record and
video.py levels wrote into piece.json after the last recording.

Standard library only.
"""
import argparse
import sys

import pieces
import settings as recording
from paths import shown

KIND = {"explainer": "Concept explainer", "short": "Short", "howto": "How-to on a guide",
        "walkthrough": "Site walkthrough"}
HEAD = """# Pieces in this folder

This file is written by `video.py list --write` from the `piece.json` and
the `script.json` of each piece, so it is not edited by hand. The words are
counted in the narration. The length and the date were measured on the
last recording. The music level is written by `video.py levels <piece>`,
so the column is empty for a piece whose recording has not been measured
with that command. A piece is recorded again with `video.py record <piece>`,
and section 2 of the guide describes the other commands.
"""


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def kind(piece, meta):
    label = KIND.get(meta.get("kind"), str(meta.get("kind")))
    if meta.get("kind") == "short":
        label += f" in the series `{piece.series}`" if piece.series else ", stand-alone"
    return label


def status(meta):
    text = str(meta.get("status", "")).capitalize()
    if meta.get("youtube"):
        text += f" (`{meta['youtube']}`)"
    if meta.get("reference"):
        text += ". Reference for look and feel"
    if meta.get("note"):
        text += f". {meta['note']}"
    return text


def rows(found):
    out = []
    for piece in found:
        meta = piece.meta()
        rec = meta.get("recorded", {})
        out.append({
            "piece": piece, "meta": meta, "kind": kind(piece, meta),
            "words": piece.words() if piece.script.exists() else "",
            "length": clock(rec["seconds"]) if rec.get("seconds") else "",
            "date": rec.get("date", ""),
            "music": f"{rec['music_db']:.1f} dB" if rec.get("music_db") is not None else "",
            "status": status(meta),
        })
    return out


def markdown(root, found):
    """The README.md of a pieces folder."""
    lines = [HEAD, "## List", "",
             "| Piece | Kind | Words | Length | Recorded | Music under the voice | Status |",
             "|---|---|---|---|---|---|---|"]
    for r in rows(found):
        link = r["piece"].folder.relative_to(root).as_posix()
        lines.append(f"| [`{r['piece'].id}`]({link}/) | {r['kind']} | {r['words']} | {r['length']} | {r['date']} | {r['music']} | {r['status']} |")
    lines += ["", "## Sources and data from outside git", "",
              "| Piece | Source | Data from outside git |", "|---|---|---|"]
    for r in rows(found):
        lines.append(f"| `{r['piece'].id}` | {r['meta'].get('source', '')} | {r['meta'].get('needs', '')} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py list")
    ap.add_argument("--write", action="store_true", help="write README.md in each pieces folder")
    ap.add_argument("--check", action="store_true", help="fail when a README.md differs from the pieces")
    args = ap.parse_args(argv)
    found = pieces.find_all()
    stale = 0
    for root in recording.folders()["pieces"]:
        here = [p for p in found if root in p.folder.parents]
        if args.write or args.check:
            path, text = root / "README.md", markdown(root, here)
            current = path.read_text(encoding="utf-8") if path.exists() else None
            if current == text:
                print(f"{shown(path)}: current, {len(here)} piece(s)")
            elif args.check:
                stale += 1
                print(f"{shown(path)}: differs from the pieces (video.py list --write)")
            else:
                path.write_text(text, encoding="utf-8")
                print(f"{shown(path)}: written, {len(here)} piece(s)")
            continue
        print(shown(root))
        for r in rows(here):
            print(f"  {r['piece'].id:<38} {r['meta'].get('kind', ''):<12} {r['words']:>4} words  {r['length']:>5}  "
                  f"{r['date']:<10}  {r['meta'].get('status', '')}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
