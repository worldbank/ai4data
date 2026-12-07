"""Make the practice piece of the primer.

    python video.py primer            # copy the practice short to practice/practice-short/
    python video.py primer --reset    # replace the copy, and remove its recording and review sheets
    python video.py primer --remove   # remove the copy with its recording and review sheets

PRIMER.md goes through the practice. The source is primer/practice-short/,
a finished stand-alone short on the timing of a step, with its fact sheet,
outline, narration and stage. The command copies it to practice/. That
folder is a pieces folder of the tool while it exists (tool/settings.py) and
is not in git, so the commands of the tool take the id practice-short, and
the practice changes no tracked file.

Standard library only.
"""
import argparse
import shutil
import sys

import pieces
from paths import HOME, OUT, shown

NAME = "practice-short"
SOURCE = HOME / "primer" / NAME
PRACTICE = HOME / "practice"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="video.py primer")
    ap.add_argument("--reset", action="store_true",
                    help="replace the practice copy, and remove its recording and review sheets")
    ap.add_argument("--remove", action="store_true",
                    help="remove the practice copy with its recording and review sheets")
    args = ap.parse_args(argv)
    folder = PRACTICE / NAME
    if folder.exists() and not (args.reset or args.remove):
        sys.exit(f"{shown(folder)} exists; `video.py steps {NAME}` shows its next step, "
                 "`video.py primer --reset` starts the practice again, and `video.py primer --remove` removes it")
    other = [p for p in pieces.find_all() if p.id == NAME and p.folder != folder]
    if other:
        sys.exit(f"a piece \"{NAME}\" exists outside the practice folder: {shown(other[0].folder)}")
    if args.reset or args.remove:
        # The list of the practice folder and the outputs belong to the copy that is replaced.
        removed = [p for p in (folder, PRACTICE / "README.md", OUT / NAME, *sorted(OUT.glob(f"{NAME}.*"))) if p.exists()]
        for path in removed:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        if removed:
            print("removed: " + ", ".join(shown(p) for p in removed))
    if args.remove:
        # An empty practice folder would stay a pieces folder of the tool.
        if PRACTICE.is_dir() and not any(PRACTICE.iterdir()):
            PRACTICE.rmdir()
        if not removed:
            print("no practice copy to remove")
        return
    PRACTICE.mkdir(exist_ok=True)
    shutil.copytree(SOURCE, folder)
    print(f"{shown(folder)}: {', '.join(sorted(p.name for p in folder.iterdir()))}")
    print(f"next: `.venv/bin/python video.py steps {NAME}` shows the steps that are done and the next one "
          "(PRIMER.md goes through the practice)")


if __name__ == "__main__":
    main()
