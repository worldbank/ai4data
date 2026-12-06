"""The video tool: one command for the pieces of this folder.

    .venv/bin/python video.py <command> [piece] [options]

    new         start a piece from a template folder
    list        list the pieces; --write writes the list of each pieces folder
    check       check the environment and play each piece without narration
    review      contact sheets of the stage; --recording for the finished video
    record      record a piece: narration, browser recording, music, subtitles
    levels      measure the music against the voice in a recording
    series      check the shorts of a series against its plan
    thumbnail   render the thumbnail page of a piece
    publish     check the upload file of a piece; --upload sends it to YouTube
    settings    print the settings of a piece and the pieces folders
    authorize   make the YouTube token, once

A piece is given by its id (the name of its folder) or by the path of its
folder. README.md is the guide; `video.py <command> --help` lists the options
of a command. The commands list, new and series need the standard library
only; the others need the environment of README section 2.
"""
import importlib
import sys
from pathlib import Path

COMMANDS = {"new": "newpiece", "list": "listing", "check": "check", "review": "review", "record": "record",
            "levels": "levels", "series": "series", "thumbnail": "thumbnail", "publish": "publish",
            "settings": "settings", "authorize": "authorize"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if sys.argv[1] not in COMMANDS:
        sys.exit(f"unknown command \"{sys.argv[1]}\" (commands: {', '.join(COMMANDS)})")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tool"))
    module = importlib.import_module(COMMANDS[sys.argv[1]])
    return module.main(sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
