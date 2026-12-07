"""The video tool: one command for the pieces of this folder.

    .venv/bin/python video.py <command> [piece] [options]

    primer      copy the practice short of PRIMER.md to practice/
    new         start a piece from a template folder
    steps       show the steps of the process for a piece, and the next one
    list        list the pieces; --write writes the list of each pieces folder
    check       check the environment and play each piece without narration
    timing      read the narration and print the time of each step and the expected length
    review      contact sheets of the stage; --recording for the finished video
    record      record a piece: narration, browser recording, music, subtitles
    levels      measure the music against the voice in a recording
    series      check the shorts of a series against its plan
    thumbnail   render the thumbnail page of a piece
    publish     check the upload file of a piece; --upload sends it to YouTube
    settings    print the settings of a piece and the pieces folders
    authorize   make the YouTube token, once

A piece is given by its id (the name of its folder) or by the path of its
folder. README.md is the guide, QUICKSTART.md goes through a first video, and
PRIMER.md is a practice on a finished short; `video.py <command> --help` lists
the options of a command. The commands primer, list, new, steps and series
need the standard library only; the others need the environment of README
section 2. ffmpeg and ffprobe are taken from the folder .ffmpeg/bin next to
this file when it exists, then from the PATH, and then from the package
static-ffmpeg when it is installed in the environment.
"""
import importlib
import os
import shutil
import sys
from pathlib import Path

PLAIN = ("primer", "new", "steps", "list", "series")

COMMANDS = {"primer": "primer", "new": "newpiece", "steps": "steps", "list": "listing", "check": "check", "timing": "narration", "review": "review", "record": "record",
            "levels": "levels", "series": "series", "thumbnail": "thumbnail", "publish": "publish",
            "settings": "settings", "authorize": "authorize"}


def media(home):
    """Put ffmpeg and ffprobe on the PATH of this run when the computer has them in one of the two other places."""
    if (home / ".ffmpeg/bin").is_dir():
        os.environ["PATH"] = f"{home / '.ffmpeg/bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    try:
        import static_ffmpeg
    except ImportError:
        return
    # The package downloads both programs into its own folder at the first call.
    print("ffmpeg and ffprobe: from the package static-ffmpeg", file=sys.stderr, flush=True)
    static_ffmpeg.add_paths(weak=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if sys.argv[1] not in COMMANDS:
        sys.exit(f"unknown command \"{sys.argv[1]}\" (commands: {', '.join(COMMANDS)})")
    home = Path(__file__).resolve().parent
    # A line of output is written when it is printed, also into a log file or a pipe.
    sys.stdout.reconfigure(line_buffering=True)
    if sys.argv[1] not in PLAIN:
        media(home)
    sys.path.insert(0, str(home / "tool"))
    module = importlib.import_module(COMMANDS[sys.argv[1]])
    try:
        return module.main(sys.argv[2:])
    except BrokenPipeError:
        # The reader of the output closed it, as `| head` does.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    sys.exit(main())
