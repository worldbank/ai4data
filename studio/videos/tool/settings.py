"""Settings of the tool: the voice, the speaking rate, the music, and the folders.

The settings of a recording come from four places. A later place replaces the
value of an earlier one:

  1. settings.json         the defaults of the tool (README section 7)
  2. settings.local.json   the defaults of one computer; not in git
  3. "settings" in the script of a piece, for that video
  4. flags of video.py record, for one recording

The recorder writes the settings that it used to out/<id>/settings.json, and
video.py levels reads them from there, so a measurement uses the gain and
ducking of the recording.

The two settings files can also have three folders (README section 2). A
relative path starts at the folder of the tool:

  "pieces"     a list of folders with pieces, in addition to pieces/
  "external"   the folder served at /external/ (default: local/ of the repository)
  "img"        the folder served at /img/ (default: website/static/img)

The environment variable STUDIO_VIDEO_PIECES adds pieces folders for one
command, separated like the entries of PATH. The folder practice/ of the
tool is a pieces folder while it exists; `video.py primer` makes it for
the practice of PRIMER.md.

    .venv/bin/python video.py settings pcn-explainer    # the settings of a piece and the source of each
"""
import json
import os
import sys
from pathlib import Path

from paths import HOME, REPO

KEYS = {"voice": str, "speed": float, "music": bool, "music_level": float,
        "duck_threshold": float, "duck_ratio": float}
FOLDERS = {"pieces": list, "external": str, "img": str}
FILES = ("settings.json", "settings.local.json")


def _files():
    return [(name, json.loads((HOME / name).read_text())) for name in FILES if (HOME / name).exists()]


def folders():
    """The pieces folders, and the folders served at /external/ and /img/."""
    found = {"pieces": [HOME / "pieces"], "external": REPO / "local", "img": REPO / "website/static/img"}
    if (HOME / "practice").is_dir():
        # The copy of the practice short (video.py primer); the folder is not in git.
        found["pieces"].append(HOME / "practice")
    for name, layer in _files():
        for key in FOLDERS:
            value = layer.get(key)
            if value is None:
                continue
            if key == "pieces":
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    sys.exit(f"{name}: \"pieces\" must be a list of folders")
                found["pieces"] += [HOME / Path(v).expanduser() for v in value]
            elif not isinstance(value, str):
                sys.exit(f"{name}: \"{key}\" must be a folder")
            else:
                found[key] = HOME / Path(value).expanduser()
    for value in filter(None, os.environ.get("STUDIO_VIDEO_PIECES", "").split(os.pathsep)):
        found["pieces"].append(Path(value).expanduser().resolve())
    seen = []
    for root in found["pieces"]:
        if root.resolve() not in seen:
            seen.append(root.resolve())
    found["pieces"] = seen
    return found


def resolve(spec=None, flags=None):
    """Returns (settings, source of each setting) for the script of a piece and the flags given."""
    layers = [(name, {k: v for k, v in layer.items() if k not in FOLDERS}) for name, layer in _files()]
    layers.append(("script of the piece", (spec or {}).get("settings", {})))
    layers.append(("flag", {k: v for k, v in (flags or {}).items() if v is not None}))
    values, source = {}, {}
    for name, layer in layers:
        for key, value in layer.items():
            if key not in KEYS:
                sys.exit(f"{name}: unknown setting \"{key}\" (settings: {', '.join(KEYS)})")
            kind = KEYS[key]
            ok = isinstance(value, bool) if kind is bool else (
                isinstance(value, (int, float)) and not isinstance(value, bool) if kind is float else isinstance(value, str))
            if not ok:
                sys.exit(f"{name}: \"{key}\" must be a {'number' if kind is float else kind.__name__}, got {value!r}")
            values[key], source[key] = (float(value) if kind is float else value), name
    missing = [k for k in KEYS if k not in values]
    if missing:
        sys.exit(f"settings.json has no value for: {', '.join(missing)}")
    return values, source


def describe(values, source):
    return "\n".join(f"  {k:<15} {str(values[k]):<10} {source[k]}" for k in KEYS)


def main(argv=None):
    import pieces
    args = sys.argv[1:] if argv is None else argv
    print(describe(*resolve(pieces.find(args[0]).spec() if args else None)))
    found = folders()
    print("Folders")
    for root in found["pieces"]:
        print(f"  pieces          {root}")
    print(f"  /external/      {found['external']}\n  /img/           {found['img']}")


if __name__ == "__main__":
    main()
