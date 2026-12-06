"""The pieces: one folder per video.

A piece is a folder with piece.json (the record of the video) and script.json
(the steps and the narration). A stage video also has stage.html. The name of
the folder is the id of the piece, and the recording is out/<id>.mp4.

A series is a folder with series.json (the plan) and one piece folder per
short. Pieces are looked for in pieces/ and in the other pieces folders of
the settings (README section 2), so that a team can keep videos outside this
repository and record them with the same tool.
"""
import json
import sys
from pathlib import Path

import settings as recording
from paths import shown

KINDS = ["explainer", "short", "howto", "walkthrough"]
STATUSES = ["draft", "recorded", "pilot", "accepted", "published"]


class Piece:
    def __init__(self, folder, series=None):
        self.folder = Path(folder)
        self.id = self.folder.name
        self.series = series
        self.script = self.folder / "script.json"
        self.record = self.folder / "piece.json"

    def meta(self):
        return json.loads(self.record.read_text(encoding="utf-8"))

    def spec(self):
        return json.loads(self.script.read_text(encoding="utf-8"))

    def file(self, name):
        """A file of the piece, or None when the piece does not have it."""
        path = self.folder / name
        return path if path.exists() else None

    def first_url(self):
        return next((s["url"] for s in self.spec()["steps"] if s.get("do") == "goto"), None)

    def words(self):
        return sum(len(s["say"].split()) for s in self.spec()["steps"] if s.get("say"))


def series_plans():
    """{series id: path of series.json} over all pieces folders."""
    found = {}
    for root in recording.folders()["pieces"]:
        for plan in sorted(root.glob("*/series.json")):
            found[plan.parent.name] = plan
    return found


def find_all():
    """All pieces, in the order of the folders. Folders whose name starts with _ or . are left out."""
    found = {}
    for root in recording.folders()["pieces"]:
        if not root.is_dir():
            sys.exit(f"pieces folder not found: {root}")
        for record in sorted(root.glob("*/piece.json")) + sorted(root.glob("*/*/piece.json")):
            folder = record.parent
            if any(part[0] in "_." for part in folder.relative_to(root).parts):
                continue
            series = folder.parent.name if (folder.parent / "series.json").exists() else None
            if folder.parent != root and series is None:
                continue
            if folder.name in found:
                sys.exit(f"two pieces have the id {folder.name}: {shown(found[folder.name].folder)} and {shown(folder)}")
            found[folder.name] = Piece(folder, series)
    return list(found.values())


def find(name):
    """The piece with this id, or the piece in this folder."""
    folder = Path(name)
    if (folder / "piece.json").exists():
        folder = folder.resolve()
        series = folder.parent.name if (folder.parent / "series.json").exists() else None
        return Piece(folder, series)
    for piece in find_all():
        if piece.id == str(name).strip("/"):
            return piece
    sys.exit(f"no piece \"{name}\" (video.py list shows the pieces)")


def update(piece, **fields):
    """Write fields into piece.json and return the record. A dict value is merged into the field."""
    meta = piece.meta()
    for key, value in fields.items():
        if isinstance(value, dict):
            meta[key] = {**meta.get(key, {}), **value}
        else:
            meta[key] = value
    piece.record.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta
