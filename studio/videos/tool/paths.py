"""Folders of the video tool and of the files that it takes from the repository."""
from pathlib import Path

TOOL = Path(__file__).resolve().parent
HOME = TOOL.parent
REPO = HOME.parents[1]
OUT = HOME / "out"
KIT = HOME / "kit"
TEMPLATES = HOME / "templates"
BRAND = REPO / "studio/shared/brand"


def shown(path):
    """A path as printed in a message: relative to the tool folder when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(HOME))
    except ValueError:
        return str(path)
