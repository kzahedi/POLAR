"""Where POLAR keeps its settings, and the door of its window: ~/.polar, or the folder in POLAR_HOME, with which a project has a POLAR of its own beside the usual one."""

import hashlib
import os
import tempfile
from pathlib import Path

LONGEST = 100  # bytes in the path of a socket; macOS allows 103


def home() -> Path:
    own = os.environ.get("POLAR_HOME")
    return Path(own).expanduser().absolute() if own else Path.home() / ".polar"


def root() -> str:
    """The folder for runs and videos if the settings name none: ~/POLAR, or POLAR_HOME itself, so that a project keeps everything in one place."""
    return str(home()) if os.environ.get("POLAR_HOME") else "~/POLAR"


def socket() -> Path:
    """What Claude and the window talk through."""
    path = home() / "window.sock"
    if len(os.fsencode(path)) <= LONGEST:
        return path
    return Path(tempfile.gettempdir()) / f"polar-{hashlib.sha1(os.fsencode(path)).hexdigest()[:12]}" / "window.sock"
