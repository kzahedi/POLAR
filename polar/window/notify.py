"""Messages of macOS when a run needs its person: it is finished, has a problem, or has levelled off. Only for what happens while the window is open."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject
from PySide6.QtGui import QGuiApplication

from polar import progress
from polar.commands import SETTINGS
from polar.run import changes
from polar.run.folder import read_json, write_json
from polar.rundata import Lines
from polar.window import words
from polar.window.work import background

LOOK = 60.0  # seconds between two looks at whether a run has levelled off
SAYS = {"finished": "{} is finished", "problem": "{} stopped because of a problem", "lost": "{} broke off"}
SCRIPT = ("on run argv", "display notification (item 2 of argv) with title (item 1 of argv)", "end run")  # the texts are handed over, never part of the script


def possible() -> bool:
    """Only on a Mac, and only for a window that a person can see. So a test never sends one."""
    return sys.platform == "darwin" and QGuiApplication.instance() is not None and QGuiApplication.platformName() == "cocoa" and shutil.which("osascript") is not None


def wanted(settings: Path | None = None) -> bool:
    """"notifications" in ~/.polar/settings.json; on if nothing is said."""
    return read_json(settings or SETTINGS).get("notifications", True) is not False


def want(on: bool, settings: Path | None = None) -> None:
    file = settings or SETTINGS
    now = json.loads(file.read_text()) if file.exists() else {}  # a file with a fault is not written over
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json(file, now | {"notifications": on})


def send(title: str, says: str) -> None:
    if possible():
        subprocess.run(["osascript", *(part for line in SCRIPT for part in ("-e", line)), title, says], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)


class _Curve:
    """As much of a run as is needed to see whether it has levelled off."""

    def __init__(self, folder: Path):
        self.folder, self.metrics, self.tests, self.changes = folder, [], [], []
        self.lines = {n: Lines(folder / f"{n}.jsonl") for n in ("metrics", "tests", "changes")}

    def level(self) -> tuple[dict | None, int]:
        """The level, and since which change it is one."""
        for name, lines in self.lines.items():
            new, kept = lines.new(), getattr(self, name)
            if lines.again:
                kept.clear()
            kept += new if name == "changes" else [{"update": r["update"], "values": {"return": r["values"].get("return")}} for r in new]
        return progress.of_run(self), progress.last_change(self.changes)


class Notifier(QObject):
    def __init__(self, parent: QObject | None = None, send: Callable[[str, str], None] = send):
        super().__init__(parent)
        self.send = send
        self.states: dict[Path, str] = {}
        self.doubtful: set[Path] = set()
        self.curves: dict[Path, _Curve] = {}
        self.told: set[tuple[Path, int]] = set()  # that it has levelled off since this change
        self.next, self.looking = 0.0, False

    def see(self, runs: list[tuple[Path, str]]) -> None:
        """All runs with their states, every time they were read. The first time a run is seen nothing is said about it."""
        now = dict(runs)
        for folder, state in runs:
            before = self.states.get(folder)
            if state == "lost" and before not in (None, "lost") and folder not in self.doubtful:
                self.doubtful.add(folder)  # a run that ends just now can look like this for a moment
                now[folder] = before
                continue
            self.doubtful.discard(folder)
            if before not in (None, state) and state in SAYS:
                self._tell(SAYS[state].format(folder.name), lambda f=folder: read_json(f / "status.json").get("message") or "")
        self.states = now
        working = [f for f, state in runs if state == "running"]
        self.curves = {f: c for f, c in self.curves.items() if f in working}
        if not self.looking and time.monotonic() >= self.next and working:
            self.looking = True
            background(self, lambda: self._levels(working), self._looked, lambda _: self._looked([]))

    def _tell(self, title: str, says: Callable[[], str]) -> None:
        background(None, lambda: self.send(title, says()) if wanted() else None)

    def _levels(self, working: list[Path]) -> list[tuple]:
        """Beside the window: which runs have levelled off, and whether this is the first look at them."""
        found = []
        for folder in working:
            first = folder not in self.curves
            curve = self.curves.get(folder) or _Curve(folder)
            level, since = curve.level()
            stops = changes.option(read_json(folder / "config.json"), "stop_when_level")  # then it is finished soon, which is told
            found.append((folder, curve, first, None if stops else level, since))
        return found

    def _looked(self, found: list[tuple]) -> None:
        self.looking, self.next = False, time.monotonic() + LOOK
        for folder, curve, first, level, since in found:
            self.curves[folder] = curve
            if level and (folder, since) not in self.told:
                self.told.add((folder, since))
                if not first:
                    says = f"Its return was {words.number(level['before'])} and is {words.number(level['now'])} after {level['updates']} more updates. It goes on until you stop it."
                    self._tell(f"{folder.name} has levelled off", lambda says=says: says)
