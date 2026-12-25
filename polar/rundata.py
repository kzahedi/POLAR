"""Reads the folder of a run, also while it is being written. No Qt in here."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Lines:
    """A file with one JSON object per line that somebody else is still writing."""

    def __init__(self, path: Path):
        self.path, self.at, self.again = path, 0, False

    def new(self) -> list[dict]:
        """What was added. `again` is True if the file became shorter, so that everything is read anew."""
        self.again = False
        try:
            with open(self.path, "rb") as f:
                f.seek(0, 2)
                if f.tell() < self.at:
                    self.at, self.again = 0, True
                f.seek(self.at)
                data = f.read()
        except FileNotFoundError:
            return []
        end = data.rfind(b"\n") + 1
        self.at += end
        lines = [line for line in data[:end].splitlines() if line.strip()]
        return json.loads(b"[" + b",".join(lines) + b"]")  # at once, so that all lines share their names; each with its own takes half as much memory again


class RunData:
    """All that is known about a run. Call refresh() now and then; it returns True if there is something new."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.config: dict = {}
        self.task: dict = {}  # TaskInfo as JSON
        self.method: dict = {}  # the description of the method: settings, losses, metrics
        self.status: dict = {}
        self.metrics: list[dict] = []
        self.episodes: list[dict] = []
        self.changes: list[dict] = []
        self.tests: list[dict] = []  # without exploration, every now and then
        self._files = {n: Lines(self.folder / f"{n}.jsonl") for n in ("metrics", "episodes", "changes", "tests")}
        self.refresh()

    @property
    def name(self) -> str:
        return self.folder.name

    def refresh(self) -> bool:
        new = False
        for name in ("config", "task", "method", "status"):
            try:
                value = json.loads((self.folder / f"{name}.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            if value != getattr(self, name):
                setattr(self, name, value)
                new = True
        for name, lines in self._files.items():
            more = lines.new()
            if lines.again:
                getattr(self, name).clear()
            if more or lines.again:
                getattr(self, name).extend(more)
                new = True
        return new

    def curve(self, metric: str) -> tuple[np.ndarray, np.ndarray]:
        """Steps and values of a metric."""
        points = [(m["steps"], m["values"][metric]) for m in self.metrics if m["values"].get(metric) is not None]
        a = np.array(points, float).reshape(-1, 2)
        return a[:, 0], a[:, 1]

    def policies(self) -> list[Path]:
        """Saved policies, the oldest first. "best.npz" and "last.npz" are not among them."""
        return sorted(p for p in (self.folder / "policies").glob("*.npz") if p.stem.isdigit())

    def recordings(self) -> list[Path]:
        """Episodes that were recorded step by step, the oldest first."""
        return sorted((self.folder / "recordings").glob("*.npz"))


def runs(folder: str | Path) -> list[Path]:
    """The runs in a folder, the newest first."""
    found = {}
    for p in Path(folder).glob("*/config.json"):
        try:
            found[p.parent] = json.loads(p.read_text()).get("created", "")
        except (FileNotFoundError, NotADirectoryError):
            continue  # it was renamed or put away just now
    return sorted(found, key=found.get, reverse=True)
