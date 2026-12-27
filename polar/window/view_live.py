"""What Live needs besides the shared views: the memory of the steps, and a simple picture of the pole."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget

from polar import drawn
from polar.rundata import RunData

from . import theme
from .view_model import Steps, discount, weights
from .view_parts import font, number

MOST = 100_000  # steps that are kept, more than half an hour


class Memory:
    """All steps since the start, as arrays that grow."""

    WIDE = {"observation": "observations", "action": "actions", "mean": "means", "spread": "spreads", "rewards": "rewards", "signals": "signals"}
    SINGLE = {"value": "values", "state": "states", "failed": "failed", "stopped": "stopped", "episode": "episodes", "step": "numbers"}

    def __init__(self, run: RunData):
        self.run, self.discrete = run, bool(run.task.get("discrete"))
        self.signal_names: list[str] = []
        self.arrays: dict[str, np.ndarray] = {}
        self.n = 0
        self.marks: list[tuple[int, str, bool]] = []  # number of the step, words, whether it is only the end of an episode

    def add(self, step: dict) -> None:
        row = {k: step.get(k) for k in (*self.WIDE, *self.SINGLE)}
        row["stopped"], row["value"] = bool(step["ended"]), np.nan if step["value"] is None else step["value"]
        if not self.arrays:
            for k, v in row.items():
                v = np.asarray(v, float)
                self.arrays[k] = np.zeros((1024, *v.shape), np.float32 if k in self.WIDE else float)
        if self.n == len(self.arrays["step"]):
            if self.n >= MOST:
                self.n //= 2
                self.arrays = {k: np.concatenate([a[-self.n :], np.zeros_like(a[: len(a) - self.n])]) for k, a in self.arrays.items()}
            else:
                self.arrays = {k: np.concatenate([a, np.zeros_like(a)]) for k, a in self.arrays.items()}
        for k, v in row.items():
            self.arrays[k][self.n] = v
        self.n += 1

    def last(self, most: int) -> Steps:
        part = {k: a[max(self.n - most, 0) : self.n] for k, a in self.arrays.items()}
        return Steps(self.run.task, part["observation"], part["action"], part["mean"], part["spread"], part["rewards"] * weights(self.run), part["value"], part["state"].astype(int),
                     part["signals"], self.signal_names, part["failed"].astype(bool), part["stopped"].astype(bool), discount(self.run))

    def events(self, most: int) -> list[tuple[int, str, bool]]:
        """The marks within the last steps, as places in them."""
        if not self.n:
            return []
        first = int(self.arrays["step"][max(self.n - most, 0)])
        return [(s - first, words, quiet) for s, words, quiet in self.marks if s >= first]

    def save(self, path: str | Path) -> None:
        """CSV with one line for each step. Rewards are not weighted."""
        names = lambda key: [x["name"] for x in self.run.task.get(key, [])]
        actions = names("actions")
        columns: list[tuple[list[str], np.ndarray]] = [(["step"], self.arrays["step"]), (["episode"], self.arrays["episode"]), (["expected return"], self.arrays["value"])]
        columns.append((names("rewards"), self.arrays["rewards"]))
        columns[-1] = ([f"reward {n}" for n in columns[-1][0]], columns[-1][1])
        columns.append((["action"] if self.discrete else [f"command {n}" for n in actions], self.arrays["action"]))
        columns.append(([f"{'probability' if self.discrete else 'mean'} {n}" for n in actions], self.arrays["mean"]))
        if not self.discrete:
            columns.append(([f"spread {n}" for n in actions], self.arrays["spread"]))
        columns.append(([f"observation {n}" for n in names("observations")], self.arrays["observation"]))
        columns.append(([f"signal {n}" for n in self.signal_names], self.arrays["signals"]))
        table = np.hstack([a[: self.n].reshape(self.n, -1) for _, a in columns])
        marks: dict[int, str] = {}
        for s, words, _ in self.marks:
            marks[s] = f"{marks[s]}; {words}" if s in marks else words
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow([n for some, _ in columns for n in some] + ["marks"])
            for line in table:
                out.writerow([f"{v:.6g}" for v in line] + [marks.get(int(line[0]) - 1, "")])


class PoleView(QWidget):
    """A pole on a cart, drawn from the observations."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.now = {"place": 0.0, "angle": 0.0, "track": 2.4, "push": 0.0}

    @staticmethod
    def fits(run: RunData) -> bool:
        return drawn.is_pole(run.task)

    def show_step(self, run: RunData, observation: np.ndarray, action) -> None:
        self.now = drawn.pole_now(run.task, observation, action)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        drawn.pole(p, w, h, **self.now)
        p.setFont(font(self, theme.SMALL))
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(0, h - 20, w, 16), Qt.AlignmentFlag.AlignCenter, f"{number(self.now['angle'])}°   {number(self.now['place'])} m")
