"""The numbers of a run as arrays that grow with it, so that drawing stays fast with 100,000 episodes. No Qt in here."""

from __future__ import annotations

from weakref import WeakKeyDictionary

import numpy as np

from polar.rundata import RunData

AXES = ("steps", "update", "time")
TEST = "test: "  # so begin the names of what was measured without exploration


class Table:
    """Columns of equal length. A column that appears late is filled up with nan."""

    def __init__(self) -> None:
        self.n, self.room = 0, 1024
        self.columns: dict[str, np.ndarray] = {}

    def add(self, row: dict[str, float]) -> None:
        if self.n == self.room:
            self.room *= 2
            for name, old in self.columns.items():
                self.columns[name] = np.full(self.room, np.nan)
                self.columns[name][: self.n] = old
        columns, n = self.columns, self.n
        for name, value in row.items():
            if value is None:
                continue
            if name not in columns:
                columns[name] = np.full(self.room, np.nan)
            columns[name][n] = value
        self.n += 1

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name][: self.n] if name in self.columns else np.full(self.n, np.nan)

    def cut(self, n: int) -> None:
        for column in self.columns.values():
            column[n : self.n] = np.nan
        self.n = n


class Columns:
    def __init__(self, run: RunData):
        self.metrics, self.episodes, self.tests = Table(), Table(), Table()
        self.ends: list[str] = []  # reasons, their numbers are in episodes["ended"]
        self._seen: list[tuple[int, dict | None]] = [(0, None)] * 3  # how many rows, and the last of them
        self.update(run)

    def update(self, run: RunData) -> None:
        for i, (rows, table, flat) in enumerate(((run.metrics, self.metrics, self._metric), (run.episodes, self.episodes, self._episode), (run.tests, self.tests, self._test))):
            seen, last = self._seen[i]
            if seen and (len(rows) < seen or rows[seen - 1] is not last):  # the list was read anew
                table.cut(0)
                seen = 0
            for k in range(seen, len(rows)):
                if rows[k].get("teacher"):
                    continue  # the starting gait walked there, not the policy
                u = rows[k].get("update", 0)
                if table.n and u < table["update"][-1]:  # the run went back to its last saved state
                    table.cut(int(np.searchsorted(table["update"], u)))
                table.add(flat(rows[k]))
            self._seen[i] = len(rows), rows[-1] if rows else None

    @staticmethod
    def _metric(row: dict) -> dict:
        return row.get("values", {}) | {"steps": row.get("steps"), "update": row.get("update"), "time": row.get("time")}

    @staticmethod
    def _test(row: dict) -> dict:
        return {TEST + n: v for n, v in row.get("values", {}).items()} | {"steps": row.get("steps"), "update": row.get("update"), "time": row.get("time")}

    @property
    def names(self) -> list[str]:
        """All curves there are."""
        return [n for n in (*self.metrics.columns, *self.tests.columns) if n not in AXES]

    def _episode(self, row: dict) -> dict:
        reason = row.get("ended") or ""
        if reason not in self.ends:
            self.ends.append(reason)
        out = {"steps": row.get("steps"), "update": row.get("update"), "return": row.get("return"), "length": row.get("length"), "ended": self.ends.index(reason)}
        for name, value in row.get("rewards", {}).items():
            out["reward: " + name] = value
        for name, value in row.get("measures", {}).items():
            out["measure: " + name] = value
        return out

    def x(self, axis: str, of_episodes: bool = False) -> np.ndarray:
        """Where the points stand: steps, updates, or hours since the first update."""
        if axis != "time":
            return (self.episodes if of_episodes else self.metrics)[axis]
        time = self.metrics["time"]
        if not len(time):
            return np.full(self.episodes.n if of_episodes else 0, np.nan)
        hours = (time - time[0]) / 3600
        return np.interp(self.episodes["update"], self.metrics["update"], hours) if of_episodes else hours

    def curve(self, metric: str, axis: str = "steps") -> tuple[np.ndarray, np.ndarray]:
        if metric.startswith(TEST):
            x, y = self.tests[axis], self.tests[metric]
            if axis == "time" and self.metrics.n:
                x = np.maximum(x - self.metrics["time"][0], 0) / 3600
            there = np.isfinite(y)
            return x[there], y[there]
        y = self.metrics[metric]
        there = np.isfinite(y)
        return (self.x(axis), y) if there.all() else (self.x(axis)[there], y[there])

    def last(self, metric: str) -> float | None:
        """The newest value of a metric."""
        y = self.metrics[metric]
        there = np.flatnonzero(np.isfinite(y[-50:]))
        return float(y[-50:][there[-1]]) if len(there) else None

    def recent(self, name: str, episodes: int = 50) -> float:
        """The mean of something over the last episodes, or nan."""
        values = self.episodes[name][-episodes:]
        values = values[np.isfinite(values)]
        return float(values.mean()) if len(values) else float("nan")

    def ends_lately(self, episodes: int = 200) -> dict[str, float]:
        """Share of each reason among the last episodes. An empty name means that time was up."""
        last = self.episodes["ended"][-episodes:]
        return {reason: float(np.mean(last == i)) for i, reason in enumerate(self.ends)} if len(last) else {}

    def spread(self, axis: str, pieces: int = 160) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Of the return of the episodes: where, and the borders within which 8 of 10 episodes are, with the middle one."""
        x, y = self.x(axis, True), self.episodes["return"]
        there = np.isfinite(y) & np.isfinite(x)
        x, y = x[there], y[there]
        n = len(y)
        if n < 10:
            return (np.empty(0),) * 4
        borders = np.unique(np.linspace(0, n, min(pieces, n // 10) + 1).astype(int))
        out = np.empty((len(borders) - 1, 4))
        for i, (a, b) in enumerate(zip(borders[:-1], borders[1:])):
            out[i] = (x[b - 1], *np.quantile(y[a:b], (0.1, 0.9, 0.5)))
        return tuple(out.T)


_known: WeakKeyDictionary[RunData, Columns] = WeakKeyDictionary()


def columns(run: RunData) -> Columns:
    """The arrays of a run, brought up to date."""
    if run in _known:
        _known[run].update(run)
    else:
        _known[run] = Columns(run)
    return _known[run]


def smooth(y: np.ndarray, width: int) -> np.ndarray:
    """The mean of `width` neighbours, half of them on each side, so that the curve does not lag behind. 0: as many as suit the length."""
    n = len(y)
    half = min(60, n // 80) if width == 0 else width // 2
    if half < 1 or n < 3:
        return y
    total = np.cumsum(np.insert(y, 0, 0.0))
    i = np.arange(n)
    half = np.minimum(half, np.minimum(i, n - 1 - i))  # fewer at the ends, as many on both sides
    return (total[i + half + 1] - total[i - half]) / (2 * half + 1)


def thin(x: np.ndarray, y: np.ndarray, most: int = 700) -> tuple[np.ndarray, np.ndarray]:
    """Fewer points that look the same: the lowest and highest of each piece."""
    n = len(x)
    if n <= most:
        return x, y
    size = n // (most // 2) + 1
    whole = n // size * size
    pieces = y[:whole].reshape(-1, size)
    starts = np.arange(0, whole, size)
    picks = np.sort(np.concatenate([starts + pieces.argmin(1), starts + pieces.argmax(1), [0, n - 1]]))
    return x[picks], y[picks]
