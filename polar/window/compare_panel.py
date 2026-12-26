"""Compare: several runs in one picture, how well they do now, and what was set differently. Runs that differ only in their random numbers can be one line."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QListWidget, QListWidgetItem, QWidget

from polar.run import changes
from polar.rundata import RunData, runs
from polar.window import theme, words
from polar.window.columns import TEST, columns, smooth
from polar.window.learn_panel import SMOOTH
from polar.window.plots import Picture, Plot, Series, range_text
from polar.window.task_panel import LATELY, reached
from polar.window.widgets import Scroll, Segments, clear, column, row, text
from polar.window.work import background

MOST = len(theme.SERIES)


def _dot(colour: str) -> QIcon:
    picture = QPixmap(20, 20)
    picture.fill(Qt.GlobalColor.transparent)
    p = QPainter(picture)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(colour))
    p.drawEllipse(4, 4, 12, 12)
    p.end()
    picture.setDevicePixelRatio(2)
    return QIcon(picture)


def _group(folder: Path) -> str:
    """Runs that were made together with several random starts have the same."""
    try:
        return json.loads((folder / "config.json").read_text()).get("group", "")
    except (OSError, ValueError):
        return ""


@dataclass
class Shown:
    """One line of the picture and one column of the tables: a run, or several random starts of the same one."""

    name: str
    colour: str
    runs: list[RunData]


def together(runs: list[RunData], metric: str, axis: str, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The mean of a curve over several runs, the lowest and the highest, as far as all of them have come."""
    curves = [(x, y if metric.startswith(TEST) else smooth(y, width)) for x, y in (columns(r).curve(metric, axis) for r in runs)]
    if not all(len(x) for x, _ in curves):
        return (np.empty(0),) * 4
    begin, end = max(x[0] for x, _ in curves), min(x[-1] for x, _ in curves)
    places = np.unique(np.concatenate([x for x, _ in curves]))
    places = places[(places >= begin) & (places <= end)]
    every = np.array([np.interp(places, x, y) for x, y in curves])
    return places, every.mean(0), every.min(0), every.max(0)


def how_now(run: RunData) -> tuple[dict[str, float], str]:
    """How well a run does, by the names of metrics.jsonl, and what these numbers are: its newest test without exploration, or else its last training episodes."""
    if run.tests:
        t = run.tests[-1]
        return t["values"], f"test, update {t['update']:,}"
    data = columns(run)
    names = [n for n in data.episodes.columns if n.startswith("measure: ")]
    return {"return": data.recent("return", LATELY), "episode length": data.recent("length", LATELY)} | {n: data.recent(n, LATELY) for n in names}, "training" if data.episodes.n else "nothing yet"


def settings_of(run: RunData) -> dict[str, str]:
    """Everything that was set, by a name that a person understands."""
    c, method = run.config, run.config.get("method", {})
    out = {"Task": words.title(Path(c.get("task", {}).get("file", "")).stem), "Method": method.get("name", "")}
    out |= {words.title(n): words.exact(v) for n, v in method.get("settings", {}).items()}
    out |= {f"Task: {words.plain(n)}": words.exact(v) for n, v in c.get("task", {}).get("settings", {}).items()}
    out |= {f"Loss {n}": words.exact(t["weight"]) if t.get("on", True) else "off" for n, t in c.get("losses", {}).items()}
    out |= {f"Reward {n}": words.exact(w) for n, w in c.get("rewards", {}).items()}
    for o in changes.options(run.task or {}):
        value = changes.option(c, o["name"])
        name = words.option(o["name"])
        out[name[:1].upper() + name[1:]] = "as the robot file" if name == "solver iterations" and not value else words.exact(value)
    return out | {"Simulators": str(c.get("simulators", "")), "Seed": str(c.get("seed", ""))}


class Table(QWidget):
    """Rows by name, one column for each run. Fills in new texts without building everything again."""

    def __init__(self) -> None:
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(20)
        self.grid.setVerticalSpacing(5)
        self.shape, self.cells = None, {}

    def show_rows(self, heads: list[tuple[str, str]], rows: list[tuple[str, list[str], str]]) -> None:
        """heads: name and colour of each run, or no colour. rows: name, texts, and what stands behind them (a goal)."""
        shape = tuple(heads), tuple((r[0], r[2]) for r in rows)
        if shape != self.shape:
            self.shape, self.cells = shape, {}
            clear(self.grid)
            for i in range(self.grid.columnCount()):
                self.grid.setColumnStretch(i, 0)
            right = Qt.AlignmentFlag.AlignRight
            for j, (name, colour) in enumerate(heads, 1):
                short = name if len(name) <= 24 else name[:22] + "…"
                self.grid.addWidget(text((f"<span style='color:{colour}'>●</span> " if colour else "") + short, "small", tip=name), 0, j, right)
            for i, (name, cells, last) in enumerate(rows, 1):
                self.grid.addWidget(text(name), i, 0)
                for j in range(len(cells)):
                    self.cells[i, j] = text()
                    self.grid.addWidget(self.cells[i, j], i, j + 1, right)
                self.grid.addWidget(text(last, "muted"), i, len(heads) + 1)
            self.grid.setColumnMinimumWidth(0, 150)
            self.grid.setColumnStretch(len(heads) + 1, 1)
        for i, (_, cells, _) in enumerate(rows, 1):
            for j, value in enumerate(cells):
                if self.cells[i, j].text() != value:
                    self.cells[i, j].setText(value)


class ComparePanel(QWidget):
    title = "Compare"

    def __init__(self, actions=None, folder: Path | None = None):
        super().__init__()
        self.folder, self.run = folder, None
        self.known: dict[Path, RunData] = {}
        self.coming: set[Path] = set()
        self.colours: dict[Path, str] = {}  # those that are shown; a run keeps its colour as long as it is
        self.touched = False

        self.list = QListWidget()
        self.list.setFixedWidth(210)
        self.list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setStyleSheet("QListWidget::item { padding: 5px 2px; }")
        self.list.itemChanged.connect(self._ticked)
        self.count = text("", "small", wrap=True)
        self.which_metric = QComboBox()
        self.which_metric.setMinimumWidth(150)
        self.which_metric.setMaxVisibleItems(28)
        self.which_metric.currentIndexChanged.connect(lambda *_: self._draw(True))
        self.axis = Segments([("steps", "Steps"), ("update", "Updates"), ("time", "Time")], "steps")
        self.axis.setMinimumWidth(self.axis.sizeHint().width())
        self.axis.changed.connect(lambda *_: self._whole())
        self.smooth = QComboBox()
        self.smooth.addItems(SMOOTH)
        self.smooth.currentIndexChanged.connect(lambda *_: self._draw())
        self.joined = QCheckBox("Random starts as one line")
        self.joined.setToolTip("Runs that differ only in their random numbers: their mean, and a band from the lowest to the highest")
        self.joined.setChecked(True)
        self.joined.toggled.connect(lambda *_: (self._list(), self._draw(True)))
        self.joined.hide()
        self.view = None
        self.plot_place = column()
        self.plot: Plot | None = None
        self.now, self.different = Table(), Table()
        self.now_head = text("", "muted", wrap=True)
        self.same = text("", "muted")
        page = Scroll(margins=(24, 0, 24, 24), gap=8)
        page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)  # many runs are wide
        inner = page.inner
        inner.addLayout(self.plot_place)
        for part in (16, text("How they do now", "heading"), self.now_head, self.now, 16, text("What was set differently", "heading"), self.same, self.different):
            inner.addSpacing(part) if isinstance(part, int) else inner.addWidget(part)
        inner.addStretch(1)
        self.first, self.second = row(self.which_metric, self.axis, self.smooth, None, gap=theme.GAP), row(None, gap=theme.GAP)
        bar = column(self.first, self.second, gap=0, margins=(24, 12, 24, 10))
        side = column(text("Runs", "strong"), self.joined, self.list, self.count, gap=8, margins=(24, 18, 0, 16))
        right = column(bar, page, gap=0)
        both = row(gap=0)
        both.addLayout(side)
        both.addLayout(right, 1)
        self.setLayout(both)

    def resizeEvent(self, event) -> None:
        """In a small window the list is narrower, and what does not fit beside the axis goes below it."""
        super().resizeEvent(event)
        small = self.width() < 860
        self.list.setFixedWidth(150 if small else 210)
        wanted = self.second if small else self.first
        if wanted.indexOf(self.smooth) < 0:
            (self.first if small else self.second).removeWidget(self.smooth)
            wanted.insertWidget(wanted.count() - 1, self.smooth)
            self.second.setContentsMargins(0, 8 if small else 0, 0, 0)

    def show_run(self, run: RunData | None) -> None:
        self.run = run
        if run:
            self.known[run.folder] = run
            if not self.touched:
                self.colours = {}
            if run.folder not in self.colours and len(self.colours) < MOST:
                self._give_colour(run.folder)
            if not self.touched and self.folder:  # at first: the newest other run of the same task
                group = run.config.get("group")
                alike = [p for p in reversed(runs(self.folder)) if group and p != run.folder and _group(p) == group]
                for p in alike:
                    self._show(p)
                other = None if alike else next((p for p in runs(self.folder) if p != run.folder and self._same_task(p)), None)
                if other:
                    self._show(other)
        self.refresh()

    def _same_task(self, folder: Path) -> bool:
        try:
            config = json.loads((folder / "config.json").read_text())
        except (OSError, ValueError):
            return False
        return config.get("task", {}).get("file") == self.run.config.get("task", {}).get("file")

    def _give_colour(self, folder: Path) -> None:
        self.colours[folder] = next(c for c in theme.SERIES if c not in self.colours.values())

    def _show(self, folder: Path) -> None:
        if len(self.colours) >= MOST:
            return
        self._give_colour(folder)
        if folder not in self.known and folder not in self.coming:
            self.coming.add(folder)

            def load() -> RunData:
                run = RunData(folder)
                columns(run)
                return run

            def then(run: RunData) -> None:
                self.coming.discard(folder)
                self.known[folder] = run
                self._list()
                self._draw()

            background(self, load, then, lambda _: self.coming.discard(folder))

    def _ticked(self, item: QListWidgetItem) -> None:
        folder, on = Path(item.data(Qt.ItemDataRole.UserRole)), item.checkState() == Qt.CheckState.Checked
        if on == (folder in self.colours):
            return
        self.touched = True
        if on:
            self._show(folder)
        else:
            del self.colours[folder]
        self._list()
        self._draw()

    def refresh(self) -> None:
        for folder, run in self.known.items():
            if folder in self.colours and run is not self.run:
                run.refresh()
        self._list()
        self._draw()

    def _list(self) -> None:
        found = runs(self.folder) if self.folder else [self.run.folder] if self.run else []
        self.colours = {p: c for p, c in self.colours.items() if p in found or self.run and p == self.run.folder}  # a run may have been renamed or put away
        one = {r.folder: s.colour for s in self._shown() for r in s.runs}  # those of one line have one colour
        shape = [(p, one.get(p, self.colours.get(p))) for p in found]
        if shape != getattr(self, "_listed", None):
            self._listed = shape
            self.list.blockSignals(True)
            self.list.clear()
            for p, colour in shape:
                item = QListWidgetItem(_dot(colour or theme.LINE), p.name)
                item.setData(Qt.ItemDataRole.UserRole, str(p))
                item.setToolTip(p.name)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if colour else Qt.CheckState.Unchecked)
                if not colour:
                    item.setForeground(QColor(theme.MUTED))
                self.list.addItem(item)
            self.list.blockSignals(False)
        self.count.setText(f"{MOST} is the most in one picture." if len(self.colours) >= MOST else "")

    def _shown(self) -> list[Shown]:
        singles = [Shown(self.known[f].name, c, [self.known[f]]) for f, c in self.colours.items() if f in self.known]
        groups: dict[str, list[Shown]] = {}
        for s in singles:
            if group := s.runs[0].config.get("group"):
                groups.setdefault(group, []).append(s)
        groups = {g: members for g, members in groups.items() if len(members) > 1}
        self.joined.setVisible(bool(groups))
        if not self.joined.isChecked():
            return singles
        out = []
        for s in singles:
            members = groups.get(s.runs[0].config.get("group"))
            if not members:
                out.append(s)
            elif s is members[0]:
                out.append(Shown(f"{s.runs[0].config['group']}, {len(members)} starts", s.colour, [m.runs[0] for m in members]))
        return out

    def _whole(self, view=None) -> None:
        self.view = view
        self._draw()

    def _draw(self, new_metric: bool = False) -> None:
        shown = self._shown()
        names = list(dict.fromkeys(n for s in shown for run in s.runs for n in ("return", *sorted(columns(run).names, key=str.lower))))
        if names != [self.which_metric.itemData(i) for i in range(self.which_metric.count())]:
            kept = self.which_metric.currentData() or "return"
            self.which_metric.blockSignals(True)
            self.which_metric.clear()
            for n in names:
                self.which_metric.addItem(words.title(n), n)
            self.which_metric.setCurrentIndex(max(0, self.which_metric.findData(kept)))
            self.which_metric.blockSignals(False)
            new_metric = True
        metric = self.which_metric.currentData() or "return"
        if new_metric or not self.plot:
            self._new_plot(metric, shown)
        axis, width = self.axis.value, SMOOTH[self.smooth.currentText()]
        series, right = [], 0.0
        for s in shown:
            if len(s.runs) > 1:
                x, y, low, high = together(s.runs, metric, axis, width)
                series.append(Series(s.name, s.colour, x, y, band=(low, high)))
            else:
                x, y = columns(s.runs[0]).curve(metric, axis)
                series.append(Series(s.name, s.colour, x, y if metric.startswith(TEST) else smooth(y, width)))
            right = max(right, float(x[-1]) if len(x) else 0.0)
        self.plot.draw(Picture(series, axis=axis, whole=(0.0, right or 1.0)), self.view)
        self._tables(shown)

    def _new_plot(self, metric: str, shown: list[Shown]) -> None:
        clear(self.plot_place)
        goal, usual, unit, says = (None, None), (None, None), "", ""
        for run in shown[0].runs[:1] if shown else ():
            for m in run.task.get("measures", []):
                if metric.removeprefix(TEST) == f"measure: {m['name']}":
                    goal, unit, says = tuple(m.get("goal") or goal), m.get("unit", ""), m.get("text", "")
            for m in run.method.get("metrics", []):
                if metric == m["name"]:
                    usual, unit, says = (m.get("low"), m.get("high")), m.get("unit", ""), m.get("text", "")
        note = f"goal {range_text(*goal)}" if any(g is not None for g in goal) else f"usual {range_text(*usual)}" if any(u is not None for u in usual) else ""
        self.plot = Plot(words.title(metric.split(": ", 1)[-1]), note, unit, usual, goal, 290, says)
        self.plot.pointed.connect(self.plot.show_values)
        self.plot.zoomed.connect(lambda a, b: self._whole((a, b)))
        self.plot.opened.connect(self._whole)  # a click shows everything again
        self.plot_place.addWidget(self.plot)

    def _tables(self, shown: list[Shown]) -> None:
        heads = [(s.name, s.colour) for s in shown]
        found = [[how_now(run) for run in s.runs] for s in shown]

        def cell(members: list[tuple[dict, str]], name: str, goal: tuple = (None, None)) -> str:
            """The value of a run, or the mean of several with the lowest and the highest."""
            values = [float(v) for given, _ in members if (v := given.get(name)) is not None and np.isfinite(v)]
            if not values:
                return words.number(None)
            middle = float(np.mean(values))
            sign = f"<span style='color:{theme.GOOD}'>✓</span> " if reached(middle, goal) else ""
            return sign + words.number(middle) + (f" <span style='color:{theme.MUTED}'>({words.number(min(values))} to {words.number(max(values))})</span>" if len(members) > 1 else "")

        rows = [("Measured in", ["<br>".join(dict.fromkeys(kind for _, kind in members)) for members in found], ""), ("Return", [cell(m, "return") for m in found], ""), ("Episode length", [cell(m, "episode length") for m in found], "steps")]
        for name, m in {m["name"]: m for s in shown for run in s.runs for m in run.task.get("measures", [])}.items():
            goal = tuple(m.get("goal") or (None, None))
            goes = range_text(*goal, m.get("unit", ""))
            rows.append((words.title(name), [cell(members, f"measure: {name}", goal) for members in found], f"goal {goes}" if goes else m.get("unit", "")))
        self.now.show_rows(heads, rows if shown else [])
        self.now_head.setText(self._says(shown))
        settings = [settings_of(s.runs[0]) | ({"Seed": ", ".join(str(r.config.get("seed", "")) for r in s.runs)} if len(s.runs) > 1 else {}) for s in shown]
        names = list(dict.fromkeys(n for s in settings for n in s))
        rows = [(n, [s.get(n, "–") for s in settings], "") for n in names if len({s.get(n, "–") for s in settings}) > 1]
        self.different.show_rows(heads, rows)
        self.different.setVisible(bool(rows))
        self.same.setText("" if rows else "Nothing: they have the same settings." if len(shown) > 1 else "Needs at least two different runs.")
        self.same.setVisible(not rows)

    @staticmethod
    def _says(shown: list[Shown]) -> str:
        """What the numbers are, and a warning if not all of them are the same."""
        runs = [r for s in shown for r in s.runs]
        if not runs:
            return "Tick the runs that you want to compare."
        tested, others = [r.name for r in runs if r.tests], [r.name for r in runs if not r.tests]
        training = f"the mean of the last {LATELY} training episodes, in which the policy also tries things at random"
        if not others:
            says = "The newest automatic test of each run, without random tries."
        elif not tested:
            says = f"No automatic tests here, so this is {training}."
        else:
            says = f"<span style='color:{theme.WARN}'>Not all are measured in the same way.</span> {', '.join(tested)}: the newest automatic test, without random tries. {', '.join(others)}: no tests, so it is {training}. That usually looks worse."
        return says + " ✓ means that the goal is reached."
