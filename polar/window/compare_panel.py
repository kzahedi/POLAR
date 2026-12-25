"""Compare: several runs in one picture, how well they do now, and what was set differently."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QComboBox, QGridLayout, QListWidget, QListWidgetItem, QWidget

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


def settings_of(run: RunData) -> dict[str, str]:
    """Everything that was set, by a name that a person understands."""
    c, method = run.config, run.config.get("method", {})
    out = {"Task": words.title(Path(c.get("task", {}).get("file", "")).stem), "Method": method.get("name", "")}
    out |= {words.title(n): words.exact(v) for n, v in method.get("settings", {}).items()}
    out |= {f"Task: {words.plain(n)}": words.exact(v) for n, v in c.get("task", {}).get("settings", {}).items()}
    out |= {f"Loss {n}": words.exact(t["weight"]) if t.get("on", True) else "off" for n, t in c.get("losses", {}).items()}
    out |= {f"Reward {n}": words.exact(w) for n, w in c.get("rewards", {}).items()}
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
        """heads: name and colour of each run. rows: name, texts, and what stands behind them (a goal)."""
        shape = tuple(heads), tuple((r[0], r[2]) for r in rows)
        if shape != self.shape:
            self.shape, self.cells = shape, {}
            clear(self.grid)
            for i in range(self.grid.columnCount()):
                self.grid.setColumnStretch(i, 0)
            right = Qt.AlignmentFlag.AlignRight
            for j, (name, colour) in enumerate(heads, 1):
                short = name if len(name) <= 18 else name[:16] + "…"
                self.grid.addWidget(text(f"<span style='color:{colour}'>●</span> {short}", "small", tip=name), 0, j, right)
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
        self.metric = QComboBox()
        self.metric.setMinimumWidth(220)
        self.metric.setMaxVisibleItems(28)
        self.metric.currentIndexChanged.connect(lambda *_: self._draw(True))
        self.axis = Segments([("steps", "Steps"), ("update", "Updates"), ("time", "Time")], "steps")
        self.axis.changed.connect(lambda *_: self._whole())
        self.smooth = QComboBox()
        self.smooth.addItems(SMOOTH)
        self.smooth.currentIndexChanged.connect(lambda *_: self._draw())
        self.view = None
        self.plot_place = column()
        self.plot: Plot | None = None
        self.now, self.different = Table(), Table()
        self.now_head = text("", "muted")
        self.same = text("", "muted")
        page = Scroll(margins=(24, 0, 24, 24), gap=8)
        inner = page.inner
        inner.addLayout(self.plot_place)
        for part in (16, text("How they do now", "heading"), self.now_head, self.now, 16, text("What was set differently", "heading"), self.same, self.different):
            inner.addSpacing(part) if isinstance(part, int) else inner.addWidget(part)
        inner.addStretch(1)
        bar = row(self.metric, self.axis, self.smooth, None, gap=theme.GAP)
        bar.setContentsMargins(24, 12, 24, 10)
        side = column(text("Runs", "strong"), self.list, self.count, gap=8, margins=(24, 18, 0, 16))
        right = column(bar, page, gap=0)
        both = row(gap=0)
        both.addLayout(side)
        both.addLayout(right, 1)
        self.setLayout(both)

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
        shape = [(p, self.colours.get(p)) for p in found]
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

    def _shown(self) -> list[tuple[RunData, str]]:
        return [(self.known[f], c) for f, c in self.colours.items() if f in self.known]

    def _whole(self, view=None) -> None:
        self.view = view
        self._draw()

    def _draw(self, new_metric: bool = False) -> None:
        shown = self._shown()
        names = list(dict.fromkeys(n for run, _ in shown for n in ("return", *sorted(columns(run).names, key=str.lower))))
        if names != [self.metric.itemData(i) for i in range(self.metric.count())]:
            kept = self.metric.currentData() or "return"
            self.metric.blockSignals(True)
            self.metric.clear()
            for n in names:
                self.metric.addItem(words.title(n), n)
            self.metric.setCurrentIndex(max(0, self.metric.findData(kept)))
            self.metric.blockSignals(False)
            new_metric = True
        metric = self.metric.currentData() or "return"
        if new_metric or not self.plot:
            self._new_plot(metric, shown)
        axis, width = self.axis.value, SMOOTH[self.smooth.currentText()]
        series, right = [], 0.0
        for run, colour in shown:
            x, y = columns(run).curve(metric, axis)
            series.append(Series(run.name, colour, x, y if metric.startswith(TEST) else smooth(y, width)))
            right = max(right, float(x[-1]) if len(x) else 0.0)
        self.plot.draw(Picture(series, axis=axis, whole=(0.0, right or 1.0)), self.view)
        self._tables(shown)

    def _new_plot(self, metric: str, shown: list) -> None:
        clear(self.plot_place)
        goal, usual, unit, says = (None, None), (None, None), "", ""
        for run, _ in shown[:1]:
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

    def _tables(self, shown: list[tuple[RunData, str]]) -> None:
        heads = [(run.name, colour) for run, colour in shown]
        data = [columns(run) for run, _ in shown]
        rows = [("Return", [words.number(d.recent("return", LATELY)) for d in data], ""), ("Episode length", [words.number(d.recent("length", LATELY)) for d in data], "steps")]
        measures = {m["name"]: m for run, _ in shown for m in run.task.get("measures", [])}
        for name, m in measures.items():
            goal, cells = tuple(m.get("goal") or (None, None)), []
            for d in data:
                value = d.recent(f"measure: {name}", LATELY)
                sign = f"<span style='color:{theme.GOOD}'>✓</span> " if reached(value, goal) else ""
                cells.append(sign + words.number(value))
            goes = range_text(*goal, m.get("unit", ""))
            rows.append((words.title(name), cells, f"goal {goes}" if goes else m.get("unit", "")))
        self.now.show_rows(heads, rows if shown else [])
        self.now_head.setText(f"Mean of the last {LATELY} episodes. ✓ means that the goal is reached." if shown else "Tick the runs that you want to compare.")
        settings = [settings_of(run) for run, _ in shown]
        names = list(dict.fromkeys(n for s in settings for n in s))
        rows = [(n, [s.get(n, "–") for s in settings], "") for n in names if len({s.get(n, "–") for s in settings}) > 1]
        self.different.show_rows(heads, rows)
        self.different.setVisible(bool(rows))
        self.same.setText("" if rows else "Nothing: they have the same settings." if len(shown) > 1 else "Needs at least two runs.")
        self.same.setVisible(not rows)
