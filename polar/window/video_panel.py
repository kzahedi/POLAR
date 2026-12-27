"""Video: which policies tell how the robot learned, how they are filmed, and the videos that are finished.

The work itself goes on in a process of its own, see polar/video_job.py. This tab only asks how far it is.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QProcess, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import QBoxLayout, QComboBox, QGridLayout, QLabel, QLineEdit, QProgressBar, QSizePolicy, QWidget

from polar.groups import groups, lessons, place, story
from polar.rundata import RunData, runs
from polar.window import theme, words
from polar.window.forms import NumberEdit
from polar.window.plots import Picture, Plot, Series
from polar.window.policy_panel import fill
from polar.window.widgets import Scroll, Segments, app_font, button, clear, column, row, rule, set_state, text
from polar.window.work import background

BUSY = ("starting", "filming", "drawing")
VIEWS = {"From the front": "front", "From the side": "side", "From above": "top", "From low down": "low"}
TURNS = {"Stands still": 0.0, "0.1": 0.1, "0.25": 0.25, "0.5": 0.5, "1": 1.0, "2": 2.0}  # how often the view from low down goes round the robot
STATES = {"waiting": "waits", "filming": "is filmed", "filmed": "filmed", "drawing": "is drawn", "finished": "ready"}
LETTERS = {"caption": 48, "explained": 88}  # as many as there is room for in the picture
AGAIN = 20.0  # seconds until the curve of a working run is worked out again
WIDE = 820  # pixels from which the settings and the preview fit side by side


class Together:
    """Runs that go on from each other, as one learning. Can be shown instead of a run."""

    ENDING = ", all runs"

    def __init__(self, name: str, folder: Path, lessons: list, read) -> None:
        self.group, self.name, self.folder, self.lessons = name, name + self.ENDING, folder / name, lessons
        self.runs = {lesson.run: read(lesson.run) for lesson in lessons}

    def total(self, run: Path, update: int) -> int | None:
        """An update of one of the runs, counted from the very first one."""
        return next((lesson.before + update for lesson in self.lessons if lesson.run == run), None)

    def curve(self) -> tuple[np.ndarray, np.ndarray, list[int]]:
        found = [(lesson, curve_of(run := self.runs[lesson.run], list(run.episodes))) for lesson in self.lessons]
        keep = [updates <= (np.inf if lesson.end is None else lesson.end) for lesson, (updates, *_) in found]
        policies = [lesson.before + p for lesson, (*_, saved) in found for p in saved if (p or not lesson.before) and (lesson.end is None or p <= lesson.end)]
        return np.concatenate([lesson.before + c[0][k] for (lesson, c), k in zip(found, keep)]), np.concatenate([c[1][k] for (_, c), k in zip(found, keep)]), policies


def curve_of(run: RunData, episodes: list[dict]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The same curve as in the video, and the updates whose policy is saved."""
    from types import SimpleNamespace

    from polar.video import curve

    return *curve(SimpleNamespace(episodes=episodes, config=run.config)), [int(p.stem) for p in run.policies()]


def length(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{int(seconds + 0.5) // 60}:{int(seconds + 0.5) % 60:02} min"


def bar() -> QProgressBar:
    b = QProgressBar()
    b.setTextVisible(False)
    b.setFixedHeight(4)
    b.setMaximum(1000)
    b.setStyleSheet(f"QProgressBar {{ background: {theme.LINE}; border: none; border-radius: 2px; }} QProgressBar::chunk {{ background: {theme.ACCENT}; border-radius: 2px; }}")
    return b


class Curve(Plot):
    """The learning curve, on which policies are picked. Those of the video have their number on it."""

    def __init__(self) -> None:
        super().__init__("Reward while learning", height=170)
        self.places = pg.ScatterPlotItem(size=20, pen=pg.mkPen(theme.BACKGROUND, width=2), brush=pg.mkBrush(theme.ACCENT))
        self.places.setZValue(40)
        self.canvas.addItem(self.places, ignoreBounds=True)
        self.numbers: list[pg.TextItem] = []

    def show_parts(self, places: list[tuple[int, float, float]]) -> None:
        """places: number, update and return."""
        self.places.setData([p[1] for p in places], [p[2] for p in places])
        for item in self.numbers:
            self.canvas.removeItem(item)
        self.numbers = []
        for number, x, y in places:
            item = pg.TextItem(str(number), color="#06262c", anchor=(0.5, 0.5))
            item.setFont(app_font(theme.SMALL, True))
            item.setZValue(41)
            item.setPos(x, y)
            self.canvas.addItem(item, ignoreBounds=True)
            self.numbers.append(item)


class VideoPanel(QWidget):
    title = "Video"

    def __init__(self, actions=None, folder: Path | None = None):
        super().__init__()
        self.actions, self.folder = actions, Path(folder or ".")
        self.run: RunData | None = None
        self.source: RunData | Together | None = None  # whose curve is shown; a part can come from any run
        self.known: dict[Path, RunData] = {}
        self.drafts: dict[Path, list[dict]] = {}  # the parts for each run, so that nothing typed is lost
        self.before: list[dict] | None = None
        self.curve: tuple[np.ndarray, np.ndarray, list[int]] = (np.empty(0), np.empty(0), [])
        self.view: tuple[float, float] | None = None
        self.drawn = 0.0
        self.now: dict = {}  # what is being made
        self.asking = self.beginning = self.ending = False
        self.shown: list | None = None
        self.looks: list = []  # the buttons Preview

        # The curve
        self.of = QComboBox()
        self.of.setMinimumWidth(170)
        self.of.setToolTip("A part can come from another run too")
        self.of.currentTextChanged.connect(self._choose_source)
        self.hint = text("", "small")
        self.whole = button("Show the whole run", "quiet", lambda: self._zoom(None))
        self.whole.hide()
        self.undo = button("Undo", "quiet", self._undo, "Brings back the parts as they were before")
        self.undo.hide()
        self.suggest = button("Suggest parts", "", self._suggest, "Picks policies that tell how the robot learned: before learning, the first progress, the first time to the end, a middle stage, the best")
        self.plot = Curve()
        self.plot.canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        self.plot.pointed.connect(self._point)
        self.plot.opened.connect(self._click)
        self.plot.zoomed.connect(lambda a, b: self._zoom((a, b)))
        self.at: float | None = None

        # The parts
        self.none = text("Click on the curve to add the policy of that moment, or let POLAR suggest the parts.", "muted", wrap=True)
        self.rows = QWidget()
        self.grid = QGridLayout(self.rows)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(6)

        # How it is made
        self.name, self.words = QLineEdit(), QLineEdit()
        self.words.setAccessibleName("Title")
        self.name.setAccessibleName("File name")
        self.kind = Segments([("3", "Three views"), ("1", "One view")], "3")
        self.kind.changed.connect(lambda *_: self._changed())
        self.views = [QComboBox() for _ in range(3)]
        for box, first in zip(self.views, VIEWS):
            box.addItems(list(VIEWS))
            box.setCurrentText(first)
            box.currentIndexChanged.connect(lambda *_: self._changed())
        for box, tip in zip(self.views, ("The large picture", "Small, on the left", "Small, on the right")):
            box.setToolTip(tip)
        self.turns = QComboBox()
        self.turns.addItems(list(TURNS))
        self.turns.setCurrentText("0.5")
        self.turns.setAccessibleName("Turns of the camera")
        self.turns.setToolTip("How often the view from low down goes round the robot in each part")
        self.turns.currentIndexChanged.connect(lambda *_: self._changed())
        self.seconds, self.slow, self.fps = NumberEdit(12.0, 3, 600), NumberEdit(1.0, 0.25, 8), NumberEdit(25, 1, 100, whole=True)
        for field, says in ((self.seconds, "Seconds for each part"), (self.slow, "Slow motion"), (self.fps, "Pictures per second")):
            field.setFixedWidth(64)
            field.setAccessibleName(says)
            field.edited.connect(self._changed)
        self.words.textEdited.connect(lambda *_: self._changed())
        self.name.textEdited.connect(lambda *_: self._changed())
        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        small = row(*self.views[1:], gap=8)
        lines = (("Title", self.words), ("File name", self.name), ("Views", kinds := row(self.kind, None)), ("Large picture", self.views[0]), ("Small pictures", small), ("Turns of the camera", around := row(self.turns, around_robot := text("round the robot in each part", "small"), None)),
                 ("Seconds for each part", row(self.seconds, text("at the usual speed", "small"), None)), ("Slow motion", row(self.slow, text("times slower", "small"), None)), ("Pictures per second", row(self.fps, None)))
        for i, (label, what) in enumerate(lines):
            head = text(label, "muted")
            form.addWidget(head, i, 0)
            if what is small:
                self.small = head
            if what is kinds:
                self.kinds = head
            if what is self.views[0]:
                self.large = head
            if what is around:
                self.around = (head, self.turns, around_robot)
            form.addWidget(what, i, 1) if isinstance(what, QWidget) else form.addLayout(what, i, 1)
        form.setColumnStretch(1, 1)
        form.setRowStretch(len(lines), 1)
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setFixedSize(400, 225)
        self.picture.setWordWrap(True)
        self.picture.setStyleSheet(f"background: {theme.SURFACE}; border: 1px solid {theme.LINE}; border-radius: 6px; color: {theme.MUTED}; padding: 0 24px;")
        self.picture.mousePressEvent = lambda _: self.preview_file and self._open(self.preview_file)
        self.preview_file = ""
        self.previewed = text("", "small")
        self._no_picture()
        beside = column(self.picture, self.previewed, None, gap=6)
        self.both = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.both.setSpacing(28)
        self.both.addLayout(form, 1)
        self.both.addLayout(beside)

        # Everything that can be chosen, what cannot be filmed, and the finished ones
        self.choices = QWidget()
        self.choices.setLayout(column(row(text("Learning curve of"), self.of, self.hint, None, self.whole, self.undo, self.suggest, gap=8), self.plot, text("Parts", "heading"), self.none, self.rows, text("How it is made", "heading"), self.both, gap=10))
        self.cannot = text("", "muted", wrap=True)
        self.cannot.setMinimumHeight(60)
        self.finished = QWidget()
        self.finished.setLayout(QGridLayout())
        self.finished.layout().setContentsMargins(0, 0, 0, 0)
        self.finished.layout().setHorizontalSpacing(20)
        self.finished.layout().setVerticalSpacing(2)
        self.page = Scroll(margins=(0, 12, 12, 20), gap=12)
        for part in (self.choices, self.cannot, text("Finished videos", "heading"), self.finished):
            self.page.inner.addWidget(part)
        self.page.inner.addStretch(1)

        # At the bottom: begin, or how far it is
        self.summary = text("", "muted", wrap=True)
        self.make = button("Make video", "main", self._make)
        self.ready = QWidget()
        self.ready.setLayout(row(self.summary, self.make, gap=theme.GAP))
        self.ready.layout().setStretch(0, 1)
        self.what = text("", "strong")
        self.left = text("", "small")
        self.cancel = button("Cancel", "", self._cancel, "Ends the work. Nothing half finished is left")
        self.lines = QGridLayout()
        self.lines.setHorizontalSpacing(12)
        self.lines.setVerticalSpacing(5)
        self.lines.setColumnStretch(1, 1)
        self.bars: list[tuple[QProgressBar, QLabel]] = []
        self.working = QWidget()
        self.working.setLayout(column(row(self.what, self.left, None, self.cancel), self.lines, gap=6))
        self.working.hide()
        self.line = rule()
        self.setLayout(column(self.page, self.line, self.ready, self.working, gap=8))
        self.layout().setStretch(0, 1)

        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(self._ask)
        self.clock.timeout.connect(self._refresh_story)
        self.clock.start()

    # What the window calls

    def show_run(self, run: RunData | None) -> None:
        if run is not self.run:
            self._forget_undo()
        self.run = run
        about = bool(run and run.task)
        self.choices.setVisible(about)
        self.ready.setVisible(about and not self._busy())
        self.line.setVisible(about or self._busy())
        self.cannot.setVisible(not about)
        self.cannot.setText("Choose a run on the left." if not run else "This run has not written down its task yet.")
        self._read_videos()
        if not about:
            return
        self.known[run.folder] = run
        self._names([run.name])
        self._read_names()
        self._show_source(run)
        self._show_parts()

    def refresh(self) -> None:
        if self.source is self.run and self.run and time.monotonic() - self.drawn > AGAIN:
            self._work_out(self.source)

    def _refresh_story(self) -> None:
        """The window only reads on in the chosen run, but another one of the story may be the one that learns."""
        if isinstance(self.source, Together) and self.isVisible() and time.monotonic() - self.drawn > AGAIN:
            for run in self.source.runs.values():
                if run is not self.run:
                    run.refresh()
            self._work_out(self.source)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._read_videos()
        self._ask()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.both.setDirection(QBoxLayout.Direction.LeftToRight if self.width() >= WIDE else QBoxLayout.Direction.TopToBottom)

    def closeEvent(self, event) -> None:
        self.clock.stop()  # the work on a video ends by itself when this program is gone
        super().closeEvent(event)

    # The curve

    def _read_names(self) -> None:
        run = self.run

        def read() -> list[str]:
            found = [p for p in runs(self.folder) if (p / "task.json").exists()]
            stories = [name + Together.ENDING for name, members in groups(found).items() if lessons(members)]
            return stories + [p.name for p in found]

        background(self, read, lambda names: self.run is run and self._names(names))

    def _names(self, names: list[str]) -> None:
        mine = [self.run.name] if self.run.name not in names else []
        fill(self.of, mine + names, self.source.name if self.source and self.source.name in names else self.run.name)

    def _choose_source(self, name: str) -> None:
        if not self.run or not name or (self.source and name == self.source.name):
            return
        folder = self.run.folder if name == self.run.name else self.folder / name
        if name.endswith(Together.ENDING):
            self._choose_story(name.removesuffix(Together.ENDING))
            return
        if folder in self.known:
            self._show_source(self.known[folder])
            return

        def then(run: RunData) -> None:
            self.known[folder] = run
            if self.of.currentText() == name:
                self._show_source(run)

        background(self, lambda: RunData(folder), then, self.actions.problem)

    def _choose_story(self, group: str) -> None:
        known = dict(self.known)

        def then(story: Together) -> None:
            self.known |= {folder: run for folder, run in story.runs.items() if folder not in self.known}
            if self.of.currentText() == story.name:
                self._show_source(story)

        background(self, lambda: Together(group, self.folder, story(runs(self.folder), group), lambda folder: known.get(folder) or RunData(folder)), then, self.actions.problem)

    def _show_source(self, run: RunData | Together) -> None:
        new = run is not self.source
        self.source = run
        self.words.setPlaceholderText(self._title())
        self.of.blockSignals(True)
        self.of.setCurrentText(run.name)
        self.of.blockSignals(False)
        if new:
            self.view, self.curve = None, (np.empty(0), np.empty(0), [])
            self.whole.hide()
            self._draw()
        self._work_out(run)

    def _work_out(self, run: RunData) -> None:
        self.drawn = time.monotonic()
        work = run.curve if isinstance(run, Together) else lambda episodes=list(run.episodes): curve_of(run, episodes)

        def then(found) -> None:
            if self.source is run:
                self.curve = found
                self._draw()

        background(self, work, then, self.actions.problem)

    def _draw(self) -> None:
        updates, returns, _ = self.curve
        end = float(updates[-1]) if len(updates) else 1.0
        lines = [Series("return", theme.SERIES[0], updates, returns)]
        if isinstance(self.source, Together) and len(updates):  # one line for each run, because each may have its own rewards
            parts = [(lesson, (updates > lesson.before) & (updates <= (np.inf if lesson.end is None else lesson.before + lesson.end)) | (updates == 0) & (lesson.before == 0)) for lesson in self.source.lessons]
            lines = [Series(lesson.run.name, theme.SERIES[k % len(theme.SERIES)], updates[at], returns[at]) for k, (lesson, at) in enumerate(parts) if at.any()]
        self.plot.draw(Picture(lines, axis="update", whole=(-0.015 * end, 1.015 * end)), self.view)  # room for the numbers at both ends
        self.plot.canvas.getAxis("bottom").unit = ""
        self._mark()

    def _mark(self) -> None:
        updates, returns, _ = self.curve
        places = []
        for k, part in enumerate(self.parts, 1):
            if self.source and len(updates) and (u := self._shown_at(part)) is not None:
                places.append((k, u, float(np.interp(u, updates, returns))))
        self.plot.show_parts(places)

    def _shown_at(self, part: dict) -> int | None:
        """Where a part is on the curve, if it belongs to it."""
        update = self._update(part)
        if update is None or not isinstance(self.source, Together):
            return update if self.source and part["run"] == self.source.folder else None
        return self.source.total(part["run"], update)

    def _update(self, part: dict) -> int | None:
        if part["policy"].isdigit():
            return int(part["policy"])
        status = self.known[part["run"]].status if part["run"] in self.known else {}
        return (status.get("best") or {}).get("update") if part["policy"] == "best" else status.get("update")

    def _zoom(self, view: tuple[float, float] | None) -> None:
        self.view = view if view and view[1] > view[0] else None
        self.whole.setVisible(self.view is not None)
        self._draw()

    def _nearest(self, x: float) -> int | None:
        return min(self.curve[2], key=lambda u: abs(u - x), default=None)

    def _point(self, x: float | None) -> None:
        self.at = x if x is not None else None
        self.plot.show_values(x)
        near = self._nearest(x) if x is not None else None
        self.hint.setText("" if x is None else "No policy is saved yet" if near is None else f"Click to add update {near:,}. Drag to look closer.")

    def _click(self) -> None:
        if self.at is not None and (near := self._nearest(self.at)) is not None:
            self.add(near)

    # The parts

    @property
    def parts(self) -> list[dict]:
        return self.drafts.setdefault(self.run.folder, []) if self.run else []

    def add(self, update: int) -> None:
        """A policy of the run whose curve is shown. It comes where it belongs in time, after those of other runs."""
        folder, own = place(self.source.lessons, update) if isinstance(self.source, Together) else (self.source.folder, update)
        part, parts = {"run": folder, "policy": str(own), "caption": "", "explained": ""}, self.parts
        if any(p["run"] == part["run"] and p["policy"] == part["policy"] for p in parts):
            self.actions.tell(f"Update {update:,} is one of the parts already.")
            return
        later = [i for i, p in enumerate(parts) if (self._shown_at(p) or 0) > update]
        parts.insert(later[0] if later else len(parts), part)
        self._forget_undo()
        self._show_parts()

    def move(self, at: int, by: int) -> None:
        if 0 <= at + by < len(self.parts):
            self.parts.insert(at + by, self.parts.pop(at))
            self._show_parts()

    def remove(self, at: int) -> None:
        self._keep()
        self.parts.pop(at)
        self._show_parts()

    def _keep(self) -> None:
        self.before = [dict(p) for p in self.parts]
        self.undo.setVisible(bool(self.before))

    def _forget_undo(self) -> None:
        self.before = None
        self.undo.hide()

    def _undo(self) -> None:
        if self.before is not None:
            self.drafts[self.run.folder] = self.before
        self._forget_undo()
        self._show_parts()

    def _suggest(self) -> None:
        run, source = self.run, self.source
        self.suggest.setEnabled(False)

        def then(found: dict) -> None:
            self.suggest.setEnabled(True)
            if self.run is not run:
                return
            self._keep()
            mine = set(source.runs) if isinstance(source, Together) else {source.folder}
            others = [p for p in self.parts if p["run"] not in mine]
            self.drafts[run.folder] = others + [{"run": self.folder / p["run"] if "run" in p else source.folder, "policy": p["policy"], "caption": p.get("caption", ""), "explained": p["explained"]} for p in found["parts"]]
            self._show_parts()

        def failed(message: str) -> None:
            self.suggest.setEnabled(True)
            self.actions.problem(message)

        self.actions.do(self, "suggest_parts", then, failed, run=source.group if isinstance(source, Together) else str(source.folder))

    def _show_parts(self) -> None:
        clear(self.grid)
        self.looks = []
        parts = self.parts
        self.none.setVisible(not parts)
        self.rows.setVisible(bool(parts))
        for j, head in enumerate(("", "Policy", "Caption", "Sentence in the picture") if parts else ()):
            self.grid.addWidget(text(head, "small"), 0, j)
        for i, part in enumerate(parts):
            number = text(str(i + 1), "strong")
            number.setFixedWidth(16)
            name = f"Update {int(part['policy']):,}" if part["policy"].isdigit() else words.title(part["policy"])
            other = part["run"] != self.run.folder
            policy = text(name + (f"<br><span style='font-size: {theme.SMALL}px; color: {theme.MUTED}'>{part['run'].name}</span>" if other else ""))
            policy.setMinimumWidth(92)
            fields = []
            for key, empty in (("caption", "Time of practice"), ("explained", "Nothing")):
                field = QLineEdit(part[key])
                field.setMaxLength(max(LETTERS[key], len(part[key])))
                field.setPlaceholderText(empty)
                field.setAccessibleName(f"{key} of part {i + 1}")
                field.textEdited.connect(lambda typed, p=part, k=key: p.__setitem__(k, typed))
                field.setCursorPosition(0)
                fields.append(field)
            up, down = button("↑", "quiet", lambda i=i: self.move(i, -1), "Earlier"), button("↓", "quiet", lambda i=i: self.move(i, 1), "Later")
            up.setEnabled(i > 0)
            down.setEnabled(i < len(parts) - 1)
            look = button("Preview", "", lambda i=i: self._preview(i), "Films a few seconds of it and shows one picture. Takes about a quarter of a minute")
            look.setEnabled(not self._busy())
            self.looks.append(look)
            out = button("×", "quiet", lambda i=i: self.remove(i), "Take this part out")
            for b, says in ((up, "earlier"), (down, "later"), (out, "take out")):
                b.setFixedWidth(26)
                b.setStyleSheet("padding: 0;")
                b.setAccessibleName(f"Part {i + 1} {says}")
            for j, w in enumerate((number, policy, *fields, row(up, down, look, out, gap=2))):
                self.grid.addWidget(w, i + 1, j) if isinstance(w, QWidget) else self.grid.addLayout(w, i + 1, j)
        self.grid.setColumnStretch(2, 2)
        self.grid.setColumnStretch(3, 5)
        self._mark()
        self._changed()

    # Making it

    def _changed(self) -> None:
        """Checks the fields, and says what comes out."""
        yars = self._in_yars()  # everything else is drawn, and there is only one view of it
        three = yars and self.kind.value == "3"
        for part in (self.kinds, self.kind, self.large, self.views[0]):
            part.setVisible(yars)
        for part in (self.small, *self.views[1:]):
            part.setVisible(three)
        for part in self.around:
            part.setVisible(yars and "low" in self._views())
        wrong = ""
        for field, says in ((self.seconds, "Seconds for each part"), (self.slow, "Slow motion"), (self.fps, "Pictures per second")):
            problem = field.read()[1]
            set_state(field, "wrong" if problem else "")
            wrong = wrong or (problem and f"{says} {problem}.")
        n = len(self.parts)
        if not wrong and not n:
            wrong = "A video needs at least one part."
        if not wrong:
            each = self.seconds.read()[0] * self.slow.read()[0]
            self.summary.setText(f"{n} part{'s' if n > 1 else ''}, at most {length(n * each)} long. {'While it is made, YARS opens its window for each view. ' if yars else ''}Closing POLAR ends the work.")
        else:
            self.summary.setText(wrong)
        self.make.setEnabled(not wrong and not self.beginning)
        if self.run:
            from polar.video_job import usual_name

            self.name.setPlaceholderText(usual_name(self.run.name, [(p["run"].name, p["policy"]) for p in self.parts]) if n else "")

    def _title(self) -> str:
        from polar.video import usual_title

        return usual_title(self.source.group if isinstance(self.source, Together) else self.run.name, self.run.config["task"]["file"])

    def _in_yars(self) -> bool:
        from polar.video import in_yars

        folders = {p["run"] for p in self.parts} or ({self.run.folder} if self.run else set())
        return any(self.known[f].task.get("uses_yars", True) if f in self.known else in_yars(f) for f in folders)

    def _views(self) -> list[str]:
        return [VIEWS[b.currentText()] for b in self.views[: 3 if self.kind.value == "3" and self._in_yars() else 1]]

    def _given(self, parts: list[dict]) -> dict[str, Any]:
        value = lambda field, usual: usual if (v := field.read()[0]) is None else v
        return {"run": str(self.run.folder), "parts": [p | {"run": str(p["run"])} for p in parts], "views": self._views(), "title": self.words.text().strip() or self._title(),
                "seconds": value(self.seconds, 12.0), "slow": value(self.slow, 1.0), "turns": TURNS[self.turns.currentText()], "fps": value(self.fps, 25)}

    def _allow(self) -> None:
        """One video at a time. The fields stay as they are, somebody may be typing."""
        for look in self.looks:
            look.setEnabled(not self._busy())
        self._changed()

    def _begin(self, given: dict) -> None:
        self.beginning = True
        self._allow()

        def then(status: dict) -> None:
            self.beginning = False
            self._take(status)
            self._allow()

        def failed(message: str) -> None:
            self.beginning = False
            self._allow()
            if given.get("preview"):
                self._no_picture()
            self.actions.problem(message)

        self.actions.do(self, "make_video", then, failed, **given)

    def _make(self) -> None:
        self._begin(self._given(self.parts) | {"out": self.name.text().strip()})

    def _preview(self, at: int) -> None:
        self.preview_file = ""
        self.picture.setPixmap(QPixmap())
        self.picture.setText("The robot is filmed for a moment.")
        self.previewed.setText(f"Part {at + 1}")
        self._begin(self._given([self.parts[at]]) | {"preview": True})

    def _cancel(self) -> None:
        self.ending = True
        self.cancel.setEnabled(False)

        def done(status: dict | None = None) -> None:
            self.ending = False
            self.cancel.setEnabled(True)
            if status:
                self._take(status)

        self.actions.do(self, "cancel_video", done, lambda message: (done(), self.actions.problem(message)))

    # How far it is

    def _busy(self) -> bool:
        return self.beginning or self.now.get("state") in BUSY

    def _ask(self) -> None:
        """Also what Claude or another window has begun."""
        if self.asking or self.beginning or not self.actions or not (self.isVisible() or self._busy()):
            return
        self.asking = True

        def then(status: dict) -> None:
            self.asking = False
            if not self.beginning:
                self._take(status)

        self.actions.do(self, "video_progress", then, lambda _: setattr(self, "asking", False))

    def _take(self, status: dict) -> None:
        was, self.now = self.now, status
        state = status.get("state")
        busy = state in BUSY
        self.working.setVisible(busy)
        self.line.setVisible(busy or self.choices.isVisibleTo(self))
        self.ready.setVisible(not busy and self.choices.isVisibleTo(self))
        if busy:
            self._show_progress(status)
        if was.get("state") in BUSY and (not busy or was.get("pid") != status.get("pid")) or (not busy and self._preview_waits(status)):
            self._ended(status)
        if (was.get("state") in BUSY) != busy:
            self._allow()

    def _preview_waits(self, status: dict) -> bool:
        """It was ready before anybody asked how far it is."""
        return bool(status.get("preview")) and not self.preview_file and self.picture.text().startswith("The robot")

    def _show_progress(self, status: dict) -> None:
        parts = status["parts"]
        self.what.setText("Preview" if status["preview"] else f"Making “{Path(status['file']).stem}”")
        left = status.get("seconds_left")
        self.left.setText("" if left is None else f"about {words.span(left)} left")
        if len(self.bars) != len(parts):
            clear(self.lines)
            self.bars = []
            for i, _ in enumerate(parts):
                self.lines.addWidget(text("", "small"), i, 0)
                b, says = bar(), text("", "small")
                says.setMinimumWidth(60)
                self.lines.addWidget(b, i, 1)
                self.lines.addWidget(says, i, 2)
                self.bars.append((b, says))
        for i, (part, (b, says)) in enumerate(zip(parts, self.bars)):
            name = f"update {int(part['policy']):,}" if part["policy"].isdigit() else part["policy"]
            self.lines.itemAtPosition(i, 0).widget().setText(f"{i + 1}  {part['run']}, {name}")
            b.setValue(int(1000 * part["share"]))
            says.setText(STATES.get(part["state"], part["state"]))

    def _ended(self, status: dict) -> None:
        state = status.get("state")
        if status.get("preview"):
            if state == "finished" and not (picture := QPixmap(status["file"])).isNull():
                ratio = self.devicePixelRatioF()
                picture = picture.scaled(self.picture.size() * ratio, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                picture.setDevicePixelRatio(ratio)
                self.picture.setStyleSheet(f"background: {theme.SURFACE}; border: none;")
                self.picture.setPixmap(picture)
                self.picture.setToolTip("Click to see it in full size")
                self.preview_file = status["file"]
            else:
                self._no_picture()
        if state == "problem":
            self.actions.problem(f"The {'preview' if status.get('preview') else 'video'} could not be made. {status['message']}")
        elif state == "finished" and not status.get("preview"):
            self.actions.tell(f"The video “{Path(status['file']).stem}” is finished.")
        elif state == "cancelled":
            self.actions.tell("The work on the video was cancelled. Nothing half finished is left.")
        self._read_videos()

    def _no_picture(self) -> None:
        self.picture.setText("Press Preview at a part to see one picture of it.")
        self.previewed.setText("")

    # The finished ones

    def _read_videos(self) -> None:
        if self.actions:
            self.actions.do(self, "videos", self._show_videos)

    def _show_videos(self, found: dict) -> None:
        videos = found["videos"]
        if videos == self.shown:
            return
        self.shown = videos
        grid = self.finished.layout()
        clear(grid)
        if not videos:
            grid.addWidget(text("None yet.", "muted"), 0, 0)
        for i, v in enumerate(videos):
            name = text(v["name"], tip=v["file"])
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            size = f"{v['megabytes']:,.0f} MB" if v["megabytes"] >= 10 else f"{v['megabytes']:.1f} MB"
            grid.addWidget(name, i, 0)
            for j, says in enumerate((words.moment(v["time"]), length(v["seconds"]) if v["seconds"] else "", size), 1):
                grid.addWidget(text(says, "muted"), i, j, Qt.AlignmentFlag.AlignRight)
            grid.addLayout(row(button("Play", "quiet", lambda f=v["file"]: self._open(f)), button("Show in Finder" if sys.platform == "darwin" else "Show the folder", "quiet", lambda f=v["file"]: self._reveal(f)), gap=2), i, 4)
        grid.setColumnStretch(0, 1)

    def _open(self, file: str) -> None:
        if not Path(file).exists() or not QDesktopServices.openUrl(QUrl.fromLocalFile(file)):
            self.actions.problem(f"{Path(file).name} could not be opened.")

    def _reveal(self, file: str) -> None:
        if sys.platform == "darwin":
            QProcess.startDetached("open", ["-R", file])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(file).parent)))
