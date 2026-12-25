"""The window of POLAR: the runs on the left, one tab for each question on the right."""

from __future__ import annotations

import base64
import importlib
import inspect
import json
import signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QAbstractListModel, QBuffer, QByteArray, QIODevice, QModelIndex, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QGuiApplication, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QCheckBox, QInputDialog, QListView, QMainWindow, QMessageBox, QProgressBar, QStackedWidget, QStyle, QStyledItemDelegate, QTabBar, QWidget

from polar.progress import seconds_left
from polar.rundata import Lines, RunData, runs
from polar.window import notify, theme, words
from polar.window.actions import Actions
from polar.window.columns import columns
from polar.window.door import HOME, Answer, Door
from polar.window.new_run import NewRun, most_simulators
from polar.window.robot_check import Watch
from polar.window.widgets import Stepper, app_font, button, column, draw_spark, dress, row, rule, text
from polar.window.work import background

TABS = {"Task": "task_panel:TaskPanel", "Method": "method_panel:MethodPanel", "Learn": "learn_panel:LearnPanel", "Episodes": "episodes_panel:EpisodesPanel",
        "Live": "live_panel:LivePanel", "Policy": "policy_panel:PolicyPanel", "Compare": "compare_panel:ComparePanel"}
OWN_MARGINS = ("Task", "Method", "Learn", "Compare")
COLOURS = {"running": theme.GOOD, "copying": theme.ACCENT, "starting": theme.ACCENT, "paused": theme.WARN, "problem": theme.BAD, "lost": theme.BAD}


# The list of runs


@dataclass
class Short:
    """What the list says about a run. Lives in the thread that reads the folder."""

    folder: Path
    config: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    returns: list[float] = field(default_factory=list)
    lines: Lines | None = None
    state: str = "prepared"

    def read(self) -> None:
        for name in ("config", "status"):
            try:
                setattr(self, name, json.loads((self.folder / f"{name}.json").read_text()))
            except (OSError, ValueError):
                pass
        self.lines = self.lines or Lines(self.folder / "metrics.jsonl")
        new = self.lines.new()
        if self.lines.again:
            self.returns = []
        self.returns += [v for m in new if (v := m.get("values", {}).get("return")) is not None]
        self.state = words.state(self.status, self.folder)

    def shown(self) -> tuple:
        y = np.array(self.returns[-20_000:], float)
        if len(y) > 60:
            y = np.array([part.mean() for part in np.array_split(y, 60)])
        return self.folder, self.state, self.status.get("steps", 0), tuple(y)


class RunModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple] = []

    def rowCount(self, parent=QModelIndex()) -> int:
        return len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.rows[index.row()][0].name
        if role == Qt.ItemDataRole.ToolTipRole:
            return str(self.rows[index.row()][0].name)
        return self.rows[index.row()] if role == Qt.ItemDataRole.UserRole else None

    def put(self, rows: list[tuple]) -> None:
        if [r[0] for r in rows] != [r[0] for r in self.rows]:
            self.beginResetModel()
            self.rows = rows
            self.endResetModel()
        elif rows != self.rows:
            self.rows = rows
            self.dataChanged.emit(self.index(0), self.index(len(rows) - 1))

    def find(self, folder: Path | None) -> QModelIndex:
        return next((self.index(i) for i, r in enumerate(self.rows) if r[0] == folder), QModelIndex())


class RunDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index) -> QSize:
        return QSize(100, 50)

    def paint(self, p: QPainter, option, index) -> None:
        folder, state, steps, returns = index.data(Qt.ItemDataRole.UserRole)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(option.rect)
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        if chosen or option.state & QStyle.StateFlag.State_MouseOver:
            p.fillRect(box, QColor(theme.SELECTED if chosen else theme.RAISED))
        if chosen:
            p.fillRect(QRectF(box.left(), box.top(), 2, box.height()), QColor(theme.ACCENT))
        curve = QRectF(box.right() - 84, box.top() + 12, 68, 26)
        draw_spark(p, curve, np.array(returns), theme.TEXT if chosen else theme.MUTED)
        room = int(curve.left() - box.left() - 18 - 10)
        strong, small = app_font(theme.NORMAL, True), app_font(theme.SMALL)
        p.setFont(strong)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(box.left() + 18, box.top() + 7, room, 18), Qt.AlignmentFlag.AlignVCenter, QFontMetrics(strong).elidedText(folder.name, Qt.TextElideMode.ElideMiddle, room))
        colour = COLOURS.get(state)
        if colour:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(colour))
            p.drawEllipse(QRectF(box.left() + 18, box.top() + 32, 6, 6))
        left = 30 if colour else 18
        said = words.STATES.get(state, state) + (f", {words.number(steps)} steps" if steps else "")
        p.setFont(small)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(box.left() + left, box.top() + 27, room + 18 - left, 16), Qt.AlignmentFlag.AlignVCenter, QFontMetrics(small).elidedText(said, Qt.TextElideMode.ElideRight, room + 18 - left))
        p.restore()


# The chosen run


class Controls(QWidget):
    """How the chosen run is doing, and the hand on it."""

    look = Signal()  # at what is suspicious about the robot

    def __init__(self, actions: Actions):
        super().__init__()
        self.actions, self.run, self.busy, self.wanted = actions, None, "", None
        self.state = text("", "strong")
        self.message = text("", "small", wrap=True)
        self.doubt = text("", "small", wrap=True)
        self.doubt.linkActivated.connect(lambda _: self.look.emit())
        self.watch = Watch(actions, self)
        self.watch.came.connect(self._checked)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.setMaximum(1000)
        self.progress.setStyleSheet(f"QProgressBar {{ background: {theme.LINE}; border: none; border-radius: 2px; }} QProgressBar::chunk {{ background: {theme.ACCENT}; border-radius: 2px; }}")
        self.steps = text("", "small")
        self.left = text("", "small")
        self.notify = QCheckBox("Notify me when a run needs me")
        self.notify.setStyleSheet(f"font-size: {theme.SMALL}px; color: {theme.MUTED};")
        self.notify.setToolTip("A message of macOS when a run is finished, stops because of a problem or has levelled off, as long as this window is open")
        self.notify.setChecked(notify.wanted())
        self.notify.setVisible(notify.possible())
        self.notify.clicked.connect(self._notify)
        self.until = button("", "quiet", self._more, "Change after how many steps the run ends")
        self.until.setStyleSheet(f"font-size: {theme.SMALL}px; min-height: 18px; padding: 0 4px;")
        self.go = button("Start", "main", lambda: self._do("start"))
        self.pause = button("Pause", "", lambda: self._do("pause"))
        self.on = button("Continue", "main", lambda: self._do("continue"))
        self.stop = button("Stop", "", lambda: self._do("stop"), "Saves everything and closes the simulators. The run can go on later.")
        self.simulators = Stepper(2, 1, most_simulators())
        self.simulators.changed.connect(self._simulators)
        self.working = text("", "small")
        self.send = QTimer(self, singleShot=True, interval=350)  # several quick clicks are one change
        self.send.timeout.connect(self._send_simulators)
        names = column(text("Simulators"), self.working, gap=0)
        steps = row(self.steps, None, self.until, gap=4)
        self.setLayout(column(self.state, self.message, self.doubt, steps, self.progress, self.left, row(self.go, self.on, self.pause, self.stop, gap=8), rule(), row(names, None, self.simulators), self.notify, gap=9, margins=(18, 14, 16, 16)))
        self.show_run(None)

    def show_run(self, run: RunData | None) -> None:
        self.run, self.busy, self.wanted = run, "", None
        self.setVisible(run is not None)
        self.doubt.hide()
        self.refresh()

    def refresh(self) -> None:
        if not self.run:
            return
        s, c = self.run.status, self.run.config
        state = words.state(s, self.run.folder)
        said = self.busy or words.STATES.get(state, state)
        if s.get("update") and not self.busy:
            said += f", update {s['update']:,}"
        self.state.setText(f"<span style='color:{COLOURS.get(state, theme.FAINT)}'>●</span>&nbsp; {said}")
        message = s.get("message") or ""
        if state == "lost":
            message = "Its process ended without a word. It can go on from the last saved state."
        elif state == "prepared":
            message = "Look at Task and Method, then start it."
        elif quiet := words.silent(s):
            message = f"No sign of life for {words.span(quiet)}. " + message
        dress(self.message, "small", theme.TEXT if state in ("problem", "lost") else "")
        self.message.setText(message if len(message) < 260 else message[:250] + "…")
        self.message.setToolTip(message if len(message) >= 260 else "")
        self.message.setVisible(bool(message))
        steps, until = s.get("steps", 0), c.get("until") or 0
        rate = s.get("steps_per_second") or 0
        left = seconds_left(self.run, time.time()) if state == "running" and not self.busy else None
        self.left.setText("" if left is None else words.left(left).capitalize())
        self.left.setVisible(left is not None)
        self.steps.setText(f"{words.number(steps)} steps")
        self.steps.setToolTip(f"{steps:,} steps, {rate:,.0f} per second")
        self.until.setText(f"of {words.short(until / 1e6)} M" if until else "no end")
        self.progress.setValue(int(1000 * min(1, steps / until)) if until else 0)
        active = state in words.ACTIVE
        self.go.setVisible(not active)
        self.go.setText("Go on" if steps else "Start")
        self.on.setVisible(state == "paused")
        self.pause.setVisible(active and state != "paused")
        self.stop.setVisible(active)
        for b in (self.go, self.on, self.pause, self.stop):
            b.setEnabled(not self.busy)
        wanted = c.get("simulators", 1)
        if self.wanted == wanted:
            self.wanted = None
        if self.wanted is None and not self.send.isActive():
            self.simulators.set(wanted)
        lent = f", {s['lent']} for Live" if s.get("lent") else ""
        active and self.working.setToolTip("A simulator finishes its piece of work before it closes; new ones join as soon as they are open.")
        self.working.setText(f"{self.simulators.value} wanted, {s.get('working', 0)} working{lent}" if active else "opened at the start")

        self.watch.follow(self.run)

    def _checked(self, found: dict | str) -> None:
        serious = [f for f in found.get("findings") or [] if f["serious"]] if isinstance(found, dict) else []
        if serious:
            more = f", and {len(serious) - 1} more" if len(serious) > 1 else ""
            self.doubt.setText(f"<span style='color:{theme.BAD}'>●</span>&nbsp; {serious[0]['what'].partition(':')[0]}{more}. <a style='color:{theme.ACCENT}' href='task'>Look</a>")
        self.doubt.setVisible(bool(serious))

    def _notify(self, on: bool) -> None:
        try:
            notify.want(on)
        except (OSError, ValueError) as e:
            self.notify.setChecked(not on)
            self.actions.problem(f"This could not be saved in {notify.SETTINGS}: {e}")

    def _do(self, what: str) -> None:
        run = self.run
        if what == "start" and run.config.get("until") and run.status.get("steps", 0) >= run.config["until"]:
            self._more()
            return
        self.busy = {"start": "Starting…", "pause": "Pausing…", "continue": "Going on…", "stop": "Saving and stopping…"}[what]
        self.refresh()

        def done(_) -> None:
            if self.run is run:
                self.busy = ""
                run.refresh()
                self.refresh()

        self.actions.do(self, what, done, lambda message: (done(None), self.actions.problem(message)), run=str(run.folder))

    def _simulators(self, value: int) -> None:
        self.wanted = value
        self.send.start()
        self.refresh()

    def _send_simulators(self) -> None:
        run, value = self.run, self.wanted
        if run and value is not None and value != run.config.get("simulators"):
            def failed(message: str) -> None:
                self.wanted = None
                self.actions.problem(message)
                self.refresh()

            self.actions.change(self, run, {"simulators": value}, failed=failed)
        else:
            self.wanted = None

    def _more(self) -> None:
        now = (self.run.config.get("until") or 0) / 1e6
        done = self.run.status.get("steps", 0) / 1e6
        value, ok = QInputDialog.getDouble(self, "End of the run", "End after how many million steps?", max(now, round(done * 1.5, 1)), 0.001, 1e6, 1)
        if ok:
            self.actions.change(self, self.run, {"until": round(value * 1e6)}, then=lambda _: self.actions.tell(f"The run ends after {words.short(value)} million steps."))


# The window


class Place(QWidget):
    """Holds a panel. If the panel has a fault, it says so here and the rest of the window goes on."""

    def __init__(self, name: str, given: dict[str, Any]):
        super().__init__()
        self.name, self.given, self.panel, self.run = name, given, None, None
        self.fault = text("", "small", wrap=True)
        self.fault.setContentsMargins(24, 8, 24, 0)
        self.fault.hide()
        self.setLayout(column(self.fault, gap=0))

    def open(self) -> None:
        """Panels are made when they are looked at for the first time."""
        if self.panel is not None:
            return
        module, kind = TABS[self.name].split(":")
        try:
            made = getattr(importlib.import_module(f"polar.window.{module}"), kind)
            takes = inspect.signature(made).parameters
            self.panel = made(**{k: v for k, v in self.given.items() if k in takes})
        except ModuleNotFoundError as e:
            missing = (e.name or "").endswith(module)
            self._instead("This tab is not there yet." if missing else f"This tab cannot be shown: {e}.")
        except Exception as e:  # noqa: BLE001 - a fault in one panel must not take the window down
            traceback.print_exc()
            self._instead(f"This tab cannot be shown: {type(e).__name__}: {e}")
        else:
            if self.name not in OWN_MARGINS:
                self.panel.setContentsMargins(24, 0, 20, 12)
            self.layout().addWidget(self.panel, 1)
            self._try("show_run", self.run)

    def _instead(self, says: str) -> None:
        self.panel = text(says, "muted", wrap=True)
        self.panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout().addWidget(self.panel, 1)

    def show_run(self, run: RunData | None) -> None:
        self.run = run
        self._try("show_run", run)

    def refresh(self) -> None:
        self._try("refresh")

    def _try(self, what: str, *given) -> None:
        if not hasattr(self.panel, what):
            return
        try:
            getattr(self.panel, what)(*given)
            self.fault.hide()
        except Exception as e:  # noqa: BLE001
            says = f"This tab has a fault, what it shows may be old. {type(e).__name__}: {e}"
            if self.fault.text() != says or self.fault.isHidden():
                traceback.print_exc()
            self.fault.setText(says)
            dress(self.fault, "small", theme.WARN)
            self.fault.show()


class Window(QMainWindow):
    def __init__(self, folder: Path, commands: Any = None, door: Path | None = None):
        super().__init__()
        self.folder, self.run, self.wanted_run = folder, None, None
        self.actions = Actions(commands)
        self.actions.said.connect(self.say)
        self.shorts: dict[Path, Short] = {}
        self.leaving = False
        self.setWindowTitle("POLAR")
        self.setMinimumSize(940, 600)
        self.resize(1440, 900)

        self.model = RunModel()
        self.list = QListView()
        self.list.setModel(self.model)
        self.list.setItemDelegate(RunDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.selectionModel().currentChanged.connect(lambda now, _: now.isValid() and self.choose(self.model.rows[now.row()][0]))
        self.none = text("No runs yet", "muted")
        self.none.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.none.setContentsMargins(16, 60, 16, 0)
        self.controls = Controls(self.actions)
        self.controls.look.connect(lambda: self.show_place(tab="Task"))
        self.notifier = notify.Notifier(self)
        head = row(text("Runs", "heading"), None, button("New run", "", self.new_run))
        head.setContentsMargins(18, 14, 16, 10)
        side = QWidget()
        side.setObjectName("side")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        side.setStyleSheet(f"#side {{ background: {theme.SURFACE}; border-right: 1px solid {theme.LINE}; }}")
        side.setFixedWidth(280)
        side.setLayout(column(head, self.none, self.list, rule(), self.controls, gap=0, margins=(0, 0, 1, 0)))
        side.layout().setStretch(2, 1)
        self.side_layout = side.layout()

        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.places: dict[str, Place] = {}
        self.pages = QStackedWidget()
        for i, name in enumerate(TABS):
            self.tabs.addTab(name)
            self.places[name] = Place(name, {"actions": self.actions, "commands": commands, "folder": folder, "runs_folder": folder})
            self.pages.addWidget(self.places[name])
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, lambda i=i: self.tabs.setCurrentIndex(i))
        QShortcut(QKeySequence.StandardKey.New, self, self.new_run)
        self.tabs.currentChanged.connect(self._tab)
        self.now = text("", "small")
        top = row(self.tabs, None, self.now)
        top.setContentsMargins(24, 5, 24, 0)
        self.said = text("", "normal", wrap=True)
        self.said_line = QWidget()
        self.said_line.setObjectName("said")
        self.said_line.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.said_line.setLayout(row(self.said, button("Close", "quiet", lambda: self.said_line.hide())))
        self.said_line.layout().setStretch(0, 1)
        self.said_line.layout().setContentsMargins(24, 7, 16, 7)
        self.said_line.hide()
        self.quiet = QTimer(self, singleShot=True, interval=8000)
        self.quiet.timeout.connect(self.said_line.hide)
        self.pages.addWidget(self._welcome())
        main = column(top, rule(), self.pages, self.said_line, gap=0)
        main.setStretch(2, 1)
        whole = QWidget()
        whole.setLayout(row(side, main, gap=0))
        self.setCentralWidget(whole)

        self.tabs.setCurrentIndex(list(TABS).index("Learn"))
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(self.tick)
        self.clock.start()
        self.door = None
        if door:
            self.door = Door(door, self.asked, self)
            if not self.door.open:
                self.say("Claude cannot reach this window: another window of POLAR is open already.", False)
        self.list.setFocus()
        self._read_folder()

    def _welcome(self) -> QWidget:
        page = QWidget()
        says = text("Choose a task for a robot and a method that learns it. Then watch the curves, change the reward or the loss while it learns, and look into the policy.", "muted", wrap=True)
        says.setFixedWidth(420)
        inside = column(None, text("Teach a robot something", "huge"), says, row(button("New run", "main", self.new_run), None), None, None, gap=14)
        page.setLayout(row(None, inside, None, None))
        self.welcome = page
        return page

    # The runs

    def _read_folder(self) -> None:
        """Looks at all runs beside the window, and again a second after it is done."""
        shorts = self.shorts

        def read() -> list[tuple]:
            found = runs(self.folder)
            for gone in set(shorts) - set(found):
                del shorts[gone]
            for p in found:
                shorts.setdefault(p, Short(p)).read()
            return [shorts[p].shown() for p in found]

        def then(rows: list[tuple]) -> None:
            self.model.put(rows)
            self.notifier.see([(r[0], r[1]) for r in rows])
            self.none.setVisible(not rows)
            self.list.setVisible(bool(rows))
            self.side_layout.setStretch(1, 0 if rows else 1)
            self.tabs.setEnabled(bool(rows))
            if bool(rows) == (self.pages.currentWidget() is self.welcome):
                self.pages.setCurrentWidget(self.welcome) if not rows else self._tab(self.tabs.currentIndex())
            if self.wanted_run is None and rows:
                working = next((r[0] for r in rows if r[1] in words.ACTIVE), rows[0][0])
                self.choose(working)
            elif rows and not self.list.currentIndex().isValid():
                self._mark_chosen()
            QTimer.singleShot(1000, self, self._read_folder)

        def failed(message: str) -> None:
            self.say(f"The folder of the runs cannot be read: {message}", True)
            QTimer.singleShot(5000, self, self._read_folder)

        background(self, read, then, failed)

    def _mark_chosen(self) -> None:
        at = self.model.find(self.wanted_run)
        if at.isValid() and at != self.list.currentIndex():
            self.list.setCurrentIndex(at)

    def choose(self, folder: Path) -> None:
        """Shows a run as soon as it is read."""
        if folder == self.wanted_run:
            return
        self.wanted_run = folder
        self._mark_chosen()

        def load() -> RunData:
            run = RunData(folder)
            columns(run)
            return run

        def then(run: RunData) -> None:
            if self.wanted_run != folder:
                return
            self.run = run
            self.setWindowTitle(f"{run.name} – POLAR")
            self.controls.show_run(run)
            for place in self.places.values():
                place.run = run
            for place in self.places.values():
                if place.panel is not None:
                    place.show_run(run)
            self._now()

        background(self, load, then, lambda message: self.say(f"{folder.name} cannot be read: {message}", True))

    def tick(self) -> None:
        if not self.run:
            return
        try:
            new = self.run.refresh()
        except (OSError, ValueError) as e:
            self.say(f"{self.run.name} cannot be read: {e}", True)
            return
        self.controls.refresh()
        if new:
            self._now()
            self.places[self.tabs.tabText(self.tabs.currentIndex())].refresh()

    def _now(self) -> None:
        s = self.run.status
        if words.state(s, self.run.folder) in ("running", "copying") and s.get("steps_per_second"):
            self.now.setText(f"{s['steps_per_second']:,.0f} steps per second")
        else:
            self.now.setText("")

    def _tab(self, index: int) -> None:
        place = self.pages.widget(index)
        self.pages.setCurrentIndex(index if self.tabs.isEnabled() else self.pages.indexOf(self.welcome))
        if place.panel is None:
            place.open()
        else:
            place.refresh()

    def new_run(self) -> None:
        dialog = NewRun(self.actions, [p.name for p in self.shorts], self)
        dialog.made.connect(lambda name: self.choose(self.folder / name))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def say(self, message: str, problem: bool = False) -> None:
        """A line at the bottom. Problems stay until they are closed."""
        self.said.setText(message)
        colour = theme.BAD if problem else theme.ACCENT
        self.said_line.setStyleSheet(f"#said {{ background: {theme.RAISED}; border-top: 1px solid {colour}; }}")
        self.said_line.show()
        self.quiet.stop() if problem else self.quiet.start()

    # What comes through the door

    def asked(self, name: str, given: dict, answer: Answer) -> None:
        if name == "show":
            self.show_place(given.get("run") or "", given.get("tab") or "")
            answer({"done": {"run": self.wanted_run.name if self.wanted_run else "", "tab": self.tabs.tabText(self.tabs.currentIndex())}})
        elif name == "picture":
            self._picture(given.get("run") or "", given.get("tab") or "", answer)
        elif self.actions.commands is None:
            answer({"problem": "This window can only show runs."})
        else:
            def then(found: Any) -> None:
                answer({"done": found})
                if name == "new_run" and isinstance(found, dict) and found.get("run"):
                    self.choose(self.folder / found["run"])
                self._tell_about(name, given, found)

            self.actions.do(self, name, then, lambda message: answer({"problem": message}), **given)

    def _tell_about(self, name: str, given: dict, found: Any) -> None:
        """The person sees what Claude does."""
        run = Path(given.get("run") or (found.get("run", "") if isinstance(found, dict) else "")).name
        of = f" {run}" if run else " the run"
        said = {"new_run": f"Claude made{of}.", "start": f"Claude started{of}.", "pause": f"Claude paused{of}.", "continue": f"Claude let{of} go on.", "stop": f"Claude stopped{of}.", "add_loss": "Claude added a term to the loss."}.get(name, "")
        if name == "change" and isinstance(found, dict) and found.get("what"):
            said = f"Claude changed{of}: {words.change_text(found['what'])}." + (f" {given['why']}" if given.get("why") else "")
        if said:
            self.say(said)

    def show_place(self, run: str = "", tab: str = "") -> None:
        if tab:
            name = next((n for n in TABS if n.lower() == tab.lower()), None)
            if not name:
                raise ValueError(f'There is no tab "{tab}"; there are: {", ".join(TABS)}.')
        if run:
            folder = self.folder / run
            if not (folder / "config.json").exists():
                raise ValueError(f'There is no run "{run}".')
            self.choose(folder)
        if tab:
            self.tabs.setCurrentIndex(list(TABS).index(name))

    def _picture(self, run: str, tab: str, answer: Answer) -> None:
        """Of the whole window, or of one tab. What the person was looking at comes back afterwards."""
        before = self.tabs.currentIndex(), self.wanted_run
        self.show_place(run, tab)
        tries = [40]

        def take() -> None:
            tries[0] -= 1
            if (self.wanted_run and (not self.run or self.run.folder != self.wanted_run)) and tries[0] > 0:
                QTimer.singleShot(100, self, take)  # still being read
                return
            widget = self.pages.currentWidget() if tab else self.centralWidget()
            shot = QPixmap(widget.size() * widget.devicePixelRatioF())
            shot.setDevicePixelRatio(widget.devicePixelRatioF())
            shot.fill(QColor(theme.BACKGROUND))
            widget.render(shot)
            data = QByteArray()
            buffer = QBuffer(data)
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            shot.save(buffer, "PNG")
            answer({"done": {"picture": base64.b64encode(bytes(data)).decode(), "run": self.run.name if self.run else "", "tab": self.tabs.tabText(self.tabs.currentIndex())}})
            self.tabs.setCurrentIndex(before[0])
            if before[1] and before[1] != self.wanted_run:
                self.choose(before[1])

        QTimer.singleShot(400, self, take)

    # The end

    def working(self) -> list[Path]:
        return [r[0] for r in self.model.rows if r[1] in words.ACTIVE]

    def closeEvent(self, event) -> None:
        working = [] if self.leaving or self.actions.commands is None else self.working()
        if working:
            choice = self.ask_about(working)
            if choice == "cancel":
                event.ignore()
                return
            if choice == "stop":
                event.ignore()
                self._stop_and_leave(working)
                return
        self.clock.stop()
        for place in self.places.values():
            if place.panel is not None:
                place.panel.close()  # Live ends its simulator here
        if self.door:
            self.door.close()
        event.accept()

    def ask_about(self, working: list[Path]) -> str:
        """"go on", "stop" or "cancel"."""
        names = working[0].name if len(working) == 1 else f"{len(working)} runs"
        box = QMessageBox(self)
        box.setWindowTitle("Close POLAR")
        box.setText(f"{names} {'is' if len(working) == 1 else 'are'} still learning.")
        box.setInformativeText("Learning can go on without the window. Open POLAR again at any time to look at it.")
        stay = box.addButton("Go on without the window", QMessageBox.ButtonRole.AcceptRole)
        stop = box.addButton("Save and stop", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stay)
        box.exec()
        return "go on" if box.clickedButton() is stay else "stop" if box.clickedButton() is stop else "cancel"

    def _stop_and_leave(self, working: list[Path]) -> None:
        self.setEnabled(False)
        self.say("Saving and stopping…")
        self.quiet.stop()
        left = set(working)

        def done(folder: Path) -> None:
            left.discard(folder)
            if not left:
                self.leaving = True
                self.close()

        def failed(message: str) -> None:
            self.setEnabled(True)
            self.say(f"Could not stop: {message}", True)

        for folder in working:
            self.actions.do(self, "stop", lambda _, f=folder: done(f), failed, run=str(folder))


def icon() -> QIcon:
    """A compass rose with a curve that rises to its pole."""
    picture = QPixmap(256, 256)
    picture.fill(Qt.GlobalColor.transparent)
    p = QPainter(picture)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(theme.SURFACE))
    p.drawRoundedRect(QRectF(16, 16, 224, 224), 50, 50)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(theme.LINE), 7))
    for r in (36, 68):
        p.drawEllipse(QRectF(128 - r, 128 - r, 2 * r, 2 * r))
    path = QPainterPath()
    path.moveTo(52, 190)
    path.cubicTo(96, 186, 92, 128, 128, 128)
    p.setPen(QPen(QColor(theme.ACCENT), 14, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(theme.TEXT))
    p.drawEllipse(QRectF(114, 114, 28, 28))
    p.end()
    return QIcon(picture)


def main(folder: str | Path | None = None) -> int:
    """Opens the window on a folder of runs, by default the one of polar.commands."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("POLAR")
    app.setApplicationDisplayName("POLAR")
    theme.apply(app)
    app.setWindowIcon(icon())
    try:
        from polar.commands import Commands

        commands = Commands(folder)
        folder = commands.folder
    except ImportError:
        traceback.print_exc()
        commands = None
    folder = Path(folder or "runs").expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    window = Window(folder, commands, HOME / "window.sock")
    screen = QGuiApplication.primaryScreen().availableGeometry()
    window.resize(min(1440, screen.width() - 40), min(920, screen.height() - 40))
    window.show()

    def leave(*_) -> None:
        window.leaving = True  # nobody is asked: runs go on, a robot that is shown is put away
        app.quit()

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, leave)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
