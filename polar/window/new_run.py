"""New run: a task, a method that fits, a name, and off it goes."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QFileDialog, QLineEdit, QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate, QWidget

from polar.window import theme, words
from polar.window.actions import Actions
from polar.window.forms import NumberEdit
from polar.window.robot_check import RobotCheck
from polar.window.widgets import Stepper, app_font, button, column, row, rule, set_state, text

TASK, TITLE, SAYS, WRONG = (Qt.ItemDataRole.UserRole + i for i in range(4))


class _Two(QStyledItemDelegate):
    """A name and what is to be said about it, on as many lines as it takes."""

    def _font(self) -> tuple:
        return app_font(theme.NORMAL, True), app_font(theme.SMALL)

    def _says(self, index) -> str:
        return index.data(WRONG) or index.data(SAYS) or ""

    def sizeHint(self, option, index) -> QSize:
        from PySide6.QtGui import QFontMetrics

        wide = self.parent().viewport().width() - 24
        height = QFontMetrics(self._font()[1]).boundingRect(0, 0, wide, 1000, Qt.TextFlag.TextWordWrap, self._says(index)).height() if self._says(index) else 0
        return QSize(100, 32 + height)

    def paint(self, p: QPainter, option, index) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(option.rect).adjusted(0, 1, 0, -1)
        chosen, over = option.state & QStyle.StateFlag.State_Selected, option.state & QStyle.StateFlag.State_MouseOver
        wrong = index.data(WRONG)
        if chosen or (over and not wrong):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SELECTED if chosen else theme.SURFACE))
            p.drawRoundedRect(box, 5, 5)
        strong, small = self._font()
        p.setFont(strong)
        p.setPen(QColor(theme.FAINT if wrong else theme.TEXT))
        p.drawText(box.adjusted(12, 6, -12, 0), Qt.AlignmentFlag.AlignTop, index.data(TITLE))
        p.setFont(small)
        p.setPen(QColor(theme.WARN if wrong else theme.MUTED))
        p.drawText(box.adjusted(12, 25, -12, 0), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self._says(index))
        p.restore()


class _List(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setItemDelegate(_Two(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setSpacing(0)
        self.setResizeMode(self.ResizeMode.Adjust)

    def put(self, key: str, title: str, says: str, wrong: str = "") -> QListWidgetItem:
        item = QListWidgetItem()
        for role, value in ((TASK, key), (TITLE, title), (SAYS, says), (WRONG, wrong)):
            item.setData(role, value)
        if wrong:
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.addItem(item)
        return item


class NewRun(QDialog):
    made = Signal(str)  # the name

    def __init__(self, actions: Actions, taken: list[str], parent: QWidget | None = None):
        super().__init__(parent)
        self.actions, self.taken, self.named = actions, {t.lower() for t in taken}, False
        self.setWindowTitle("New run")
        self.resize(760, 560)
        self.asked = ""
        self.tasks, self.methods = _List(), _List()
        self.tasks.currentItemChanged.connect(lambda *_: self._task_chosen())
        self.methods.currentItemChanged.connect(lambda *_: self._check())
        self.about = text("", "muted", wrap=True)
        self.about.setMinimumHeight(34)
        self.name = QLineEdit()
        self.name.setMinimumWidth(210)
        self.name.textEdited.connect(self._name_typed)
        self.until = NumberEdit(None, 0.001, 100_000)
        self.until.edited.connect(self._check)
        self.seed = NumberEdit(1, 0, None, whole=True)
        self.seed.setFixedWidth(64)
        self.seed.edited.connect(self._check)
        self.simulators = Stepper(2, 1, most_simulators())
        self.starts = Stepper(1, 1, 10)
        self.starts.setToolTip("So many runs that differ only in their random numbers, one after the other. One run alone cannot show what was luck")
        self.problem = text("", "normal", wrap=True)
        self.prepare = button("Only prepare", "", lambda: self._make(False), "Makes the run without starting it, so that you can set weights and settings first")
        self.start = button("Start", "main", lambda: self._make(True))
        self.start.setDefault(True)
        cancel = button("Cancel", "quiet", self.reject)
        other = button("Choose a file…", "quiet", self._file, "A task of your own: a Python file with a class that is a Task")
        left = column(row(text("Task", "heading"), None, other), self.tasks, gap=8)
        method = text("Method", "heading")
        method.setFixedHeight(other.sizeHint().height())
        right = column(method, self.methods, gap=8)
        lists = row(left, right, gap=28)
        lists.setStretch(0, 1)
        lists.setStretch(1, 1)
        field = lambda name, widget: column(text(name, "small"), widget, gap=4)
        values = row(field("Name", self.name), field("Simulators", self.simulators), field("Ends after, in million steps", self.until), field("Seed", self.seed), field("Random starts", self.starts), gap=22)
        values.setStretch(0, 1)
        values.setAlignment(Qt.AlignmentFlag.AlignBottom)
        self.setLayout(column(lists, self.about, rule(), values, self.problem, row(cancel, None, self.prepare, self.start), gap=14, margins=(24, 20, 24, 18)))
        self.layout().setStretch(0, 1)
        self.layout().insertWidget(2, RobotCheck.beside(self.tasks, actions))
        self._check()
        actions.do(self, "tasks", self._tasks_came, self._failed)

    def _failed(self, message: str) -> None:
        self.problem.setText(f"<span style='color:{theme.BAD}'>{message}</span>")
        self._busy(False)

    def _tasks_came(self, found: dict) -> None:
        for t in found["tasks"]:
            self.tasks.put(t["name"], words.title(t["name"]), t.get("text", ""))
        if self.tasks.count():
            self.tasks.setCurrentRow(0)

    def _file(self) -> None:
        file, _ = QFileDialog.getOpenFileName(self, "A task of your own", "", "Python files (*.py)")
        if file:
            self.tasks.setCurrentItem(self.tasks.put(file, words.title(Path(file).stem), Path(file).name))

    def _task_chosen(self) -> None:
        item = self.tasks.currentItem()
        if not item:
            return
        self.asked = item.data(TASK)
        self.problem.setText("")
        self.about.setText("")
        self.methods.clear()
        if not self.named:
            self.name.setText(self._free(Path(self.asked).stem))
        self._check()
        asked = self.asked
        mine = lambda f: lambda found: asked == self.asked and f(found)
        self.actions.do(self, "methods", mine(self._methods_came), mine(self._failed), task=asked)
        self.actions.do(self, "task", mine(self._task_came), lambda _: None, task=asked)

    def _task_came(self, info: dict) -> None:
        kind = "possible actions" if info["discrete"] else "commands"
        self.about.setText(f"{len(info['observations'])} observations, {len(info['actions'])} {kind}, {len(info['rewards'])} reward terms, episodes of at most {words.span(info['max_steps'] / info['steps_per_second'])}."
                           + (" The simulator is YARS." if info.get("uses_yars") else "") + (" The policy can first copy a starting gait." if info.get("has_teacher") else ""))
        if not self.until.isModified():
            self.until.set(10 if info.get("uses_yars") else 1)

    def _methods_came(self, found: dict) -> None:
        self.methods.clear()
        first = None
        for m in found["methods"]:
            item = self.methods.put(m["name"], m["name"], m.get("text", ""), m.get("problem", ""))
            if not m.get("problem") and first is None:
                first = item
        if first:
            self.methods.setCurrentItem(first)
        self._check()

    def _free(self, stem: str) -> str:
        """The first name with a number that no run has."""
        begin = re.sub(r"[^\w-]+", "-", stem).strip("-") or "run"
        return next(n for i in range(1, 100_000) if (n := f"{begin}-{i}").lower() not in self.taken)

    def _name_typed(self) -> None:
        self.named = bool(self.name.text().strip())
        self._check()

    def _check(self) -> None:
        name, wrong = self.name.text().strip(), ""
        if name.lower() in self.taken:
            wrong = f"There is already a run {name}."
        elif name and not re.fullmatch(r"[\w][\w .+()-]{0,79}", name):
            wrong = "The name can have letters, numbers, spaces and - _ . + ( )."
        set_state(self.name, "wrong" if wrong else "")
        for field, what in ((self.until, "The number of steps"), (self.seed, "The seed")):
            bad = field.read()[1] if field.text() else ""  # empty means the standard
            set_state(field, "wrong" if bad else "")
            wrong = wrong or (f"{what} {bad}." if bad else "")
        self.problem.setText(f"<span style='color:{theme.BAD}'>{wrong}</span>" if wrong else "")
        ready = bool(self.asked and self.methods.currentItem() and self.methods.currentItem().isSelected() and not wrong)
        self.start.setEnabled(ready)
        self.prepare.setEnabled(ready)

    def _busy(self, busy: bool) -> None:
        for w in (self.start, self.prepare, self.tasks, self.methods, self.name):
            w.setEnabled(not busy)
        self.start.setText("Making it…" if busy else "Start")
        if not busy:
            self._check()

    def _make(self, start: bool) -> None:
        self._busy(True)
        given = {"task": self.asked, "method": self.methods.currentItem().data(TASK), "name": self.name.text().strip(), "simulators": self.simulators.value}
        if (seed := self.seed.read()[0]) is not None:
            given["seed"] = seed
        if self.starts.value > 1:
            given["random_starts"] = self.starts.value
        if self.until.text():
            given["until"] = round(self.until.read()[0] * 1e6)
        self.actions.do(self, "new_run", lambda made: self._made(made, start), self._failed, **given)

    def _made(self, made: dict, start: bool) -> None:
        self.made.emit(made["run"])
        if start:  # the window shows how it goes; a simulator may take a while to open
            window = self.parent() or self.actions
            self.actions.do(window, "start", None, None, run=made["run"])
        self.accept()


def most_simulators() -> int:
    try:
        from polar.run.changes import most_simulators as most

        return most()
    except ImportError:
        import os

        return max(1, (os.cpu_count() or 3) - 2)
