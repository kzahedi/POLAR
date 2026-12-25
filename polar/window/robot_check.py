"""What is suspicious about a robot, shown where a run is made and where its task is explained."""

from __future__ import annotations

import html
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QListWidget, QWidget

from polar.check import recorded_text
from polar.rundata import RunData
from polar.window import theme
from polar.window.actions import Actions
from polar.window.widgets import clear, column, dress, text
from polar.window.words import ACTIVE

AGAIN = 300.0  # seconds until the new recordings of a working run are looked at


class Watch(QObject):
    """Has the robot of a run checked, beside the window, and again now and then while the run works."""

    came = Signal(object)  # what polar.commands found, or the reason why not as a text

    def __init__(self, actions: Actions | None, parent: QObject):
        super().__init__(parent)
        self.actions, self.asked, self.next = actions, None, 0.0

    def follow(self, run: RunData | None) -> None:
        """May be called as often as one likes."""
        asked = run and (run.folder, str(run.config.get("task")))
        again = run is not None and run.status.get("state") in ACTIVE and time.monotonic() >= self.next
        if asked and (asked != self.asked or again):
            self._ask(asked, run=str(run.folder))
        self.asked = asked

    def task(self, task: str, settings: dict | None = None) -> None:
        self._ask((task, str(settings)), task=task, task_settings=settings)

    def _ask(self, asked: tuple, **given) -> None:
        self.asked, self.next = asked, time.monotonic() + AGAIN
        if self.actions is not None and self.actions.commands is not None:
            mine = lambda found: self.came.emit(found if isinstance(found, dict) else {}) if self.asked == asked else None
            self.actions.do(self, "check", mine, lambda message: self.asked == asked and self.came.emit(message), **given)


class RobotCheck(QWidget):
    """The findings one below the other. close: only what it is and what to do, the rest when the mouse rests on it."""

    def __init__(self, actions: Actions | None, close: bool = False):
        super().__init__()
        self.close_, self.watch = close, Watch(actions, self)
        self.watch.came.connect(self.show_found)
        self.setLayout(column(gap=5 if close else 12, margins=(0, 0, 0, 0 if close else 12)))
        self.hide()

    @classmethod
    def beside(cls, tasks: QListWidget, actions: Actions) -> RobotCheck:
        """For a list of tasks: always about the robot of the chosen one."""
        out = cls(actions, close=True)

        def chosen(item, _=None) -> None:
            out.hide()
            if item:
                out.watch.task(item.data(Qt.ItemDataRole.UserRole))

        tasks.currentItemChanged.connect(chosen)
        return out

    def show_found(self, found: dict | str) -> None:
        clear(self.layout())
        if isinstance(found, str):
            self.layout().addWidget(text(found, "small", wrap=True))
            self.show()
            return
        findings, recorded = found.get("findings") or [], found.get("recorded")
        for f in findings[:3] if self.close_ else findings:
            self.layout().addWidget(self._finding(f))
        if self.close_ and len(findings) > 3:
            self.layout().addWidget(text(f"and {len(findings) - 3} more, see the tab Task of the run", "small"))
        if not findings and found.get("robot") and not self.close_:
            said = "Nothing about the robot is suspicious." + (f" {recorded_text(recorded)}" if recorded else "")
            self.layout().addWidget(text(said, "muted", wrap=True))
        self.setVisible(self.layout().count() > 0)

    def _finding(self, f: dict) -> QWidget:
        colour = theme.BAD if f["serious"] else theme.WARN
        what, means, do = (html.escape(f[k].rstrip("."), quote=False) + "." for k in ("what", "means", "do"))
        head = f"<span style='color:{colour}'>●</span>&nbsp; "
        if self.close_:
            label = text(f"{head}{what} <span style='color:{theme.MUTED}'>{do}</span>", wrap=True, tip=f"<p>{means}</p>")
            dress(label, "small", theme.TEXT)
            return label
        box = QWidget()
        lines = text(head + what, "strong", wrap=True), text(means, "muted", wrap=True), text(f"What to do: {do}", wrap=True)
        for line in lines:
            line.setTextFormat(Qt.TextFormat.RichText)
        box.setLayout(column(*lines, gap=3))
        return box
