"""What can be done with a whole run: the menu of the list, and the questions behind it."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QPoint, QProcess, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import QCheckBox, QDialog, QGridLayout, QLineEdit, QListView, QMenu, QSpinBox, QWidget, QWidgetAction

from polar import manage
from polar.window import theme, words
from polar.window.actions import Actions
from polar.window.widgets import button, column, row, text
from polar.window.work import background

FINDER = "Show in Finder" if sys.platform == "darwin" else "Show the folder"
KEYS = [QKeySequence("Ctrl+Return"), QKeySequence("Shift+F10"), QKeySequence(Qt.Key.Key_Menu)]  # a keyboard of a Mac has no key for menus


def size(megabytes: float) -> str:
    """0.4 MB, 38 MB, 1.2 GB."""
    value, unit = (megabytes / 1000, "GB") if megabytes >= 999.5 else (megabytes, "MB")
    return "under 0.1 MB" if 0 < megabytes < 0.05 else f"{value:.{1 if value < 9.95 else 0}f} {unit}"


def show_folder(folder: Path) -> None:
    if sys.platform == "darwin":
        QProcess.startDetached("/usr/bin/open", ["-R", str(folder)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class RunList(QListView):
    """A list of runs whose menu opens with the right button or a key. The right button does not choose another run: that would close what is shown live."""

    wanted = Signal(object, object)  # the place of the run in the list, and where the menu goes
    folded = Signal(str)  # the name of a group whose head was clicked

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
        elif (at := self.indexAt(event.position().toPoint())).isValid() and not at.flags():
            event.accept()
            self.folded.emit(at.data())
        else:
            super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:
        event.accept()
        if event.reason() == event.Reason.Mouse:
            at = self.indexAt(event.pos())
            if at.isValid() and at.flags():
                self.wanted.emit(at, event.globalPos())
        else:
            self.ask()

    def keyPressEvent(self, event) -> None:
        pressed = QKeySequence(event.keyCombination())
        if pressed in KEYS or pressed == QKeySequence("Ctrl+Enter"):
            event.accept()
            self.ask()
        else:
            super().keyPressEvent(event)

    def ask(self) -> None:
        """The menu of the current run, next to it."""
        at = self.currentIndex()
        if at.isValid():
            self.scrollTo(at)
            self.wanted.emit(at, self.viewport().mapToGlobal(self.visualRect(at).bottomLeft() + QPoint(18, 0)))


class RunMenu:
    """Makes the menu and does what is chosen in it. `changed` is called after something has changed on the disk."""

    def __init__(self, window: QWidget, actions: Actions, runs: Path, changed: Callable[[], None], like: Callable[[Path], None] | None = None, after: Callable[[Path], None] | None = None):
        self.window, self.actions, self.runs, self.changed, self.like, self.after = window, actions, runs, changed, like, after
        self.menu: QMenu | None = None
        self.dialog: QDialog | None = None

    def open(self, folder: Path, where: QPoint, archived: bool = False) -> None:
        """First looks beside the window whether somebody uses the run, then shows the menu."""

        def look() -> tuple[dict, str]:
            return manage.marks(folder), manage.hindrance(self.runs, folder)

        background(self.window, look, lambda found: self._show(folder, where, archived, *found), self.actions.problem)

    def _show(self, folder: Path, where: QPoint, archived: bool, marks: dict, why: str) -> None:
        if self.menu:
            self.menu.close()
        self.menu = menu = QMenu(self.window)
        menu.setToolTipsVisible(True)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.destroyed.connect(lambda *_: self.menu is menu and setattr(self, "menu", None))
        head = QWidget()
        name = text(folder.name if len(folder.name) < 34 else folder.name[:15] + "…" + folder.name[-15:], "strong")
        reason = [text(why, "small", wrap=True)] if why else []  # also for those who come with the keyboard and see no tooltip
        for r in reason:
            r.setFixedWidth(230)
        head.setLayout(column(name, *reason, gap=3, margins=(14, 6, 14, 6)))
        about = QWidgetAction(menu)
        about.setDefaultWidget(head)
        about.setEnabled(False)
        menu.addAction(about)
        menu.addSeparator()
        only = "" if self.actions.commands is not None else "This window can only show runs"

        def add(label: str, does: Callable[[], None], against: str = "", tip: str = "") -> QAction:
            a = menu.addAction(label)
            a.setEnabled(not against)
            a.setToolTip(against or tip or label)
            a.triggered.connect(lambda *_: does())
            return a

        if archived:
            add("Bring back", lambda: self._do("bring_back", folder, f"{folder.name} is back in the list."), only or why, "Puts it into the list of runs again")
        else:
            if self.like and self.after:
                add("New run like this…", lambda: self.like(folder), only, "With everything this run has. You change what shall be different")
                add("Begin after…", lambda: self.after(folder), only, "Lets this run wait until another one has finished")
                menu.addSeparator()
            star = marks.get("star", False)
            add("Remove the star" if star else "Star", lambda: self._do("mark", folder, "", star=not star), only, "Starred runs come first in the list")
            add("Note…", lambda: self.note(folder, marks.get("note", "")), only, "What you want to remember about this run")
            add("Rename…", lambda: self.rename(folder), only or why)
        menu.addSeparator()
        add("Free up space…", lambda: self.free(folder), only, "Shows what takes the room, and deletes recordings or policies")
        add(FINDER, lambda: show_folder(folder))
        menu.addSeparator()
        if not archived:
            add("Archive", lambda: self._do("archive", folder, f"{folder.name} is in the archive now, below the list."), only or why, "Takes it out of the list. Everything is kept, and you can bring it back")
        add("Move to Trash…", lambda: self.delete(folder), only or why, "The whole run. You are asked first")
        menu.popup(where)

    def _do(self, name: str, folder: Path, says: str, **given: Any) -> None:
        def then(found: dict) -> None:
            if says or found.get("message"):
                self.actions.tell(" ".join(filter(None, (says, found.get("message") and found["message"] + "."))))
            self.changed()

        self.actions.do(self.window, name, then, None, run=folder.name, **given)

    def _open(self, dialog: QDialog) -> None:
        self.dialog = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda *_: self.dialog is dialog and setattr(self, "dialog", None))
        dialog.finished.connect(lambda *_: self.changed())
        dialog.open()

    def rename(self, folder: Path) -> None:
        self._open(Words(self.window, self.actions, folder, "rename", "to", folder.name, "Rename", "Another name for this run", "Letters, numbers, spaces and - _ . + ( ) are possible."))

    def note(self, folder: Path, now: str) -> None:
        self._open(Words(self.window, self.actions, folder, "mark", "note", now, "Save", f"A note for {folder.name}", "It stands in the list below the name. An empty note is taken away."))

    def free(self, folder: Path) -> None:
        self._open(Space(self.window, self.actions, folder))

    def delete(self, folder: Path) -> None:
        self._open(Delete(self.window, self.actions, folder))


class Question(QDialog):
    """A heading, something below it, and two buttons. What goes wrong is said in it, and it stays open."""

    def __init__(self, window: QWidget, title: str, yes: str, inside, width: int = 420):
        super().__init__(window)
        self.setWindowTitle(title)
        self.setFixedWidth(width)
        self.problem = text("", "normal", wrap=True)
        self.problem.hide()
        self.cancel = button("Cancel", "", self.reject)
        self.yes = button(yes, "main", self.go)
        heading = text(title, "heading", wrap=True)
        self.setLayout(column(heading, inside, self.problem, row(None, self.cancel, self.yes), gap=14, margins=(24, 20, 24, 18)))

    def go(self) -> None:
        raise NotImplementedError

    def busy(self, busy: bool) -> None:
        self.yes.setEnabled(not busy)
        self.problem.hide()

    def failed(self, message: str) -> None:
        self.busy(False)
        self.problem.setText(message)
        self.problem.setStyleSheet(f"color: {theme.BAD}; background: transparent;")
        self.problem.show()
        self.adjustSize()


class Words(Question):
    """One line of text: a name or a note."""

    def __init__(self, window: QWidget, actions: Actions, folder: Path, command: str, field: str, now: str, yes: str, title: str, says: str):
        self.actions, self.folder, self.command, self.field = actions, folder, command, field
        self.edit = QLineEdit(now)
        self.edit.setMaxLength(manage.LONGEST_NOTE if field == "note" else 80)
        super().__init__(window, title, yes, column(self.edit, text(says, "small", wrap=True), gap=6))
        self.yes.setDefault(True)
        self.adjustSize()
        self.edit.selectAll()
        self.edit.setFocus()

    def go(self) -> None:
        said = self.edit.text().strip()
        if self.command == "rename" and said in ("", self.folder.name):
            return self.reject()
        self.busy(True)
        self.actions.do(self, self.command, lambda _: self.accept(), self.failed, run=self.folder.name, **{self.field: said})


class Delete(Question):
    """The only way to the Trash in the window. It can be agreed to when it is known what is lost."""

    def __init__(self, window: QWidget, actions: Actions, folder: Path):
        self.actions, self.folder = actions, folder
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(20)
        self.grid.setVerticalSpacing(5)
        self.grid.setColumnStretch(1, 1)
        self.values = {}
        for i, name in enumerate(("Size", "Updates", "Best return", "Note")):
            label, self.values[name] = text(name, "muted"), text("…", wrap=name == "Note")
            self.grid.addWidget(label, i, 0, Qt.AlignmentFlag.AlignTop)
            self.grid.addWidget(self.values[name], i, 1)
        self.values["Note"].setTextFormat(Qt.TextFormat.PlainText)
        self.note_row = self.grid.itemAtPosition(3, 0).widget(), self.values["Note"]
        says = text("The whole run goes to the Trash: everything it has learned and recorded. As long as the Trash is not emptied, you can put it back from there.", wrap=True)
        super().__init__(window, f"Move {folder.name} to the Trash?", "Move to Trash", column(self.grid, says, gap=14))
        self.yes.setProperty("look", "")
        self.yes.setStyleSheet(f"QPushButton {{ color: {theme.BAD}; }} QPushButton:disabled {{ color: {theme.FAINT}; }}")
        self.yes.setAutoDefault(False)
        self.cancel.setDefault(True)
        self.cancel.setFocus()
        self.yes.setEnabled(False)
        for w in self.note_row:
            w.hide()
        actions.do(self, "about_run", self._known, self._unknown, run=folder.name)

    def _known(self, run: dict) -> None:
        self.values["Size"].setText(size(run["megabytes"]))
        self.values["Updates"].setText(f"{run['update']:,} ({words.number(run['steps'])} steps)" if run["steps"] else "none, it has not begun")
        self.values["Best return"].setText("none yet" if run["best"] is None else words.number(run["best"]))
        self.values["Note"].setText(run["note"])
        for w in self.note_row:
            w.setVisible(bool(run["note"]))
        self.yes.setEnabled(True)
        self.adjustSize()

    def _unknown(self, message: str) -> None:
        self.failed(message)
        self.yes.setEnabled(False)

    def go(self) -> None:
        self.busy(True)

        def then(_) -> None:
            self.actions.tell(f"{self.folder.name} is in the Trash.")
            self.accept()

        self.actions.do(self, "delete_run", then, self.failed, run=self.folder.name)


class Space(Question):
    """What takes the room, and how much of it may go."""

    PARTS = {"recordings": ("Recorded episodes", "The newest stay, and some of the whole time before", 100),
             "policies": ("Saved policies", "The last and the best always stay", 100),
             "set aside": ("Set aside", "What was learned after the last saved state before a crash", 0)}

    def __init__(self, window: QWidget, actions: Actions, folder: Path):
        self.actions, self.folder, self.known = actions, folder, {}
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(10)
        self.grid.setColumnStretch(0, 1)
        self.ticks: dict[str, QCheckBox] = {}
        self.sizes, self.keep = {}, {}
        for i, (part, (label, tip, keep)) in enumerate(self.PARTS.items()):
            tick = self.ticks[part] = QCheckBox(label)
            tick.setToolTip(tip)
            tick.setEnabled(False)
            tick.toggled.connect(lambda *_: self._sum())
            self.sizes[part] = text("…", "muted")
            self.grid.addWidget(tick, i, 0)
            self.grid.addWidget(self.sizes[part], i, 1, Qt.AlignmentFlag.AlignRight)
            if part != "set aside":  # that is only deleted as a whole
                box = self.keep[part] = QSpinBox(prefix="keep ", maximum=10_000_000, value=keep)
                box.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
                box.setFixedWidth(96)
                box.setToolTip(tip)
                box.setEnabled(False)
                box.valueChanged.connect(lambda *_: self._sum())
                self.grid.addWidget(box, i, 2)
        self.rest = text("", "small", wrap=True)
        self.sum = text("", wrap=True)
        super().__init__(window, f"Free up space in {folder.name}", "Delete for good", column(self.grid, self.rest, self.sum, gap=12), 480)
        self.yes.setProperty("look", "")
        self.yes.setStyleSheet(f"QPushButton {{ color: {theme.BAD}; }} QPushButton:disabled {{ color: {theme.FAINT}; }}")
        self.yes.setAutoDefault(False)
        self.cancel.setText("Close")
        self.cancel.setDefault(True)
        self.yes.setEnabled(False)
        self._look()

    def _look(self) -> None:
        background(self, lambda: manage.space(self.folder), self._known, self.failed)

    def failed(self, message: str) -> None:
        super().failed(message)
        self.yes.setEnabled(False)

    def _known(self, space: dict) -> None:
        self.known = space
        for part, tick in self.ticks.items():
            files, there = space[part]["files"], space[part]["megabytes"]
            self.sizes[part].setText(f"{files:,} files, {size(there)}" if files else "none")
            tick.setEnabled(files > 0)
            tick.setChecked(False)
            if part in self.keep:
                self.keep[part].setEnabled(files > 0)
        self.rest.setText(f"The whole run takes {size(space['all']['megabytes'])}. The curves, the settings and the state to go on from are {size(space['rest']['megabytes'])} of it and stay.")
        self._sum()

    def _chosen(self) -> list[tuple[str, int, int]]:
        """What to delete, how many stay, and how many go."""
        out = []
        for part, tick in self.ticks.items():
            files = self.known.get(part, {}).get("files", 0)
            stay = min(self.keep[part].value(), files) if part in self.keep else 0
            if tick.isChecked() and files > stay:
                out.append((part, stay, files - stay))
        return out

    def _sum(self) -> None:
        chosen = self._chosen()
        frees = math.fsum(self.known[p]["megabytes"] * go / self.known[p]["files"] for p, _, go in chosen)
        self.sum.setText(f"{sum(go for *_, go in chosen):,} files go, about {size(frees)}. They do not go to the Trash and cannot be brought back." if chosen
                         else "There is nothing to delete: so many are not there." if any(t.isChecked() for t in self.ticks.values()) else "Tick what may go.")
        self.yes.setEnabled(bool(chosen))
        self.adjustSize()

    def go(self) -> None:
        left, freed = self._chosen(), []
        self.busy(True)

        def one(found: dict | None = None) -> None:
            if found:
                freed.append(found["megabytes"])
            if left:
                part, stay, _ = left.pop(0)
                given = {"keep": stay} if stay else {}
                self.actions.do(self, "delete", one, self.failed, what=part, run=str(self.folder), by="person", **given)
            else:
                self.actions.tell(f"{size(math.fsum(freed))} of {self.folder.name} are free now.")
                self.accept()

        one()
