"""The one place where the window tells polar.commands what to do. Everything runs beside the window, which only hears how it ended."""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QObject, Signal

from polar.rundata import RunData
from polar.window.words import ACTIVE
from polar.window.work import background


class Actions(QObject):
    said = Signal(str, bool)  # a message for the person, and whether it is a problem

    def __init__(self, commands: Any = None):
        super().__init__()
        self.commands = commands

    def do(self, owner: QObject, name: str, then: Callable[[Any], None] | None = None, failed: Callable[[str], None] | None = None, /, **given: Any) -> None:
        """Calls a command by its name. A problem that nobody else takes is shown in the window."""

        def work() -> Any:
            if self.commands is None:
                raise RuntimeError("This window can only show runs: the part of POLAR that starts and changes them could not be loaded.")
            return self.commands.do(name, given)

        background(owner, work, then, failed or self.problem)

    def change(self, owner: QObject, run: RunData, what: dict[str, Any], why: str = "", then: Callable[[Any], None] | None = None, failed: Callable[[str], None] | None = None) -> None:
        """what: settings, losses, rewards, task, simulators, until; only what is different."""
        self.do(owner, "change", then, failed, run=str(run.folder), by="person", why=why, **what)

    def add_loss(self, owner: QObject, run: RunData, file: str) -> None:
        self.do(owner, "add_loss", lambda _: self.tell("The term was loaded. Its curve comes with the next update."), run=str(run.folder), file=file, by="person")

    def problem(self, message: str) -> None:
        self.said.emit(message, True)

    def tell(self, message: str) -> None:
        self.said.emit(message, False)


def begun(run: RunData) -> bool:
    """Whether the run has learned something, so that its shape is fixed."""
    return bool(run.metrics) or run.status.get("state") in ACTIVE or (run.folder / "state.pt").exists()
