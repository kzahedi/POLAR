"""The queue: which runs wait for another one to finish, and the hand on it."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QInputDialog, QWidget

from polar.begin import WAITS, candidates, queue
from polar.rundata import RunData, runs
from polar.window import theme, words
from polar.window.actions import Actions
from polar.window.widgets import button, clear, column, dress, row, rule, text
from polar.window.work import background

MOST = 4  # lines


class Waiting(QWidget):
    """Below the list of runs. Hidden as long as no run waits and the chosen one could not."""

    def __init__(self, actions: Actions, folder: Path, chosen: Callable[[], RunData | None]):
        super().__init__()
        self.actions, self.folder, self.chosen, self.shown = actions, folder, chosen, None
        self.lines = column(gap=6)
        self.setLayout(column(rule(), self.lines, gap=10))
        self.lines.setContentsMargins(18, 0, 12, 10)
        self.hide()
        self.clock = QTimer(self, singleShot=True)
        self.clock.timeout.connect(self.read)
        self.clock.start(0)

    def read(self) -> None:
        """Beside the window, and again a second after it is done."""
        run = self.chosen()

        def look() -> tuple:
            found = runs(self.folder)
            return queue(found), candidates(found, run.folder) if run else []

        def then(both: tuple) -> None:
            links, ahead = both
            waits = run is not None and any(q["run"] == run.name for q in links)
            self._show(links, run.name if run and not waits else "", ahead if self.actions.commands is not None and not waits else [])
            self.clock.start(1000)

        background(self, look, then, lambda _: self.clock.start(5000))

    def _show(self, links: list[dict], name: str, ahead: list[str]) -> None:
        if (now := (links, name, ahead)) == self.shown:
            return
        self.shown = now
        clear(self.lines)
        if links:
            head = text("Queue", "strong", tip="One after the other, so together they never use more simulators than one of them")
            self.lines.addWidget(head)
        waiting = {q["run"] for q in links}
        for q in links[:MOST]:
            line = text(f"<b>{q['run']}</b> begins after {q['after']}", "small", wrap=True, tip=WAITS.format(first=q["after"]))
            back = button("Take back", "quiet", lambda r=q["run"]: self._do(r, ""), f"{q['run']} does not begin by itself any more. The run stays")
            back.setStyleSheet(f"font-size: {theme.SMALL}px; min-height: 18px; padding: 0 4px;")
            one = row(line, back, gap=4)
            one.setStretch(0, 1)
            self.lines.addLayout(one)
            if q["state"] in ("stopped", "problem") and q["after"] not in waiting:  # one that waits itself is not late
                says = text(f"{q['after']} {'has a problem' if q['state'] == 'problem' else 'is not working'}. {q['run']} waits until it has gone on and finished.", "small", wrap=True)
                dress(says, "small", theme.WARN)
                self.lines.addWidget(says)
        if len(links) > MOST:
            self.lines.addWidget(text(f"and {len(links) - MOST} more", "small"))
        if ahead:
            label = f"Start after {ahead[0] if len(ahead[0]) < 20 else ahead[0][:18] + '…'}" if len(ahead) == 1 else "Start after another run…"
            self.lines.addLayout(row(button(label, "", lambda: self.ask(name, ahead), f"Puts {name} into the queue. {WAITS.format(first=ahead[0] if len(ahead) == 1 else 'the other run')}"), None))
        self.setVisible(bool(links or ahead))

    def ask(self, name: str, ahead: list[str]) -> None:
        """Puts a run behind one that is not finished; asks which one if there are several."""
        if len(ahead) > 1:
            after, ok = QInputDialog.getItem(self, "Start after another run", f"{name} begins when this run has finished:", ahead, 0, False)
            if not ok:
                return
        else:
            after = ahead[0]
        self._do(name, after)

    def _do(self, name: str, after: str) -> None:
        def done(found: dict) -> None:
            self.actions.tell(f"{name} begins when {found['after']} has finished." if found.get("after") else f"{name} does not wait any more.")
            self.clock.start(0)

        self.actions.do(self, "start_after", done, run=name, after=after)
