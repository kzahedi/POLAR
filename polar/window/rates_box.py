"""How decisions, physics steps and solver iterations belong together, below the field for the solver iterations."""

from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

from polar import rates
from polar.window import theme
from polar.window.forms import SettingsForm
from polar.window.widgets import clear, column, text


class RatesBox(QWidget):
    """One line for each thing, from large to small. Nothing can be set here."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("rates")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(f"#rates {{ background: {theme.SURFACE}; border: 1px solid {theme.LINE}; border-radius: 6px; }}")
        self.shown: tuple | None = None
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(5)
        self.grid.setColumnStretch(1, 1)
        self.source = text("", "small", wrap=True)
        self.setLayout(column(self.grid, self.source, gap=8, margins=(12, 10, 12, 10)))
        self.hide()

    def follow(self, task: dict, options: SettingsForm, method: SettingsForm) -> None:
        """What is typed in the forms, for a robot in YARS. May be called as often as one likes."""
        solver, every = options.rows.get("solver_iterations"), method.rows.get("steps_per_update")
        if not solver or not task:
            self.setVisible(False)
            return
        new = rates.lines(task, solver.read()[0], every and every.read()[0] or 0), rates.source(task)
        if new != self.shown:
            self.shown = new
            self._fill(*new)
        self.setVisible(True)

    def _fill(self, lines: list[rates.Line], source: str) -> None:
        clear(self.grid)
        top = Qt.AlignmentFlag.AlignTop
        for i, line in enumerate(lines):
            note = f"<br><span style='color:{theme.BAD if line.wrong else theme.MUTED}; font-size:{theme.SMALL}px'>{html.escape(line.note)}</span>" if line.note else ""
            self.grid.addWidget(text(line.one, "muted"), i, 0, top)
            self.grid.addWidget(text(html.escape(line.has) + note, wrap=True), i, 1, top)
        self.source.setText(source)

    def texts(self) -> list[str]:
        """What can be read here."""
        return [l.text() for l in self.findChildren(QLabel) if not l.isHidden()] if self.shown else []
