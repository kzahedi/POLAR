"""A policy that is a table: a row for each state, a column for each action, with p(a|s) or Q(s, a)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QRectF, QSortFilterProxyModel, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QStyledItemDelegate, QTableView

from . import theme
from .view_parts import AMOUNT, SIGNED, number, ramp_colour

SORT = Qt.ItemDataRole.UserRole


class _Table(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.states: list[str] = []
        self.actions: list[str] = []
        self.values = np.zeros((0, 0))
        self.visits = np.zeros(0)
        self.signed = False

    def words(self, i: int, j: int) -> str:
        return number(self.values[i, j], True) if self.signed else f"{self.values[i, j]:.2f}"

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.states)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.actions) + 2

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return (["State", "Visits"] + self.actions)[section] if section < self.columnCount() else None
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return int(Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if section == 0 else Qt.AlignmentFlag.AlignHCenter))
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        i, j = index.row(), index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self.states[i] if j == 0 else f"{int(self.visits[i]):,}" if j == 1 else self.words(i, j - 2)
        if role == SORT:
            return self.states[i] if j == 0 else float(self.visits[i]) if j == 1 else float(self.values[i, j - 2])
        if role == Qt.ItemDataRole.ForegroundRole and self.visits[i] == 0:
            return QColor(theme.FAINT)
        if role == Qt.ItemDataRole.TextAlignmentRole and j == 1:
            return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{self.states[i]}\n" + (f"visited {int(self.visits[i]):,} times" if self.visits[i] else "never visited: these numbers are only the starting values")
        return None


class _Fields(QStyledItemDelegate):
    def __init__(self, view: "TableView"):
        super().__init__(view)
        self.view = view

    def paint(self, p: QPainter, option, index) -> None:
        t = self.view.table
        j = index.column() - 2
        i = self.view.rows.mapToSource(index).row()
        v, known = t.values[i, j], t.visits[i] > 0
        p.save()
        p.setOpacity(1.0 if known else 0.28)
        box = QRectF(option.rect).adjusted(1, 1, -1, -1)
        c = ramp_colour(v, -self.view.limit, self.view.limit, SIGNED) if t.signed else ramp_colour(v, 0, 1, AMOUNT)
        p.fillRect(box, c)
        best = v == t.values[i].max() and known
        light = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue() > 130
        p.setPen(QColor(theme.BACKGROUND if light else theme.TEXT if best else theme.MUTED))
        f = p.font()
        f.setBold(bool(best))
        p.setFont(f)
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, t.words(i, j))
        if i == self.view.now:
            p.setOpacity(1)
            p.fillRect(QRectF(option.rect.left(), option.rect.bottom(), option.rect.width(), 1), QColor(theme.ACCENT))
            if j == self.view.action:
                p.setPen(QColor(theme.TEXT))
                p.drawRect(box)
        p.restore()


class TableView(QTableView):
    """Can be sorted by each column and searched by the words of the states."""

    def __init__(self):
        super().__init__()
        self.table, self.rows = _Table(), QSortFilterProxyModel()
        self.now, self.action, self.limit = -1, -1, 1.0
        self.rows.setSourceModel(self.table)
        self.rows.setSortRole(SORT)
        self.rows.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.setModel(self.rows)
        self.fields = _Fields(self)
        self.setSortingEnabled(True)
        self.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.setShowGrid(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(24)

    def show_table(self, values: np.ndarray, states: list[str], actions: list[str], visits: np.ndarray, signed: bool) -> None:
        t = self.table
        new = t.states != states or t.actions != actions
        if new:
            t.beginResetModel()
        t.states, t.actions, t.values, t.visits, t.signed = list(states), list(actions), np.asarray(values, float), np.asarray(visits, float), signed
        seen = t.values[t.visits > 0] if (t.visits > 0).any() else t.values
        self.limit = max(float(np.abs(seen).max(initial=0)), 1e-9)
        if new:
            t.endResetModel()
            for j in range(2, len(actions) + 2):
                self.setItemDelegateForColumn(j, self.fields)
            self._widths()
        else:
            t.dataChanged.emit(t.index(0, 0), t.index(len(states) - 1, len(actions) + 1))

    def _widths(self) -> None:
        m, n = self.fontMetrics(), len(self.table.actions)
        least = [max(min(m.horizontalAdvance(a) + 34, 150), 64) for a in self.table.actions]
        state = min(max((m.horizontalAdvance(s) for s in self.table.states), default=100) + 28, max(self.viewport().width() - 78 - sum(least) - 4, 150))
        tight = max((m.horizontalAdvance(s) for s in self.table.states), default=0) + 12 > state
        self.setWordWrap(tight)
        self.verticalHeader().setDefaultSectionSize(2 * m.height() + 6 if tight else 24)
        header = self.horizontalHeader()
        header.setMinimumSectionSize(52)
        self.setColumnWidth(0, state)
        self.setColumnWidth(1, 78)
        room = self.viewport().width() - state - 78 - 2
        for j in range(n):
            self.setColumnWidth(j + 2, max(min(room // max(n, 1), 220), least[j]))
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.table.states:
            self._widths()

    def search(self, words: str) -> None:
        self.rows.setFilterFixedString(words.strip())

    def light(self, state: int, action: int) -> None:
        """The present state and the chosen action, while the robot moves."""
        if state != self.now:
            self.now, self.action = state, action
            if 0 <= state < len(self.table.states):
                self.scrollTo(self.rows.mapFromSource(self.table.index(state, 0)))
        self.action = action
        self.viewport().update()
