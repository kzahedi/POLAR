"""Numbers as coloured fields with names: weights of a layer, influence of observations on joints. And how often each size of a weight occurs."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme
from .view_parts import AMOUNT, SIGNED, SMALL, Group, colour, font, groups, number, picture, strong_limit, text_width

GAP = 5


class MatrixView(QWidget):
    """Rows with names, columns with names or numbers. The value under the pointer stands on top."""

    clicked = Signal(int, int)

    def __init__(self, hint: str = "Point at a field to read its value"):
        super().__init__()
        self.values = np.zeros((0, 0))
        self.hint, self.signed, self.limit = hint, True, 1.0
        self.marked_row = -1
        self._over = (-1, -1)
        self._images: list[tuple[QImage, int, int]] | None = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_values(self, values: np.ndarray, rows: list[str], columns: list[str], limit: float | None = None, signed: bool = True, column_word: str = "", arrow: str = " · ") -> None:
        self.values = np.asarray(values, float)
        if [rows, columns, column_word] != getattr(self, "_names", None):
            self._names = [rows, columns, column_word]
            self.rows, self.columns, self.column_word = rows, columns, column_word
            self.row_groups, self.row_short = groups(rows)
            self.column_groups, self.column_short = groups(columns) if not column_word else ([Group("", tuple(range(len(columns))))], columns)
            self._over = (-1, -1)
            self.setMinimumSize(self.minimumSizeHint())
        self.limit, self.signed, self.arrow = limit or strong_limit(self.values), signed, arrow
        self._images = None
        self.update()

    def mark(self, row: int) -> None:
        self.marked_row = row
        self.update()

    def minimumSizeHint(self) -> QSize:
        return QSize(260, int(self.values.shape[0] * 9 + 90)) if self.values.size else QSize(200, 120)

    # Places

    def _places(self) -> None:
        small, strong = font(self, SMALL), font(self, SMALL, True)
        self._names_left = text_width(strong, [g.name for g in self.row_groups]) + 12 if self.row_groups[0].name else 0
        left = self._names_left + text_width(small, self.row_short) + 12
        foot = 20
        if not self.column_word:
            foot = text_width(small, self.column_short) + 14 + (28 if self.column_groups[0].name else 0)
        area = QRectF(left, 26, self.width() - left - 4, self.height() - 26 - foot)
        rows, columns = self.values.shape
        gaps_y, gaps_x = GAP * (len(self.row_groups) - 1), GAP * (len(self.column_groups) - 1)
        self._h = min((area.height() - gaps_y) / max(rows, 1), 30)
        self._w = min((area.width() - gaps_x) / max(columns, 1), 90)
        self.area = area
        self._y, self._x = np.empty(rows), np.empty(columns)
        for parts, places, size, start in ((self.row_groups, self._y, self._h, area.top()), (self.column_groups, self._x, self._w, area.left())):
            for g in parts:
                for i in g.members:
                    places[i] = start
                    start += size
                start += GAP

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        if not self.values.size:
            return
        self._places()
        low = -self.limit if self.signed else 0.0
        if self._images is None:
            ramp = SIGNED if self.signed else AMOUNT
            self._images = [(picture(self.values[np.ix_(a.members, b.members)], low, self.limit, ramp), a.members[0], b.members[0]) for a in self.row_groups for b in self.column_groups]
        for image, i, j in self._images:
            p.drawImage(QRectF(self._x[j], self._y[i], self._w * image.width(), self._h * image.height()), image)
        if self._w > 34 and self._h > 11:
            p.setFont(font(self, SMALL))
            for (i, j), v in np.ndenumerate(self.values):
                p.setPen(QColor(theme.TEXT) if abs(v) > 0.02 * self.limit else QColor(theme.FAINT))
                p.drawText(QRectF(self._x[j], self._y[i], self._w, self._h), Qt.AlignmentFlag.AlignCenter, number(v, self.signed))
        elif self._w > 5 and self._h > 5:
            p.setPen(QPen(QColor(theme.BACKGROUND), 1))
            for x in self._x:
                p.drawLine(QPointF(x, self._y.min()), QPointF(x, self._y.max() + self._h))
            for y in self._y:
                p.drawLine(QPointF(self._x.min(), y), QPointF(self._x.max() + self._w, y))
        self._draw_names(p)
        self._draw_pointer(p)

    def _draw_names(self, p: QPainter) -> None:
        small, strong = font(self, int(min(max(self._h, 8), 11))), font(self, SMALL, True)
        i_over, j_over = self._over
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for g in self.row_groups:
            p.setFont(small)
            for i in g.members:
                p.setPen(QColor(theme.ACCENT if i == self.marked_row else theme.TEXT if i == i_over or i_over < 0 else theme.MUTED))
                p.drawText(QRectF(0, self._y[i] - 3, self.area.left() - 6, self._h + 6), right, self.row_short[i])
            if g.name:
                top, bottom = self._y[g.members[0]], self._y[g.members[-1]] + self._h
                p.setFont(strong)
                p.setPen(QColor(theme.MUTED))
                p.drawText(QRectF(0, (top + bottom) / 2 - 8, self._names_left - 10, 16), right, g.name)
                p.fillRect(QRectF(self._names_left - 6, top + 1, 1, bottom - top - 2), QColor(theme.LINE))
        bottom = self._y.max(initial=0) + self._h
        p.setPen(QColor(theme.MUTED))
        p.setFont(font(self, SMALL))
        if self.column_word:
            step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 1000) if s * self._w >= 26)
            for k in range(len(self.columns)):
                if k % step == 0 or k == j_over:
                    p.setPen(QColor(theme.TEXT if k == j_over else theme.MUTED))
                    if j_over >= 0 and k != j_over and abs(k - j_over) * self._w < 26:
                        continue
                    p.drawText(QRectF(self._x[k] - 20, bottom + 3, 40 + self._w, 14), Qt.AlignmentFlag.AlignCenter, self.column_short[k])
            return
        longest = text_width(font(self, SMALL), self.column_short)
        for g in self.column_groups:
            p.setFont(font(self, SMALL))
            for j in g.members:
                p.save()
                p.translate(self._x[j] + self._w / 2, bottom + 5)
                p.setPen(QColor(theme.TEXT if j == j_over or j_over < 0 else theme.MUTED))
                if self._w > longest + 6:
                    p.drawText(QRectF(-self._w / 2, 0, self._w, 14), Qt.AlignmentFlag.AlignCenter, self.column_short[j])
                else:
                    p.rotate(-90)
                    p.drawText(QRectF(-longest - 2, -7, longest + 2, 14), right, self.column_short[j])
                p.restore()
            if g.name:
                p.setFont(strong)
                p.setPen(QColor(theme.MUTED))
                x0, x1 = self._x[g.members[0]], self._x[g.members[-1]] + self._w
                tight = QFontMetricsF(strong).horizontalAdvance(g.name) > x1 - x0 + GAP - 2
                p.drawText(QRectF(x0 - 20, bottom + longest + 10, x1 - x0 + 40, 26), Qt.AlignmentFlag.AlignHCenter, g.name.replace(" ", "\n") if tight else g.name)

    def _draw_pointer(self, p: QPainter) -> None:
        i, j = self._over
        p.setFont(font(self, theme.SMALL))
        if i < 0:
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(self.area.left(), 0, self.area.width(), 20), Qt.AlignmentFlag.AlignVCenter, self.hint)
            return
        v = self.values[i, j]
        p.setPen(QPen(colour(theme.TEXT, 0.9), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(self._x[j], self._y[i], self._w, self._h))
        column = f"{self.column_word} {self.columns[j]}".strip()
        text = f"{self.rows[i]}{self.arrow}{column}   "
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(self.area.left(), 0, self.area.width(), 20), Qt.AlignmentFlag.AlignVCenter, text)
        p.setFont(font(self, theme.SMALL, True))
        p.setPen(QColor(theme.POSITIVE if v > 0 else theme.NEGATIVE) if self.signed else QColor(theme.ACCENT))
        x = self.area.left() + QFontMetricsF(font(self, theme.SMALL)).horizontalAdvance(text)
        p.drawText(QRectF(x, 0, 90, 20), Qt.AlignmentFlag.AlignVCenter, number(v, self.signed))

    # The pointer

    def _field(self, point: QPointF) -> tuple[int, int]:
        if not self.values.size or not hasattr(self, "_x"):
            return -1, -1
        j = np.flatnonzero((self._x <= point.x()) & (point.x() < self._x + self._w))
        i = np.flatnonzero((self._y <= point.y()) & (point.y() < self._y + self._h))
        return (int(i[0]), int(j[0])) if len(i) and len(j) else (-1, -1)

    def mouseMoveEvent(self, event) -> None:
        found = self._field(event.position())
        if found != self._over:
            self._over = found
            self.update()

    def leaveEvent(self, event) -> None:
        self._over = (-1, -1)
        self.update()

    def mousePressEvent(self, event) -> None:
        self.clicked.emit(*self._field(event.position()))


class Histogram(QWidget):
    """How many weights have which size, one line for each layer. What counts as near zero is shaded."""

    def __init__(self):
        super().__init__()
        self.layers: list[tuple[str, np.ndarray]] = []
        self.zero = 0.0
        self.setMinimumHeight(110)

    def show_weights(self, layers: list[tuple[str, np.ndarray]], zero: float) -> None:
        self.layers, self.zero = [(n, np.asarray(w, float).ravel()) for n, w in layers], zero
        everything = np.concatenate([w for _, w in self.layers]) if self.layers else np.zeros(1)
        self.edge = max(float(np.quantile(np.abs(everything), 0.998)), 1e-6)
        self.counts = [np.histogram(np.clip(w, -self.edge, self.edge), 60, (-self.edge, self.edge))[0] / max(w.size, 1) for _, w in self.layers]
        self.update()

    def paintEvent(self, event) -> None:
        if not self.layers:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = font(self, SMALL)
        p.setFont(f)
        head = 14 * len(self.layers) + 2
        box = QRectF(2, head, self.width() - 4, self.height() - head - 16)
        for k, (name, w) in enumerate(self.layers):
            p.fillRect(QRectF(2, 14 * k + 6, 10, 2), QColor(theme.SERIES[k % 8]))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(17, 14 * k, self.width() - 60, 14), Qt.AlignmentFlag.AlignVCenter, name)
            p.drawText(QRectF(self.width() - 80, 14 * k, 78, 14), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"±{number(float(w.std()))}")
        to_x = lambda v: box.center().x() + v / self.edge * box.width() / 2
        p.fillRect(QRectF(to_x(-self.zero), box.top(), max(to_x(self.zero) - to_x(-self.zero), 1), box.height()), QColor(theme.RAISED))
        top = max(float(c.max()) for c in self.counts) or 1
        for k, counts in enumerate(self.counts):
            p.setPen(QPen(QColor(theme.SERIES[k % 8]), 1.3))
            xs = np.linspace(box.left(), box.right(), len(counts) + 1)[:-1] + box.width() / len(counts) / 2
            p.drawPolyline([QPointF(x, box.bottom() - c / top * box.height()) for x, c in zip(xs, counts)])
        p.setPen(QColor(theme.LINE))
        p.drawLine(box.bottomLeft(), box.bottomRight())
        p.setPen(QColor(theme.MUTED))
        for v, flag in ((-self.edge, Qt.AlignmentFlag.AlignLeft), (0.0, Qt.AlignmentFlag.AlignHCenter), (self.edge, Qt.AlignmentFlag.AlignRight)):
            p.drawText(QRectF(2, box.bottom() + 2, self.width() - 4, 14), flag, "0" if v == 0 else number(v))
