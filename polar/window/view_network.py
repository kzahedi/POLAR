"""The structure of a network: observations and joints by name, neurons in between, connections by sign and size.

Thousands of connections at once are unreadable. So only the strongest of each layer are drawn (a slider says how
many), the neurons are placed next to what they listen to, and a click shows all connections of one neuron. A layer
with few connections is drawn whole: of the 64 to the output of a critic only two were left, as if it used no others.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QToolTip, QWidget

from . import theme
from .view_parts import SMALL, colour, font, groups, number, text_width

FEW = 100  # connections of a layer that can all be drawn
HEAD, FOOT, GROUP_GAP, BAR = 30, 8, 7, 44  # BAR: room for a bar, or for the value of a connection

_t = np.linspace(0, 1, 15)
ALONG = 3 * _t * (1 - _t) ** 2 * 0.42 + 3 * _t ** 2 * (1 - _t) * 0.58 + _t ** 3  # the same curve as in NetworkView._line
BEND = 3 * _t ** 2 * (1 - _t) + _t ** 3


def placed(weights: list[np.ndarray], first: np.ndarray) -> list[np.ndarray]:
    """For each hidden layer the order from top to bottom, so that a neuron is near what it listens to."""
    orders, position = [], first / max(len(first) - 1, 1)
    for w in weights[:-1]:
        strength = w ** 2
        centre = position @ strength / np.maximum(strength.sum(0), 1e-12)
        order = np.argsort(centre, kind="stable")
        orders.append(order)
        position = np.empty(len(order))
        position[order] = np.linspace(0, 1, len(order))
    return orders


class NetworkView(QWidget):
    selected = Signal(int, int)  # layer (0 = observations), number; -1, -1 for none

    def __init__(self):
        super().__init__()
        self.weights: list[np.ndarray] = []
        self.names: list[list[str]] = [[], []]
        self.share = 0.05
        self.choice: tuple[int, int] = (-1, -1)
        self.activity: list[np.ndarray] | None = None
        self.off: set[tuple[int, int]] = set()
        self.orders: list[np.ndarray] = []
        self.last_word, self.bar = "commands", BAR
        self._at: list[tuple[np.ndarray, np.ndarray]] = []
        self._still: QPixmap | None = None  # the connections
        self._words: QPixmap | None = None  # the names
        self._words_of: tuple = ()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    # What is shown

    def show_network(self, weights: list[np.ndarray], inputs: list[str], outputs: list[str], last_word: str = "commands", order_by: list[np.ndarray] | None = None) -> None:
        """Weights as (from, to). The places of the neurons stay as they are while the size of the network does."""
        same = [w.shape for w in weights] == [w.shape for w in self.weights] and inputs == self.names[0]
        self.weights, self.names, self.last_word = [np.asarray(w, float) for w in weights], [list(inputs), list(outputs)], last_word
        self._in_groups, self._in_short = groups(self.names[0])
        self._out_groups, self._out_short = groups(self.names[1])
        if not same or order_by is not None:
            rank = np.empty(len(inputs))
            rank[[i for g in self._in_groups for i in g.members]] = np.arange(len(inputs))
            self.orders = placed(order_by or self.weights, rank)
        if not same:
            self.choice, self.activity = (-1, -1), None
        self._scale = [max(float(np.abs(w).max(initial=0)), 1e-9) for w in self.weights]
        self.updateGeometry()
        self.setMinimumHeight(self.minimumSizeHint().height())
        self._place()

    def set_share(self, share: float) -> None:
        self.share = share
        self._still = None
        self.update()

    def set_activity(self, layers: list[np.ndarray] | None) -> None:
        """Activity of each layer, the observations first and the commands last."""
        if layers is not None and [len(a) for a in layers] != [len(x) for x, _ in self._at]:
            layers = None
        self.activity = None if layers is None else [np.asarray(a, float) for a in layers]
        self.update()

    def set_off(self, off: set[tuple[int, int]]) -> None:
        self.off = off
        self.update()

    def select(self, layer: int, index: int) -> None:
        self.choice = (layer, index)
        self.selected.emit(layer, index)
        self.update()

    def name(self, layer: int, index: int) -> str:
        if layer == 0:
            return self.names[0][index]
        if layer == len(self.weights):
            return self.names[1][index]
        return f"neuron {layer}.{index + 1}"

    def shown(self) -> int:
        return sum(self._count(w) for w in self.weights)

    # Places

    def minimumSizeHint(self) -> QSize:
        if not self.weights:
            return QSize(420, 240)
        rows = max(len(n) + (len(groups(n)[0]) - 1) * 0.6 for n in self.names)
        return QSize(330, int(max(rows * 10.5, max(w.shape[1] for w in self.weights[:-1]) * 5.5 if len(self.weights) > 1 else 0, 180)) + HEAD + FOOT)

    def sizeHint(self) -> QSize:
        return self.minimumSizeHint()

    def resizeEvent(self, event) -> None:
        self._place()

    def _rows(self, parts: list, count: int, top: float, bottom: float) -> np.ndarray:
        gap = min(GROUP_GAP, (bottom - top) * 0.02)
        step = min((bottom - top - gap * (len(parts) - 1)) / max(count, 1), 30)
        y = (top + bottom - step * count - gap * (len(parts) - 1)) / 2 + step / 2
        out = np.empty(count)
        for g in parts:
            for i in g.members:
                out[i] = y
                y += step
            y += gap
        return out

    def _place(self) -> None:
        self._still = self._words = None
        self._at = []
        if not self.weights:
            return self.update()
        f, strong = font(self, SMALL), font(self, SMALL, True)
        self.bar = BAR if self.width() >= 520 else 12
        high = (self.height() - HEAD - FOOT) / max(len(n) for n in self.names)
        parts = [g for g in self._in_groups + self._out_groups if g.name]
        self._upright = self.width() < 620 and all(text_width(strong, [g.name]) < high * len(g.members) + 4 for g in parts)  # names of groups turned round to save room
        self._left_group = text_width(strong, [g.name for g in self._in_groups]) + 14
        self._right_group = text_width(strong, [g.name for g in self._out_groups]) + 16
        if self._upright:
            self._left_group = 22 if self._in_groups[0].name else 0
            self._right_group = 22 if self._out_groups[0].name else 0
        left = self._left_group + text_width(f, self._in_short) + self.bar + 16
        right = self.width() - self._right_group - text_width(f, self._out_short) - self.bar - 16
        top, bottom = HEAD + 4, self.height() - FOOT
        xs = np.linspace(left, right, len(self.weights) + 1)
        for k, x in enumerate(xs):
            if k == 0:
                y = self._rows(self._in_groups, len(self.names[0]), top, bottom)
            elif k == len(self.weights):
                y = self._rows(self._out_groups, len(self.names[1]), top, bottom)
            else:
                n = len(self.orders[k - 1])
                step = min((bottom - top) / n, 26)
                y = np.empty(n)
                y[self.orders[k - 1]] = (top + bottom - step * n) / 2 + step * (np.arange(n) + 0.5)
            self._at.append((np.full(len(y), x), y))
        self.update()

    # Drawing

    def _count(self, w: np.ndarray) -> int:
        return int(np.count_nonzero(w)) if self.share >= 1 or w.size <= FEW else min(max(int(round(w.size * self.share)), 1), int(np.count_nonzero(w)))

    def _line(self, p: QPainter, k: int, i: int, j: int, size: float, positive: bool, full: float = 1.0) -> None:
        a, b = self._at[k], self._at[k + 1]
        x0, y0, x1, y1 = a[0][i], a[1][i], b[0][j], b[1][j]
        bend = (x1 - x0) * 0.42
        path = QPainterPath(QPointF(x0, y0))
        path.cubicTo(x0 + bend, y0, x1 - bend, y1, x1, y1)
        p.setPen(QPen(colour(theme.POSITIVE if positive else theme.NEGATIVE, full * (0.10 + 0.90 * size ** 2)), 0.6 + 2.6 * size ** 2.5))
        p.drawPath(path)

    def _strongest(self, k: int) -> np.ndarray:
        size = np.abs(self.weights[k]).ravel()
        n = self._count(self.weights[k])
        best = np.argpartition(-size, n - 1)[:n] if 0 < n < size.size else np.flatnonzero(size)
        return best[np.argsort(size[best])]

    def _layer_of(self, draw) -> QPixmap:
        """A picture of the size of this view that is kept."""
        ratio = self.devicePixelRatioF()
        pix = QPixmap(self.size() * ratio)
        pix.setDevicePixelRatio(ratio)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw(p)
        p.end()
        return pix

    def _draw_strongest(self, p: QPainter) -> None:
        for k, w in enumerate(self.weights):
            for n in self._strongest(k):
                i, j = divmod(int(n), w.shape[1])
                self._line(p, k, i, j, abs(w[i, j]) / self._scale[k], w[i, j] > 0)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        if not self.weights:
            p.setPen(QColor(theme.MUTED))
            p.setFont(font(self, 12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No network yet")
            return
        if self._still is None:
            self._still = self._layer_of(self._draw_strongest)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        layer, index = self.choice
        p.setOpacity(0.10 if layer >= 0 else 0.16 if self.activity is not None else 1.0)
        p.drawPixmap(0, 0, self._still)
        p.setOpacity(1.0)
        if layer >= 0:
            self._draw_choice(p, layer, index)
        elif self.activity is not None:
            self._draw_flow(p)
        what = (self.size(), self.devicePixelRatioF(), self.choice, frozenset(self.off))
        if self._words is None or what != self._words_of:
            self._words, self._words_of = self._layer_of(lambda q: (self._draw_heads(q), self._draw_names(q))), what
        p.drawPixmap(0, 0, self._words)
        self._draw_neurons(p)

    def _draw_choice(self, p: QPainter, layer: int, index: int) -> None:
        for k, values, line in ((layer - 1, None, 0), (layer, None, 1)):
            if not 0 <= k < len(self.weights):
                continue
            values = self.weights[k][index] if line else self.weights[k][:, index]
            limit = max(float(np.abs(values).max(initial=0)), 1e-9)
            for m in np.argsort(np.abs(values)):
                if values[m]:
                    i, j = (index, m) if line else (m, index)
                    self._line(p, k, int(i), int(j), abs(values[m]) / limit, values[m] > 0)

    def _draw_flow(self, p: QPainter) -> None:
        """The connections that carry most at this moment: weight times activity."""
        for k, w in enumerate(self.weights):
            flow = w * self.activity[k][:, None]
            size = np.abs(flow).ravel()
            n = min(24, size.size)
            best = np.argpartition(-size, n - 1)[:n]
            limit = max(float(size[best].max()), 1e-9)
            (x0, y0), (x1, y1) = self._at[k], self._at[k + 1]
            for m in best[np.argsort(size[best])]:
                if size[m] <= 0:
                    continue
                i, j = divmod(int(m), w.shape[1])
                strong = size[m] / limit
                p.setPen(QPen(colour(theme.POSITIVE if flow[i, j] > 0 else theme.NEGATIVE, 0.08 + 0.78 * strong ** 2), 0.6 + 2.6 * strong ** 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
                y = y0[i] + (y1[j] - y0[i]) * BEND
                x = x0[i] + (x1[j] - x0[i]) * ALONG
                p.drawLines([QLineF(*q) for q in zip(x[:-1].tolist(), y[:-1].tolist(), x[1:].tolist(), y[1:].tolist())])  # much faster than a curve

    def _draw_heads(self, p: QPainter) -> None:
        p.setFont(font(self, 11))
        p.setPen(QColor(theme.MUTED))
        last = len(self.weights)
        for k, (x, y) in enumerate(self._at):
            word = "observations" if k == 0 else self.last_word if k == last else "neurons"
            if 0 < k < last and self.width() < 520:
                word = ""
            text = f"{len(x)} {word}" if len(x) > 1 or word not in ("value",) else word
            if 0 < k < last and self._at[1][0][0] - self._at[0][0][0] < 78:
                text = str(len(x))
            wide = 160
            at = min(max(x[0] - wide / 2, 0), self.width() - wide)
            side = Qt.AlignmentFlag.AlignHCenter
            if k == 0:
                at, side = 0, Qt.AlignmentFlag.AlignLeft
            elif k == last:
                at, side = self.width() - wide, Qt.AlignmentFlag.AlignRight
            p.drawText(QRectF(at, 6, wide, 16), side | Qt.AlignmentFlag.AlignVCenter, text)

    def _peers(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Weights between the chosen neuron and the observations, and the commands, where there are any."""
        layer, index = self.choice
        first = self.weights[0][:, index] if layer == 1 else None
        last = self.weights[-1][index] if layer == len(self.weights) - 1 else None
        return first, last

    def _draw_names(self, p: QPainter) -> None:
        first, last = self._peers()
        strength = (np.linalg.norm(self.weights[0], axis=1), np.linalg.norm(self.weights[-1], axis=0))
        for side, (parts, short, values) in enumerate(((self._in_groups, self._in_short, first), (self._out_groups, self._out_short, last))):
            x, y = self._at[0 if side == 0 else -1]
            layer = 0 if side == 0 else len(self.weights)
            sign = -1 if side == 0 else 1
            total = strength[side] / max(float(strength[side].max(initial=0)), 1e-9)
            step = np.diff(np.sort(y)).min(initial=30)
            small = font(self, int(min(max(step * 0.95, 8), 11)))
            height = max(step, 12)
            for g in parts:
                for i in g.members:
                    chosen = self.choice == (layer, i)
                    off = (layer, i) in self.off
                    strong = values is None or abs(values[i]) > 0.35 * np.abs(values).max()
                    p.setFont(small)
                    p.setPen(QColor(theme.ACCENT if chosen else theme.TEXT) if (strong or chosen) and not off else colour(theme.MUTED, 0.55))
                    edge = x[i] + sign * (self.bar + 12)
                    box = QRectF(edge - 200, y[i] - height / 2, 200, height) if side == 0 else QRectF(edge, y[i] - height / 2, 200, height)
                    flag = Qt.AlignmentFlag.AlignRight if side == 0 else Qt.AlignmentFlag.AlignLeft
                    p.drawText(box, flag | Qt.AlignmentFlag.AlignVCenter, short[i])
                    if values is not None and self.bar == BAR:
                        p.setPen(QColor(theme.POSITIVE if values[i] > 0 else theme.NEGATIVE) if strong else colour(theme.MUTED, 0.6))
                        box = QRectF(x[i] - self.bar - 8, y[i] - height / 2, self.bar, height) if side == 0 else QRectF(x[i] + 8, y[i] - height / 2, self.bar, height)
                        p.drawText(box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, number(values[i], True))
                    elif values is None and len(self.names[side]) > 1:
                        bar = QRectF(x[i] + sign * 8, y[i] - 1.5, sign * (self.bar - (10 if self.bar == BAR else 2)) * total[i], 3).normalized()
                        p.fillRect(bar, colour(theme.MUTED, 0.25 if off else 0.6))
                if g.name:
                    ys = y[list(g.members)]
                    line = self._left_group - 6 if side == 0 else self.width() - self._right_group + 6
                    p.fillRect(QRectF(line - 0.5, ys.min() - step * 0.4, 1, ys.max() - ys.min() + step * 0.8), QColor(theme.LINE))
                    p.setFont(font(self, SMALL, True))
                    p.setPen(QColor(theme.MUTED))
                    if self._upright:
                        p.save()
                        p.translate(line - 9 if side == 0 else line + 9, ys.mean())
                        p.rotate(-90)
                        p.drawText(QRectF(-60, -8, 120, 16), Qt.AlignmentFlag.AlignCenter, g.name)
                        p.restore()
                        continue
                    box = QRectF(0, ys.mean() - 8, line - 6, 16) if side == 0 else QRectF(line + 6, ys.mean() - 8, self.width() - line - 6, 16)
                    p.drawText(box, (Qt.AlignmentFlag.AlignRight if side == 0 else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter, g.name)

    def _draw_neurons(self, p: QPainter) -> None:
        last = len(self.weights)
        for k, (x, y) in enumerate(self._at):
            step = np.diff(np.sort(y)).min(initial=16)
            r = float(min(max(step * 0.36, 2.0), 6.5))
            use = np.linalg.norm(self.weights[k], axis=1) if k < last else np.ones(len(x))
            use = use / max(float(use.max(initial=0)), 1e-9)
            for i in range(len(x)):
                if (k, i) == self.choice:
                    p.setPen(QPen(QColor(theme.ACCENT), 2))
                    p.setBrush(QColor(theme.BACKGROUND))
                    p.drawEllipse(QPointF(x[i], y[i]), r + 2, r + 2)
                if (k, i) in self.off:
                    p.setPen(QPen(QColor(theme.WARN), 1.4))
                    p.drawLine(QPointF(x[i] - r, y[i] - r), QPointF(x[i] + r, y[i] + r))
                    p.drawLine(QPointF(x[i] - r, y[i] + r), QPointF(x[i] + r, y[i] - r))
                    continue
                p.setPen(Qt.PenStyle.NoPen)
                if self.activity is not None:
                    a = float(np.clip(self.activity[k][i], -1, 1))
                    p.setBrush(QColor(theme.RAISED))
                    p.drawEllipse(QPointF(x[i], y[i]), r, r)
                    p.setBrush(colour(theme.POSITIVE if a > 0 else theme.NEGATIVE, abs(a)))
                else:
                    p.setBrush(QColor(theme.BACKGROUND))
                    p.drawEllipse(QPointF(x[i], y[i]), r, r)
                    p.setBrush(colour(theme.TEXT, 0.25 + 0.65 * float(use[i])))
                p.drawEllipse(QPointF(x[i], y[i]), r, r)

    # The pointer

    def _under(self, point: QPointF) -> tuple[int, int]:
        for k, (x, y) in enumerate(self._at):
            named = k in (0, len(self.weights))
            reach = 130 if named else 12
            inside = (point.x() <= x[0] + 10 if k == 0 else point.x() >= x[0] - 10 if named else abs(point.x() - x[0]) < 12) if len(x) else False
            if inside:
                i = int(np.abs(y - point.y()).argmin())
                if abs(y[i] - point.y()) < 12 and abs(x[i] - point.x()) < reach + self.bar:
                    return k, i
        return -1, -1

    def mousePressEvent(self, event) -> None:
        found = self._under(event.position())
        self.select(*((-1, -1) if found == self.choice else found))

    def mouseMoveEvent(self, event) -> None:
        k, i = self._under(event.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if k >= 0 else Qt.CursorShape.ArrowCursor)
        if k < 0:
            return QToolTip.hideText()
        text = self.name(k, i)
        if self.activity is not None:
            text += f"  {number(self.activity[k][i], True)}"
        elif self.choice[0] >= 0 and abs(self.choice[0] - k) == 1:
            a, b = sorted((self.choice, (k, i)))
            text = f"{self.name(*a)} → {self.name(*b)}  {number(self.weights[a[0]][a[1], b[1]], True)}"
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            return self.select(-1, -1)
        super().keyPressEvent(event)
