"""Tracks under each other with one time axis: curves, bands, bars and fields of colour. For recorded episodes and for the robot that moves now."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget
from pyqtgraph.functions import arrayToQPolygonF
from pyqtgraph.Qt.internals import PrimitiveArray

from . import theme
from .view_parts import SIGNED, SMALL, colour, font, groups, number, picture, strong_limit

LEFT, RIGHT, AXIS, BETWEEN = 188, 8, 22, 9


@dataclass
class Track:
    """`values` is (T, K), one column for each name. Kinds: "lines", "area" (one signed curve), "bars" (on or off), "heat" (a row of colours for each name)."""

    title: str
    kind: str
    values: np.ndarray
    names: list[str] = field(default_factory=list)
    height: int = 74  # at least; what is left over is shared out in proportion
    colours: list[str] = field(default_factory=lambda: list(theme.SERIES))
    spread: np.ndarray | None = None  # around the first line
    limit: float | None = None  # of the colours of "heat"
    low: float | None = None
    high: float | None = None
    marks: list[int] = field(default_factory=list)  # moments with a small triangle


class Timeline(QWidget):
    moved = Signal(int)  # the chosen moment
    row_clicked = Signal(str, int)  # title of the track, number of the row

    def __init__(self):
        super().__init__()
        self.tracks: list[Track] = []
        self.dt, self.length, self.now, self.start = 0.02, 0, 0, 0.0  # start: time of the first step
        self.view = (0.0, 1.0)  # shown part, in steps
        self.events: list[tuple[int, str, bool]] = []  # step, words, quiet
        self.chosen_rows: dict[str, int] = {}
        self.live = False
        self.hint = ""  # what stands here without any tracks
        self.for_events = False  # two lines on top for their words
        self._over = QPointF(-1, -1)
        self._still: QPixmap | None = None  # the tracks without what follows the pointer
        self._still_of: tuple = ()
        self._limits: dict[str, tuple[float, float]] = {}
        self._turn = 0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_tracks(self, tracks: list[Track], dt: float, now: int | None = None, events: list[tuple[int, str, bool]] = (), start: float = 0.0, room: int = 0, keep_view: bool = False) -> None:
        """`room`: how many steps the width stands for, if there may be fewer (Live)."""
        shape = [(t.title, t.height, len(t.names)) for t in tracks]
        if shape != [(t.title, t.height, len(t.names)) for t in self.tracks]:
            self.tracks = tracks
            self.setMinimumHeight(self.minimumSizeHint().height())
        self.tracks, self.dt, self.events, self.start = tracks, dt, list(events), start
        self._turn += 1
        self.length = max((len(t.values) for t in tracks), default=0)
        if not keep_view or self.view[1] > max(self.length, 2):
            self.view = (0.0, float(max(self.length - 1, room - 1, 1)))
        self.now = min(self.now if now is None else now, max(self.length - 1, 0))
        self.update()

    def go(self, t: int) -> None:
        t = int(min(max(t, 0), max(self.length - 1, 0)))
        a, b = self.view
        if not a <= t <= b:
            a = min(max(t - (b - a) / 2, 0), max(self.length - 1 - (b - a), 0))
            self.view = (a, a + b - self.view[0])
        if t != self.now:
            self.now = t
            self.moved.emit(t)
        self.update()

    def minimumSizeHint(self) -> QSize:
        return QSize(LEFT + 200, sum(t.height for t in self.tracks) + BETWEEN * len(self.tracks) + AXIS + self._top())

    # Places

    def _plot(self) -> tuple[float, float]:
        return LEFT, self.width() - RIGHT

    def _x(self, t):
        a, b = self._plot()
        return a + (t - self.view[0]) / max(self.view[1] - self.view[0], 1e-9) * (b - a)

    def _t(self, x: float) -> int:
        a, b = self._plot()
        return int(round(self.view[0] + (x - a) / (b - a) * (self.view[1] - self.view[0])))

    def _top(self) -> int:
        return 26 if self.for_events else 14

    def _boxes(self) -> list[QRectF]:
        left, right = self._plot()
        room = self.height() - AXIS - self._top() - BETWEEN * len(self.tracks)
        scale = max(room / max(sum(t.height for t in self.tracks), 1), 1)
        y, out = float(self._top()), []
        for t in self.tracks:
            out.append(QRectF(left, y, right - left, t.height * scale))
            y += t.height * scale + BETWEEN
        return out

    # Drawing

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        if not self.tracks:
            p.setFont(font(self, theme.NORMAL))
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.hint)
            return
        boxes = self._boxes()
        what = (self._turn, self.view, self.size(), self.devicePixelRatioF(), tuple(self.chosen_rows.items()))
        if self.live:
            self._draw_tracks(p, boxes)
        else:
            if what != self._still_of:
                self._still = QPixmap(self.size() * self.devicePixelRatioF())
                self._still.setDevicePixelRatio(self.devicePixelRatioF())
                self._still.fill(Qt.GlobalColor.transparent)
                q = QPainter(self._still)
                self._draw_tracks(q, boxes)
                q.end()
                self._still_of = what
            p.drawPixmap(0, 0, self._still)
        for t, box in zip(self.tracks, boxes):
            self._draw_legend(p, t, box)
        self._draw_events(p, boxes)
        if self.length and not self.live:
            x = self._x(self.now)
            p.fillRect(QRectF(x - 0.5, boxes[0].top() - 6, 1.2, boxes[-1].bottom() - boxes[0].top() + 10), QColor(theme.TEXT))

    def _draw_tracks(self, p: QPainter, boxes: list[QRectF]) -> None:
        a, b = max(int(self.view[0]), 0), min(int(np.ceil(self.view[1])) + 1, self.length)
        p.setFont(self.font())
        self._draw_grid(p, boxes)
        for t, box in zip(self.tracks, boxes):
            p.save()
            p.setClipRect(box.adjusted(-1, -1, 1, 1))
            if len(t.values):
                getattr(self, f"_draw_{t.kind}")(p, t, box, a, min(b, len(t.values)))
            p.restore()

    def _draw_grid(self, p: QPainter, boxes: list[QRectF]) -> None:
        left, right = self._plot()
        seconds = (self.view[1] - self.view[0]) * self.dt
        step = next((s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if seconds / s <= max((right - left) / 70, 2)), 1200)
        first = np.ceil((self.start + self.view[0] * self.dt) / step) * step
        p.setFont(font(self, SMALL))
        bottom = boxes[-1].bottom()
        for s in np.arange(first, self.start + self.view[1] * self.dt + 1e-9, step):
            x = self._x((s - self.start) / self.dt)
            p.fillRect(QRectF(x, boxes[0].top(), 1, bottom - boxes[0].top()), colour(theme.LINE, 0.55))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(x - 30, bottom + 5, 60, 14), Qt.AlignmentFlag.AlignCenter, f"{s:.{0 if step >= 1 else 1 if step >= 0.1 else 2}f} s")

    def _points(self, box: QRectF, y: np.ndarray, a: int, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        x = np.arange(a, a + len(y), dtype=float)
        most = int(box.width()) or 1
        if len(y) > 3 * most:  # the lowest and highest of each piece look the same
            size = len(y) // most + 1
            whole = len(y) // size * size
            pieces = y[:whole].reshape(-1, size)
            starts = np.arange(0, whole, size)
            keep = np.unique(np.concatenate([starts + pieces.argmin(1), starts + pieces.argmax(1), [len(y) - 1]]))
            x, y = x[keep], y[keep]
        return self._x(x), box.bottom() - 2 - (np.nan_to_num(y, nan=low) - low) / (high - low) * (box.height() - 4)

    def _curve(self, *what) -> QPolygonF:
        return arrayToQPolygonF(*self._points(*what))

    def _line(self, p: QPainter, *what) -> None:
        """Single lines: Qt draws them ten times as fast as one long one."""
        x, y = self._points(*what)
        if len(x) > 1:
            lines = PrimitiveArray(QLineF, 4)
            lines.resize(len(x) - 1)
            lines.ndarray()[:] = np.stack([x[:-1], y[:-1], x[1:], y[1:]], 1)
            p.drawLines(*lines.drawargs())

    def _range(self, t: Track, a: int, b: int) -> tuple[float, float]:
        part = t.values[a:b]
        part = part[np.isfinite(part)]
        low = t.low if t.low is not None else float(part.min(initial=0 if t.kind == "area" else np.inf))
        high = t.high if t.high is not None else float(part.max(initial=0 if t.kind == "area" else -np.inf))
        if t.spread is not None and len(part):
            low, high = min(low, float((t.values[a:b, 0] - t.spread[a:b]).min())), max(high, float((t.values[a:b, 0] + t.spread[a:b]).max()))
        if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-9:
            middle = low if np.isfinite(low) else 0.0
            low, high = middle - 0.5, middle + 0.5
        return low, high

    def _scale(self, p: QPainter, t: Track, box: QRectF, low: float, high: float) -> None:
        if low < 0 < high:
            y = box.bottom() - 2 + low / (high - low) * (box.height() - 4)
            p.fillRect(QRectF(box.left(), y, box.width(), 1), QColor(theme.LINE))
        self._limits[t.title] = (low, high)

    def _draw_lines(self, p: QPainter, t: Track, box: QRectF, a: int, b: int) -> None:
        low, high = self._range(t, a, b)
        self._scale(p, t, box, low, high)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if t.spread is not None:
            upper = self._curve(box, t.values[a:b, 0] + t.spread[a:b], a, low, high)
            lower = self._curve(box, t.values[a:b, 0] - t.spread[a:b], a, low, high)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(colour(t.colours[0], 0.22))
            p.drawPolygon(QPolygonF(list(upper) + list(lower)[::-1]))
        for k in reversed(range(t.values.shape[1])):
            p.setPen(QPen(QColor(t.colours[k % len(t.colours)]), 1.4))
            self._line(p, box, t.values[a:b, k], a, low, high)

    def _draw_area(self, p: QPainter, t: Track, box: QRectF, a: int, b: int) -> None:
        low, high = self._range(t, a, b)
        self._scale(p, t, box, low, high)
        zero = box.bottom() - 2 + low / (high - low) * (box.height() - 4)
        for sign, name in ((1, theme.POSITIVE), (-1, theme.NEGATIVE)):
            y = np.clip(t.values[a:b, 0] * sign, 0, None) * sign
            line = self._curve(box, y, a, low, high)
            if line.isEmpty():
                continue
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(colour(name, 0.6))
            p.drawPolygon(QPolygonF([QPointF(line.first().x(), zero)] + list(line) + [QPointF(line.last().x(), zero)]))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.WARN))
        for m in t.marks:
            if a <= m < b:
                x, y = self._x(m), box.top() + 1
                p.drawPolygon(QPolygonF([QPointF(x - 4, y), QPointF(x + 4, y), QPointF(x, y + 7)]))

    def _draw_bars(self, p: QPainter, t: Track, box: QRectF, a: int, b: int) -> None:
        high = box.height() / max(len(t.names), 1)
        for k in range(len(t.names)):
            on = np.flatnonzero(np.diff(np.concatenate([[0], t.values[a:b, k].astype(np.int8), [0]])))
            c = QColor(t.colours[k % len(t.colours)])
            y = box.top() + k * high
            p.fillRect(QRectF(box.left(), y + high - 1, box.width(), 1), colour(theme.LINE, 0.4))
            for s, e in on.reshape(-1, 2):
                p.fillRect(QRectF(self._x(a + s - 0.5), y + high * 0.18, self._x(e) - self._x(s), high * 0.62), c)

    def _draw_heat(self, p: QPainter, t: Track, box: QRectF, a: int, b: int) -> None:
        parts, _ = groups(t.names)
        order = [i for g in parts for i in g.members]
        part = t.values[a:b]
        step = max((b - a) // max(int(box.width() * 1.5), 1), 1)
        limit = t.limit or strong_limit(t.values)
        image = picture(part[::step][:, order].T, -limit, limit, SIGNED)
        p.drawImage(QRectF(self._x(a - 0.5), box.top(), self._x(a + step * image.width()) - self._x(a), box.height()), image)
        high, at = box.height() / len(order), 0
        for g in parts[:-1]:
            at += len(g.members)
            p.fillRect(QRectF(box.left(), box.top() + at * high - 1, box.width(), 2), QColor(theme.BACKGROUND))
        chosen = self.chosen_rows.get(t.title, -1)
        if chosen in order:
            p.setPen(QPen(QColor(theme.ACCENT), 1))
            p.drawRect(QRectF(box.left(), box.top() + order.index(chosen) * high, box.width() - 1, max(high, 2)))

    def _draw_legend(self, p: QPainter, t: Track, box: QRectF) -> None:
        """On the left: what it is, and the values at the chosen moment."""
        small, strong = font(self, theme.SMALL), font(self, theme.SMALL, True)
        metrics = QFontMetricsF(small)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        there = 0 <= self.now < len(t.values)
        wide = LEFT - 12
        if t.kind in ("bars", "heat"):
            parts, short = groups(t.names)
            if t.kind == "bars":
                high = box.height() / max(len(t.names), 1)
                f = font(self, int(min(max(high * 0.95, 7), 11)))
                for k, n in enumerate(t.names):
                    p.setFont(f)
                    p.setPen(QColor(theme.TEXT if there and t.values[self.now, k] else theme.MUTED))
                    p.drawText(QRectF(60, box.top() + k * high - 2, wide - 60, high + 4), right, n)
                p.setFont(strong)
                p.setPen(QColor(theme.TEXT))
                return p.drawText(QRectF(0, box.top() - 2, 90, 15), Qt.AlignmentFlag.AlignVCenter, t.title)
            p.setFont(strong)
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(0, box.top() - 2, 96, 15), Qt.AlignmentFlag.AlignVCenter, t.title)
            order = [i for g in parts for i in g.members]
            row = self._row(t, box)
            if row < 0:
                row = self.chosen_rows.get(t.title, -1)
            if row >= 0 and there:
                p.setFont(small)
                p.setPen(QColor(theme.ACCENT))
                p.drawText(QRectF(0, box.top() + 13, 106, 28), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, t.names[row])
                p.setPen(QColor(theme.TEXT))
                p.drawText(QRectF(0, box.top() + 41, 92, 14), Qt.AlignmentFlag.AlignVCenter, number(float(t.values[self.now, row]), True))
            high, at = box.height() / len(order), box.top()
            p.setFont(font(self, SMALL))
            p.setPen(QColor(theme.MUTED))
            for g in parts:
                tall = high * len(g.members)
                if tall >= 9:
                    p.drawText(QRectF(60, at, wide - 60, tall), right, g.name or (t.names[g.members[0]] if len(g.members) == 1 else ""))
                    if not g.name and high >= 9:
                        for m, i in enumerate(g.members):
                            p.drawText(QRectF(60, at + m * high, wide - 60, high), right, short[i])
                at += tall
            return
        low, high = self._limits.get(t.title, (0.0, 1.0))
        p.setFont(font(self, SMALL))
        p.setPen(colour(theme.MUTED, 0.8))
        if box.height() > 40:
            p.drawText(QRectF(wide - 44, box.top() - 2, 44, 12), right, number(high))
            p.drawText(QRectF(wide - 44, box.bottom() - 11, 44, 12), right, number(low))
        lines = [(t.title, None, "")] + [(n, float(t.values[self.now, k]) if there else None, t.colours[k % len(t.colours)]) for k, n in enumerate(t.names)]
        if t.kind == "area" and there:
            lines = [(t.title, None, ""), (number(float(t.values[self.now, 0]), True), None, "value")]
        y, gap = box.top() - 2, min(14, box.height() / len(lines))
        for name, v, c in lines:
            if c == "value":
                p.setFont(small)
                p.setPen(QColor(theme.TEXT))
                p.drawText(QRectF(0, y, wide - 50, gap), Qt.AlignmentFlag.AlignVCenter, name)
            elif not c:
                p.setFont(strong)
                p.setPen(QColor(theme.TEXT))
                p.drawText(QRectF(0, y, wide, gap), Qt.AlignmentFlag.AlignVCenter, name)
            else:
                p.fillRect(QRectF(0, y + gap / 2 - 1, 8, 2), QColor(c))
                p.setFont(small)
                p.setPen(QColor(theme.MUTED))
                p.drawText(QRectF(12, y, 78, gap), Qt.AlignmentFlag.AlignVCenter, metrics.elidedText(name, Qt.TextElideMode.ElideRight, 76))
                if v is not None:
                    p.setPen(QColor(theme.TEXT))
                    p.drawText(QRectF(86, y, 44, gap), right, number(v))
            y += gap

    def _draw_events(self, p: QPainter, boxes: list[QRectF]) -> None:
        p.setFont(font(self, SMALL))
        ends = [-1.0, -1.0]  # of the words in each of the two lines
        for t, words, quiet in sorted(self.events, key=lambda e: (e[2], e[0])):  # what a person did comes first
            if not self.view[0] <= t <= self.view[1]:
                continue
            x, c = self._x(t), theme.MUTED if quiet else theme.WARN
            p.setPen(QPen(colour(c, 0.45 if quiet else 0.9), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, boxes[0].top() - 2), QPointF(x, boxes[-1].bottom()))
            wide = QFontMetricsF(p.font()).horizontalAdvance(words)
            at = min(x + 3, self.width() - wide - 2)
            lane = next((k for k in range(2 if self.for_events else 1) if at > ends[k]), -1)
            if lane >= 0:
                p.setPen(QColor(c))
                p.drawText(QRectF(at, 12 * lane, wide + 4, 12), Qt.AlignmentFlag.AlignVCenter, words)
                ends[lane] = at + wide + 6

    # The pointer

    def _row(self, t: Track, box: QRectF) -> int:
        if t.kind != "heat" or not box.contains(self._over):
            return -1
        order = [i for g in groups(t.names)[0] for i in g.members]
        return order[min(int((self._over.y() - box.top()) / box.height() * len(order)), len(order) - 1)]

    def mousePressEvent(self, event) -> None:
        self._over = event.position()
        for t, box in zip(self.tracks, self._boxes()):
            if (row := self._row(t, box)) >= 0:
                self.chosen_rows[t.title] = row
                self.row_clicked.emit(t.title, row)
        if event.position().x() >= LEFT - 6 and not self.live:
            self.go(self._t(event.position().x()))
        self.update()

    def mouseMoveEvent(self, event) -> None:
        self._over = event.position()
        for t, box in zip(self.tracks, self._boxes()):
            if event.position().x() < LEFT and box.top() <= event.position().y() <= box.bottom() and t.kind != "heat":
                QToolTip.showText(event.globalPosition().toPoint(), "\n".join([t.title, *t.names]), self)
        if event.buttons() & Qt.MouseButton.LeftButton and not self.live:
            self.go(self._t(event.position().x()))
        elif not self.live:
            self.update()

    def leaveEvent(self, event) -> None:
        self._over = QPointF(-1, -1)
        self.update()

    def wheelEvent(self, event) -> None:
        """With Command or Control: zoom around the pointer. To the side: move along. Otherwise the panel scrolls."""
        d = event.angleDelta()
        a, b = self.view
        end = max(self.length - 1, 1)
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and not self.live:
            at = min(max(self._t(event.position().x()), a), b)
            f = 0.85 ** (d.y() / 60)
            a, b = max(at - (at - a) * f, 0), min(at + (b - at) * f, end)
            if b - a >= 10:
                self.view = (a, b)
        elif abs(d.x()) > abs(d.y()) and not self.live:
            by = min(max(-d.x() / 600 * (b - a), -a), end - b)
            self.view = (a + by, b + by)
        else:
            return event.ignore()
        event.accept()
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if not self.live:
            self.view = (0.0, float(max(self.length - 1, 1)))
            self.update()

    def keyPressEvent(self, event) -> None:
        by = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_PageUp: -50, Qt.Key.Key_PageDown: 50}.get(event.key())
        if by is None or self.live:
            return super().keyPressEvent(event)
        self.go(self.now + by)
