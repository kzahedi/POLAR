"""Curves over the learning, all with the same habits: drag to look closer, click to enlarge, a line that shows the values at one place in all of them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtWidgets import QToolTip, QWidget

from polar.window import theme, words
from polar.window.columns import thin
from polar.window.widgets import app_font, column, row, text

pg.setConfigOptions(antialias=True, background=None, foreground=theme.MUTED)
X_NAMES = {"steps": "", "update": "", "time": " h"}


@dataclass
class Series:
    name: str
    colour: str
    x: np.ndarray
    y: np.ndarray
    raw: np.ndarray | None = None  # before smoothing, drawn faintly behind
    band: tuple[np.ndarray, np.ndarray] | None = None  # lower and upper border around the curve, at the same x


@dataclass
class Mark:
    """A place on the x axis where something was changed."""

    x: float
    text: str


@dataclass
class Picture:
    """All that one plot shows."""

    series: list[Series]
    spread: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # x, lower and upper border
    marks: list[Mark] = field(default_factory=list)
    axis: str = "steps"
    whole: tuple[float, float] = (0.0, 1.0)  # the x range when nothing is zoomed


def range_text(low: float | None, high: float | None, unit: str = "") -> str:
    if low is not None and high is not None:
        return words.with_unit(f"{words.short(low)} to {words.short(high)}", unit)
    if low is not None:
        return words.with_unit(f"above {words.short(low)}", unit)
    return words.with_unit(f"below {words.short(high)}", unit) if high is not None else ""


class _Axis(pg.AxisItem):
    def __init__(self, side: str):
        super().__init__(side, pen=pg.mkPen(None), textPen=pg.mkPen(theme.MUTED), tickPen=pg.mkPen(theme.LINE), maxTickLength=0)
        self.enableAutoSIPrefix(False)
        self.setStyle(tickFont=app_font(theme.SMALL), tickTextOffset=6, autoExpandTextSpace=False, hideOverlappingLabels=True)
        self.unit = ""
        self.setWidth(48) if side == "left" else self.setHeight(20)

    def tickStrings(self, values, scale, spacing):
        return [words.axis_number(v, spacing) + self.unit for v in values]

    def tickValues(self, low, high, size):
        """Few round numbers, no lines in between."""
        wanted = max(2, size / (30 if self.orientation == "left" else 90))
        rough = (high - low) / wanted * (0.8 if wanted < 5 else 1)
        if not np.isfinite(rough) or rough <= 0:
            return []
        power = 10.0 ** np.floor(np.log10(rough))
        gap = next(power * k for k in (1, 2, 2.5, 5, 10) if power * k >= rough * 0.999)
        first = np.ceil(low / gap - 1e-9) * gap
        return [(gap, [first + i * gap for i in range(int((high - first) / gap + 1e-9) + 1)])]


class _Canvas(pg.PlotWidget):
    pointed, clicked, zoomed = Signal(object), Signal(), Signal(float, float)

    def __init__(self) -> None:
        super().__init__(axisItems={"left": _Axis("left"), "bottom": _Axis("bottom")})
        self.box = self.plotItem.vb
        self.plotItem.setContentsMargins(0, 2, 2, 0)
        self.plotItem.hideButtons()
        self.plotItem.setMenuEnabled(False)
        self.box.setMouseEnabled(False, False)
        self.box.disableAutoRange()
        self.setFrameShape(self.Shape.NoFrame)
        self.setMouseTracking(True)
        self.left = self.getAxis("left")
        self.left.setGrid(70)
        self.left.setZValue(-20)
        self.pressed: float | None = None
        self.chosen = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(theme.ACCENT + "30"), pen=pg.mkPen(None))
        self.chosen.hide()
        self.addItem(self.chosen, ignoreBounds=True)

    def x_at(self, event) -> float:
        low, high = self.box.viewRange()[0]
        return float(np.clip(self.box.mapSceneToView(self.mapToScene(event.position().toPoint())).x(), low, high))

    def pixel(self, x: float) -> float:
        return self.mapFromScene(self.box.mapViewToScene(QPointF(x, 0))).x()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed = self.x_at(event)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        x = self.x_at(event)
        if self.pressed is not None and abs(self.pixel(self.pressed) - self.pixel(x)) > 5:
            self.chosen.setRegion(sorted((self.pressed, x)))
            self.chosen.show()
        self.pointed.emit(x)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self.pressed is None:
            return
        start, self.pressed = self.pressed, None
        was_drag = self.chosen.isVisible()
        self.chosen.hide()
        if was_drag:
            self.zoomed.emit(*sorted((start, self.x_at(event))))
        else:
            self.clicked.emit()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        event.accept()

    def leaveEvent(self, event) -> None:
        self.pointed.emit(None)
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        event.ignore()  # the page scrolls


class Plot(QWidget):
    """One picture with a title, the values at the line, and never more than one y axis."""

    pointed, opened, zoomed = Signal(object), Signal(), Signal(float, float)

    def __init__(self, title: str, note: str = "", unit: str = "", usual=(None, None), goal=(None, None), height: int = 150, tip: str = ""):
        super().__init__()
        self.unit, self.goal, self.usual = unit, goal, usual
        self.picture: Picture | None = None
        self.at: float | None = None
        self.title = text(title, "strong", tip=tip)
        self.note = text(note, "faint", tip=tip)
        self.value = text("", "normal")
        self.legend = text("", "normal", wrap=True)
        self.legend.hide()
        self.canvas = _Canvas()
        self.canvas.setFixedHeight(height)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.empty = text("No values yet", "faint")
        self.empty.setParent(self.canvas)
        self.empty.move(56, 10)
        head = row(self.title, self.note, None, self.value, gap=8)
        self.setLayout(column(head, self.legend, self.canvas, gap=2))
        self.canvas.pointed.connect(self._pointed)
        self.canvas.clicked.connect(self.opened)
        self.canvas.zoomed.connect(self.zoomed)

        add = lambda item, z: (item.setZValue(z), self.canvas.addItem(item, ignoreBounds=True))[1]
        self.band = pg.LinearRegionItem(orientation="horizontal", movable=False, pen=pg.mkPen(None), brush=pg.mkBrush((theme.GOOD if any(g is not None for g in goal) else theme.MUTED) + "24"))
        add(self.band, -30)
        self.band.hide()
        self.low_edge, self.high_edge = pg.PlotCurveItem(pen=pg.mkPen(None)), pg.PlotCurveItem(pen=pg.mkPen(None))
        self.spread = pg.FillBetweenItem(self.low_edge, self.high_edge, brush=pg.mkBrush(theme.SERIES[0] + "30"))
        for item in (self.low_edge, self.high_edge, self.spread):
            add(item, -10)
        self.lines: list[tuple[pg.PlotCurveItem, pg.PlotCurveItem]] = []
        self.bands: dict[int, tuple[pg.PlotCurveItem, pg.PlotCurveItem, pg.FillBetweenItem]] = {}  # by the number of the series
        self.marks: list[pg.InfiniteLine] = []
        self.line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.TEXT, width=1))
        self.line.setOpacity(0.55)
        add(self.line, 30)
        self.line.hide()

    def set_height(self, height: int) -> None:
        self.canvas.setFixedHeight(height)

    def draw(self, picture: Picture, view: tuple[float, float] | None = None) -> None:
        """view: the part of the x axis to show, None for all of it."""
        self.picture = picture
        self.canvas.getAxis("bottom").unit = X_NAMES[picture.axis]
        while len(self.lines) < len(picture.series):
            pair = pg.PlotCurveItem(skipFiniteCheck=True), pg.PlotCurveItem(skipFiniteCheck=True)
            for item, z in zip(pair, (0, 10)):
                item.setZValue(z)
                self.canvas.addItem(item, ignoreBounds=True)
            self.lines.append(pair)
        left, right = view or picture.whole
        if right <= left:
            right = left + 1
        heights = []
        for i, (faint, strong) in enumerate(self.lines):
            if i >= len(picture.series):
                faint.setData([], [])
                strong.setData([], [])
                continue
            s = picture.series[i]
            a, b = self._part(s.x, left, right)
            x, y = thin(s.x[a:b], s.y[a:b])
            strong.setData(x, y, pen=pg.mkPen(s.colour, width=1.6))
            heights.append(y)
            if s.raw is not None:
                x, y = thin(s.x[a:b], s.raw[a:b])
                faint.setData(x, y, pen=pg.mkPen(s.colour + "4d", width=1))
                heights.append(y)
            else:
                faint.setData([], [])
        self._draw_bands(picture.series, left, right, heights)
        if picture.spread is not None and len(picture.spread[0]) > 1:
            x, low, high = picture.spread
            self.low_edge.setData(x, low)
            self.high_edge.setData(x, high)
            a, b = self._part(x, left, right)
            heights += [low[a:b], high[a:b]]
            self.spread.show()
        else:
            self.spread.hide()
        self._fit(left, right, heights)
        self._draw_marks(picture.marks)
        self.empty.setVisible(not any(len(h) for h in heights))
        self.show_values()

    def _draw_bands(self, series: list[Series], left: float, right: float, heights: list[np.ndarray]) -> None:
        for i, items in self.bands.items():
            items[2].setVisible(i < len(series) and series[i].band is not None)
        for i, s in enumerate(series):
            if s.band is None:
                continue
            if i not in self.bands:
                edges = pg.PlotCurveItem(pen=pg.mkPen(None)), pg.PlotCurveItem(pen=pg.mkPen(None))
                self.bands[i] = (*edges, pg.FillBetweenItem(*edges))
                for item in self.bands[i]:
                    item.setZValue(-10)
                    self.canvas.addItem(item, ignoreBounds=True)
            low, high, fill = self.bands[i]
            a, b = self._part(s.x, left, right)
            low.setData(s.x, s.band[0])
            high.setData(s.x, s.band[1])
            fill.setBrush(pg.mkBrush(s.colour + "38"))
            heights += [s.band[0][a:b], s.band[1][a:b]]

    @staticmethod
    def _part(x: np.ndarray, left: float, right: float) -> tuple[int, int]:
        """The points in view and one more on each side."""
        return max(0, int(np.searchsorted(x, left)) - 1), int(np.searchsorted(x, right, "right")) + 1

    def _fit(self, left: float, right: float, heights: list[np.ndarray]) -> None:
        y = np.concatenate(heights) if heights else np.empty(0)
        limits = self.goal if any(g is not None for g in self.goal) else self.usual
        cut = ""
        if len(y):
            low, high = float(y.min()), float(y.max())
            if len(y) > 40:  # a few wild values must not press everything else flat
                a, b = np.quantile(y, (0.02, 0.98))
                room = max(b - a, 1e-12) * 1.5
                if high > b + 4 * room:
                    cut, high = f"up to {words.number(high)}", b + room
                if low < a - 4 * room:
                    cut, low = f"down to {words.number(low)}", a - room
            wide = max(high - low, abs(high) * 0.02, 1e-9)
            for edge in limits:
                if edge is not None and low - 2.5 * wide <= edge <= high + 2.5 * wide:
                    low, high = min(low, edge), max(high, edge)
        else:
            low, high = 0.0, 1.0
        room = max((high - low) * 0.08, abs(high) * 0.01, 1e-9)
        low, high = low - room, high + room
        self.canvas.box.setRange(xRange=(left, right), yRange=(low, high), padding=0)
        if any(edge is not None for edge in limits):
            bottom = max(low, limits[0]) if limits[0] is not None else low
            top = min(high, limits[1]) if limits[1] is not None else high
            self.band.setVisible(bool(top > bottom))  # Qt does not take the bool of numpy
            self.band.setRegion((bottom, max(top, bottom)))
        self.cut = cut

    def _draw_marks(self, marks: list[Mark]) -> None:
        while len(self.marks) < len(marks):
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.MUTED, width=1, style=Qt.PenStyle.DashLine))
            line.setOpacity(0.55)
            line.setZValue(-5)
            self.canvas.addItem(line, ignoreBounds=True)
            self.marks.append(line)
        for i, line in enumerate(self.marks):
            line.setVisible(i < len(marks))
            if i < len(marks):
                line.setValue(marks[i].x)

    def show_values(self, at: float | None = None) -> None:
        """The values at a place, or the newest ones."""
        self.at = at
        self.line.setVisible(at is not None)
        if at is not None:
            self.line.setValue(at)
        if not self.picture:
            return
        found = []
        for s in self.picture.series:
            i = len(s.x) - 1 if at is None else int(np.searchsorted(s.x, at))
            if 0 < i < len(s.x) and at - s.x[i - 1] < s.x[i] - at if at is not None else False:
                i -= 1
            i = min(i, len(s.x) - 1)
            found.append(words.number(float(s.y[i])) if i >= 0 else "–")
        cut = f"<span style='color:{theme.FAINT}'>{self.cut} &nbsp;</span>" if self.cut else ""
        if len(found) == 1:
            self.value.setText(cut + (words.with_unit(found[0], self.unit) if found[0] != "–" else "–"))
        elif found:
            self.value.setText(cut)
            wide = max(7, max(len(f) for f in found))
            self.legend.setText("&nbsp;&nbsp;&nbsp; ".join(
                f"<span style='white-space:nowrap'><span style='color:{s.colour}'>●</span> <span style='color:{theme.MUTED}'>{s.name}</span> {f}{(wide - len(f)) * words.BLANK}</span>" for s, f in zip(self.picture.series, found)))
        self.legend.setVisible(len(found) > 1)

    def _pointed(self, x: float | None) -> None:
        self.pointed.emit(x)
        if x is None or not self.picture:
            return
        here = self.canvas.pixel(x)
        near = [m for m in self.picture.marks if abs(self.canvas.pixel(m.x) - here) < 6]
        if near:
            QToolTip.showText(self.canvas.mapToGlobal(QPointF(here + 6, 4)).toPoint(), "<br><br>".join(m.text for m in near), self.canvas)
        elif QToolTip.isVisible():
            QToolTip.hideText()
