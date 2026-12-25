"""Small parts that several panels use."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from polar.window import theme

LOOKS = {  # size, colour, bold
    "normal": (theme.NORMAL, theme.TEXT, False),
    "strong": (theme.NORMAL, theme.TEXT, True),
    "muted": (theme.NORMAL, theme.MUTED, False),
    "small": (theme.SMALL, theme.MUTED, False),
    "faint": (theme.SMALL, theme.FAINT, False),
    "heading": (theme.LARGE, theme.TEXT, True),
    "huge": (theme.HUGE, theme.TEXT, True),
}


def dress(label: QLabel, look: str, colour: str = "") -> None:
    size, own, bold = LOOKS[look]
    style = f"font-size: {size}px; color: {colour or own}; font-weight: {600 if bold else 400}; background: transparent;"
    if label.styleSheet() != style:
        label.setStyleSheet(style)


def text(content: str = "", look: str = "normal", wrap: bool = False, tip: str = "") -> QLabel:
    label = QLabel(content)
    dress(label, look)
    label.setWordWrap(wrap)
    label.setToolTip(tip)
    if wrap:
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    return label


def button(label: str, look: str = "", clicked=None, tip: str = "") -> QPushButton:
    b = QPushButton(label)
    if look:
        b.setProperty("look", look)
    if clicked:
        b.clicked.connect(lambda *_: clicked())
    b.setToolTip(tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def set_state(widget: QWidget, state: str) -> None:
    """Marks a field as "changed" or "wrong", or as neither."""
    if widget.property("state") != state:
        widget.setProperty("state", state)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def rule() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background: {theme.LINE}; border: none;")
    return line


def row(*parts, gap: int = 8, stretch_last: bool = False) -> QHBoxLayout:
    """Widgets side by side; None is a stretch."""
    out = QHBoxLayout()
    out.setContentsMargins(0, 0, 0, 0)
    out.setSpacing(gap)
    for part in parts:
        if part is None:
            out.addStretch(1)
        elif isinstance(part, QWidget):
            out.addWidget(part)
        else:
            out.addLayout(part)
    if stretch_last:
        out.setStretch(out.count() - 1, 1)
    return out


def column(*parts, gap: int = 8, margins: tuple[int, int, int, int] = (0, 0, 0, 0)) -> QVBoxLayout:
    out = QVBoxLayout()
    out.setContentsMargins(*margins)
    out.setSpacing(gap)
    for part in parts:
        if part is None:
            out.addStretch(1)
        elif isinstance(part, QWidget):
            out.addWidget(part)
        else:
            out.addLayout(part)
    return out


def clear(layout) -> None:
    """Takes everything out of a layout and away."""
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout():
            clear(item.layout())


class Scroll(QScrollArea):
    """Scrolls up and down only. Its content goes into `inner`, a layout from top to bottom."""

    def __init__(self, margins: tuple[int, int, int, int] = (0, 0, theme.GAP, 0), gap: int = 8):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.inner = column(gap=gap, margins=margins)
        self.body.setLayout(self.inner)
        self.setWidget(self.body)


class Segments(QWidget):
    """One of a few choices, all visible."""

    changed = Signal(str)

    def __init__(self, choices: list[tuple[str, str]], chosen: str):
        super().__init__()
        self.setObjectName("segments")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(f"#segments {{ background: {theme.SURFACE}; border: 1px solid {theme.LINE}; border-radius: 6px; }}")
        self.setLayout(row(gap=0))
        self.layout().setContentsMargins(2, 2, 2, 2)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.group, self.value = QButtonGroup(self), chosen
        for key, label in choices:
            b = button(label, "part")
            b.setCheckable(True)
            b.setChecked(key == chosen)
            b.toggled.connect(lambda on, k=key: on and self._take(k))
            self.group.addButton(b)
            self.layout().addWidget(b)

    def _take(self, key: str) -> None:
        self.value = key
        self.changed.emit(key)


class Stepper(QWidget):
    """− 2 +"""

    changed = Signal(int)

    def __init__(self, value: int, low: int, high: int):
        super().__init__()
        self.low, self.high, self.value = low, high, value
        self.less, self.more = button("\u2212", clicked=lambda: self._step(-1)), button("+", clicked=lambda: self._step(1))
        for b in (self.less, self.more):
            b.setFixedSize(28, 28)
            b.setStyleSheet("padding: 0; font-size: 15px;")
        self.less.setAccessibleName("fewer")
        self.more.setAccessibleName("more")
        self.shown = text(str(value), "strong")
        self.shown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.shown.setFixedWidth(30)
        self.setLayout(row(self.less, self.shown, self.more, gap=2))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.set(value)

    def set(self, value: int) -> None:
        self.value = min(max(value, self.low), self.high)
        self.shown.setText(str(self.value))
        self.less.setEnabled(self.value > self.low)
        self.more.setEnabled(self.value < self.high)

    def _step(self, by: int) -> None:
        self.set(self.value + by)
        self.changed.emit(self.value)


class PendingBar(QWidget):
    """Says what was changed but not applied yet, with an optional reason."""

    applied = Signal(str)  # why
    discarded = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("pending")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(f"#pending {{ background: {theme.SELECTED}; border-top: 1px solid {theme.ACCENT}; }}")
        self.what = text("", "normal", wrap=True)
        self.why = QLineEdit()
        self.why.setPlaceholderText("Why? (optional)")
        self.why.setMinimumWidth(180)
        self.why.setMaximumWidth(320)
        self.why.returnPressed.connect(self._apply)
        self.apply = button("Apply", "main", self._apply)
        self.discard = button("Discard", "", self.discarded.emit)
        self.setLayout(row(self.what, self.why, self.discard, self.apply, gap=theme.GAP))
        self.layout().setContentsMargins(24, 9, 24, 9)
        self.layout().setStretch(0, 1)
        self.hide()

    def show_changes(self, parts: list[str], problem: str = "") -> None:
        """An empty list hides the bar."""
        self.setVisible(bool(parts or problem))
        shown = ", ".join(parts[:4]) + (f" and {len(parts) - 4} more" if len(parts) > 4 else "")
        self.what.setText(problem or f"Not applied yet: {shown}")
        self.apply.setEnabled(not problem)

    def _apply(self) -> None:
        if self.apply.isEnabled():
            self.applied.emit(self.why.text().strip())
            self.why.clear()


def app_font(size: int = theme.NORMAL, bold: bool = False) -> QFont:
    from PySide6.QtWidgets import QApplication

    font = QFont(QApplication.font())
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return font


def draw_spark(p: QPainter, box: QRectF, y: np.ndarray, colour: str, dot: bool = True) -> None:
    """A tiny curve without axes."""
    y = y[np.isfinite(y)]
    if len(y) < 2:
        return
    if len(y) > 60:
        y = np.array([part.mean() for part in np.array_split(y, 60)])
    low, high = float(y.min()), float(y.max())
    wide = (high - low) or 1.0
    xs = box.left() + np.arange(len(y)) / (len(y) - 1) * (box.width() - 4)
    ys = box.bottom() - 2 - (y - low) / wide * (box.height() - 4)
    path = QPainterPath(QPointF(xs[0], ys[0]))
    for a, b in zip(xs[1:], ys[1:]):
        path.lineTo(a, b)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(colour), 1.3))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    if dot:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(colour))
        p.drawEllipse(QPointF(xs[-1], ys[-1]), 2, 2)


class Spark(QWidget):
    def __init__(self, colour: str = theme.MUTED, width: int = 90, height: int = 22):
        super().__init__()
        self.colour, self.y = colour, np.empty(0)
        self.setFixedSize(width, height)

    def set(self, y: np.ndarray) -> None:
        self.y = y
        self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        draw_spark(p, QRectF(self.rect()), self.y, self.colour)
        p.end()
