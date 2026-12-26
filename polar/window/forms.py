"""Forms from the descriptions of settings and terms. Nothing is applied from here: a form only knows what differs from the run."""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QWidget

from polar.window import theme, words
from polar.window.widgets import column, row, set_state, text

FIELD = 112  # width of a field


class NumberEdit(QLineEdit):
    """A number that can be typed. Wrong input is marked, `problem` says why."""

    edited = Signal()

    def __init__(self, value: float | None = None, low: float | None = None, high: float | None = None, whole: bool = False):
        super().__init__()
        self.low, self.high, self.whole = low, high, whole
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setFixedWidth(FIELD)
        self.set(value)
        self.textEdited.connect(lambda *_: self.edited.emit())

    def set(self, value: float | None) -> None:
        self.setText("" if value is None else words.exact(value).replace(",", ""))
        self.setCursorPosition(0)

    def read(self) -> tuple[float | int | None, str]:
        """The number, and what is wrong with it."""
        typed = self.text().strip().replace(",", "").replace(" ", "").replace(words.MINUS, "-")
        try:
            value = float(typed)
        except ValueError:
            return None, "is not a number"
        if not math.isfinite(value):
            return None, "is not a number"
        if self.whole:
            if value != int(value):
                return None, "must be a whole number"
            value = int(value)
        if self.low is not None and value < self.low:
            return None, f"must be at least {words.exact(self.low)}"
        if self.high is not None and value > self.high:
            return None, f"must be at most {words.exact(self.high)}"
        return value, ""


class SettingRow(QWidget):
    """Name and explanation on the left, the value on the right."""

    edited = Signal()

    def __init__(self, setting: dict, value: Any, locked: bool = False, units: bool = False):
        super().__init__()
        self.setting, self.locked, self.kept = setting, locked, value
        kind = setting["kind"]
        if kind == "switch":
            self.field = QCheckBox()
            self.field.setStyleSheet("QCheckBox { spacing: 0; }")
            self.field.clicked.connect(lambda *_: self._edited())
        elif kind == "choice":
            self.field = QComboBox()
            self.field.addItems([words.plain(str(c)) for c in setting["choices"]])
            self.field.activated.connect(lambda *_: self._edited())
            self.field.setMinimumWidth(FIELD)
        elif kind == "text":
            self.field = QLineEdit()
            self.field.setFixedWidth(FIELD + 28)
            self.field.textEdited.connect(lambda *_: self._edited())
        else:
            self.field = NumberEdit(None, setting.get("low"), setting.get("high"), kind == "whole")
            self.field.edited.connect(self._edited)
        self.field.setEnabled(not locked)
        self.field.setAccessibleName(words.plain(setting["name"]))
        limits = [words.exact(v) for v in (setting.get("low"), setting.get("high")) if v is not None]
        tip = " to ".join(limits) if len(limits) == 2 else ""
        self.field.setToolTip("; ".join(p for p in (f"From {tip}" if tip else "", f"standard {words.exact(setting['standard'])}") if p))
        unit = text(setting.get("unit", ""), "small")
        unit.setMinimumWidth(28 if units else 0)
        says = [text(words.title(setting["name"]))]
        if setting.get("text"):
            says.append(text(setting["text"], "small", wrap=True))
        left = column(*says, gap=1)
        self.setLayout(row(left, self.field, unit, gap=8))
        self.layout().setStretch(0, 1)
        self.layout().setAlignment(self.field, Qt.AlignmentFlag.AlignTop)
        self.layout().setAlignment(unit, Qt.AlignmentFlag.AlignVCenter if not setting.get("text") else Qt.AlignmentFlag.AlignTop)
        if setting.get("text"):
            unit.setContentsMargins(0, 6, 0, 0)
        self._put(value)

    @property
    def name(self) -> str:
        return self.setting["name"]

    def _put(self, value: Any) -> None:
        kind = self.setting["kind"]
        if kind == "switch":
            self.field.setChecked(bool(value))
        elif kind == "choice":
            choices = list(self.setting["choices"])
            self.field.setCurrentIndex(choices.index(value) if value in choices else -1)
        elif kind == "text":
            self.field.setText(str(value if value is not None else ""))
        else:
            self.field.set(value)
        self._mark()

    def read(self) -> tuple[Any, str]:
        kind = self.setting["kind"]
        if kind == "switch":
            return self.field.isChecked(), ""
        if kind == "choice":
            return self.setting["choices"][max(0, self.field.currentIndex())], ""
        if kind == "text":
            return self.field.text().strip(), ""
        return self.field.read()

    def changed(self) -> bool:
        value, wrong = self.read()
        return bool(wrong) or value != self.kept

    def show_value(self, value: Any) -> None:
        """What the run has now. Something that a person is changing stays as typed."""
        if value == self.kept:
            return
        mine = self.changed()
        self.kept = value
        self._mark() if mine else self._put(value)

    def reset(self) -> None:
        self._put(self.kept)

    def _edited(self) -> None:
        self._mark()
        self.edited.emit()

    def _mark(self) -> None:
        _, wrong = self.read()
        set_state(self.field, "wrong" if wrong else "changed" if self.changed() else "")


class SettingsForm(QWidget):
    """All settings in their groups. `below`: what is shown under a setting, by its name."""

    edited = Signal()

    def __init__(self, settings: list[dict], values: dict[str, Any], begun: bool = False, columns: int = 1, below: dict[str, QWidget] | None = None):
        super().__init__()
        self.rows: dict[str, SettingRow] = {}
        groups: dict[str, list[dict]] = {}
        for s in settings:
            groups.setdefault(s.get("group") or "", []).append(s)
        lanes = [column(gap=10) for _ in range(columns)]
        self.setLayout(row(*lanes, gap=36))
        heights = [0] * columns
        for lane in range(columns):
            self.layout().setStretch(lane, 1)
        for name, members in groups.items():
            lane = heights.index(min(heights))
            heights[lane] += len(members) + 1
            part = column(gap=10, margins=(0, 0, 0, 14))
            if name:
                head = [text(words.title(name), "strong")]
                if begun and not any(s.get("live", True) for s in members):
                    head.append(text("fixed since the start", "faint"))
                part.addLayout(row(*head, None))
            for s in members:
                one = SettingRow(s, values.get(s["name"], s["standard"]), begun and not s.get("live", True), any(s.get("unit") for s in settings))
                one.edited.connect(self.edited)
                self.rows[s["name"]] = one
                part.addWidget(one)
                if below and s["name"] in below:
                    part.addWidget(below[s["name"]])
            lanes[lane].addLayout(part)
        for lane in lanes:
            lane.addStretch(1)

    def show_values(self, values: dict[str, Any]) -> None:
        for name, one in self.rows.items():
            one.show_value(values.get(name, one.setting["standard"]))

    def changes(self) -> dict[str, tuple[Any, Any]]:
        """name -> (now in the run, wanted); only what is valid."""
        out = {}
        for name, one in self.rows.items():
            value, wrong = one.read()
            if not wrong and value != one.kept:
                out[name] = one.kept, value
        return out

    def problem(self) -> str:
        for name, one in self.rows.items():
            if wrong := one.read()[1]:
                return f"{words.title(name)} {wrong}."
        return ""

    def reset(self) -> None:
        for one in self.rows.values():
            one.reset()


def arrow(name: str, old: Any, new: Any) -> str:
    """A change in one line, for the bar and the log."""
    sign = lambda v: words.exact(v).replace("-", words.MINUS) if isinstance(v, (int, float)) and not isinstance(v, bool) else words.exact(v)
    return f"{words.plain(name)} {sign(old)} → <b>{sign(new)}</b>"


class Sketch(QWidget):
    """A network as a silhouette: one bar for each layer, as high as it is wide in neurons."""

    def __init__(self, name: str, colour: str = theme.SERIES[0]):
        super().__init__()
        self.name, self.colour, self.sizes = name, colour, []
        self.setFixedHeight(104)
        self.setMinimumWidth(180)

    def set(self, sizes: list[int]) -> None:
        self.sizes = sizes
        self.update()

    def paintEvent(self, _) -> None:
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QColor, QPainter, QPolygonF

        from polar.window.widgets import app_font

        if len(self.sizes) < 2:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        tall, middle, bar = 62.0, 34.0, 5.0
        most = math.sqrt(max(self.sizes))
        halves = [max(2.0, math.sqrt(n) / most * tall / 2) for n in self.sizes]
        gap = (self.width() - 44) / (len(self.sizes) - 1)
        xs = [22 + i * gap for i in range(len(self.sizes))]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.tint(self.colour, 0.18))
        for i in range(len(xs) - 1):
            a, b, h, k = xs[i] + bar / 2, xs[i + 1] - bar / 2, halves[i], halves[i + 1]
            p.drawPolygon(QPolygonF([QPointF(a, middle - h), QPointF(b, middle - k), QPointF(b, middle + k), QPointF(a, middle + h)]))
        p.setFont(app_font(theme.SMALL))
        for i, (x, h, n) in enumerate(zip(xs, halves, self.sizes)):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(self.colour))
            p.drawRoundedRect(QRectF(x - bar / 2, middle - h, bar, 2 * h), 2, 2)
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(x - 22, 70, 44, 15), Qt.AlignmentFlag.AlignCenter, f"{n:,}")
            p.setPen(QColor(theme.MUTED))
            label = "inputs" if i == 0 else "outputs" if i == len(xs) - 1 else ""
            p.drawText(QRectF(x - 24, 85, 48, 15), Qt.AlignmentFlag.AlignCenter, label)
        p.end()
