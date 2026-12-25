"""Small things that the views of a policy share: names in groups, colours, numbers, lists with bars."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QScrollArea, QWidget

from . import theme

LEG = re.compile(r"\b(front|fore|centre|center|middle|mid|hind|rear|back)[ _-]+(left|right)\b", re.I)
SMALL = 10  # pixels, for names in dense pictures


@dataclass(frozen=True)
class Group:
    name: str
    members: tuple[int, ...]


def leg_of(name: str) -> str:
    found = LEG.search(name)
    return f"{found[1]} {found[2]}".lower() if found else ""


def is_contact(name: str) -> bool:
    return "contact" in name.lower()


def groups(names: list[str]) -> tuple[list[Group], list[str]]:
    """Names by leg, contacts, clock and what is left, and a short label for each name inside its group."""
    if len(names) < 9:
        return [Group("", tuple(range(len(names))))], list(names)
    found: dict[str, list[int]] = {}
    short = []
    for i, name in enumerate(names):
        leg, rest = leg_of(name), name
        if is_contact(name):
            group, rest = "contacts", leg or re.sub(r"\bcontact\b", "", name, flags=re.I)
        elif "clock" in name.lower():
            group, rest = "clock", re.sub(r"\bclock\b", "", name, flags=re.I)
        elif leg:
            group, rest = leg, LEG.sub("", name)
            rest = re.sub(r"^\s*(sensor|joint|motor|angle)\b", "", rest, flags=re.I)
        else:
            group = "other"
        found.setdefault(group, []).append(i)
        short.append(" ".join(rest.split()).strip(" /:,") or name)
    if len(found) == 1:
        found = {"": next(iter(found.values()))}
    return [Group(n, tuple(m)) for n, m in found.items()], short


def brief(name: str) -> str:
    """Without the words that say nothing in a list of observations. A contact of a leg can only be that of its foot."""
    if is_contact(name) and leg_of(name):
        return f"contact {leg_of(name)}"
    return re.sub(r"^sensor\s+", "", name, flags=re.I)


def number(value: float, signed: bool = False) -> str:
    """Short, for dense pictures: at most four characters and a sign."""
    size = abs(value)
    if not np.isfinite(value):
        return "–"
    digits = 0 if size >= 1000 else 1 if size >= 100 else 2 if size >= 10 else 3 if size < 0.1 else 2
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace("-", "−")


def font(widget: QWidget, size: int = SMALL, bold: bool = False) -> QFont:
    f = QFont(widget.font())
    f.setPixelSize(size)
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f


def colour(name: str, alpha: float = 1.0) -> QColor:
    c = QColor(name)
    c.setAlphaF(float(min(max(alpha, 0), 1)))
    return c


def _ramp(*colours: str) -> np.ndarray:
    """256 colours in between, as 0xffRRGGBB."""
    c = np.array([QColor(x).getRgb()[:3] for x in colours], float)
    at = np.linspace(0, len(colours) - 1, 256)
    rgb = np.stack([np.interp(at, range(len(colours)), c[:, k]) for k in range(3)], 1).round().astype(np.uint32)
    return 0xFF000000 | rgb[:, 0] << 16 | rgb[:, 1] << 8 | rgb[:, 2]


SIGNED = _ramp(theme.NEGATIVE, theme.SURFACE, theme.POSITIVE)
AMOUNT = _ramp(theme.SURFACE, "#1c5563", theme.ACCENT)


def picture(values: np.ndarray, low: float, high: float, ramp: np.ndarray) -> QImage:
    """One pixel for each value, first row on top."""
    span = (high - low) or 1.0
    at = np.nan_to_num((values - low) * (255 / span), nan=127.5 if ramp is SIGNED else 0)
    data = np.ascontiguousarray(ramp[np.clip(at, 0, 255).astype(np.uint8)].astype(np.uint32))
    return QImage(data.data, data.shape[1], data.shape[0], data.shape[1] * 4, QImage.Format.Format_RGB32).copy()


def ramp_colour(value: float, low: float, high: float, ramp: np.ndarray) -> QColor:
    at = int(np.clip((value - low) / ((high - low) or 1) * 255, 0, 255))
    return QColor.fromRgb(int(ramp[at]))


class _Bars(QWidget):
    ROW = 17

    def __init__(self):
        super().__init__()
        self.sections: list[tuple[str, list[tuple[str, float]]]] = []
        self.limits: list[float] = []  # one for each section

    def rows(self) -> list[tuple[str, float | None, float]]:
        """Name, value and length of the bar; a heading has no value."""
        out: list[tuple[str, float | None, float]] = []
        for (title, items), limit in zip(self.sections, self.limits):
            if title:
                out.append((title, None, 0))
            out += [(n, v, min(abs(v) / limit, 1)) for n, v in items]
        return out

    def sizeHint(self) -> QSize:
        return QSize(230, len(self.rows()) * self.ROW + 6)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        plain, bold = font(self, 11), font(self, 11, True)
        rows = self.rows()
        widest = max((QFontMetricsF(plain).horizontalAdvance(n) for n, v, _ in rows if v is not None), default=50)
        name = min(widest + 8, self.width() * 0.56)
        value = 46
        middle = name + (self.width() - name - value) / 2
        half = (self.width() - name - value) / 2 - 4
        for k in range(event.rect().top() // self.ROW, min(event.rect().bottom() // self.ROW + 1, len(rows))):
            text, v, size = rows[k]
            y = k * self.ROW
            if v is None:
                p.setFont(bold)
                p.setPen(QColor(theme.TEXT))
                p.drawText(QRectF(0, y, self.width(), self.ROW), Qt.AlignmentFlag.AlignVCenter, text)
                continue
            p.setFont(plain)
            p.setPen(QColor(theme.MUTED))
            shown = QFontMetricsF(plain).elidedText(text, Qt.TextElideMode.ElideMiddle, name - 6)
            p.drawText(QRectF(0, y, name, self.ROW), Qt.AlignmentFlag.AlignVCenter, shown)
            length = half * size
            p.fillRect(QRectF(middle, y + 4, length if v > 0 else -length, self.ROW - 8).normalized(), QColor(theme.POSITIVE if v > 0 else theme.NEGATIVE))
            p.fillRect(QRectF(middle - 0.5, y + 1, 1, self.ROW - 2), QColor(theme.LINE))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(self.width() - value, y, value - 2, self.ROW), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, number(v, True))


class Ranked(QScrollArea):
    """Names with a bar and a number, the largest first. Several lists under each other, each with a heading."""

    def __init__(self):
        super().__init__()
        self.bars = _Bars()
        self.setWidget(self.bars)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QScrollArea.Shape.NoFrame)

    def show_values(self, *sections: tuple[str, list[str], np.ndarray], own_scale: bool = False) -> None:
        """`own_scale`: the sections have different units, so each gets bars of its own length."""
        largest = [max(float(np.abs(v).max(initial=0)), 1e-9) for _, _, v in sections]
        self.bars.limits = largest if own_scale else [max(largest)] * len(largest)
        self.bars.sections = []
        for title, names, values in sections:
            values = np.asarray(values, float)
            self.bars.sections.append((title, [(names[i], float(values[i])) for i in np.argsort(-np.abs(values), kind="stable")]))
        self.bars.setMinimumHeight(self.bars.sizeHint().height())
        self.bars.update()


def text_width(f: QFont, texts: list[str]) -> float:
    m = QFontMetricsF(f)
    return max((m.horizontalAdvance(t) for t in texts), default=0.0)


def strong_limit(values: np.ndarray) -> float:
    """A largest value for colours that a few extreme ones do not spoil."""
    size = np.abs(values[np.isfinite(values)])
    return max(float(np.quantile(size, 0.995)) if size.size else 0.0, 1e-9)
