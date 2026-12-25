"""What the critic expects and what the policy does, over the ranges of two observations. The others keep the values of a recorded moment."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from polar.policy import Policy

from . import theme
from .view_model import look_at_all
from .view_parts import AMOUNT, SIGNED, SMALL, colour, font, number, picture

POINTS = 61


class MapView(QWidget):
    def __init__(self):
        super().__init__()
        self.maps: list[tuple[str, np.ndarray, float, float, np.ndarray]] = []
        self.over: tuple[float, float] | None = None
        self.setMouseTracking(True)
        self.setMinimumSize(420, 260)

    def show_map(self, policy: Policy, held: np.ndarray, x: int, y: int, action: int, channels: list[dict], action_name: str, been: np.ndarray | None) -> None:
        """`held` is the observation of the moment, `been` all observations of its episode."""
        self.held, self.x, self.y, self.been, self.channels = held, x, y, been, channels
        low, high = self._range(x), self._range(y)
        grid = np.repeat(held[None], POINTS * POINTS, 0).astype(np.float32)
        across, up = np.meshgrid(np.linspace(*low, POINTS), np.linspace(*high, POINTS)[::-1])
        grid[:, x], grid[:, y] = across.ravel(), up.ravel()
        out, value = look_at_all(policy, grid)
        out, value = out[:, action].reshape(POINTS, POINTS), value.reshape(POINTS, POINTS)
        self.maps = []
        if np.isfinite(value).all():
            self.maps.append(("What the critic expects", value, float(value.min()), float(value.max()), AMOUNT))
        if policy.kind == "categorical":
            self.maps.append((f"Probability of {action_name}", out, 0.0, 1.0, AMOUNT))
        else:
            most = max(float(np.abs(out).max()), 0.05)
            self.maps.append((f"Command {action_name}", out, -most, most, SIGNED))
        self.pictures = [picture(v, a, b, ramp) for _, v, a, b, ramp in self.maps]
        self.update()

    def _range(self, i: int) -> tuple[float, float]:
        """-1..1, or more if the robot went beyond."""
        seen = self.been[:, i] if self.been is not None and len(self.been) else self.held[i : i + 1]
        return min(-1.0, float(seen.min())), max(1.0, float(seen.max()))

    def _real(self, i: int, v: float) -> float:
        c = self.channels[i]
        return c["low"] + (v + 1) / 2 * (c["high"] - c["low"])

    def _boxes(self) -> list[QRectF]:
        n = len(self.maps)
        wide = (self.width() - 62 - 34 * (n - 1)) / max(n, 1)
        high = min(self.height() - 92, wide * 1.4)
        wide = min(wide, high * 1.2)
        return [QRectF(58 + k * (wide + 34), 24, wide, high) for k in range(n)]

    def paintEvent(self, event) -> None:
        if not self.maps:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        small, muted, text = font(self, SMALL), QColor(theme.MUTED), QColor(theme.TEXT)
        (x0, x1), (y0, y1) = self._range(self.x), self._range(self.y)
        name = lambda i: self.channels[i]["name"] + (f" ({self.channels[i]['unit']})" if self.channels[i].get("unit") else "")
        for k, (box, image, (title, values, low, high, ramp)) in enumerate(zip(self._boxes(), self.pictures, self.maps)):
            place = lambda a, b: QPointF(box.left() + (a - x0) / (x1 - x0) * box.width(), box.bottom() - (b - y0) / (y1 - y0) * box.height())
            p.setFont(font(self, theme.SMALL, True))
            p.setPen(text)
            p.drawText(QRectF(box.left(), 0, box.width(), 20), Qt.AlignmentFlag.AlignVCenter, title)
            p.drawImage(box, image)
            if self.been is not None:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(colour(theme.TEXT, 0.38))
                for a, b in self.been[:: max(len(self.been) // 400, 1), [self.x, self.y]]:
                    p.drawEllipse(place(a, b), 1.2, 1.2)
            p.setPen(QPen(text, 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(place(self.held[self.x], self.held[self.y]), 5, 5)
            p.setFont(small)
            p.setPen(muted)
            for v, flag in ((x0, Qt.AlignmentFlag.AlignLeft), (x1, Qt.AlignmentFlag.AlignRight)):
                p.drawText(QRectF(box.left(), box.bottom() + 4, box.width(), 14), flag, number(self._real(self.x, v)))
            p.drawText(QRectF(box.left() + 36, box.bottom() + 4, box.width() - 72, 14), Qt.AlignmentFlag.AlignCenter, name(self.x))
            if k == 0:
                for v, top in ((y1, box.top()), (y0, box.bottom() - 14)):
                    p.drawText(QRectF(0, top, 52, 14), Qt.AlignmentFlag.AlignRight, number(self._real(self.y, v)))
                p.save()
                p.translate(40, box.center().y())
                p.rotate(-90)
                p.drawText(QRectF(-box.height() / 2, -7, box.height(), 14), Qt.AlignmentFlag.AlignCenter, name(self.y))
                p.restore()
            scale = QRectF(box.left() + 44, box.bottom() + 28, box.width() - 88, 6)
            p.drawImage(scale, picture(np.linspace(low, high, 120)[None], low, high, ramp))
            p.drawText(QRectF(box.left(), scale.top() - 4, 40, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, number(low))
            p.drawText(QRectF(scale.right() + 4, scale.top() - 4, 44, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, number(high))
            if self.over:
                a, b = self.over
                at = QPointF(box.left() + a * box.width(), box.top() + b * box.height())
                p.setPen(QPen(colour(theme.TEXT, 0.5), 1))
                p.drawLine(QPointF(box.left(), at.y()), QPointF(box.right(), at.y()))
                p.drawLine(QPointF(at.x(), box.top()), QPointF(at.x(), box.bottom()))
                v = values[min(int(b * POINTS), POINTS - 1), min(int(a * POINTS), POINTS - 1)]
                p.setPen(text)
                p.setFont(font(self, theme.SMALL, True))
                p.drawText(QRectF(box.left(), box.bottom() + 38, box.width(), 18), Qt.AlignmentFlag.AlignCenter, number(float(v)))

    def mouseMoveEvent(self, event) -> None:
        self.over = None
        for box in self._boxes():
            if box.contains(event.position()):
                self.over = ((event.position().x() - box.left()) / box.width(), (event.position().y() - box.top()) / box.height())
        self.update()

    def leaveEvent(self, event) -> None:
        self.over = None
        self.update()
