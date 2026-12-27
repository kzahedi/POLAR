"""Pictures of tasks that need no simulator, for the Live tab and for videos."""

from __future__ import annotations

from math import cos, radians, sin

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF

from polar.window import theme

MOST = 6  # observations that are shown if nobody knows how the robot looks


def is_pole(task: dict) -> bool:
    """Whether this is a pole on a cart, by what task.json says."""
    names = [o["name"] for o in task.get("observations", [])]
    return not task.get("uses_yars") and any("angle" in n for n in names) and any("cart" in n for n in names)


def real(task: dict, observation: np.ndarray) -> list[float]:
    """From -1..1 back to what it means."""
    return [o["low"] + (float(v) + 1) / 2 * (o["high"] - o["low"]) for v, o in zip(observation, task["observations"])]


def pole_now(task: dict, observation: np.ndarray, action) -> dict[str, float]:
    """What `pole` needs."""
    now = {"place": 0.0, "angle": 0.0, "track": 2.4}
    for v, o in zip(real(task, observation), task["observations"]):
        if "angle" in o["name"]:
            now["angle"] = v
        elif "cart" in o["name"] and "speed" not in o["name"]:
            now["place"], now["track"] = v, o["high"]
    if task.get("discrete"):
        return now | {"push": 1.0 if "right" in task["actions"][int(action)]["name"] else -1.0}
    return now | {"push": float(np.clip(np.ravel(action)[0], -1, 1))}


def pole(p: QPainter, w: float, h: float, place: float, angle: float, track: float, push: float) -> None:
    """A pole on a cart. An arrow shows where it is pushed."""
    ground, long = h - 30, min(h - 62, w * 0.3)
    to_x = lambda v: w / 2 + v / track * (w / 2 - 50)
    p.setPen(QPen(QColor(theme.LINE), 2))
    p.drawLine(QPointF(to_x(-track), ground), QPointF(to_x(track), ground))
    for v in (-track, 0, track):
        p.drawLine(QPointF(to_x(v), ground - 4), QPointF(to_x(v), ground + 4))
    x = to_x(place)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(theme.MUTED))
    p.drawRoundedRect(QRectF(x - 26, ground - 20, 52, 16), 3, 3)
    p.setPen(QPen(QColor(theme.ACCENT), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    a = radians(angle)
    p.drawLine(QPointF(x, ground - 20), QPointF(x + long * sin(a), ground - 20 - long * cos(a)))
    p.setPen(QPen(QColor(theme.WARN), 2.5))
    side = 1 if push > 0 else -1
    start, end = x + side * 30, x + side * (32 + 22 * abs(push))
    p.drawLine(QPointF(start, ground - 12), QPointF(end, ground - 12))
    for up in (-4, 4):
        p.drawLine(QPointF(end, ground - 12), QPointF(end - side * 5, ground - 12 + up))


def course(p: QPainter, w: float, h: float, task: dict, seen: np.ndarray, most: int) -> None:
    """What the robot has observed so far, for a task of which nobody knows how it looks. seen: (steps, observations), the last one is now; most: steps that fit in."""
    chosen = range(min(len(task["observations"]), MOST))
    high = (h - 40) / len(chosen)
    size = QFont(p.font())
    size.setPixelSize(22)
    p.setFont(size)
    seen = seen[-most:]
    for k in chosen:
        o, top = task["observations"][k], 20 + k * high
        p.setPen(QColor(theme.MUTED))
        p.drawText(QPointF(30, top + 26), o["name"])
        p.drawText(QRectF(0, top + 4, w - 30, 30), Qt.AlignmentFlag.AlignRight, f"{real(task, seen[-1])[k]:.3g} {o.get('unit', '')}".strip())
        middle, half = top + 36 + (high - 46) / 2, (high - 46) / 2
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.drawLine(QPointF(30, middle), QPointF(w - 30, middle))
        p.setPen(QPen(QColor(theme.ACCENT), 3))
        p.drawPolyline(QPolygonF([QPointF(w - 30 - (len(seen) - 1 - i) * (w - 60) / max(most - 1, 1), middle - half * float(np.clip(v, -1, 1))) for i, v in enumerate(seen[:, k])]))


def picture(task: dict, size: tuple[int, int], seen: np.ndarray, action, most: int) -> QImage:
    """One moment. seen: all observations up to now."""
    image = QImage(*size, QImage.Format.Format_RGB32)
    image.fill(QColor(theme.SURFACE))
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if is_pole(task):
        larger = 2.5  # it is made for the small view in the Live tab
        p.translate(0, size[1] * 0.1)
        p.scale(larger, larger)
        pole(p, size[0] / larger, size[1] * 0.8 / larger, **pole_now(task, seen[-1], action))
    else:
        course(p, *size, task, seen, most)
    p.end()
    return image
