"""Harder or easier conditions for the test of a policy: how much grip the ground gives, and how steep it is. No Qt in here.

They are only written into the copy of the robot file with which YARS starts for a test. A run never learns under them.

A push is missing: YARS can move a robot only by its own motors, and takes no force from outside. Gravity cannot be used for it, because
YARS reads it once at the start.
"""

from __future__ import annotations

from math import cos, hypot, radians, sin
from typing import Any

from polar.api import Setting
from polar.run.folder import Problem

ALL = (
    Setting("friction", "number", 1.0, "How much grip the ground gives, compared with the robot file. 0.5 is half of it", 0.05, 10),
    Setting("slope", "number", 0.0, "How steep the ground rises in the direction in which the robot shall go. Below 0 it goes down. What the robot reports about its tilt is measured against the ground, so it does not feel the slope there", -30, 30, unit="degrees"),
)
USUAL = {"friction": (0.5, 0.75, 1.0, 1.5, 2.0), "slope": (-10.0, -5.0, 0.0, 5.0, 10.0)}  # values for a series
MOST = 12  # values in a series
BULLET = 0.5  # what a part has of friction if its robot file says nothing


def of_task(task: dict) -> list[Setting]:
    """The conditions that can be changed for a task (its TaskInfo as JSON): none without YARS."""
    return list(ALL) if task.get("uses_yars") else []


def checked(given: dict[str, Any] | None, task: dict) -> dict[str, float]:
    """Only what differs from the usual."""
    known, out = {c.name: c for c in of_task(task)}, {}
    for name, value in (given or {}).items():
        if name == "push":
            raise Problem("YARS cannot push a robot from outside, so there is no such condition")
        if name not in known:
            raise Problem(f'There is no condition "{name}" for this task; ' + (f"there are: {', '.join(known)}" if known else "only robots in YARS have conditions"))
        c = known[name]
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if isinstance(value, bool) or not c.low <= number <= c.high:
            raise Problem(f'"{name}" cannot be {value}. It must be a number from {c.low:g} to {c.high:g}')
        if number != c.standard:
            out[name] = number
    return out


def only_unusual(given: dict[str, float]) -> dict[str, float]:
    return {c.name: given[c.name] for c in ALL if given.get(c.name, c.standard) != c.standard}


def series(name: str, values: list | None, task: dict) -> list[float]:
    """The values of one condition that are tested one after the other, in rising order."""
    checked({name: 1.0}, task)
    values = list(USUAL[name]) if not values else values if isinstance(values, (list, tuple)) else [values]
    for v in values:
        checked({name: v}, task)
    values = sorted({float(v) for v in values})
    if not 2 <= len(values) <= MOST:
        raise Problem(f"A series needs 2 to {MOST} different values")
    return values


def said(given: dict[str, float]) -> str:
    """For a person: "friction × 0.5, slope 5°". Empty if everything is as usual."""
    return ", ".join(f"friction × {v:g}" if n == "friction" else f"{n} {v:g}°".replace("-", "\u2212") for n, v in given.items())


def apply(whole: dict, given: dict[str, float], ahead: tuple[float, float]) -> None:
    """Changes what a robot file says. `ahead`: the direction x, y in which the ground rises."""
    yars = whole["yars"]
    if "friction" in given:
        # YARS multiplies the friction of the two parts that touch, and its ground always has 1. So the robot gets the factor.
        # Where two legs of the robot touch, it counts twice.
        robot = yars["robots"][0]
        _friction(robot.get("robot", robot).get("body", {}), given["friction"])
    if "slope" in given:
        # The ground of YARS is always level. Gravity that is turned the other way is the same for everything that moves on it.
        place = yars.setdefault("environment", {})
        old = place.pop("gravitation", {})
        old = {"z": -9.81} | (old[0] if isinstance(old, list) else old)
        size = hypot(*(float(old.get(a, 0)) for a in "xyz"))
        angle, long = radians(given["slope"]), hypot(*ahead)
        place["gravitation"] = {"x": -size * sin(angle) * ahead[0] / long, "y": -size * sin(angle) * ahead[1] / long, "z": -size * cos(angle)}


def _friction(part: Any, factor: float) -> None:
    if isinstance(part, list):
        for p in part:
            _friction(p, factor)
    elif isinstance(part, dict):
        for name, value in part.items():
            if name != "physics":
                _friction(value, factor)
                continue
            for p in value if isinstance(value, list) else [value]:
                if isinstance(p.get("friction"), dict):
                    p["friction"]["value"] = float(p["friction"]["value"]) * factor
                else:
                    p["friction_value"] = float(p.get("friction_value", BULLET)) * factor
