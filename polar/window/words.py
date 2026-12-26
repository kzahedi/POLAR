"""Numbers, times and states as people read them. No Qt in here."""

from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path

from polar.run.folder import is_working

MINUS, BLANK = "\u2212", "\u2007"  # a real minus; a space as wide as a digit

STATES = {
    "prepared": "Prepared",
    "starting": "Starting",
    "copying": "Copying the teacher",
    "running": "Learning",
    "paused": "Paused",
    "stopped": "Stopped",
    "finished": "Finished",
    "problem": "Problem",
    "lost": "Broke off",
}
ACTIVE = ("starting", "copying", "running", "paused")


def number(value: float | None, digits: int = 3) -> str:
    """Short, with about three digits that count: 0.0123, 12.3, 1,230, 1.23 M."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    size = abs(value)
    if size == 0:
        return "0"
    if size >= 999_500:
        text = f"{size / 1e6:.{2 if size < 1e7 else 1 if size < 1e8 else 0}f} M"
    elif size >= 1000:
        text = f"{size:,.0f}"
    elif size < 0.0001:
        text = f"{size:.1e}".replace("e-0", "e-").replace("-", MINUS)
    else:
        places = max(0, digits - 1 - math.floor(math.log10(size)))
        text = f"{size:.{min(places, 5)}f}"
    return (MINUS if value < 0 else "") + text


def short(value: float) -> str:
    """Like number, without zeros at the end: for limits and goals."""
    text = number(value)
    return text.rstrip("0").rstrip(".") if "." in text and " " not in text else text


def exact(value) -> str:
    """A setting as a person would type it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:.6g}".replace("e-0", "e-").replace("e+0", "e")
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10_000 else str(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(exact(v) for v in value) or "none"
    if isinstance(value, dict):
        return ", ".join(f"{plain(k)} {exact(v)}" for k, v in value.items())
    return "none" if value is None else str(value)


def signed(value: float) -> str:
    return ("+" if value > 0 else "") + number(value)


def _places(gap: float) -> int:
    """Digits after the point that are needed to tell numbers apart that are `gap` apart."""
    places = max(0, -math.floor(math.log10(gap) + 1e-9))
    return places if abs(gap * 10**places - round(gap * 10**places)) < 1e-6 else places + 1


def axis_number(value: float, gap: float) -> str:
    """A label on an axis whose labels are `gap` apart."""
    if abs(value) < gap * 1e-6:
        return "0"
    size, sign = abs(value), MINUS if value < 0 else ""
    for unit, name, least in ((1e6, " M", 1e6), (1e3, " k", 1e4)):
        if size >= least:
            places = min(3, _places(gap / unit))
            return f"{sign}{size / unit:.{places}f}{name}"
    places = _places(gap)
    return f"{sign}{size:,.{places}f}" if places <= 5 else f"{sign}{size:.1e}"


def plain(name: str) -> str:
    """learning_rate -> learning rate, kl_limit -> KL limit."""
    return " ".join(w.upper() if w in ("kl", "gae", "td", "yars") else w for w in name.replace("_", " ").split(" "))


def option(name: str) -> str:
    """An option of a run. Older runs call the solver iterations just iterations."""
    return plain("solver_iterations" if name == "iterations" else name)


def with_unit(value: str, unit: str) -> str:
    if unit.startswith("degrees"):
        return f"{value}°{unit.removeprefix('degrees')}"
    return f"{value} {unit}" if unit else value


def title(name: str) -> str:
    name = plain(name)
    return name[:1].upper() + name[1:]


def span(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    if seconds < 172_800:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def left(seconds: float) -> str:
    """The time that something still needs, rounded up, because it is only guessed: "about 1 h 20 min left"."""
    if seconds < 60:
        return "less than a minute left"
    if seconds < 172_800:
        step = 1 if seconds <= 600 else 5 if seconds <= 3600 else 10 if seconds <= 36_000 else 60
        hours, minutes = divmod(math.ceil(seconds / 60 / step) * step, 60)
        return "about " + " ".join(p for p in (f"{hours} h" if hours else "", f"{minutes} min" if minutes else "") if p) + " left"
    return f"about {math.ceil(seconds / 86400)} days left"


def moment(stamp: float | str) -> str:
    """The time of the day, with the date if it was not today."""
    try:
        t = datetime.fromtimestamp(stamp) if isinstance(stamp, (int, float)) else datetime.fromisoformat(stamp)
    except (ValueError, OSError):
        return str(stamp)
    if t.date() == datetime.now().date():
        return f"{t:%H:%M}"
    return f"{t.day} {t:%b}, {t:%H:%M}"


def state(status: dict, folder: Path | None = None) -> str:
    """The state of a run from its status.json, also when its process died without a word. That can be seen from its lock, which the system opens; it takes about 0.05 ms."""
    if not status:
        return "prepared"
    s = status.get("state", "prepared")
    if s == "stopped" and not status.get("steps") and status.get("message") == "Not started yet":
        return "prepared"
    if s in ACTIVE and folder and (folder / "runner.lock").exists() and not is_working(folder):
        return "lost"
    return s


def silent(status: dict) -> float:
    """Seconds without a sign of life of a run that should be working, else 0."""
    quiet = time.time() - status.get("time", time.time())
    return quiet if status.get("state") in ("starting", "copying", "running") and quiet > 180 else 0.0


def change_text(what: dict) -> str:
    """{"rewards/sliding feet": [-0.3, -0.5]} -> "Reward sliding feet −0.3 → −0.5"."""
    parts = []
    for path, pair in what.items():
        head, _, rest = path.partition("/")
        if not rest:
            head, rest = "", head
        kind = {"rewards": "reward ", "losses": "loss ", "settings": "", "method": "", "task": "task ", "options": ""}.get(head, head + " " if head else "")
        old, new = pair if isinstance(pair, (list, tuple)) and len(pair) == 2 else (None, pair)
        rest = rest.removesuffix("/weight").replace("/on", " switched").replace("/", " ")
        text = f"{kind}{option(rest) if head == 'options' else plain(rest)} " + (f"{exact(old)} → {exact(new)}" if old is not None else exact(new))
        parts.append(text.replace("-", MINUS) if any(isinstance(v, (int, float)) for v in (old, new)) and "-" not in rest else text)
    text = "; ".join(parts)
    return text[:1].upper() + text[1:]
