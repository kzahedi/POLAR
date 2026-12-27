"""`polar video`: a film of how a robot learned, with what goes on inside next to it.

Each part shows one policy. YARS films the robot, and the same steps are drawn next to it: which feet stand, how active
the network is, and where on the learning curve this policy is. All policies get the same start, so they can be compared.

Nothing in here knows a certain robot. A task can say what its video shows (`video`, see Video in polar/task.py); what
it does not say is worked out from the robot. A task without YARS is drawn by polar/drawn.py.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from math import dist, hypot
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from polar.commands import Commands, videos_folder
from polar.live import Loan, policy_file
from polar.policy import Policy
from polar.run.folder import IN_USE, Lock, Problem, read_json, replace
from polar.rundata import RunData
from polar.yars import YarsError, find_yars, read_camera, read_contacts

if TYPE_CHECKING:
    from polar.task import Foot, Task

WIDTH, HEIGHT = 1920, 1080
LEFT, TOP, GAP = 40, 116, 12
LARGE, SMALL, ALONE = (1200, 620), (594, 300), (1200, 932)  # the pictures of YARS: with two small ones below, or alone
RIGHT, RIGHT_END = 1292, 1852  # the column next to them
MOST_ROWS = 8  # feet or commands that are shown
PAST = 8.0  # seconds that the steps go back
# Where the cameras stand: to the right of the robot, ahead of it and above the point they look at, as shares of the distance of the front camera, which shows the whole robot. front: as the task or the robot file has it
VIEWS = {"front": None, "side": (0.9, 0.05, 0.15), "top": (0.06, 0.0, 1.2), "low": (0.8, 0.65, 0.25)}
USUAL = (5.0, 5.0, 5.5), (0.0, 0.0, 2.0)  # for a robot file without a camera
ROUND = ("low",)  # these go round the robot; from high enough to see the ground turn, so nobody thinks that the robot turns
TURNS = 0.5  # how often they go round it in each part, if nobody says it
VIEW_NAMES = {"front": "from the front", "side": "from the side", "top": "from above", "low": "from low down"}
FEW, BRIEF = 2, 4.0  # pictures for each second of a walk of which only one is wanted, and how long it is at most
STRONGEST = 260  # connections that are drawn for each layer


@dataclass
class Stretch:
    """What one run adds to the learning: a run that began with the policy of another one goes on from there."""

    run: str
    end: int  # so many of its updates count
    updates: np.ndarray
    returns: np.ndarray


@dataclass
class Rows:
    """What happens over time, one line below the other: bars while a foot stands or a choice is taken, or the course of commands from -1 to 1."""

    heading: str
    names: tuple[str, ...]
    values: np.ndarray  # (steps, rows)
    groups: tuple[str, ...] = ()  # for each row, if they have any
    course: bool = False


@dataclass
class Part:
    """One policy at work: a picture for each moment and what belongs to it."""

    run: str
    version: int
    pictures: list[Path]
    layers: list[np.ndarray]  # each (steps, neurons)
    weights: list[np.ndarray]
    outputs: list[str]
    rows: Rows
    step_of: np.ndarray  # for each picture the step it shows
    dt: float
    figures: list[tuple[str, str]]  # the most important measures, as they are written, and what they are
    ended: str
    updates: np.ndarray
    returns: np.ndarray
    practice: float  # hours that the robot has walked up to here
    copied: bool
    caption: str = ""
    explained: str = ""  # a sentence in the large picture
    slow: float = 1.0  # so many times slower than it was
    view: str = "front"
    small: tuple[Part, ...] = ()  # the same walk from elsewhere
    file: Path = Path()  # a copy of the policy, since "newest" may be another one a moment later
    story: tuple[Stretch, ...] = ()  # all runs that led here, the first one first, and this one
    does: str = "joint"  # what one output of the network is
    table: np.ndarray | None = None  # (states, actions), if it has no network
    states: np.ndarray | None = None  # for each step, with a table

    @property
    def before(self) -> int:
        """Updates in the runs before this one."""
        names = [s.run for s in self.story]
        return sum(s.end for s in self.story[: names.index(self.run)]) if self.run in names else 0


@dataclass
class Wanted:
    """A part before it is filmed."""

    run: Path
    policy: str
    caption: str = ""
    explained: str = ""


def camera(task: Task, view: str, seconds: float, turns: float = TURNS) -> tuple | None:
    """Where it stands, what it looks at and, if it goes round the robot, how many degrees in each second of the walk."""
    if VIEWS[view] is None:
        return None
    if not (place := task.video.views.get(view)):
        front, look = task.camera or read_camera(task.robot_file()) or USUAL
        far, (x, y) = dist(front, look), np.array(task.ahead) / hypot(*task.ahead)
        right, ahead, up = (far * share for share in VIEWS[view])
        place = (look[0] + right * y + ahead * x, look[1] - right * x + ahead * y, look[2] + up), tuple(look)
    return (*place[:2], 360 * turns / seconds) if view in ROUND else tuple(place[:2])


def usual_title(name: str, task_file: str) -> str:
    """The usual words at the top."""
    from polar.task import load_task

    try:
        learns = load_task(task_file).video.learns
    except Exception:  # noqa: BLE001 - the task file of a person may be gone or broken, and this is only a title
        learns = ""
    return f"{name} learns {learns}".strip()


def feet_of(task: Task, names: list[str]) -> list[Foot]:
    """The feet that the task names, or else all contacts. names: what the robot reports."""
    from polar.task import Foot

    if task.video.feet:
        return [f for f in task.video.feet if f.sensor in names]
    found = [n for c in read_contacts(task.robot_file(), task.build) if (n := c.removeprefix("sensor ")) in names] if task.robot else []
    plain = lambda n: " ".join(w for w in n.split() if w not in ("contact", "binary", "sensor")) or n
    return [Foot(plain(n), n) for n in found][:MOST_ROWS]


def rows_of(task: Task, about: dict, names: list[str], signals: np.ndarray, actions: np.ndarray) -> Rows:
    """Which feet stand. For a robot without any: what the policy does. signals: (steps, names); actions: (steps, commands), or (steps,) for choices."""
    if feet := feet_of(task, names):
        groups = tuple(f.group for f in feet)
        return Rows("On the ground" if task.video.feet else "Contacts", tuple(f.name for f in feet), signals[:, [names.index(f.sensor) for f in feet]] > 0.5, groups if any(groups) else ())
    called = [a["name"] for a in about["actions"]]
    if actions.ndim == 1:
        most = sorted(np.argsort(-np.bincount(actions, minlength=len(called)), kind="stable")[:MOST_ROWS])
        return Rows("What it does", tuple(called[i] for i in most), actions[:, None] == np.array(most))
    most = sorted(np.argsort(-actions.std(0), kind="stable")[:MOST_ROWS])
    return Rows("What it does", tuple(called[i] for i in most), actions[:, most], course=True)


def figures_of(task: Task, about: dict, measures: dict[str, float], seconds: float) -> list[tuple[str, str]]:
    """At most two measures in large figures. One without a value is left out."""
    value = lambda name: v if (v := measures.get(name)) is not None and np.isfinite(v) else None
    if shown := task.video.highlights:
        return [(h.form.format(value(h.measure) * h.times), h.text) for h in shown
                if value(h.measure) is not None and seconds >= h.seconds and (not h.needs or (value(h.needs[0]) or 0) > h.needs[1])][:2]
    known = sorted(about.get("measures", []), key=lambda m: all(g is None for g in m.get("goal") or [None]))
    return [(f"{value(m['name']):.3g} {m['unit']}".strip(), m["name"]) for m in known if value(m["name"]) is not None][:2]


def film(run: Path, which: str, seconds: float, fps: int, folder: Path, seed: int = 100, view: str = "front", size: tuple[int, int] = ALONE, slow: float = 1.0, turns: float = TURNS, tell: Callable[[str], None] = print, told: Callable[[float], None] = lambda share: None) -> Part:
    """Lets a policy walk, without exploration, and films it. Takes one simulator of a working run for that time. `told` hears how much is done, from 0 to 1."""
    from polar.task import load_task, make_env, settings_of

    config, about = read_json(run / "config.json"), read_json(run / "task.json")
    file = _file(run, which)
    policy, loan, env = Policy.load(file), Loan(run), None
    task = load_task(config["task"]["file"])
    settings = settings_of(task, config)
    made_task = task(settings)
    yars, rate = about.get("uses_yars", True), round(about["steps_per_second"])
    physics = json.loads(made_task.robot_file().read_text())["yars"]["simulator"]["frequency"] if yars else rate
    every = max(round(physics / fps / slow), 1)  # physics of YARS from one picture to the next
    folder.mkdir(parents=True, exist_ok=True)
    copy = Path(shutil.copy(file, folder / "policy.npz"))
    if new := {n: v for n, v in settings.items() if n not in config["task"].get("settings", {})}:
        tell(f"{run.name} is older than some settings of its task, these are as they were then: {new}")
    loan.take()
    try:
        env = make_env(task, settings, **({"window": True, "geometry": f"{size[0]}x{size[1]}+60+60", "film": folder, "film_every": every, "camera": camera(made_task, view, seconds, turns)} if yars else {}))
        x = np.asarray(env.reset(seed), np.float32)
        names, looks, states, seen, signals, actions, ended = list(env.signals()), [], [], [], [], [], ""
        made = [_pictures(folder)]  # how many there are at the start and after each step
        rng = np.random.default_rng(seed)
        for k in range(steps := round(seconds * rate)):
            states.append(env.state())
            looks.append(policy.look(x, states[-1])["layers"])
            action = policy.act(x, states[-1], rng, False)[0]
            actions.append(action if about.get("discrete") else np.clip(action, -1, 1))
            s = env.step(actions[-1])
            x = np.asarray(s.observation, np.float32)
            seen.append(x)
            signals.append(list(env.signals().values()))
            made.append(_pictures(folder))
            told((k + 1) / steps * (1 if yars else 0.5))
            if s.ended:
                ended = s.ended
                break
        measures = env.measures()
    finally:
        if env is not None:
            env.close()
        loan.give_back()
    if yars:
        pictures = sorted(folder.glob("frame_*.png"))
        try:
            which, step_of, missing = in_time(made, physics // rate, every)
        except Problem as e:
            raise Problem(f"The view {VIEW_NAMES[view]} is missing. {e}") from None
        if missing > 0.02:
            tell(f"{run.name} {VIEW_NAMES[view]}: {missing:.0%} of the pictures are missing, the one before stays a little longer")
        pictures, slower = [pictures[i] for i in which], physics / fps / every
    else:
        step_of = np.minimum(np.arange(max(round(len(seen) / rate * fps * slow), 1)) * rate / fps / slow, len(seen) - 1).astype(int)
        pictures, slower = _drawn(about, folder, size, np.array(seen), actions, step_of, round(PAST * rate), told), slow
    data = RunData(run)
    before = [line for line in data.metrics if line["update"] <= max(policy.version, 0)]
    updates, returns = curve(data)
    earlier, walked = lessons(run)
    steps = walked + (before[-1]["steps"] if before else 0)
    story = (*earlier, Stretch(run.name, max(int(updates[-1]) if len(updates) else 0, policy.version), updates, returns))
    does = "choice" if about.get("discrete") else "joint" if yars else "command"
    return Part(run.name, policy.version, pictures, [np.stack([a[k] for a in looks]) for k in range(len(looks[0]))],
                [np.asarray(layer[0]) for layer in policy.layers()], [a["name"] for a in about["actions"]], rows_of(env.task, about, names, np.array(signals), np.array(actions)), step_of, 1 / rate,
                figures_of(env.task, about, measures, len(seen) / rate), ended, updates, returns, steps / rate / 3600, policy.version == 0 and copies(config, about), slow=slower, view=view, file=copy, story=story,
                does=does, table=policy.table(), states=np.array(states))


def _drawn(about: dict, folder: Path, size: tuple[int, int], seen: np.ndarray, actions: list, step_of: np.ndarray, most: int, told: Callable[[float], None]) -> list[Path]:
    """The pictures of a task that has no simulator."""
    from PySide6.QtGui import QGuiApplication

    from polar.drawn import picture

    app = QGuiApplication.instance() or QGuiApplication(["polar"])  # noqa: F841 - it writes only as long as this is there
    files = {}
    for n, k in enumerate(steps := np.unique(step_of).tolist()):
        files[k] = folder / f"frame_{k:08d}.png"
        if not picture(about, size, seen[: k + 1], actions[k], most).save(str(files[k])):
            raise Problem(f"The picture {files[k]} could not be written")
        told(0.5 + 0.5 * (n + 1) / len(steps))
    return [files[k] for k in step_of.tolist()]


def lessons(run: Path) -> tuple[list[Stretch], int]:
    """The runs from which this one has its first policy, the first one first, and how many steps that policy had learned.
    Of a run that is gone only the number of updates is known, and nothing of those before it."""
    found, steps, seen = [], 0, {run.name}
    while (start := read_json(run / "config.json").get("from")) and start["run"] not in seen:
        run = run.parent / start["run"]
        seen.add(run.name)
        steps += int(start.get("steps") or 0)
        end, there = int(start.get("update") or 0), (run / "config.json").exists()
        updates, returns = curve(RunData(run)) if there else (np.zeros(0), np.zeros(0))
        found.append(Stretch(run.name, end, updates[updates <= end], returns[updates <= end]))
        if not there:
            break
    return found[::-1], steps


def join(parts: list[Part]) -> None:
    """A part from an early run also shows what came after it, if a later part of the video goes on from there."""
    for part in parts:
        for story in sorted((other.story for other in parts), key=len, reverse=True):
            mine = next((i for i, s in enumerate(story) if s.run == part.run), None)
            if len(story) > len(part.story) and mine is not None and part.version <= story[mine].end:
                part.story = story
                break


def _file(run: Path, which: str) -> Path:
    file = policy_file(run, which)
    if not file.exists():
        raise Problem(f'"{run.name}" has no policy "{which}". The command policies shows all there are')
    return file


def in_yars(run: Path) -> bool:
    return read_json(run / "task.json").get("uses_yars", True)


def copies(config: dict, about: dict) -> bool:
    """Whether a run begins as a copy of the starting gait. Older runs do not say how long they copied."""
    return bool(about.get("has_teacher") and not config.get("from") and config["method"]["settings"].get("pretrain_steps", 1))


def _pictures(folder: Path) -> int:
    return sum(name.startswith("frame_") for name in os.listdir(folder))


def in_time(made: list[int], per_step: int, every: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Which picture to show at each moment, `every` steps of the physics apart, the step of the policy it belongs to, and
    the share of moments without a picture of their own. `made`: how many pictures there were at the start and after each
    step. YARS leaves one out now and then, and some save one for every step of the physics, so they cannot just be counted."""
    n = len(made) - 1
    when = np.concatenate([np.zeros(0)] + [(i + np.arange(1, new + 1) / new) * per_step for i, new in enumerate(np.diff(made)) if new > 0])
    if len(when) < 2:
        raise Problem("YARS has saved no pictures. Is its window open on the screen?")
    when = when[:-1]  # the very last may be half written
    moments = np.arange(every, n * per_step + 1, every)
    after = np.searchsorted(when, moments).clip(1, len(when) - 1)
    nearest = np.where(moments - when[after - 1] <= when[after] - moments, after - 1, after)
    return made[0] + nearest, (moments - 1) // per_step, float(np.mean(np.diff(nearest, prepend=-1) == 0))


def curve(data: RunData) -> tuple[np.ndarray, np.ndarray]:
    """The return for each update, all with the present weights. Otherwise a changed weight would look like something learned or lost."""
    found: dict[int, list[float]] = {}
    for e in data.episodes:
        if not e.get("teacher"):
            found.setdefault(e["update"], []).append(sum(data.config["rewards"].get(n, 0.0) * v for n, v in e["rewards"].items()))
    return np.array(sorted(found)), np.array([np.mean(found[u]) for u in sorted(found)])


class Drawing:
    """The picture around the robot."""

    def __init__(self, title: str):
        from PySide6.QtGui import QGuiApplication

        self.app = QGuiApplication.instance() or QGuiApplication(["polar"])
        self.title = title

    def begin(self, part: Part) -> None:
        """What stays the same during a part: places, connections and the scale of the activity."""
        from polar.window.view_network import placed

        self.part = part
        if part.table is not None:
            return
        x0, y0, w, h = RIGHT, 128, RIGHT_END - RIGHT, 300
        sizes = [part.weights[0].shape[0]] + [a.shape[1] for a in part.weights]
        orders = [np.arange(sizes[0]), *placed(part.weights, np.arange(sizes[0], dtype=float)), np.arange(sizes[-1])]
        self.places = []
        for k, (size, order) in enumerate(zip(sizes, orders)):
            y = np.empty(size)
            y[order] = y0 + (np.arange(size) + 0.5) * h / size
            self.places.append((x0 + w * k / (len(sizes) - 1), y))
        self.scale = [np.maximum(np.percentile(np.abs(a), 98), 1e-6) for a in part.layers]
        self.lines = []
        for k, weight in enumerate(part.weights):
            strong = np.argsort(np.abs(weight), axis=None)[::-1][:STRONGEST]
            i, j = np.unravel_index(strong, weight.shape)
            self.lines.append((i, j, np.abs(weight[i, j]) / np.abs(weight).max()))

    def frame(self, number: int, fade: float = 0.0):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QImage, QPainter

        from polar.window import theme

        part, step = self.part, int(self.part.step_of[number])
        image = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB32)
        image.fill(QColor(theme.BACKGROUND))
        p = QPainter(image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self._words(p, theme)
        places = [(LEFT, TOP, *(LARGE if part.small else ALONE))] + [(LEFT + k * (SMALL[0] + GAP), TOP + LARGE[1] + GAP, *SMALL) for k in range(len(part.small))]
        for one, (x, y, w, h) in zip((part, *part.small), places):
            p.drawImage(QRectF(x, y, w, h), QImage(str(one.pictures[number])))
            if one is part and part.explained:
                p.fillRect(QRectF(x, y + h - 64, w, 64), theme.tint(theme.BACKGROUND, 0.8))
                self._text(p, x + w / 2, y + h - 23, part.explained, 26, theme.TEXT, middle=True)
            elif part.small:
                p.fillRect(QRectF(x, y + h - 34, self._width(VIEW_NAMES[one.view], 18) + 24, 34), theme.tint(theme.BACKGROUND, 0.75))
                self._text(p, x + 12, y + h - 11, VIEW_NAMES[one.view], 18, theme.TEXT)
        if part.slow < 0.99 or part.slow > 1.01:
            end = TOP + (LARGE if part.small else ALONE)[1] - (64 if part.explained else 0)
            text, wide = f"{part.slow:g} times slower", self._width(f"{part.slow:g} times slower", 18)
            p.fillRect(QRectF(LEFT + LARGE[0] - wide - 24, end - 34, wide + 24, 34), theme.tint(theme.BACKGROUND, 0.75))
            self._text(p, LEFT + LARGE[0] - 12, end - 11, text, 18, theme.TEXT, right=True)
        self._steps(p, theme, step)
        self._network(p, theme, step)
        self._curve(p, theme)
        if fade > 0:
            p.fillRect(QRectF(0, 0, WIDTH, HEIGHT), theme.tint(theme.BACKGROUND, fade))
        p.end()
        return image

    def _width(self, text: str, size: int) -> float:
        from PySide6.QtGui import QFont, QFontMetricsF

        font = QFont(self.app.font())
        font.setPixelSize(size)
        return QFontMetricsF(font).horizontalAdvance(text)

    def _text(self, p, x: float, y: float, text: str, size: int, colour: str, right: bool = False, bold: bool = False, middle: bool = False) -> float:
        """Writes on the line y and gives back the width."""
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QColor, QFont, QFontMetricsF

        font = QFont(self.app.font())
        font.setPixelSize(size)
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        font.setFeature(QFont.Tag("tnum"), 1)
        width = QFontMetricsF(font).horizontalAdvance(text)
        p.setFont(font)
        p.setPen(QColor(colour))
        p.drawText(QPointF(x - width if right else x - width / 2 if middle else x, y), text)
        return width

    def _words(self, p, theme) -> None:
        part = self.part
        self._text(p, 40, 76, self.title, 40, theme.TEXT, bold=True)
        updates = part.before + part.version
        now = "Before learning" if updates == 0 else f"After {updates:,} updates"
        if part.caption:
            more = part.caption
        elif part.copied:
            more = "So far it only copies the starting gait"
        elif part.practice < 1:
            more = f"{part.practice * 60:.0f} minutes of practice"
        else:
            more = f"{part.practice:.1f} hours of practice"
        self._text(p, 1240, 58, now, 30, theme.TEXT, right=True, bold=True)
        if more != now:
            self._text(p, 1240, 92, more, 22, theme.MUTED, right=True)

    def _steps(self, p, theme, step: int) -> None:
        """Bars while a foot stands, or the course of what the policy does. Now is on the right."""
        from PySide6.QtCore import QLineF, QPointF, QRectF
        from PySide6.QtGui import QColor, QPen, QPolygonF

        part, rows, right, top = self.part, self.part.rows, RIGHT_END, 556
        self._text(p, RIGHT, 512, rows.heading, 24, theme.TEXT, bold=True)
        if not (n := len(rows.names)):
            return
        high = min(34, 132 / n)
        size = min(17, int(high) - 1)
        left = RIGHT + min(max(116, max(self._width(name, size) for name in rows.names) + 14), 240)
        groups = list(dict.fromkeys(rows.groups))
        x = left
        for k, words in enumerate(groups):
            p.fillRect(QRectF(x, 526, 16, 14), QColor(theme.SERIES[k % len(theme.SERIES)]))
            x += 24 + self._text(p, x + 24, 540, words, 17, theme.MUTED) + 22
        scale, begin = (right - left) / PAST, max(0, step + 1 - int(PAST / part.dt))
        for k, name in enumerate(rows.names):
            y = top + k * high
            colour = QColor(theme.SERIES[(groups.index(rows.groups[k]) if groups else k if n <= 2 else 0) % len(theme.SERIES)])
            self._text(p, RIGHT, y + high / 2 + size * 0.33, self._short(name, size, left - RIGHT - 10), size, theme.MUTED)
            p.fillRect(QRectF(left, y + 2, right - left, high - 4), QColor(theme.SURFACE))
            past = rows.values[begin : step + 1, k]
            if rows.course:
                p.setPen(QPen(colour, 2))
                p.drawPolyline(QPolygonF([QPointF(right - (len(past) - 1 - i) * part.dt * scale, y + high / 2 - float(v) * (high / 2 - 3)) for i, v in enumerate(past)]))
                continue
            on = np.concatenate([[0], past.astype(int), [0]])
            for a, b in zip(np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)):
                xa, xb = right - (len(past) - a) * part.dt * scale, right - (len(past) - b) * part.dt * scale
                p.fillRect(QRectF(xa, y + 2, xb - xa, high - 4), colour)
        p.setPen(QPen(QColor(theme.TEXT), 2))
        p.drawLine(QLineF(right, top - 4, right, top + n * high + 2))

    def _short(self, text: str, size: int, wide: float) -> str:
        """Cut off if there is not enough room."""
        if self._width(text, size) <= wide:
            return text
        while text and self._width(text + "…", size) > wide:
            text = text[:-1]
        return text + "…"

    def _table(self, p, theme, step: int) -> None:
        """One field for each state, in the colour of what it does there. The stronger, the surer. The present state has a frame."""
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QPen

        part, table = self.part, self.part.table
        self._text(p, RIGHT, 58, "The table", 24, theme.TEXT, bold=True)
        x = RIGHT
        for k, name in enumerate(part.outputs[:4]):
            p.fillRect(QRectF(x, 74, 16, 14), QColor(theme.SERIES[k]))
            x += 24 + self._text(p, x + 24, 88, name, 18, theme.MUTED) + 22
        n, wide, high, top = len(table), RIGHT_END - RIGHT, 300, 116
        across = max(int(np.ceil(np.sqrt(n * wide / high))), 1)
        w, h = wide / across, high / int(np.ceil(n / across))
        field = lambda s: QRectF(RIGHT + s % across * w + 1, top + s // across * h + 1, w - 2, h - 2)
        even = 1 / table.shape[1]
        for s, best in enumerate(table.argmax(1).tolist()):
            sure = (float(table[s, best]) - even) / max(1 - even, 1e-9)
            p.fillRect(field(s), theme.tint(theme.SERIES[best % len(theme.SERIES)], 0.12 + 0.88 * sure))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.TEXT), 3))
        p.drawRect(field(int(part.states[step])))
        self._text(p, RIGHT, 456, f"{n} states, the present one has a frame", 18, theme.MUTED)

    def _network(self, p, theme, step: int) -> None:
        """Brighter is more active. A connection is as bright as what goes through it."""
        from PySide6.QtCore import QLineF, QPointF, Qt
        from PySide6.QtGui import QColor, QPen

        part = self.part
        if part.table is not None:
            return self._table(p, theme, step)
        self._text(p, RIGHT, 58, "The neural network", 24, theme.TEXT, bold=True)
        self._text(p, RIGHT, 88, "brighter means more active", 18, theme.MUTED)
        accent, dark = np.array(QColor(theme.ACCENT).getRgb()[:3]), np.array(QColor(theme.LINE).getRgb()[:3])
        level = [np.clip(np.abs(a[step]) / s, 0, 1) for a, s in zip(part.layers, self.scale)]
        for k, (i, j, strength) in enumerate(self.lines):
            (xa, ya), (xb, yb) = self.places[k], self.places[k + 1]
            for a, b, s in zip(i, j, strength * level[k][i]):
                if s > 0.04:
                    p.setPen(QPen(theme.tint(theme.ACCENT, min(float(s) * 0.75, 0.75)), 0.8 + 1.4 * float(s)))
                    p.drawLine(QLineF(xa, ya[a], xb, yb[b]))
        p.setPen(Qt.PenStyle.NoPen)
        for (x, ys), values in zip(self.places, level):
            size = min(300 / len(ys) * 0.42, 5)
            for y, v in zip(ys, values):
                p.setBrush(QColor(*(int(c) for c in dark + (accent - dark) * float(v))))
                p.drawEllipse(QPointF(x, y), size, size)
        inner = " and ".join(str(len(ys)) for _, ys in self.places[1:-1])
        self._text(p, 1280, 456, f"{len(self.places[0][1])} senses", 18, theme.MUTED)
        if inner:
            self._text(p, 1572, 456, f"{inner} neurons", 18, theme.MUTED, middle=True)
        self._text(p, 1864, 456, f"{len(part.outputs)} {part.does}{'s' if len(part.outputs) != 1 else ''}", 18, theme.MUTED, right=True)

    def _curve(self, p, theme) -> None:
        from PySide6.QtCore import QLineF, QPointF, Qt
        from PySide6.QtGui import QColor, QPen, QPolygonF

        part, left, right, top, bottom = self.part, RIGHT, RIGHT_END, 778, 888
        self._text(p, left, 752, "Reward while learning", 24, theme.TEXT, bold=True)
        story = part.story if len(part.story) > 1 else (Stretch(part.run, int(part.updates[-1]) if len(part.updates) else 0, part.updates, part.returns),)
        total, now, begin = max(sum(s.end for s in story), 1), part.before + part.version, 0
        if len(story) > 1:
            self._text(p, right, 752, f"{len(story)} lessons, each with its own rewards", 17, theme.MUTED, right=True)
        if any(len(s.updates) > 1 for s in story):
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QLineF(left, bottom, right, bottom))
            for number, s in enumerate(story):
                a, b = left + (right - left) * begin / total, left + (right - left) * (begin + s.end) / total
                if number:
                    p.setPen(QPen(QColor(theme.LINE), 1))
                    p.drawLine(QLineF(a, top - 8, a, bottom))
                if len(s.updates) > 1:
                    low, high = min(float(s.returns.min()), 0.0), float(s.returns.max())
                    at = lambda u, r: QPointF(a + (b - a) * u / max(s.end, 1), bottom - (bottom - top) * (r - low) / max(high - low, 1e-9))
                    here = s.run == part.run
                    for shown, colour, wide in ((s.updates >= 0, theme.LINE, 3), (s.updates <= (max(part.version, s.updates[0]) if here else now - begin), theme.ACCENT, 4)):
                        line = QPolygonF([at(u, r) for u, r in zip(s.updates[shown], s.returns[shown])])
                        p.setPen(QPen(QColor(colour), wide, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                        p.drawPolyline(line)
                    if here:
                        k = int(np.argmin(np.abs(s.updates - part.version)))
                        dot = at(s.updates[k], s.returns[k])
                begin += s.end
            if any(s.run == part.run and len(s.updates) > 1 for s in story):
                p.setPen(QPen(QColor(theme.BACKGROUND), 3))
                p.setBrush(QColor(theme.TEXT))
                p.drawEllipse(dot, 9, 9)
            self._text(p, left, 914, "start", 17, theme.MUTED)
            self._text(p, right, 914, f"{total:,} updates", 17, theme.MUTED, right=True)
        for x, (value, text) in zip((1292, 1600), part.figures):
            self._text(p, x, 1000, self._short(value, 34, 285), 34, theme.TEXT, bold=True)
            self._text(p, x, 1032, self._short(text, 18, 285), 18, theme.MUTED)


def write(parts: list[Part], out: Path, title: str, fps: int, tell: Callable[[str], None] = print, told: Callable[[int, float], None] = lambda part, share: None) -> Path:
    """Draws every picture and gives them to ffmpeg."""
    if not (program := shutil.which("ffmpeg")):
        raise Problem("ffmpeg is needed to write a video, and it was not found")
    join(parts)
    drawing, new = Drawing(title), out.with_name(f".{out.stem}.{os.getpid()}{out.suffix}")
    command = [program, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(new)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for k, part in enumerate(parts):
            drawing.begin(part)
            n, soft = len(part.pictures), max(round(fps * 0.4), 1)
            for i in range(n):
                fade = max(1 - i / soft, 1 - (n - 1 - i) / soft, 0.0)
                image = drawing.frame(i, fade)  # needs a name, or its memory is gone before it is written
                process.stdin.write(bytes(image.constBits()))
                told(k, (i + 1) / n)
            tell(f"Drawn: {part.run}, update {part.version}, {n / fps:.1f} s")
        process.stdin.close()
        if process.wait():
            raise Problem("ffmpeg could not write the video")
        if out.exists():
            raise Problem(f"In the meantime somebody else has made {out}. POLAR does not write over it")
        os.replace(new, out)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        new.unlink(missing_ok=True)
    return out


def check(parts: list[Wanted], seconds: float, fps: int, views: tuple[str, ...] | list[str], slow: float, turns: float, out: Path) -> None:
    """Finds what would go wrong before anything is filmed."""
    if unknown := [v for v in views if v not in VIEWS]:
        raise Problem(f'There is no view "{unknown[0]}"; there are: {", ".join(VIEWS)}')
    if len(views) not in (1, 3):
        raise Problem("Give one view, or three: a large one and two small ones")
    if seconds < 3:
        raise Problem("Film at least 3 seconds")
    if not 0.25 <= slow <= 8:
        raise Problem('"slow" must be from 0.25 to 8')
    if not 0 <= turns <= 10:
        raise Problem('"turns" must be from 0 to 10')
    if not 1 <= fps <= 100:
        raise Problem("Pictures per second must be from 1 to 100")
    if not parts:
        raise Problem("A video needs at least one part")
    if out.exists():
        raise Problem(f"{out} is already there. Give another name; POLAR does not write over it")
    for part in parts:
        _file(part.run, part.policy)
    if not shutil.which("ffmpeg"):
        raise Problem("ffmpeg is needed to write a video, and it was not found")
    if any(in_yars(part.run) for part in parts):
        try:
            find_yars()
        except YarsError as e:
            raise Problem(str(e)) from None


def shoot(part: Wanted, space: Path, seconds: float, fps: int, views: tuple[str, ...] | list[str], slow: float = 1.0, turns: float = TURNS, tell: Callable[[str], None] = print, told: Callable[[float], None] = lambda share: None) -> Part:
    """Films one part from all views. A task without YARS is drawn, and there is only one view of it."""
    if not in_yars(part.run):
        views = views[:1]
    walks: list[Part] = []
    for v, view in enumerate(views):  # the same walk again for each view: from the same start it is the same to the last digit
        size = ALONE if len(views) == 1 else SMALL if v else LARGE
        walks.append(film(part.run, part.policy if not walks else str(walks[0].file), seconds, fps, space / str(v), view=view, size=size, slow=slow, turns=turns, tell=tell if not v else lambda text: None, told=lambda share, v=v: told((v + share) / len(views))))
    if any(w.rows.names != walks[0].rows.names or not np.array_equal(w.rows.values, walks[0].rows.values) for w in walks):
        raise Problem("The walk was not the same from each view. Try again, or with one view")
    shortest = min(len(w.pictures) for w in walks)
    for w in walks:  # all end with the same step
        w.pictures, w.step_of = w.pictures[-shortest:], w.step_of[-shortest:]
    walks[0].small = tuple(walks[1:])
    walks[0].caption, walks[0].explained = part.caption, part.explained
    return walks[0]


def still(wanted: Wanted, out: Path, title: str, seconds: float, views: tuple[str, ...] | list[str], slow: float, turns: float, told: Callable[[int, str, float], None] = lambda part, what, share: None) -> Path:
    """One picture from the first seconds of a part. The robot only walks for a moment and YARS takes few pictures, which is much quicker than the whole part."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with picture_space(out.parent) as space:
        part = shoot(wanted, Path(space), brief := min(seconds, BRIEF), FEW, views, turns=turns * brief / seconds, tell=lambda text: None, told=lambda share: told(0, "filming", share))
        part.slow = slow
        drawing = Drawing(title)
        drawing.begin(part)
        replace(out, lambda new: drawing.frame(len(part.pictures) - 1).save(str(new)))
    return out


def picture_space(folder: Path) -> tempfile.TemporaryDirectory:
    """For the pictures of YARS, on the drive of the videos, since they are many. Its name says whose it is."""
    return tempfile.TemporaryDirectory(prefix=f".pictures-{os.getpid()}-", dir=folder)


@contextmanager
def kept(wanted: list[Wanted]) -> Iterator[None]:
    """Nobody moves or deletes the runs until the video is finished, also not between two views or while it is drawn."""
    locks = [Lock(folder, IN_USE) for folder in {one.run for one in wanted}]
    try:
        for lock in locks:
            if not lock.take(0.5, shared=True):
                raise Problem(f'"{lock.path.parent.name}" is being moved or deleted at the moment')
        yield
    finally:
        for lock in locks:
            lock.free()


def produce(wanted: list[Wanted], target: Path, title: str, seconds: float, fps: int, views: tuple[str, ...] | list[str], slow: float, turns: float, tell: Callable[[str], None] = print, told: Callable[[int, str, float], None] = lambda part, what, share: None) -> Path:
    """Films all parts and puts them together. `told` hears for each part "filming" or "drawing" and how much of it is done."""
    parts = []
    target.parent.mkdir(parents=True, exist_ok=True)
    with kept(wanted), picture_space(target.parent) as space:
        for k, one in enumerate(wanted):
            parts.append(shoot(one, Path(space) / str(k), seconds, fps, views, slow, turns, tell, lambda share, k=k: told(k, "filming", share)))
            told(k, "filmed", 1.0)
            tell(f"Filmed: {parts[-1].run}, update {parts[-1].version}, {len(parts[-1].pictures)} pictures" + (f", ended: {parts[-1].ended}" if parts[-1].ended else ""))
        return write(parts, target, title, fps, tell, lambda k, share: told(k, "drawing", share))


def find(commands: Commands, run: str, which: str) -> tuple[Path, str]:
    """The run and the policy. `run` can also be the common name of runs that go on from each other; then the updates are counted from the first one."""
    from polar.groups import policy

    lessons = commands.story(run)
    return policy(lessons, which) if lessons else (commands.path(run), which)


def read_part(commands: Commands, run: str, words: str) -> Wanted:
    """"svenja-3:0=Her first steps=A sentence in the picture". Without a run it is a policy of `run`."""
    which, _, words = words.partition("=")
    caption, _, explained = words.partition("=")
    other, _, number = which.rpartition(":")
    return Wanted(*find(commands, other or run, number), caption, explained)


def make(run: str, policies: list[str], out: str = "", seconds: float = 12.0, fps: int = 25, title: str = "", views: tuple[str, ...] | list[str] = ("front", "side", "top"), slow: float = 1.0, turns: float = TURNS, tell: Callable[[str], None] = print) -> Path:
    """The whole video. A policy can also come from another run and have words of its own: "svenja-3:0=Her first steps=A sentence in the picture"."""
    commands = Commands()
    name = run if (lessons := commands.story(run)) else commands.path(run).name
    if not policies:
        if not lessons:
            raise Problem("Say which policies: numbers of updates, \"best\" or \"newest\"")
        wanted = [Wanted(commands.path(p["run"]), p["policy"], p.get("caption", ""), p["explained"]) for p in commands.suggest_parts(run)["parts"]]
    else:
        wanted = [read_part(commands, run, words) for words in policies]
    target = Path(out).expanduser().resolve() if out else videos_folder(commands.folder) / f"{name} {'-'.join(p.partition('=')[0].replace(':', ' ') for p in policies) or 'all'}.mp4"
    check(wanted, seconds, fps, views, slow, turns, target)
    return produce(wanted, target, title or usual_title(name, read_json(wanted[0].run / "config.json")["task"]["file"]), seconds, fps, views, slow, turns, tell)
