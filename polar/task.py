"""What a robot shall learn: what it sees and does, its reward, and when an episode ends. One Python file for each task."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import numpy as np

from polar.api import Channel, Env, Measure, Setting, Step, TaskInfo, Term
from polar.yars import MOST_SOLVER_ITERATIONS, Rates, Value, Yars, YarsError, read_rates, read_robot

HERE = Path(__file__).parent / "tasks"


# ---- Words for task files --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Clock:
    """An observation of two numbers, the sine and the cosine of a steady rhythm. seconds: one round, or the name of a setting."""

    seconds: float | str


@dataclass(frozen=True)
class Command:
    """An observation: what the motors with such a name (* for anything) were last told. Useful if commands are smoothed."""

    motor: str = "*"


@dataclass(frozen=True)
class Rate:
    """An observation: how fast the sensors with such a name change. For joints in degrees per second, `most` is what usually occurs."""

    sensor: str
    most: float


@dataclass(frozen=True)
class State:
    """One value cut into ranges, for a table. The outer ranges also take all that lies beyond them."""

    name: str
    borders: tuple[float, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Action:
    """One of the things an agent can choose from. value: what the task or the motors get."""

    name: str
    value: Any


@dataclass(frozen=True)
class Foot:
    """For videos: a sensor that says whether this foot stands. Feet of the same group get the same colour, and the group is explained above them."""

    name: str
    sensor: str
    group: str = ""


@dataclass(frozen=True)
class Highlight:
    """For videos: a measure in large figures. form: how `times` its value is written. Left out in a walk shorter than `seconds`, or if the measure in `needs` is not above that number."""

    measure: str
    text: str
    form: str = "{:.2g}"
    times: float = 1
    seconds: float = 0
    needs: tuple[str, float] | None = None


@dataclass(frozen=True)
class Video:
    """What a video of this task shows. What is not given is worked out from the robot, so a video also works without any of it."""

    learns: str = ""  # for the title, such as "to walk"
    feet: tuple[Foot, ...] = ()  # empty: everything that reports a contact, or else what the policy does
    highlights: tuple[Highlight, ...] = ()  # at most two. Empty: the first measures, those with a goal before the others
    views: dict[str, tuple] = field(default_factory=dict)  # other places for the cameras "side", "top" and "low", like `camera` of the task. What is missing is worked out from `camera` and `ahead`


def state(name: str, *borders: float, labels: tuple[str, ...] = ()) -> State:
    """state("pole angle", -12, -4, 0, 4, 12) has four ranges. The task needs a method pole_angle, or a sensor of this name."""
    if len(borders) < 2 or list(borders) != sorted(set(borders)):
        raise ValueError(f'The borders of the state "{name}" must rise, and there must be at least two.')
    labels = labels or tuple(f"{name} {a:g} to {b:g}" for a, b in zip(borders, borders[1:]))
    if len(labels) != len(borders) - 1:
        raise ValueError(f'The state "{name}" has {len(borders) - 1} ranges but {len(labels)} labels.')
    return State(name, tuple(map(float, borders)), tuple(labels))


def action(name: str, value: Any) -> Action:
    return Action(name, value)


def _mark(kind: str, name: str = "", text: str = "", **what) -> Callable:
    def mark(f: Callable) -> Callable:
        f.polar = {"kind": kind, "name": name or f.__name__.replace("_", " "), "text": text or inspect.cleandoc(f.__doc__ or "").replace("\n", " "), **what}
        return f

    return mark


def reward(weight: float, text: str = "", name: str = "", on: bool = True) -> Callable:
    """A part of the reward. The function returns the value of this step without the weight."""
    return _mark("reward", weight=weight, text=text, name=name, on=on)


def end(f: Callable | None = None, *, name: str = "") -> Callable:
    """The episode ends in failure as soon as the function returns something true."""
    return _mark("end", name=name)(f) if f else _mark("end", name=name)


def measure(low: float, high: float, unit: str = "", goal: tuple[float | None, float | None] = (None, None), text: str = "", name: str = "") -> Callable:
    """Something about the whole episode that is shown but not rewarded. low and high: what usually occurs."""
    return _mark("measure", low=low, high=high, unit=unit, goal=goal, text=text, name=name)


def observation(low: float, high: float, unit: str = "", name: str = "") -> Callable:
    """An observation that the task calculates. low..high becomes -1..1 for the agent."""
    return _mark("observation", low=low, high=high, unit=unit, name=name)


class Task:
    """The base of all tasks.

    With a robot: name its file; the task finds what the robot reports in self.sensors (see find) and the last commands
    in self.commands. Without one: write move(action) and calculate everything yourself.

    Every setting becomes an attribute: Setting("top_speed", ...) is self.top_speed.
    """

    name: str = ""
    text: str = ""
    robot: str = ""  # file, relative to that of the task
    seconds: float = 10
    steps_per_second: float = 50  # with a robot, its file says it
    discount: float = 0.99
    settings: tuple[Setting, ...] = ()
    observe: tuple | list = ()  # names of sensors, with * for anything, Command, Rate and Clock
    actions: tuple | list = ()  # Channel for commands of any size, or action(...) for choices; with a robot, all motors
    states: tuple | list = ()  # state(...), if a table can learn it
    solver_iterations: int = 0  # with a robot, while it learns: how often the solver goes over all joints and contacts within one physics step. Fewer are quicker but less exact; 0: as the robot file says
    camera: tuple | None = None  # with a robot: where the camera of the window stands and what it looks at, both (x, y, z) in m from the robot. None: as the robot file says
    ahead: tuple[float, float] = (0.0, 1.0)  # with a robot: x and y of the direction in which it shall go. For tests on a slope
    video: Video = Video()  # what a video shows next to the robot. Everything in it can be left out
    mirrored: tuple[str, ...] | None = None  # observations and commands that change their sign when left and right are swapped, if the robot is its own mirror image

    rng: np.random.Generator
    steps: int  # of this episode
    phase: float  # 0..1, where the clock starts in this episode
    sensors: np.ndarray
    commands: np.ndarray

    # -- What a task may bring

    def prepare(self) -> None:
        """Once, when the names of the sensors are known."""

    def begin(self) -> None:
        """At the start of each episode. Use self.rng to make the starts different."""

    def move(self, what: Any) -> None:
        """Without a robot: one step of the world. Gets the numbers of a command, or the value of the chosen action."""
        raise NotImplementedError("A task without a robot needs the method move(self, what).")

    def command(self, action: np.ndarray) -> np.ndarray:
        """With a robot: what the motors get for this action. For example to make movements smoother."""
        return action

    def explain_commands(self) -> list[str]:
        """In words, for a policy that is used outside of POLAR: what happens to an action (-1..1) before it is a command to the motors. One entry for each step."""
        if type(self).command is Task.command:
            return []
        return [inspect.cleandoc(type(self).command.__doc__ or "The task changes the action in its function command, see task.py").replace("\n", " ")]

    def after_step(self) -> None:
        """After each step, before reward, ends and measures are asked."""

    def teacher(self) -> np.ndarray | None:
        """What a simple controller would do now, -1..1 for each action. To start from something better than chance."""
        return None

    def more_signals(self) -> dict[str, float]:
        """Values of the task itself that are worth a line in the timelines."""
        return {}

    # -- What a task can use

    @property
    def time(self) -> float:
        """Seconds since the start of the episode."""
        return self.steps / self.steps_per_second

    def turn(self, seconds: float) -> float:
        """Where a rhythm of this length is now, from 0 to 1."""
        return (self.phase + self.time / seconds) % 1

    def find(self, pattern: str) -> np.ndarray:
        """The places in self.sensors of all sensors with such a name."""
        return np.array(_matching(pattern, self._sensor_values, self.robot), int)

    def drive(self, commands: np.ndarray) -> None:
        """Moves the robot by one step that does not count. For begin."""
        self.commands = np.asarray(commands, float)
        self.sensors = self._yars.step(self._to_yars(self.commands))

    def show_target(self, vx: float, vy: float, direction: float) -> None:
        """Shows on the ground where the robot shall go: the wanted velocity in m/s as an arrow, and where its front shall point, in degrees. Only for the eye; the policy needs its own observations."""
        if self._yars:
            self._yars.show_target(vx, vy, direction)

    def show_path(self, points: np.ndarray) -> None:
        """Shows a line on the ground through these points, (n, 2) in m. For begin, because it is gone after each episode."""
        if self._yars:
            self._yars.show_path(points)

    # -- Inside

    def __init__(self, settings: dict | None = None):
        given = dict(settings or {})
        for s in self.settings:
            setattr(self, s.name, _checked(s, given.pop(s.name, s.standard)))
        if given:
            raise ValueError(f'The task "{self.name}" has no setting {", ".join(map(repr, given))}. It has: {", ".join(s.name for s in self.settings) or "none"}.')
        self.steps, self.phase, self.rng = 0, 0.0, np.random.default_rng(0)
        self.sensors = self.commands = np.zeros(0)
        self._yars: Yars | None = None
        self._sensor_values: list[Value] = []
        self._motor_values: list[Value] = []
        self._rates = Rates(self.steps_per_second, 0, 0)
        self.set_up()
        if self.robot:
            self._sensor_values, self._motor_values, self.steps_per_second = read_robot(self.robot_file(), self.build)
            self._rates = read_rates(self.robot_file(), self.build)
        self._marked = {kind: [] for kind in ("reward", "end", "measure", "observation")}
        for n in dict.fromkeys(n for c in reversed(type(self).__mro__) for n in vars(c)):
            f = getattr(type(self), n)
            if isinstance(mark := getattr(f, "polar", None), dict) and "kind" in mark:
                self._marked[mark["kind"]].append((mark, getattr(self, n)))

    def set_up(self) -> None:
        """For a task whose actions, states or observations depend on its settings."""

    def build(self, robot: dict) -> None:
        """Changes the robot before it is built, for example its body by a setting. `robot` is what its file says; the file stays as it is."""

    @classmethod
    def file(cls) -> Path:
        return Path(sys.modules[cls.__module__].__file__).resolve()

    def robot_file(self) -> Path:
        for c in type(self).__mro__:  # a task that is built on another one takes the robot from beside that one
            if vars(c).get("robot"):
                return Path(sys.modules[c.__module__].__file__).resolve().parent / c.robot
        raise YarsError("This task has no robot.")

    def _to_yars(self, commands: np.ndarray) -> np.ndarray:
        return self._motor_low + (np.clip(commands, -1, 1) + 1) * self._motor_half

    @property
    def _discrete(self) -> bool:
        return bool(self.actions) and isinstance(self.actions[0], Action)


def _checked(s: Setting, value: Any) -> Any:
    try:
        if s.kind in ("number", "whole"):
            value = float(value) if s.kind == "number" else int(value)
            if (s.low is not None and value < s.low) or (s.high is not None and value > s.high):
                raise ValueError
        elif s.kind == "choice" and value not in s.choices:
            raise ValueError
    except (TypeError, ValueError):
        allowed = f"one of {', '.join(s.choices)}" if s.choices else f"a {'whole ' if s.kind == 'whole' else ''}number" + (f" from {s.low:g}" if s.low is not None else "") + (f" to {s.high:g}" if s.high is not None else "")
        raise ValueError(f'The setting "{s.name}" cannot be {value!r}. It must be {allowed}.') from None
    return value


def _matching(pattern: str, values: list[Value], robot: str, kind: str = "sensor") -> list[int]:
    found = [i for i, v in enumerate(values) if fnmatchcase(v.name, pattern)]
    if not found:
        raise ValueError(f'"{pattern}" fits no {kind} of {robot or "this task, because it has no robot"}. There are: {", ".join(v.name for v in values) or "none"}.')
    return found


# ---- From a task to a robot that lives in it -------------------------------------------------------------------------


def _channels(task: Task) -> tuple[list[Channel], list[tuple[str, Any]]]:
    """All observations, and where each comes from."""
    channels, places = [], []
    for o in task.observe:
        if isinstance(o, Clock):
            channels += [Channel("clock sine"), Channel("clock cosine")]
            places.append(("clock", o.seconds))
        elif isinstance(o, Command):
            for i in _matching(o.motor, task._motor_values, task.robot, "motor"):
                v = task._motor_values[i]
                channels.append(Channel(f"command {v.name}", v.real_low, v.real_high, _unit(v)))
                places.append(("command", i))
        elif isinstance(o, Rate):
            for i in _matching(o.sensor, task._sensor_values, task.robot):
                v = task._sensor_values[i]
                most = o.most if v.real_high >= v.real_low else -o.most
                channels.append(Channel(f"speed {v.name.removeprefix('sensor ')}", -most, most, f"{_unit(v)}/s".removeprefix("/")))
                places.append(("rate", (i, abs(v.real_high - v.real_low) / (v.high - v.low) * task.steps_per_second / o.most)))
        else:
            for i in _matching(o, task._sensor_values, task.robot):
                v = task._sensor_values[i]
                if not np.isfinite(v.low):
                    raise ValueError(f'"{v.name}" has no range, so it cannot be an observation as it is. Write a method with @observation(low, high) for it.')
                channels.append(Channel(v.name.removeprefix("sensor "), v.real_low, v.real_high, _unit(v)))
                places.append(("sensor", i))
    for mark, f in task._marked["observation"]:
        channels.append(Channel(mark["name"], mark["low"], mark["high"], mark["unit"]))
        places.append(("own", f))
    names = [c.name for c in channels]
    if twice := {n for n in names if names.count(n) > 1}:
        raise ValueError(f"These observations are there twice: {', '.join(sorted(twice))}.")
    return channels, places


def _unit(v: Value) -> str:
    return "" if (v.low, v.high) == (v.real_low, v.real_high) else v.unit


def _solver_iterations(task: Task) -> int:
    """What the task says last. Older task files call it "iterations"."""
    names = ("solver_iterations", "iterations")
    name = next(n for place in (vars(task), *map(vars, type(task).__mro__)) for n in names if n in place)
    value = getattr(task, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value % 1 or not 0 <= value <= MOST_SOLVER_ITERATIONS:
        raise ValueError(f'"{name}" of the task "{task.name}" cannot be {value!r}. It must be a whole number from 1 to {MOST_SOLVER_ITERATIONS}, or 0 for what the robot file says.')
    return int(value)


def _info(task: Task) -> TaskInfo:
    if task._discrete or task.actions:
        actions = tuple(Channel(a.name) if isinstance(a, Action) else a for a in task.actions)
    else:
        actions = tuple(Channel(v.name, v.real_low, v.real_high, _unit(v)) for v in task._motor_values)
    if not actions:
        raise ValueError(f'The task "{task.name}" has no actions.')
    states = [""] if task.states else []
    for s in task.states:
        states = [f"{a}, {b}" if a else b for a in states for b in s.labels]
    return TaskInfo(
        name=task.name or type(task).__name__,
        observations=tuple(_channels(task)[0]),
        actions=actions,
        discrete=task._discrete,
        states=tuple(states),
        rewards=tuple(Term(m["name"], m["weight"], m["text"], m["on"]) for m, _ in task._marked["reward"]),
        measures=tuple(Measure(m["name"], m["low"], m["high"], m["text"], m["unit"], tuple(m["goal"])) for m, _ in task._marked["measure"]),
        ends=tuple(m["name"] for m, _ in task._marked["end"]),
        discount=task.discount,
        steps_per_second=task.steps_per_second,
        max_steps=round(task.seconds * task.steps_per_second),
        settings=tuple(task.settings),
        has_teacher=type(task).teacher is not Task.teacher,
        uses_yars=bool(task.robot),
        physics_per_second=task._rates.physics,
        solver_iterations=_solver_iterations(task) if task.robot else 0,
        robot_solver_iterations=task._rates.solver_iterations,
        mirrored=task.mirrored,
        text=task.text or inspect.cleandoc(type(task).__doc__ or ""),
    )


class TaskEnv:
    """A robot in its task: what api.Env asks for."""

    def __init__(self, task: Task, window: bool = False, **yars):
        self.task, self.info = task, _info(task)
        self._ends = [(m["name"], f) for m, f in task._marked["end"]]
        self._rewards = [f for _, f in task._marked["reward"]]
        self._measures = [(m["name"], f) for m, f in task._marked["measure"]]
        self._own = [(k, f, 2 / (m["high"] - m["low"]), m["low"]) for k, (m, f) in enumerate(task._marked["observation"], len(self.info.observations) - len(task._marked["observation"]))]
        places = _channels(task)[1]
        slots, at = [], 0  # places in the observation
        for kind, _ in places:
            slots.append(at)
            at += 2 if kind == "clock" else 1
        self._clocks = [(s, getattr(task, p) if isinstance(p, str) else p) for s, (k, p) in zip(slots, places) if k == "clock"]
        self._to = np.array([s for s, (k, _) in zip(slots, places) if k == "sensor"], int)
        self._from = np.array([p for k, p in places if k == "sensor"], int)
        self._command_to = np.array([s for s, (k, _) in zip(slots, places) if k == "command"], int)
        self._command_from = np.array([p for k, p in places if k == "command"], int)
        self._rate_to = np.array([s for s, (k, _) in zip(slots, places) if k == "rate"], int)
        self._rate_from = np.array([p[0] for k, p in places if k == "rate"], int)
        self._rate_scale = np.array([p[1] for k, p in places if k == "rate"])
        v = task._sensor_values
        self._low = np.array([v[i].low for i in self._from])
        self._scale = np.array([2 / (v[i].high - v[i].low) for i in self._from])
        ranged = [i for i, x in enumerate(v) if np.isfinite(x.low)]
        self._signal_scale = np.ones(len(v))
        self._signal_shift = np.zeros(len(v))
        for i in ranged:
            self._signal_scale[i] = (v[i].real_high - v[i].real_low) / (v[i].high - v[i].low)
            self._signal_shift[i] = v[i].real_low - v[i].low * self._signal_scale[i]
        self._names = [x.name.removeprefix("sensor ") for x in v]
        self._borders = [np.array(s.borders[1:-1]) for s in task.states]
        self._state_values = [self._reader(s.name) for s in task.states]
        if task.robot:
            m = task._motor_values
            task._motor_low = np.array([x.low for x in m])
            task._motor_half = np.array([(x.high - x.low) / 2 for x in m])
            task.sensors, task.commands = np.zeros(len(v)), np.zeros(len(m))
            yars["camera"] = yars.get("camera") or task.camera
            task._yars = Yars(task.robot_file(), window=window, build=task.build, **yars)
        try:
            task.prepare()
        except BaseException:
            self.close()
            raise

    def _reader(self, name: str) -> Callable[[], float]:
        own = getattr(self.task, name.replace(" ", "_"), None)
        if callable(own):
            return own
        i = self.task.find(name)[0]
        return lambda: self.task.sensors[i] * self._signal_scale[i] + self._signal_shift[i]

    def reset(self, seed: int) -> np.ndarray:
        t = self.task
        t.rng, t.steps, t.phase = np.random.default_rng(seed), 0, 0.0
        if t._yars:
            t.sensors, t.commands = t._yars.reset(), np.zeros(len(t._motor_values))
        t.begin()
        self._last = t.sensors
        return self._observe()

    def step(self, action: np.ndarray | int) -> Step:
        t = self.task
        what = t.actions[int(action)].value if self.info.discrete else np.clip(np.asarray(action, float), -1, 1)
        if t._yars:
            self._last = t.sensors
            t.commands = np.asarray(t.command(np.asarray(what, float)), float)
            t.sensors = t._yars.step(t._to_yars(t.commands))
        else:
            t.move(what)
        t.steps += 1
        t.after_step()
        rewards = np.array([f() for f in self._rewards], np.float32)
        ended = next((name for name, f in self._ends if f()), "")
        return Step(self._observe(), rewards, ended, not ended and t.steps >= self.info.max_steps)

    def teacher(self) -> np.ndarray | None:
        a = self.task.teacher()
        return None if a is None else np.asarray(a, np.float32)

    def state(self) -> int:
        n = 0
        if not self._borders:
            return -1
        for borders, value in zip(self._borders, self._state_values):
            n = n * (len(borders) + 1) + int(np.searchsorted(borders, value(), "right"))
        return n

    def measures(self) -> dict[str, float]:
        return {name: float(f()) for name, f in self._measures}

    def signals(self) -> dict[str, float]:
        """Joints in degrees, everything else as the robot reports it."""
        t = self.task
        out = dict(zip(self._names, (t.sensors * self._signal_scale + self._signal_shift).tolist()))
        own = self._observe()
        for k, _, scale, low in self._own:
            out[self.info.observations[k].name] = float((own[k] + 1) / scale + low)
        return out | {k: float(x) for k, x in t.more_signals().items()}

    @property
    def takes_solver_iterations(self) -> bool:
        """Whether a new number reaches the robot while it works. If not, the simulator has to be started again."""
        return not self.task._yars or self.task._yars.takes_solver_iterations

    def set_solver_iterations(self, iterations: int) -> None:
        if self.task._yars:
            self.task._yars.set_solver_iterations(iterations)

    def close(self) -> None:
        if self.task._yars:
            self.task._yars.close()

    def _observe(self) -> np.ndarray:
        t, o = self.task, np.empty(len(self.info.observations), np.float32)
        if len(self._to):
            o[self._to] = (t.sensors[self._from] - self._low) * self._scale - 1
        if len(self._command_to):
            o[self._command_to] = t.commands[self._command_from]
        if len(self._rate_to):
            o[self._rate_to] = (t.sensors[self._rate_from] - self._last[self._rate_from]) * self._rate_scale
        for k, seconds in self._clocks:
            a = 2 * np.pi * t.turn(seconds)
            o[k], o[k + 1] = np.sin(a), np.cos(a)
        for k, f, scale, low in self._own:
            o[k] = (f() - low) * scale - 1
        return np.clip(o, -5, 5, out=o)  # a robot that is thrown about must not blow up a network


# ---- Finding tasks ---------------------------------------------------------------------------------------------------


def _built_in() -> dict[str, tuple[str, Path]]:
    """Name, module and file. tasks/pole.py is "pole", tasks/svenja/task.py is "svenja". An installed package brings tasks of its own with the entry points "polar.tasks"."""
    found = {}
    for e in entry_points(group="polar.tasks"):
        try:
            spec = importlib.util.find_spec(e.value)
        except (ImportError, ValueError):
            spec = None  # a package that is broken must not hide the other tasks
        if spec and spec.origin:
            found[e.name] = e.value, Path(spec.origin)
    ours = {p.stem: p for p in HERE.glob("*.py") if not p.stem.startswith("_")} | {p.parent.name: p for p in HERE.glob("*/task.py")}
    found |= {n: (".".join(("polar.tasks", *p.relative_to(HERE).with_suffix("").parts)), p) for n, p in ours.items()}
    return dict(sorted(found.items()))


def settings_of(task: type[Task], config: dict) -> dict:
    """The settings of the task for a run with this config. What is missing there came later than the run: it stays as it was then, even if new runs do it in another way."""
    given = config["task"].get("settings") or {}
    return {s.name: s.standard if s.before is None else s.before for s in task.settings if s.name not in given} | given


def load_task(path_or_name: str | Path) -> type[Task]:
    """The task of a file, or a built-in one by its name. A file is read anew each time."""
    name, built_in = str(path_or_name), _built_in()
    if name in built_in:
        module_name, where = built_in[name]
        module = importlib.import_module(module_name)
    else:
        where = Path(name).expanduser().resolve()
        if not where.is_file():
            raise FileNotFoundError(f'There is no task "{name}": neither a file nor one of {", ".join(built_in)}.')
        module_name = f"polar_task_{hashlib.sha1(str(where).encode()).hexdigest()[:12]}"
        spec = importlib.util.spec_from_file_location(module_name, where)
        module = sys.modules[module_name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    found = [c for c in vars(module).values() if inspect.isclass(c) and issubclass(c, Task) and c.__module__ == module.__name__]
    if not found:
        raise ValueError(f"The file {where} has no class that is built on Task.")
    return found[-1]


def tasks() -> list[tuple[str, str, str]]:
    """Name, path and description of the built-in tasks."""
    return [(n, str(p), describe(load_task(n)).text) for n, (_, p) in _built_in().items()]


def describe(task_class: type[Task], settings: dict | None = None) -> TaskInfo:
    """All about a task, without starting a simulator."""
    return _info(task_class(settings))


def make_env(task_class: type[Task], settings: dict | None = None, window: bool = False, **yars) -> Env:
    """The robot in its task. window: YARS shows itself. yars: more for its simulator, such as the size of the window."""
    return TaskEnv(task_class(settings), window, **yars)
