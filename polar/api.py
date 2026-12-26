"""What the parts of POLAR tell each other. Everything here is plain data, so it can go between processes and into files."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class Setting:
    """One value a person can set. The window makes its forms from these."""

    name: str
    kind: str  # "number", "whole", "switch", "choice", "text"
    standard: Any
    text: str = ""  # what it does, in one or two plain sentences
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    unit: str = ""
    live: bool = True  # may be changed during a run
    group: str = ""  # heading in the form
    before: Any = None  # what runs did that are older than this setting. None: the same as the standard


@dataclass(frozen=True)
class Term:
    """A part of the reward or of the loss, with its standard weight."""

    name: str
    weight: float
    text: str = ""
    on: bool = True


@dataclass(frozen=True)
class Metric:
    """A curve that a method draws. Names are unique within the method."""

    name: str
    group: str  # "Loss", "Policy", "Critic", "Data", "Gradients"
    text: str = ""  # what it means and what is usual
    low: float | None = None  # usual range, drawn as a band
    high: float | None = None
    unit: str = ""


@dataclass(frozen=True)
class Measure:
    """Something about a whole episode that is shown but not rewarded."""

    name: str
    low: float
    high: float
    text: str = ""
    unit: str = ""
    goal: tuple[float | None, float | None] = (None, None)


@dataclass(frozen=True)
class Channel:
    """One observation or one action. The agent sees and gives -1..1; low and high are what that means in the units of the robot."""

    name: str
    low: float = -1.0
    high: float = 1.0
    unit: str = ""


@dataclass(frozen=True)
class TaskInfo:
    name: str
    observations: tuple[Channel, ...]
    actions: tuple[Channel, ...]  # for a discrete task one for each possible action, with its label as the name
    discrete: bool  # the action is the number of one of the actions
    states: tuple[str, ...]  # labels of the states if the task can be learned with a table, else empty
    rewards: tuple[Term, ...]
    measures: tuple[Measure, ...]
    ends: tuple[str, ...]  # reasons for the end of an episode, without "time is up"
    discount: float
    steps_per_second: float
    max_steps: int
    settings: tuple[Setting, ...] = ()  # of the task itself
    has_teacher: bool = False
    uses_yars: bool = False
    physics_per_second: int = 0  # physics steps, from the robot file. 0: there is no robot of YARS
    solver_iterations: int = 0  # while a new run learns: how often the solver goes over all joints and contacts within one physics step. 0: as the robot file says
    robot_solver_iterations: int = 0  # what the robot file says
    text: str = ""
    mirrored: tuple[str, ...] | None = None  # observations and actions that change their sign when left and right are swapped. None: not known

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Step:
    observation: np.ndarray  # float32, -1..1 as far as the ranges are right
    rewards: np.ndarray  # float32, one for each term, not weighted
    ended: str = ""  # a reason from TaskInfo.ends, or empty
    timeout: bool = False  # time is up: the episode stops, but nothing went wrong


class Env(Protocol):
    """A robot with a task. One at a time, not for several threads."""

    info: TaskInfo

    def reset(self, seed: int) -> np.ndarray: ...

    def step(self, action: np.ndarray | int) -> Step: ...

    def teacher(self) -> np.ndarray | None:
        """What the starting gait would do now, -1..1, or None if the task has no teacher."""

    def state(self) -> int:
        """The number of the present state for a table, or -1."""

    def measures(self) -> dict[str, float]:
        """Of the episode up to now."""

    def signals(self) -> dict[str, float]:
        """Everything the robot reports now, by name, in its own units. For the timelines and Live."""

    def close(self) -> None: ...


@dataclass
class Fragment:
    """What one actor experienced in one piece of work. It may hold ends of episodes in the middle."""

    observations: np.ndarray  # (T, O)
    actions: np.ndarray  # (T, A) float32, or (T,) int64 for a discrete task
    log_probs: np.ndarray  # (T,) of the policy that acted
    rewards: np.ndarray  # (T, R), not weighted
    ended: np.ndarray  # (T,) bool: the robot failed or finished here, nothing comes after
    timeout: np.ndarray  # (T,) bool: time was up here
    next_observations: np.ndarray  # (T, O), before a reset
    states: np.ndarray  # (T,) int64, -1 without a table
    next_states: np.ndarray  # (T,)
    teacher: np.ndarray | None  # (T, A), if the task has a teacher
    version: int  # of the policy
    actor: int
    seconds: float  # how long it took
    episodes: list[dict] = field(default_factory=list)  # those that ended here, as in episodes.jsonl

    def __len__(self) -> int:
        return len(self.rewards)
