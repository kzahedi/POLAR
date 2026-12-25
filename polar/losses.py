"""Parts of the loss that work with every method that has a neural network, and a person's own parts from a file.

An own part is a Python file with one function. It gets a `Batch` and returns one number (a tensor); learning makes
that number, times its weight, smaller. TEMPLATE below is a complete example.
"""

from __future__ import annotations

import re
import traceback
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from polar.api import TaskInfo, Term

TEMPLATE = '''"""Quiet knees: commands with "knee" in their name should stay close to the middle."""
import torch

weight = 0.1  # to begin with; it can be changed in the window


def loss(batch):
    """Learning makes the returned number smaller.

    N is the number of steps in the batch (picked at random from the last experience), O of observations, A of actions.
    Everything is a torch tensor unless it says otherwise. "Gradient" marks what the networks produce now: only what
    is calculated from these can change them.

    batch.means             (N, A) commands of the policy, without exploration. For discrete actions: their probabilities. Gradient
    batch.next_means        (N, A) the same one step later. Gradient
    batch.spreads           (N, A) spread of the exploration, None for discrete actions. Gradient for PPO and SAC
    batch.log_probs         (N,) logarithm of the probability of the actions, None for TD3. Gradient
    batch.values            (N,) what the critic expects. PPO: in its own scale, like batch.returns, gradient of the critic.
                            SAC and TD3: Q of the present commands, gradient of the policy only
    batch.observations      (N, O) as the robot reports them, -1..1
    batch.next_observations (N, O) one step later
    batch.actions           (N, A) what was done, with exploration. For discrete actions (N,), their numbers
    batch.rewards           dict: name of the reward term -> (N,), without its weight
    batch.ended             (N,) True where the robot failed or finished
    batch.teacher           (N, A) what the starting gait would have done, or None
    batch.returns           (N,) only PPO: the return that was really reached, in the scale of batch.values
    batch.advantages        (N,) only PPO: how much better than expected, mean 0 and spread 1
    batch.weights           list of the weight matrices of the policy. Gradient
    batch.policy(x)         commands for any other observations x (M, O). Gradient
    batch.observation_names, batch.action_names   lists of names, in the order of the columns
    batch.settings          dict with the settings of the method
    batch.steps             number of steps the run has made
    """
    knees = [i for i, name in enumerate(batch.action_names) if "knee" in name.lower()]
    if not knees:
        return torch.zeros(())
    return (batch.means[:, knees] ** 2).mean()
'''


class NotPossible(Exception):
    """This part of the loss does not fit the task. The text says why."""


@dataclass
class Batch:
    """What a part of the loss may use; explained in TEMPLATE. The names here are a promise to people's own files."""

    observations: torch.Tensor
    actions: torch.Tensor
    means: torch.Tensor
    next_observations: torch.Tensor | None = None
    spreads: torch.Tensor | None = None
    log_probs: torch.Tensor | None = None
    old_log_probs: torch.Tensor | None = None  # when the action was chosen
    entropies: torch.Tensor | None = None
    values: torch.Tensor | None = None
    returns: torch.Tensor | None = None
    advantages: torch.Tensor | None = None
    rewards: dict[str, torch.Tensor] = field(default_factory=dict)
    ended: torch.Tensor | None = None
    teacher: torch.Tensor | None = None
    weights: list[torch.Tensor] = field(default_factory=list)
    policy: Callable[[torch.Tensor], torch.Tensor] | None = None
    observation_names: list[str] = field(default_factory=list)
    action_names: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    steps: int = 0
    mirror: Mirror | str = "This task has no left and right."

    @cached_property
    def next_means(self) -> torch.Tensor:
        return self.policy(self.next_observations)


# --- parts for every method ---


def teacher(batch: Batch) -> torch.Tensor:
    if batch.teacher is None:
        raise NotPossible("This task has no teacher.")
    if batch.actions.dim() == 1:  # discrete: probability of what the teacher does
        return -(torch.log(batch.means + 1e-8) * batch.teacher).sum(-1).mean()
    return ((batch.means - batch.teacher) ** 2).mean()


def jerky(batch: Batch) -> torch.Tensor:
    return ((batch.next_means - batch.means) ** 2).mean()


def left_and_right(batch: Batch) -> torch.Tensor:
    if isinstance(batch.mirror, str):
        raise NotPossible(batch.mirror)
    return ((batch.policy(batch.mirror.observations(batch.observations)) - batch.mirror.actions(batch.means)) ** 2).mean()


def size_of_weights(batch: Batch) -> torch.Tensor:
    return sum(w.abs().sum() for w in batch.weights)


def beyond_the_range(batch: Batch) -> torch.Tensor:
    return (torch.relu(batch.means.abs() - 1) ** 2).mean()


COMMON: dict[str, tuple[Term, Callable[[Batch], torch.Tensor]]] = {
    "teacher": (Term("teacher", 1.0, "Mean squared distance between the commands and those of the starting gait. Keeps the robot close to it. Lower the weight step by step to let the policy find its own way.", False), teacher),
    "jerky commands": (Term("jerky commands", 0.5, "Mean squared change of the commands from one step to the next, without the exploration. Makes movements smoother. Too much of it and the robot hardly moves.", False), jerky),
    "left and right": (Term("left and right", 0.5, "How differently the policy treats left and right: it is asked about the mirrored situation, half a step cycle later, and should answer with the mirrored commands.", False), left_and_right),
    "size of weights": (Term("size of weights", 1e-4, "Sum of all weights of the policy, without their signs (L1). Pushes weights that are not needed towards zero, which makes the network easier to read. If the return falls, use less.", False), size_of_weights),
}


# --- left and right ---

SIDES = re.compile(r"(?<![a-z])(left|right)(?![a-z])", re.IGNORECASE)
CLOCK = re.compile(r"(?<![a-z])(clock|sine|cosine)(?![a-z])", re.IGNORECASE)
TURNS_ROUND = re.compile(r"(?<![a-z])(roll|yaw|sideways|lateral|heading|turn|turned|turning|drift)(?![a-z])", re.IGNORECASE)
STAYS = re.compile(r"(?<![a-z])(height|pitch|forward|forwards|upright|speed)(?![a-z])", re.IGNORECASE)


def _other_side(name: str) -> str:
    def swap(m: re.Match) -> str:
        new = "right" if m[0].lower() == "left" else "left"
        return new.upper() if m[0].isupper() else new.capitalize() if m[0][0].isupper() else new

    return SIDES.sub(swap, name)


@dataclass
class Mirror:
    """Which observation and action takes the place of which when left and right are swapped, and whether its sign changes."""

    observation_from: torch.Tensor
    observation_sign: torch.Tensor
    action_from: torch.Tensor
    action_sign: torch.Tensor

    def observations(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.observation_from] * self.observation_sign.to(x.dtype)

    def actions(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.action_from] * self.action_sign.to(x.dtype)


def _by_phase(observations: np.ndarray, columns: np.ndarray, clock: list[int], bins: int = 40) -> np.ndarray | None:
    """Mean of each column at each moment of the step cycle, (bins, columns)."""
    if len(clock) != 2:
        return None
    phase = np.arctan2(observations[:, clock[0]], observations[:, clock[1]])
    number = ((phase + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    count = np.bincount(number, minlength=bins)
    if (count == 0).any():
        return None
    return np.stack([np.bincount(number, c, bins) / count for c in columns.T], 1)


def _known_mirror(info: TaskInfo) -> Mirror | str:
    """The mirror map of a task that says itself what changes its sign."""
    maps = []
    for channels in (info.observations, info.actions):
        names = [c.name for c in channels]
        for n in names:
            if _other_side(n) not in names:
                return f'"{n}" has no counterpart "{_other_side(n)}".'
        maps += [[names.index(_other_side(n)) for n in names], [-1.0 if n in info.mirrored or CLOCK.search(n) else 1.0 for n in names]]
    return Mirror(*map(torch.tensor, maps))


def find_mirror(info: TaskInfo, observations: np.ndarray | None = None, teacher: np.ndarray | None = None) -> Mirror | str:
    """The mirror map from the names, or the reason why there is none.

    Names that differ only in left and right are swapped, a clock moves by half a cycle. Whether a joint on the left turns
    the same way as the one on the right is seen from their ranges, or else from the starting gait (`observations` and
    `teacher` while it walks): half a cycle later, one side should do what the other did.
    """
    if info.mirrored is not None:
        return _known_mirror(info)
    clock = [i for i, c in enumerate(info.observations) if CLOCK.search(c.name)]
    halves = None if observations is None else _by_phase(observations, observations, clock)
    commands = None if observations is None or teacher is None or info.discrete else _by_phase(observations, teacher, clock)

    def side_map(channels, cycle) -> tuple[list[int], list[float]] | str:
        names = [c.name for c in channels]
        if not any(SIDES.search(n) for n in names):
            return "Nothing here has left or right in its name."
        origin, sign = [], []
        for i, c in enumerate(channels):
            if not SIDES.search(c.name):
                origin.append(i)
                if CLOCK.search(c.name) or TURNS_ROUND.search(c.name):
                    sign.append(-1.0)
                elif STAYS.search(c.name):
                    sign.append(1.0)
                else:
                    return f'It is not clear what becomes of "{c.name}" when left and right are swapped.'
                continue
            if (other := _other_side(c.name)) not in names:
                return f'"{c.name}" has no counterpart "{other}".'
            j = names.index(other)
            origin.append(j)
            d = channels[j]
            near = lambda a, b: abs(a - b) < 1e-3 * max(abs(c.high - c.low), 1e-9)
            even = near(c.low, -c.high)  # then the range says nothing
            same_end = near(c.low, d.low) and near(c.high, d.high) or near(c.low, -d.low) and near(c.high, -d.high)
            other_end = near(c.low, -d.high) and near(c.high, -d.low) or near(c.low, d.high) and near(c.high, d.low)
            if info.discrete and channels is info.actions or re.search("contact|force|touch|pressure", c.name, re.IGNORECASE):
                sign.append(1.0)
            elif not even and (same_end or other_end):  # -1 means the same on both sides, or the opposite
                sign.append(1.0 if same_end else -1.0)
            elif cycle is None:
                return f'It is not clear whether "{c.name}" and "{other}" turn the same way. A start with a teacher and a clock among the observations would show it.'
            else:
                a, b = cycle[:, i], np.roll(cycle[:, j], len(cycle) // 2)
                moves = min(a.std(), b.std()) > 0.02
                alike = np.corrcoef(a, b)[0, 1] if moves else a.mean() * b.mean() / max(abs(a.mean() * b.mean()), 1e-4)
                if moves and abs(alike) < 0.3:
                    return f'"{c.name}" and "{other}" move too differently in the starting gait to see whether they turn the same way.'
                sign.append(-1.0 if alike < 0 else 1.0)
        return origin, sign

    if isinstance(actions := side_map(info.actions, commands), str):
        return actions
    if isinstance(seen := side_map(info.observations, halves), str):
        return seen
    return Mirror(torch.tensor(seen[0]), torch.tensor(seen[1]), torch.tensor(actions[0]), torch.tensor(actions[1]))


# --- own parts ---


def explain(error: BaseException, file: str | Path) -> str:
    """An error in a person's file, in one line that says where it is."""
    if isinstance(error, SyntaxError):
        return f"line {error.lineno} cannot be read as Python: {error.msg}"
    lines = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == str(file)]
    where = f"line {lines[-1].lineno} ({lines[-1].line}): " if lines else ""
    return f"{where}{type(error).__name__}: {error}"


class OwnLoss:
    """A person's file with `def loss(batch)`. A changed file is read again; `problem` says what is wrong with it, or is empty."""

    def __init__(self, file: str | Path):
        self.file = Path(file)
        self.name, self.weight, self.text = self.file.stem.replace("_", " "), 1.0, ""
        self.problem, self._stamp, self._loss = "", None, None
        self.refresh()

    def refresh(self) -> bool:
        """Reads the file if it changed. True if it did."""
        try:
            stat = self.file.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp == self._stamp:
                return False
            source = self.file.read_text()
        except (OSError, UnicodeDecodeError) as e:
            self.problem, self._loss, self._stamp = f"{self.file.name} cannot be read: {e}", None, None
            return False
        self._stamp, self._loss, self.problem = stamp, None, ""
        space: dict = {"__name__": "polar_own_loss", "__file__": str(self.file)}
        try:
            exec(compile(source, str(self.file), "exec"), space)
            self.name, self.weight = str(space.get("name", self.name)), float(space.get("weight", 1.0))
            self.text = (space.get("__doc__") or "").strip()
        except (Exception, SystemExit) as e:
            self.problem = f"{self.file.name}, {explain(e, self.file)}"
            return True
        self._loss = space.get("loss")
        if not callable(self._loss):
            self._loss, self.problem = None, f"{self.file.name} has no function loss(batch)."
        return True

    def __call__(self, batch: Batch) -> torch.Tensor:
        """The number, or NotPossible with the reason in plain words."""
        if self._loss is None:
            raise NotPossible(self.problem)
        try:
            value = self._loss(batch)
        except (Exception, SystemExit) as e:
            raise NotPossible(f"{self.file.name}, {explain(e, self.file)}") from e
        if isinstance(value, (int, float)):
            value = torch.tensor(float(value))
        if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.numel() != 1:
            what = f"a tensor of shape {tuple(value.shape)}" if isinstance(value, torch.Tensor) else type(value).__name__
            raise NotPossible(f"{self.file.name}: loss(batch) has to return one number, but it returned {what}. Often .mean() at the end is missing.")
        if not torch.isfinite(value):
            raise NotPossible(f"{self.file.name}: loss(batch) returned {float(value.detach())}. Look for a division by zero, a root or a logarithm of zero.")
        return value.reshape(())
