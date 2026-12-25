"""What all methods have in common: settings, parts of the loss, networks, and what they need to know about experience."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from polar.api import Fragment, Metric, Setting, TaskInfo, Term
from polar.losses import COMMON, Batch, Mirror, NotPossible, OwnLoss, find_mirror
from polar.policy import LIMIT, Policy

THREADS = 1  # measured: more do not help networks of this size, and slow them down while the simulators keep the other cores busy


# --- settings ---


def checked(settings: Sequence[Setting], given: dict) -> dict:
    """The given values in their right type. ValueError in plain words if one does not fit."""
    known, found = {s.name: s for s in settings}, {}
    for name, value in given.items():
        if (s := known.get(name)) is None:
            raise ValueError(f'There is no setting "{name}". There are: {", ".join(known)}.')
        if s.kind in ("number", "whole"):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'"{name}" has to be a number, not {value!r}.')
            if s.kind == "whole" and value != int(value):
                raise ValueError(f'"{name}" has to be a whole number, not {value!r}.')
            if (s.low is not None and value < s.low) or (s.high is not None and value > s.high):
                raise ValueError(f'"{name}" has to be between {s.low} and {s.high}, not {value}.')
            value = int(value) if s.kind == "whole" else float(value)
        elif s.kind == "switch" and not isinstance(value, bool):
            raise ValueError(f'"{name}" can be on (true) or off (false), not {value!r}.')
        elif s.kind == "choice" and value not in s.choices:
            raise ValueError(f'"{name}" can be {" or ".join(s.choices)}, not {value!r}.')
        elif s.kind == "text" and not isinstance(value, str):
            raise ValueError(f'"{name}" has to be a text, not {value!r}.')
        if s.name in ("policy_layers", "critic_layers"):
            layer_sizes(value)
        found[name] = value
    return found


def layer_sizes(text: str) -> list[int]:
    """"64 64" or "64, 64" or "64+64" -> [64, 64]"""
    parts = re.split(r"[\s,+x]+", text.strip())
    if not all(p.isdigit() and 1 <= int(p) <= 4096 for p in parts) or len(parts) > 8:
        raise ValueError(f'The sizes of the layers are whole numbers such as "64 64", not "{text}".')
    return [int(p) for p in parts]


# --- experience ---


def gae(rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray, ended: np.ndarray, timeout: np.ndarray, discount: float, trace: float) -> np.ndarray:
    """How much better each step was than the critic expected (generalised advantage estimation), for one piece of one actor.

    After a real end nothing more is expected. At a timeout and at the end of the piece the robot could have gone on, so
    there the critic says what would have followed. Nothing flows back over any of these borders.
    """
    surprise = rewards + discount * next_values * ~ended - values
    goes_on = discount * trace * ~(ended | timeout)
    found, later = np.zeros(len(rewards)), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        found[t] = later = surprise[t] + goes_on[t] * later
    return found


def joint_groups(names: Sequence[str]) -> dict[str, list[int]]:
    """The same joint of all legs together, such as "Fe-Ti", if the names allow it. Else empty."""
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        rest = re.sub(r"(?<![a-z])(left|right|front|centre|center|middle|rear|hind|leg)(?![a-z])", " ", name, flags=re.IGNORECASE)
        groups.setdefault(" ".join(rest.split()).strip(" :,_-"), []).append(i)
    return groups if 2 <= len(groups) <= 8 and len(groups) < len(names) and "" not in groups else {}


# --- networks ---


def network(sizes: Sequence[int], activation: str, generator: torch.Generator, last_gain: float) -> nn.Sequential:
    """Orthogonal weights to begin with. A small last layer makes all first commands almost zero."""
    parts: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        layer = nn.Linear(a, b)
        nn.init.orthogonal_(layer.weight, last_gain if last else math.sqrt(2), generator=generator)
        nn.init.zeros_(layer.bias)
        parts += [layer] if last else [layer, nn.Tanh() if activation == "tanh" else nn.ReLU()]
    return nn.Sequential(*parts)


def share_sides(net: nn.Sequential, mirror: Mirror, commands: bool) -> Callable[[], None]:
    """Left and right share their weights from now on: the network answers a mirrored situation with the mirrored commands, or a critic with the same value.

    The neurons of a hidden layer are pairs, one for each side. A weight and its partner in the mirror are always equal, except
    for the sign, so only half of them are free and every step teaches both sides. Returns what makes the pairs equal again to
    the last digit; call it after learning, as rounding slowly drives them apart.
    """
    layers = [m for m in net if isinstance(m, nn.Linear)]
    same = lambda n: (torch.arange(n), torch.ones(n))

    def pairs(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        half = n // 2  # an odd one is its own partner
        return torch.cat([torch.arange(half, 2 * half), torch.arange(half), torch.arange(2 * half, n)]), torch.ones(n)

    ends = [(mirror.observation_from, mirror.observation_sign.float()), *(pairs(m.out_features) for m in layers[:-1]),
            (mirror.action_from, mirror.action_sign.float()) if commands else same(layers[-1].out_features)]
    rules = []
    for m, (i, si), (o, so) in zip(layers, ends[:-1], ends[1:]):
        rules += [(m.weight, lambda w, i=i, si=si, o=o, so=so: (w + so[:, None] * w[o][:, i] * si) / 2), (m.bias, lambda b, o=o, so=so: (b + so * b[o]) / 2)]

    def tie() -> None:
        with torch.no_grad():
            for p, rule in rules:
                p.copy_(rule(p))

    tie()
    with torch.no_grad():
        for m in layers:
            m.weight *= math.sqrt(2)  # the mean of two independent numbers is smaller than each of them
    for p, rule in rules:
        p.register_hook(rule)
    return tie


def numbers(net: nn.Module) -> list[tuple[np.ndarray, np.ndarray]]:
    """Weights (from, to) and bias of each layer, for a Policy."""
    return [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in net.modules() if isinstance(m, nn.Linear)]


def put_numbers(net: nn.Module, layers: Sequence[tuple[np.ndarray, np.ndarray]]) -> bool:
    """The other way round. False, and nothing is changed, if the sizes are different."""
    own = [m for m in net.modules() if isinstance(m, nn.Linear)]
    if [(m.in_features, m.out_features) for m in own] != [w.shape for w, _ in layers]:
        return False
    with torch.no_grad():
        for m, (w, b) in zip(own, layers):
            m.weight.copy_(torch.tensor(w.T))
            m.bias.copy_(torch.tensor(b))
    return True


class Normaliser:
    """Running mean and spread of the observations."""

    LOWEST = 0.05  # of a range of -1..1: an input that hardly moves is not blown up

    def __init__(self, size: int):
        self.count, self.mean, self.squares = 0, torch.zeros(size, dtype=torch.float64), torch.zeros(size, dtype=torch.float64)
        self._ready()

    def _ready(self) -> None:
        spread = (self.squares / max(self.count, 1)).sqrt().clamp(min=self.LOWEST) if self.count else torch.ones_like(self.mean)
        self.mean_used, self.spread_used = self.mean.float(), spread.float()

    def add(self, x: torch.Tensor, *first_layers: nn.Linear) -> None:
        """More data. The given layers are changed so that their networks still answer the same."""
        x = x.double()
        n, mean = len(x), x.mean(0)
        away, all_ = mean - self.mean, self.count + n
        self.squares = self.squares + ((x - mean) ** 2).sum(0) + away**2 * (self.count * n / all_)
        self.mean, self.count = self.mean + away * (n / all_), all_
        old_mean, old_spread = self.mean_used, self.spread_used
        self._ready()
        with torch.no_grad():
            for layer in first_layers:
                layer.bias += layer.weight @ ((self.mean_used - old_mean) / old_spread)
                layer.weight *= self.spread_used / old_spread

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean_used.to(x.dtype)) / self.spread_used.to(x.dtype)).clamp(-LIMIT, LIMIT)

    def like(self, policy: Policy, steps: int) -> None:
        """As the policy sees its inputs. `steps`: how many it has seen; the more, the slower this changes."""
        self.count, self.mean = steps, torch.tensor(policy.mean_seen, dtype=torch.float64)
        self.squares = torch.tensor(policy.spread_seen, dtype=torch.float64) ** 2 * steps
        self._ready()

    def state(self) -> dict:
        return {"count": self.count, "mean": self.mean.clone(), "squares": self.squares.clone()}

    def load(self, state: dict) -> None:
        self.count, self.mean, self.squares = state["count"], state["mean"].clone(), state["squares"].clone()
        self._ready()


# --- methods ---

STEPS = Setting("steps_per_update", "whole", 8000, "Steps that are collected before the method learns from them.", 50, 1_000_000, group="Data")


def network_settings(sizes: str = "64 64", activation: str = "tanh") -> list[Setting]:
    return [
        Setting("policy_layers", "text", sizes, 'Neurons in each hidden layer of the policy, for example "64 64".', live=False, group="Networks"),
        Setting("critic_layers", "text", sizes, "Neurons in each hidden layer of the critic, which only helps to learn. The robot does not need it.", live=False, group="Networks"),
        Setting("activation", "choice", activation, "How a neuron answers to its input. tanh gives smooth movements, relu learns a little faster in large networks.", choices=("tanh", "relu"), live=False, group="Networks"),
        Setting("normalise", "switch", True, "Brings every observation to mean 0 and spread 1, with the values seen so far. Nearly always helps.", live=False, group="Networks"),
    ]


def teacher_settings(info: TaskInfo) -> list[Setting]:
    return [
        Setting("pretrain_steps", "whole", 20000 if info.has_teacher else 0, "Steps of the starting gait that the policy copies before it learns from the reward. 0: it starts from nothing, or from the policy of another run.", 0, 1_000_000, live=False, group="Start"),
        Setting("pretrain_epochs", "whole", 50, "How often it goes through these steps while copying. More if the distance to the teacher is still large.", 1, 1000, live=False, group="Start"),
    ]


class Method:
    """A way to learn. A new one gives `name`, `text`, `settings_for`, `terms_for`, `metrics_for`, `policy`, `wanted`, `update`, and the state of what it learned."""

    name = ""
    text = ""
    explore = True
    KINDS: tuple[str, ...] = ()  # of policies that it makes and can go on with

    @classmethod
    def fits(cls, info: TaskInfo) -> str:
        """Empty, or the reason why this method cannot learn the task."""
        return ""

    @classmethod
    def settings_for(cls, info: TaskInfo) -> list[Setting]:
        return []

    @classmethod
    def terms_for(cls, info: TaskInfo) -> list[Term]:
        return []

    @classmethod
    def metrics_for(cls, info: TaskInfo) -> list[Metric]:
        return []

    @classmethod
    def describe(cls, info: TaskInfo) -> dict:
        metrics = cls.metrics_for(info)
        terms = cls.terms_for(info)
        for t in terms:
            metrics.append(Metric(f"loss: {t.name}", "Loss", t.text))
            metrics.append(Metric(f"gradient: {t.name}", "Gradients", f'How strongly "{t.name}" pulls at the weights of the networks, with its weight in the loss. If one part is far above the others, it decides alone; lower its weight.'))
        found = {"name": cls.name, "text": cls.text, "settings": [asdict(s) for s in cls.settings_for(info)], "losses": [asdict(t) for t in terms], "metrics": [asdict(m) for m in metrics]}
        return json.loads(json.dumps(found))

    def __init__(self, info: TaskInfo, settings: dict | None = None, losses: dict | None = None, reward_weights: dict | None = None, seed: int = 0):
        if reason := self.fits(info):
            raise ValueError(reason)
        torch.set_num_threads(THREADS)
        self.info = info
        self._known = self.settings_for(info)
        self.settings = {s.name: s.standard for s in self._known} | checked(self._known, settings or {})
        self.losses: dict[str, dict] = {t.name: {"weight": t.weight, "on": t.on} for t in self.terms_for(info)}
        self.own: dict[str, OwnLoss] = {}
        self.reward_weights = {t.name: t.weight if t.on else 0.0 for t in info.rewards}
        self.problems: dict[str, str] = {}  # part of the loss -> what is wrong with it, in plain words
        self._left_out: set[str] = set()
        self.mirror: Mirror | str = find_mirror(info)
        self.random = torch.Generator().manual_seed(seed)
        self.version = self.steps = 0
        for name, given in (losses or {}).items():
            if name not in self.losses and given.get("file"):
                own = OwnLoss(given["file"])  # may be broken; then the run goes on without it and says so
                self.own[name] = own
                self.losses[name] = {"weight": own.weight, "on": True, "file": str(own.file)}
        self.change(losses=losses, reward_weights=reward_weights)

    def description(self) -> dict:
        """Like describe, with a person's own parts of the loss."""
        found = self.describe(self.info)
        for name, own in self.own.items():
            text = own.text or f"Your own part from {own.file.name}."
            found["losses"].append(asdict(Term(name, own.weight, text)))
            found["metrics"] += [asdict(Metric(f"loss: {name}", "Loss", text)), asdict(Metric(f"gradient: {name}", "Gradients", f'How strongly "{name}" pulls at the weights.'))]
        return json.loads(json.dumps(found))

    def change(self, settings: dict | None = None, losses: dict | None = None, reward_weights: dict | None = None) -> None:
        """Changes during a run, from the next update on. If one of them is not possible, none is made (ValueError)."""
        new = checked(self._known, settings or {})
        for s in self._known:
            if not s.live and s.name in new and new[s.name] != self.settings[s.name]:
                raise ValueError(f'"{s.name}" can only be set before a run starts.')
        for name, given in (losses or {}).items():
            if name not in self.losses:
                raise ValueError(f'There is no part of the loss called "{name}". There are: {", ".join(self.losses) or "none"}.')
            weight = given.get("weight", 0.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
                raise ValueError(f'The weight of "{name}" has to be a number, not {weight!r}.')
        for name, weight in (reward_weights or {}).items():
            if name not in self.reward_weights:
                raise ValueError(f'There is no reward called "{name}". There are: {", ".join(self.reward_weights)}.')
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
                raise ValueError(f'The weight of "{name}" has to be a number, not {weight!r}.')
        self.settings |= new
        for name, given in (losses or {}).items():
            self.losses[name] |= {k: given[k] for k in ("weight", "on") if k in given}
        self.reward_weights |= {n: float(w) for n, w in (reward_weights or {}).items()}
        self._changed(new)

    def _changed(self, settings: dict) -> None:
        """For a method that has to do something about a new value."""

    def add_loss(self, file: str | Path) -> str:
        """Takes a person's own part of the loss from a file, or reads it again. Returns its name. ValueError says what is wrong with the file."""
        if type(self).terms_for(self.info) == []:
            raise ValueError(f"{self.name} has no loss that could be extended.")
        for name, own in self.own.items():
            if own.file == Path(file):
                own.refresh()
                break
        else:
            own = OwnLoss(file)
            name = own.name
            if not own.problem:
                if name in self.losses:
                    raise ValueError(f'There is already a part of the loss called "{name}". Give the file another name.')
                self.own[name] = own
                self.losses[name] = {"weight": own.weight, "on": True, "file": str(own.file)}
        if own.problem:
            raise ValueError(own.problem)
        return name

    # --- parts of the loss ---

    def _begin(self) -> None:
        """Before each update: changed files are read again, and parts that did not work get another chance."""
        self.problems, self._left_out = {}, set()
        for own in self.own.values():
            own.refresh()

    def _leave_out(self, name: str, why: str) -> None:
        self.problems[name] = why
        self._left_out.add(name)

    def _parts(self, batch: Batch, own_functions: dict[str, Callable[[Batch], torch.Tensor]]) -> dict[str, torch.Tensor]:
        """The value of each part that is switched on. One that does not work is left out until the next update."""
        found = {}
        for name, about in self.losses.items():
            if not about["on"] or name in self._left_out:
                continue
            function = own_functions.get(name) or self.own.get(name) or COMMON[name][1]
            try:
                found[name] = function(batch)
            except NotPossible as e:
                self._leave_out(name, str(e))
        return found

    def _pulls(self, parts: dict[str, torch.Tensor], weights: list[torch.Tensor]) -> dict[str, float]:
        """Size of the gradient of each part, with its weight. A person's part whose gradient cannot be used is left out."""
        found = {}
        for name, value in list(parts.items()):
            size = 0.0
            try:
                if value.requires_grad:
                    slopes = torch.autograd.grad(value * self.losses[name]["weight"], weights, retain_graph=True, allow_unused=True)
                    size = math.sqrt(sum(float((g**2).sum()) for g in slopes if g is not None))
                if not math.isfinite(size):
                    raise ValueError("its gradient is not a number. Often a root or a logarithm of zero; add a small number inside")
            except (RuntimeError, ValueError) as e:
                if name not in self.own:
                    raise
                self._leave_out(name, f"{self.own[name].file.name}: {e}.")
                del parts[name]
                continue
            found[name] = size
        return found

    def _total(self, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        return sum((value * self.losses[name]["weight"] for name, value in parts.items()), torch.zeros(()))

    @property
    def resting(self) -> bool:
        """Whether only the critic learns at the moment."""
        return False

    # --- experience ---

    def _gather(self, fragments: Iterable[Fragment]) -> dict[str, torch.Tensor]:
        """All pieces one after the other."""
        fragments = list(fragments)
        join = lambda name, kind: torch.from_numpy(np.concatenate([np.asarray(getattr(f, name)) for f in fragments]).astype(kind))
        found = {n: join(n, np.float32) for n in ("observations", "next_observations", "rewards", "log_probs")}
        found |= {n: join(n, bool) for n in ("ended", "timeout")}
        found["actions"] = join("actions", np.int64 if self.info.discrete else np.float32)
        if self.info.discrete:
            found["actions"] = found["actions"].reshape(-1)
        if all(f.teacher is not None for f in fragments):
            teacher = join("teacher", np.float32)
            if self.info.discrete and (teacher.dim() == 1 or teacher.shape[1] == 1):  # the number of an action
                teacher = nn.functional.one_hot(teacher.reshape(-1).long(), len(self.info.actions)).float()
            found["teacher"] = teacher
        return found

    def _weighted(self, rewards: torch.Tensor) -> torch.Tensor:
        return rewards @ torch.tensor([self.reward_weights[t.name] for t in self.info.rewards], dtype=rewards.dtype)

    def _advantages(self, fragments: Sequence[Fragment], rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray, trace: float) -> np.ndarray:
        """Piece by piece, so that different actors are never mixed up."""
        found, at = [], 0
        for f in fragments:
            part = slice(at, at := at + len(f))
            found.append(gae(rewards[part], values[part], next_values[part], np.asarray(f.ended, bool), np.asarray(f.timeout, bool), self.settings["discount"], trace))
        return np.concatenate(found)

    def _find_mirror(self, data: dict[str, torch.Tensor]) -> None:
        if isinstance(self.mirror, str) and "teacher" in data:
            self.mirror = find_mirror(self.info, data["observations"].numpy(), data["teacher"].numpy())

    def _about(self, data: dict[str, torch.Tensor], i: torch.Tensor) -> dict:
        """What every method can tell the parts of the loss about the steps i."""
        rewards = data["rewards"][i]
        return dict(observations=data["observations"][i], next_observations=data["next_observations"][i], actions=data["actions"][i], ended=data["ended"][i],
                    rewards={t.name: rewards[:, k] for k, t in enumerate(self.info.rewards)}, teacher=data["teacher"][i] if "teacher" in data else None,
                    observation_names=[c.name for c in self.info.observations], action_names=[c.name for c in self.info.actions],
                    settings=self.settings, steps=self.steps, mirror=self.mirror)

    # --- what each method does itself ---

    def wanted(self) -> int:
        """Steps it wants before the next update."""
        return self.settings["steps_per_update"]

    def policy(self) -> Policy:
        raise NotImplementedError

    def update(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        raise NotImplementedError

    def pretrain(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        raise ValueError(f"{self.name} cannot copy a teacher.")

    # --- starting from a policy ---

    @classmethod
    def exploring_like(cls, policy: Policy, exploration: float | None, settings: dict) -> dict:
        """Settings that have to be different, so that a run which begins with this policy explores as the policy did, or as `exploration` says. ValueError if it cannot be set."""
        return {}

    @classmethod
    def more_from(cls, state: dict, policy: Policy) -> dict | None:
        """What a saved state of this method knows about the policy beyond the file of the policy, if both belong together."""
        return None

    def unfit(self, policy: Policy) -> str:
        """Empty, or the reason why this method cannot begin with the policy."""
        if policy.kind not in self.KINDS:
            return f"{self.name} cannot go on with this policy, because it was learned by another method."
        info = self.info
        pairs = [("inputs", policy.observation_names, [c.name for c in info.observations]), ("actions" if info.discrete else "commands", policy.action_names, [c.name for c in info.actions])]
        if policy.kind == "table":  # it sees nothing but the state
            pairs[0] = ("states", policy.state_names, list(info.states))
        some = lambda names: ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
        for what, has, wants in pairs:
            if has != wants:
                only, new = [n for n in has if n not in wants], [n for n in wants if n not in has]
                says = "; ".join(p for p in (f"only the policy has {some(only)}" if only else "", f"only the task has {some(new)}" if new else "") if p)
                return f"The policy has {len(has)} {what} and this task has {len(wants)}: {says or 'they are the same, but in another order'}."
        return ""

    def _unfit_network(self, policy: Policy) -> str:
        s, hidden = self.settings, [w.shape[1] for w, _ in policy.layers()[:-1]]
        if hidden != layer_sizes(s["policy_layers"]):
            return f'The network of the policy has the hidden layers {" ".join(map(str, hidden))}, but "policy_layers" is {s["policy_layers"]}.'
        if policy.activation != s["activation"]:
            return f'The neurons of the policy use {policy.activation}, but "activation" is {s["activation"]}.'
        if not s["normalise"] and (policy.mean_seen.any() or (policy.spread_seen != 1).any()):
            return 'The policy brings its inputs to mean 0 and spread 1, so "normalise" has to be on.'
        return ""

    def start_from(self, policy: Policy, exploration: float | None = None, rate: float | None = None, steps: int = 0, more: dict | None = None) -> None:
        """Begins with a policy that another run has learned, instead of a new one. It has to fit, see unfit.

        exploration: instead of that of the policy. rate: the learning rate that the policy was used to. steps: from how many it was learned. more: from more_from.
        """
        raise ValueError(f"{self.name} cannot begin with a policy.")

    # --- saving ---

    def state(self) -> dict:
        """What was learned and everything to go on exactly: only tensors, numbers and texts. Settings and weights are not in it, they belong to the configuration of the run."""
        m = self.mirror
        return {"method": self.name, "version": self.version, "steps": self.steps, "random": self.random.get_state(),
                "mirror": m if isinstance(m, str) else [m.observation_from, m.observation_sign, m.action_from, m.action_sign]}

    def load(self, state: dict) -> None:
        """Goes on from a saved state. The method has to be made with the settings of the run first."""
        if state["method"] != self.name:
            raise ValueError(f'This was saved by {state["method"]}, not by {self.name}.')
        self.version, self.steps = state["version"], state["steps"]
        self.random.set_state(state["random"].cpu())
        if self.info.mirrored is None:  # else the task knows it better
            self.mirror = state["mirror"] if isinstance(state["mirror"], str) else Mirror(*state["mirror"])


def clean(metrics: dict[str, float]) -> dict[str, float]:
    """Only real numbers; whatever could not be calculated is left out."""
    return {n: float(v) for n, v in metrics.items() if v is not None and math.isfinite(v)}


def explained_variance(expected: np.ndarray, reached: np.ndarray) -> float:
    spread = reached.var()
    return float(1 - (reached - expected).var() / spread) if spread > 1e-12 else math.nan


def common_terms(info: TaskInfo) -> list[Term]:
    """The parts of the loss for all methods with networks. If one does not fit the task, its text says why."""
    why = {"teacher": "" if info.has_teacher else "This task has no teacher.", "left and right": m if isinstance(m := find_mirror(info), str) else ""}
    return [replace(t, text=t.text + (f" Not possible now: {why[n]}" if why.get(n) else "")) for n, (t, _) in COMMON.items()]


def copied(value):
    """Tensors in a state must not change when learning goes on."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: copied(v) for k, v in value.items()}
    return [copied(v) for v in value] if isinstance(value, list) else value
