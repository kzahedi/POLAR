"""A policy as plain numbers, without PyTorch: it acts for the robot and shows how it comes to its decisions."""

from __future__ import annotations

import copy
import io
import json
import math
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

Layer = tuple[np.ndarray, np.ndarray]  # weights (from, to) and bias
LIMIT = 10.0  # normalised observations are cut off here
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
NAMES = ("observation_names", "action_names", "state_names")
NUMBERS = ("spread", "mean_seen", "spread_seen", "q_values", "seen")
PLAIN = ("kind", "version", "activation", "critic_activation", "critic_sees_action", "value_mean", "value_spread", "temperature", "random", "memory")


def _layers(layers: Iterable) -> list[Layer]:
    return [(np.ascontiguousarray(w, np.float32), np.ascontiguousarray(b, np.float32)) for w, b in layers]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Policy:
    """Kinds:

    - "gaussian" (PPO): the network gives the mean of each command, `spread` is the same everywhere.
    - "squashed" (SAC, TD3): the mean goes through tanh, so it stays in -1..1. SAC has a second output for the
      spread (`spread_head`), which acts before the tanh. For TD3 the spread is fixed and added after it.
    - "categorical": one output for each possible action, turned into probabilities.
    - "table": values Q(s, a), turned into probabilities p(a|s) by softmax with `temperature`.

    With `memory` (0 to below 1) the exploration of a "gaussian" policy stays similar from step to step: each command is
    still spread in the same way, but chance pushes in one direction for a while. `forget` starts it anew.

    The network sees (observation - mean_seen) / spread_seen. `exploration` makes the spread larger or smaller.
    """

    def __init__(self, kind: str, observation_names: Sequence[str], action_names: Sequence[str], state_names: Sequence[str] = (), version: int = 0,
                 layers: Iterable = (), activation: str = "tanh", spread=None, spread_head: Layer | None = None, mean_seen=None, spread_seen=None,
                 critic: Iterable = (), critic_activation: str = "tanh", critic_sees_action: bool = False, value_mean: float = 0.0, value_spread: float = 1.0,
                 q_values=None, seen=None, temperature: float = 1.0, random: bool = False, memory: float = 0.0):
        self.kind, self.version, self.activation, self.critic_activation = kind, int(version), activation, critic_activation
        self.observation_names, self.action_names, self.state_names = list(observation_names), list(action_names), list(state_names)
        self.critic_sees_action, self.value_mean, self.value_spread = bool(critic_sees_action), float(value_mean), float(value_spread)
        self.temperature, self.random, self.exploration = float(temperature), bool(random), 1.0
        self.memory, self._last_z = float(memory), None
        o, a = len(self.observation_names), len(self.action_names)
        self._net, self._critic = _layers(layers), _layers(critic)
        self._spread_head = _layers([spread_head])[0] if spread_head is not None else None
        self.spread = np.zeros(a, np.float32) if spread is None else np.asarray(spread, np.float32)
        self.mean_seen = np.zeros(o, np.float32) if mean_seen is None else np.asarray(mean_seen, np.float32)
        self.spread_seen = np.ones(o, np.float32) if spread_seen is None else np.asarray(spread_seen, np.float32)
        self.q_values = np.zeros((len(self.state_names), a)) if q_values is None else np.asarray(q_values, float)
        self.seen = np.zeros(self.q_values.shape, np.int64) if seen is None else np.asarray(seen, np.int64)
        self._p = _softmax(self.q_values / max(self.temperature, 1e-12)) if kind == "table" else None

    # --- files ---

    def save(self, path: str | Path) -> None:
        """Written to a new file first, so that nobody reads half a policy."""
        path = Path(path)
        new = path.with_name(path.name + ".new")
        new.write_bytes(self.packed())
        os.replace(new, path)

    def packed(self) -> bytes:
        """What is in its file."""
        arrays = {n: getattr(self, n) for n in NUMBERS}
        for name, layers in (("net", self._net), ("critic", self._critic), ("head", [self._spread_head] if self._spread_head else [])):
            for i, (w, b) in enumerate(layers):
                arrays[f"{name} {i} weights"], arrays[f"{name} {i} bias"] = w, b
        about = {n: getattr(self, n) for n in NAMES + PLAIN}
        file = io.BytesIO()
        np.savez(file, about=np.array(json.dumps(about)), **arrays)
        return file.getvalue()

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        with np.load(path, allow_pickle=False) as f:
            a = {n: f[n] for n in f.files}
        about = json.loads(str(a["about"]))
        layers = lambda name: [(a[f"{name} {i} weights"], a[f"{name} {i} bias"]) for i in range(len(a)) if f"{name} {i} weights" in a]
        return cls(layers=layers("net"), critic=layers("critic"), spread_head=(layers("head") or [None])[0], q_values=a["q_values"], seen=a["seen"],
                   spread=a["spread"], mean_seen=a["mean_seen"], spread_seen=a["spread_seen"], **about)

    def with_inputs(self, names: Sequence[str]) -> Policy:
        """A copy that sees these observations, in this order. Those that it does not know yet have no effect until it learns what they are for, so it acts as before."""
        if gone := [n for n in self.observation_names if n not in names]:
            raise ValueError(f"The policy needs {', '.join(gone)}.")
        new, places, old = copy.copy(self), [list(names).index(n) for n in self.observation_names], len(self.observation_names)

        def wider(layers: list[Layer]) -> list[Layer]:
            if not layers:
                return layers
            w, b = layers[0]
            more = np.zeros((len(names) + len(w) - old, w.shape[1]), np.float32)  # a critic may see the action behind them
            more[places], more[len(names) :] = w[:old], w[old:]
            return [(more, b.copy()), *layers[1:]]

        new.observation_names, new._net, new._critic, new._last_z = list(names), wider(self._net), wider(self._critic), None
        new.mean_seen, new.spread_seen = np.zeros(len(names), np.float32), np.full(len(names), 0.5, np.float32)  # usual for values within -1..1
        new.mean_seen[places], new.spread_seen[places] = self.mean_seen, self.spread_seen
        return new

    # --- acting ---

    def _input(self, observation: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum((observation - self.mean_seen) / self.spread_seen, -LIMIT), LIMIT).astype(np.float32, copy=False)

    @staticmethod
    def _run(layers: list[Layer], x: np.ndarray, activation: str) -> list[np.ndarray]:
        """The activity of all layers, the input first. The last layer has no activation function."""
        found = [x]
        for w, b in layers[:-1]:
            x = x.dot(w) + b
            x = np.tanh(x) if activation == "tanh" else np.maximum(x, 0)
            found.append(x)
        w, b = layers[-1]
        found.append(x.dot(w) + b)
        return found

    def _inner_spread(self, last_hidden: np.ndarray) -> np.ndarray:
        w, b = self._spread_head
        return np.exp(np.clip(last_hidden.dot(w) + b, -5, 2))

    def forget(self) -> None:
        self._last_z = None

    def act(self, observation: np.ndarray, state: int = -1, rng: np.random.Generator | None = None, explore: bool = True) -> tuple[np.ndarray | int, float]:
        """The action, and the logarithm of its probability (density) when exploring. Without exploring: the mean, or the most probable action.

        Commands of a "gaussian" policy may lie outside of -1..1; the robot's side cuts them off, the learner needs them as they are.
        """
        explore = explore and rng is not None
        if self.kind in ("table", "categorical"):
            if self.random and explore:
                n = len(self.action_names)
                return int(rng.integers(n)), -math.log(n)
            p = self._p[state] if self.kind == "table" else _softmax(self._run(self._net, self._input(observation), self.activation)[-1].astype(float))
            a = min(int(np.searchsorted(np.cumsum(p), rng.random(), side="right")), len(p) - 1) if explore else int(p.argmax())
            return a, math.log(max(p[a], 1e-38))
        if self.random and explore:
            n = len(self.action_names)
            return rng.uniform(-1, 1, n).astype(np.float32), -n * math.log(2)
        layers = self._run(self._net, self._input(observation), self.activation)
        mean = layers[-1]
        if self._spread_head is not None:
            spread = self._inner_spread(layers[-2]) * self.exploration
            z = rng.standard_normal(len(mean), np.float32) if explore else np.zeros_like(mean)
            action = np.tanh(mean + spread * z)
            return action, float(-0.5 * z.dot(z) - np.log(spread * (1 - action * action + 1e-6)).sum() - HALF_LOG_2PI * len(mean))
        if self.kind == "squashed":
            mean = np.tanh(mean)
        spread = np.maximum(self.spread * self.exploration, 1e-6)
        if not explore:
            return mean, float(-np.log(spread).sum() - HALF_LOG_2PI * len(mean))
        z = rng.standard_normal(len(mean), np.float32)
        if self.memory > 0:
            if self._last_z is not None:
                z = self.memory * self._last_z + math.sqrt(1 - self.memory**2) * z
            self._last_z = z = z.astype(np.float32, copy=False)
        action = mean + spread * z
        if self.kind == "squashed":
            action = np.clip(action, -1, 1)
        return action, float(-0.5 * z.dot(z) - np.log(spread).sum() - HALF_LOG_2PI * len(mean))

    # --- looking inside ---

    def look(self, observation: np.ndarray, state: int = -1) -> dict:
        """What goes on inside: `layers` (activity, the normalised input first), `mean` and `spread` of the commands, `value`, and `probabilities` for discrete actions."""
        if self.kind == "table":
            p = self._p[state]
            return {"layers": [], "mean": p, "spread": np.zeros(len(p)), "value": float(p @ self.q_values[state]), "probabilities": p, "state": state}
        layers = self._run(self._net, self._input(observation), self.activation)
        found = {"layers": layers, "mean": layers[-1], "spread": self.spread * self.exploration}
        if self.kind == "categorical":
            found["mean"] = found["probabilities"] = _softmax(layers[-1])
        elif self.kind == "squashed":
            found["mean"] = np.tanh(layers[-1])
            if self._spread_head is not None:
                found["spread"] = self._inner_spread(layers[-2]) * self.exploration * (1 - found["mean"] ** 2)
        found["value"] = self.value(observation, found["mean"])
        return found

    def value(self, observation: np.ndarray, action: np.ndarray | None = None) -> float:
        """The return that the critic expects from here on. NaN without a critic."""
        if self.kind == "table" or not self._critic:
            return math.nan
        x = self._input(observation)
        if self.critic_sees_action:
            action = self.act(observation, explore=False)[0] if action is None else action
            x = np.concatenate([x, action]).astype(np.float32)
        return float(self._run(self._critic, x, self.critic_activation)[-1][0] * self.value_spread + self.value_mean)

    def layers(self) -> list[Layer]:
        """Weights (from, to) and bias of each layer; the last one leads to the actions."""
        return self._net

    def critic_layers(self) -> list[Layer]:
        """The same for the critic. Its inputs are the observations, for SAC and TD3 followed by the actions."""
        return self._critic

    def critic_input_names(self) -> list[str]:
        return self.observation_names + (self.action_names if self.critic_sees_action else [])

    def table(self) -> np.ndarray | None:
        """p(a|s) as (states, actions), or None if this is no table."""
        return self._p

    def q(self) -> np.ndarray | None:
        return self.q_values if self.kind == "table" else None

    def visits(self) -> np.ndarray | None:
        """How often each action was tried in each state (states, actions)."""
        return self.seen if self.kind == "table" else None

    @staticmethod
    def _slopes(layers: list[Layer], activity: list[np.ndarray], activation: str) -> np.ndarray:
        """Gradient of the outputs with respect to the inputs, (outputs, inputs)."""
        slopes = layers[-1][0].T
        for (w, _), h in zip(reversed(layers[:-1]), reversed(activity[1:-1])):
            slopes = (slopes * (1 - h * h if activation == "tanh" else h > 0)) @ w.T
        return slopes

    def _observation_slope(self, x: np.ndarray) -> np.ndarray:
        return (np.abs(x) < LIMIT) / self.spread_seen

    def influence(self, observation: np.ndarray) -> np.ndarray:
        """How much each mean command (row) changes per unit of each observation (column). For discrete actions: how much its probability changes."""
        if self.kind == "table":
            return np.zeros((len(self.action_names), len(self.observation_names)))
        x = self._input(observation)
        layers = self._run(self._net, x, self.activation)
        slopes = self._slopes(self._net, layers, self.activation) * self._observation_slope(x)
        if self.kind == "squashed":
            slopes = slopes * (1 - np.tanh(layers[-1]) ** 2)[:, None]
        elif self.kind == "categorical":
            p = _softmax(layers[-1])
            slopes = p[:, None] * (slopes - p @ slopes)
        return slopes

    def attention(self, observation: np.ndarray) -> np.ndarray:
        """How much the expected return changes per unit of each observation. For SAC and TD3 with the effect of the changed command."""
        n = len(self.observation_names)
        if self.kind == "table" or not self._critic:
            return np.zeros(n)
        x = self._input(observation)
        both = np.concatenate([x, self.look(observation)["mean"]]).astype(np.float32) if self.critic_sees_action else x
        slopes = self._slopes(self._critic, self._run(self._critic, both, self.critic_activation), self.critic_activation)[0] * self.value_spread
        found = slopes[:n] * self._observation_slope(x)
        return found + slopes[n:] @ self.influence(observation) if self.critic_sees_action else found

    # --- experiments ---

    def _number(self, observation: int | str) -> int:
        return self.observation_names.index(observation) if isinstance(observation, str) else int(observation)

    def without(self, observations: Sequence[int | str] = (), neurons: Sequence[tuple[int, int]] = (), hold: dict[int | str, float] | None = None) -> Policy:
        """A changed copy. The critic stays as it is.

        observations: these are not seen any more; the network gets their usual value instead.
        neurons: (layer, number) as in look()["layers"], so layer 0 are the inputs; these stay silent.
        hold: observations that keep a value, whatever the robot reports.
        """
        if self.kind == "table":
            raise ValueError("A table has no observations or neurons that could be switched off.")
        new = copy.copy(self)
        new._net = [(w.copy(), b.copy()) for w, b in self._net]
        new._spread_head = tuple(p.copy() for p in self._spread_head) if self._spread_head else None
        inputs = [new._net[0]] + ([new._spread_head] if new._spread_head and len(new._net) == 1 else [])
        for name, value in (hold or {}).items():
            i = self._number(name)
            x = float(np.clip((value - self.mean_seen[i]) / self.spread_seen[i], -LIMIT, LIMIT))
            for w, b in inputs:
                b += x * w[i]
                w[i] = 0
        for i in [self._number(o) for o in observations] + [i for layer, i in neurons if layer == 0]:
            for w, _ in inputs:
                w[i] = 0
        for layer, i in neurons:
            if layer > 0:  # nothing goes in, so tanh and relu give 0
                new._net[layer - 1][0][:, i] = 0
                new._net[layer - 1][1][i] = 0
        return new
