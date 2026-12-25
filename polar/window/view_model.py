"""What the panels ask about a saved policy and a recorded episode. No Qt in here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polar.policy import Policy
from polar.rundata import RunData


@dataclass(frozen=True)
class Saved:
    """A choice in the lists of policies."""

    name: str
    path: Path


def saved(run: RunData | None) -> list[Saved]:
    """The newest, the best and all others, the newest of them first."""
    if run is None:
        return []
    folder = run.folder / "policies"
    first = [Saved(n, folder / f) for n, f in (("Newest", "last.npz"), ("Best", "best.npz")) if (folder / f).exists()]
    numbered = run.policies()[::-1]
    if numbered and not (folder / "last.npz").exists():
        first.insert(0, Saved("Newest", numbered[0]))
    return first + [Saved(f"Update {int(p.stem):,}", p) for p in numbered]


def look_at_all(policy: Policy, observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean commands (or probabilities) and values for many observations at once, one per row."""
    x = policy._input(np.asarray(observations, np.float32))
    out = policy._run(policy._net, x, policy.activation)[-1]
    if policy.kind == "squashed":
        out = np.tanh(out)
    elif policy.kind == "categorical":
        e = np.exp(out - out.max(1, keepdims=True))
        out = e / e.sum(1, keepdims=True)
    if not policy.critic_layers():
        return out, np.full(len(x), np.nan)
    seen = np.concatenate([x, out], 1).astype(np.float32) if policy.critic_sees_action else x
    value = policy._run(policy._critic, seen, policy.critic_activation)[-1][:, 0]
    return out, value * policy.value_spread + policy.value_mean


@dataclass
class Steps:
    """What happened step by step, in a recorded episode or just now, and what follows from it."""

    task: dict
    observations: np.ndarray  # (T, O), before the action of the same row
    actions: np.ndarray  # (T, A), or (T,) if discrete
    means: np.ndarray  # or the probabilities
    spreads: np.ndarray
    weighted: np.ndarray  # reward (T, R), with the weights
    values: np.ndarray
    states: np.ndarray
    signals: np.ndarray
    signal_names: list[str]
    failed: np.ndarray  # (T,) bool: nothing came after this step
    stopped: np.ndarray  # (T,) bool: an episode ended here, for whatever reason
    discount: float
    version: int = 0

    def __post_init__(self):
        self.dt = 1.0 / (self.task.get("steps_per_second") or 50)
        self.discrete = bool(self.task.get("discrete"))
        self.reward_names, self.observation_names, self.action_names = ([x["name"] for x in self.task.get(k, [])] for k in ("rewards", "observations", "actions"))
        self.known = bool(np.isfinite(self.values).any())
        self._follow_up()

    def __len__(self) -> int:
        return len(self.weighted)

    def _follow_up(self, smoothing: float = 0.95) -> None:
        """What really came is the discounted sum of the rewards. Where time was up or the steps end, the critic's last value stands for what would have come."""
        n, value = len(self), np.nan_to_num(np.asarray(self.values, float))
        reward = np.asarray(self.weighted, float).sum(1)
        stop = self.stopped.copy()
        if n:
            stop[-1] = True
        after = np.where(self.failed, 0.0, np.where(stop, value, np.append(value[1:], 0.0)))
        self.surprise = reward + self.discount * after - value  # better (+) or worse (-) than expected, for each step
        came, advantage, g, a = [0.0] * n, [0.0] * n, 0.0, 0.0
        r, s, e, z, d = reward.tolist(), self.surprise.tolist(), after.tolist(), stop.tolist(), self.discount
        for t in range(n - 1, -1, -1):
            if z[t]:
                g, a = e[t], 0.0
            came[t] = g = r[t] + d * g
            advantage[t] = a = s[t] + d * smoothing * a
        self.came, self.advantage = np.array(came), np.array(advantage)

    def surprises(self, most: int = 8, apart: float = 0.4) -> list[int]:
        """The moments with the largest surprise of the critic, at least `apart` seconds from each other, in the order of time."""
        if not self.known:
            return []
        left, found, reach = np.abs(self.surprise), [], max(int(apart / self.dt), 1)
        while len(found) < most and len(left) and left.max() > 0:
            t = int(left.argmax())
            found.append(t)
            left[max(t - reach, 0) : t + reach + 1] = 0
        return sorted(found)


def discount(run: RunData) -> float:
    return float(run.config.get("method", {}).get("settings", {}).get("discount") or run.task.get("discount", 0.99))


def weights(run: RunData, update: int | None = None) -> np.ndarray:
    """Of the reward terms, now or at an update."""
    found = dict(run.config.get("rewards", {}))
    for change in reversed(run.changes) if update is not None else ():
        for what, pair in change.get("what", {}).items():
            if change.get("update", 0) > update and what.startswith("rewards/") and isinstance(pair, list) and isinstance(pair[0], (int, float)):
                found[what.removeprefix("rewards/").removesuffix("/weight")] = pair[0]
    return np.array([found.get(r["name"], r["weight"]) for r in run.task.get("rewards", [])], float)


def recording(path: Path, run: RunData) -> Steps:
    with np.load(path, allow_pickle=False) as f:
        a = {n: f[n] for n in f.files}
    stopped = np.zeros(len(a["rewards"]), bool)
    stopped[-1:] = True
    return Steps(run.task, a["observations"], a["actions"], a["means"], a["spreads"], a["rewards"] * weights(run, int(a["version"])), a["values"].astype(float), a["states"],
                 a["signals"], [str(n) for n in a["signal_names"]], stopped & bool(str(a["ended"])), stopped, discount(run), int(a["version"]))


def contacts(names: list[str], values: np.ndarray, others: list[str], other_values: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Which feet are on the ground, (T, feet) as bool: from signals or observations with "contact" in their name."""
    for n, v in ((names, values), (others, other_values)):
        found = [i for i, name in enumerate(n) if "contact" in name.lower()]
        binary = [i for i in found if "binary" in n[i].lower()]
        found = binary or found
        if found and len(v):
            some = np.asarray(v)[:, found]
            return [n[i] for i in found], some > (0 if some.min() < 0 else 1e-3)
    return [], np.zeros((len(values), 0), bool)
