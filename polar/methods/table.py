"""Q-learning with a table: for each state and action one value, and p(a|s) from these values. Surprises are passed back over several steps."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import torch

from polar.api import Fragment, Metric, Setting, TaskInfo
from polar.methods.base import Method, clean, explained_variance
from polar.policy import Policy


def _difference(q: np.ndarray, visits: np.ndarray) -> float:
    """The usual difference between the actions of a state, weighted by how often it was visited."""
    often = visits.sum(1)
    return max(float((q.std(1) * often).sum() / max(often.sum(), 1)), 1e-9)


class QTable(Method):
    name = "Q-table"
    KINDS = ("table",)
    text = ("Learns one value for each action in each state: the return that follows. Better actions become more probable, first a little, later clearly. "
            "Nothing is hidden: the whole policy can be read as a table. Only for tasks with few states.")

    @classmethod
    def fits(cls, info: TaskInfo) -> str:
        if not info.discrete:
            return "A table needs a list of actions to choose from, but the actions of this task are continuous."
        return "" if info.states else "A table needs a list of states, but this task names none."

    @classmethod
    def settings_for(cls, info: TaskInfo) -> list[Setting]:
        return [
            Setting("steps_per_update", "whole", 250, "Steps before the table is changed. A small number, because the calculation is quick.", 1, 100_000, group="Data"),
            Setting("learning_rate", "number", 0.05, "How far a value moves towards what was just seen. The first visits of a state count more (one divided by their number). Smaller is steadier, larger forgets quicker.", 1e-4, 1.0, group="Learning"),
            Setting("discount", "number", info.discount, "How much a reward counts one step later.", 0.0, 1.0, group="Return"),
            Setting("look_back", "number", 0.97, "How far a surprise is passed back to earlier steps (lambda). 0 is plain Q-learning: only the step before learns from it. Larger values help much if each state holds many different situations.", 0.0, 1.0, group="Return"),
            Setting("next_action", "choice", "as the policy", "What is expected to follow a step. With \"the best\" it is Q-learning in the strict sense, which is often too optimistic; \"as the policy\" counts the exploration too (expected SARSA) and was clearly better for the pole.", choices=("as the policy", "the best"), group="Return"),
            Setting("temperature_start", "number", 2.0, "Exploration at the start. The unit is the usual difference between the actions of a state: at 1 an action that is better by this much is chosen about 2.7 times as often.", 0.001, 1000.0, group="Exploration"),
            Setting("temperature_end", "number", 0.1, "Exploration at the end. At 0.1 the best action is nearly always chosen.", 0.001, 1000.0, group="Exploration"),
            Setting("temperature_steps", "whole", 75_000, "Steps until the temperature has fallen from the first to the last value. If the return stands still early, take longer.", 1, 1_000_000_000, group="Exploration"),
        ]

    @classmethod
    def metrics_for(cls, info: TaskInfo) -> list[Metric]:
        return [
            Metric("loss: values", "Loss", "Mean squared difference between a value and what was just seen for it. Never becomes zero, because a state holds many slightly different situations."),
            Metric("change of the table", "Policy", "Mean change of the probabilities p(a|s) in this update, over the states that were visited. Falls when the policy settles."),
            Metric("entropy", "Policy", "How undecided the policy is in the states it visits. Highest at the start, falls with the temperature.", 0.0, math.log(max(len(info.actions), 2))),
            Metric("temperature", "Policy", "Exploration now, in units of the usual difference between the actions of a state."),
            Metric("Q-values", "Critic", "Mean value of the states that were visited. Should come close to the actual return."),
            Metric("expected return", "Critic", "What the table expected for these steps, to compare with the actual return."),
            Metric("actual return", "Critic", "Discounted return that followed these steps. Expected far above actual: overestimation, use a smaller learning rate."),
            Metric("explained variance", "Critic", "How much of the differences between returns the table foresees. 1 is perfect; with coarse states it stays well below.", 0.0, 1.0),
            Metric("states visited", "Data", "Share of all states that were visited at least once. Some may be impossible to reach.", 0.0, 1.0),
            Metric("reward per step", "Data", "Mean weighted reward for a step."),
            Metric("time to learn", "Data", "Seconds for the calculation of this update.", unit="s"),
        ]

    @classmethod
    def exploring_like(cls, policy: Policy, exploration: float | None, settings: dict) -> dict:
        """The temperature of a policy is in units of its values, the setting in those of the usual difference between actions."""
        now = policy.temperature / _difference(policy.q(), policy.visits()) if exploration is None else exploration
        now = min(max(float(f"{now:.4g}"), 0.001), 1000.0)
        return {"temperature_start": now, "temperature_end": min(now, settings["temperature_end"])}

    def start_from(self, policy: Policy, exploration: float | None = None, rate: float | None = None, steps: int = 0, more: dict | None = None) -> None:
        """How much it explores is in the settings, see exploring_like."""
        if why := self.unfit(policy):
            raise ValueError(why)
        self.q, self.visits = policy.q().copy(), policy.visits().copy()

    def __init__(self, info: TaskInfo, settings: dict | None = None, losses: dict | None = None, reward_weights: dict | None = None, seed: int = 0):
        super().__init__(info, settings, losses, reward_weights, seed)
        self.q = np.zeros((len(info.states), len(info.actions)))
        self.visits = np.zeros(self.q.shape, np.int64)

    def _temperature(self) -> float:
        """Falls evenly on a logarithmic scale."""
        s = self.settings
        share = min(self.steps / s["temperature_steps"], 1)
        return s["temperature_start"] ** (1 - share) * s["temperature_end"] ** share

    def policy(self) -> Policy:
        info = self.info
        return Policy("table", [c.name for c in info.observations], [c.name for c in info.actions], info.states, self.version, q_values=self.q.copy(), seen=self.visits.copy(),
                      temperature=self._temperature() * _difference(self.q, self.visits))

    def update(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        began, s, q = time.perf_counter(), self.settings, self.q
        self._begin()
        before = self.policy().table()
        join = lambda name: np.concatenate([np.asarray(getattr(f, name)) for f in fragments])
        states, next_states, actions, ended = join("states").astype(int), join("next_states").astype(int), join("actions").astype(int).reshape(-1), join("ended").astype(bool)
        if min(states.min(), next_states[~ended].min(initial=0)) < 0:
            raise ValueError("The task did not say in which state it was.")
        weights = np.array([self.reward_weights[t.name] for t in self.info.rewards])
        rewards = join("rewards").astype(float) @ weights
        value = (before * q).sum(1) if s["next_action"] == "as the policy" else q.max(1)
        expected = q[states, actions]
        base = value[states] if s["next_action"] == "as the policy" else expected
        reached = self._advantages(fragments, rewards, base, value[next_states], 1.0) + base
        wanted = self._advantages(fragments, rewards, base, value[next_states], s["look_back"]) + base
        for state, action, goal in zip(states.tolist(), actions.tolist(), wanted.tolist()):
            self.visits[state, action] += 1
            q[state, action] += max(s["learning_rate"], 1 / self.visits[state, action]) * (goal - q[state, action])
        self.steps += len(states)
        self.version += 1
        now, visited = self.policy().table(), np.unique(states)
        p = now[states]
        return clean({"loss: values": float(((wanted - expected) ** 2).mean()), "change of the table": float(np.abs(now - before)[visited].mean()), "entropy": float(-(p * np.log(np.maximum(p, 1e-12))).sum(1).mean()),
                      "temperature": self._temperature(), "Q-values": float((p * q[states]).sum(1).mean()), "expected return": float(expected.mean()), "actual return": float(reached.mean()),
                      "explained variance": explained_variance(expected, reached), "states visited": float((self.visits.sum(1) > 0).mean()), "reward per step": float(rewards.mean()),
                      "time to learn": time.perf_counter() - began})

    def state(self) -> dict:
        return super().state() | {"q": torch.from_numpy(self.q.copy()), "visits": torch.from_numpy(self.visits.copy())}

    def load(self, state: dict) -> None:
        super().load(state)
        if tuple(state["q"].shape) != self.q.shape:
            raise ValueError("The saved table has other states or actions than the task.")
        self.q, self.visits = state["q"].numpy().copy(), state["visits"].numpy().copy()
