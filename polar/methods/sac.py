"""SAC, soft actor-critic, and what it shares with TD3: learning from a replay memory."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from polar.api import Fragment, Metric, Setting, TaskInfo, Term
from polar.losses import Batch
from polar.methods.base import Method, Normaliser, clean, common_terms, copied, explained_variance, layer_sizes, network, network_settings, numbers, put_numbers, teacher_settings
from polar.policy import HALF_LOG_2PI, Policy


class Memory:
    """The last steps. When it is full, new ones take the place of the oldest."""

    def __init__(self, size: int):
        self.size, self.count, self.at = size, 0, 0
        self.data: dict[str, torch.Tensor] = {}

    def add(self, steps: dict[str, torch.Tensor]) -> None:
        n = len(steps["rewards"])
        if n > self.size:
            steps, n = {k: v[-self.size:] for k, v in steps.items()}, self.size
        for k, v in steps.items():
            if k not in self.data:
                self.data[k] = torch.zeros((self.size, *v.shape[1:]), dtype=v.dtype)
        where = (torch.arange(n) + self.at) % self.size
        for k in self.data:
            self.data[k][where] = steps[k]
        self.at, self.count = (self.at + n) % self.size, min(self.count + n, self.size)

    def state(self) -> dict:
        return {"count": self.count, "at": self.at, "data": {k: v[: self.count].clone() for k, v in self.data.items()}}

    def load(self, state: dict) -> None:
        if state["count"] > self.size:
            raise ValueError("The saved replay memory is larger than the setting allows.")
        self.count, self.at, self.data = state["count"], state["at"] % self.size, {}
        for k, v in state["data"].items():
            self.data[k] = torch.zeros((self.size, *v.shape[1:]), dtype=v.dtype)
            self.data[k][: self.count] = v


class OffPolicy(Method):
    """Shared by SAC and TD3: replay memory, two critics Q(s, a) with slow copies, and a policy that goes where Q is high."""

    HEAD = False  # whether the policy gives its own spread
    EVERY = 1  # the policy learns in every ... step of the critics
    KINDS = ("squashed",)

    @classmethod
    def fits(cls, info: TaskInfo) -> str:
        return f"{cls.name} needs continuous actions, but this task has a list of {len(info.actions)} actions to choose from." if info.discrete else ""

    @classmethod
    def settings_for(cls, info: TaskInfo) -> list[Setting]:
        return [
            Setting("steps_per_update", "whole", 250, "Steps between two rounds of learning. Small, because old steps are used again anyway.", 1, 100_000, group="Data"),
            Setting("updates_per_step", "number", 1.0, "Changes of the networks for each new step. More learns from fewer steps, but takes longer and can make the critics too optimistic.", 0.01, 20.0, group="Data"),
            Setting("minibatch", "whole", 256, "Steps from the memory for one change of the networks.", 8, 10_000, group="Data"),
            Setting("memory", "whole", 200_000, "Steps that are remembered. The oldest are forgotten first.", 1000, 5_000_000, live=False, group="Data"),
            Setting("random_steps", "whole", 2000, "Steps with random commands at the start, to see a bit of everything. Left out after copying a teacher.", 0, 1_000_000, live=False, group="Exploration"),
            Setting("critics_first", "whole", 5000, "Steps after copying a teacher, or after a start from the policy of another run, in which only the critics learn. They have to find out what other commands lead to, before the policy may follow them.", 0, 1_000_000, live=False, group="Start"),
            Setting("learning_rate", "number", 3e-4, "Size of the changes of the policy. If the commands stick to their limits, use less.", 1e-6, 1e-1, group="Learning"),
            Setting("critic_learning_rate", "number", 1e-3, "The same for the critics. They have to be quicker than the policy. If the Q-values run away, use less.", 1e-6, 1e-1, group="Learning"),
            Setting("target_rate", "number", 0.02, "How fast the slow copies of the critics follow. Smaller is steadier.", 1e-4, 1.0, group="Learning"),
            Setting("discount", "number", info.discount, "How much a reward counts one step later. 0.99 at 50 steps per second looks about 2 seconds ahead.", 0.0, 0.9999, group="Return"),
        ] + network_settings("64 64", "relu") + teacher_settings(info)

    @classmethod
    def terms_for(cls, info: TaskInfo) -> list[Term]:
        # The teacher is on from the start: without it, the policy follows the critics to commands that nobody has tried.
        # Measured with 24 joints: weight 1 loses the gait, 10 keeps it roughly, 100 hardly lets it change.
        return [
            Term("policy", 1.0, "Moves the commands to where the critics expect a higher return. Has no goal value; look at the return."),
            Term("critics", 1.0, "How wrong the critics are about reward plus what follows, squared and in their own scale. Usually small and steady; a steady rise means that they run away: smaller learning rate."),
        ] + [replace(t, weight=30.0, on=info.has_teacher) if t.name == "teacher" else t for t in common_terms(info)]

    @classmethod
    def metrics_for(cls, info: TaskInfo) -> list[Metric]:
        found = [
            Metric("Q-values", "Critic", "Mean of what the critics expect for steps from the memory. Should settle near the return that is reached. Growing without end means overestimation: smaller learning rate, or fewer updates per step."),
            Metric("expected return", "Critic", "What the critic expected for the newest steps, to compare with the actual return."),
            Metric("actual return", "Critic", "Discounted return that followed these steps. Expected far above actual: overestimation."),
            Metric("explained variance", "Critic", "How much of the differences between returns the critic foresees. 1 is perfect, below 0 is worse than a constant.", 0.5, 1.0),
            Metric("critics apart", "Critic", "Mean difference between the two critics, in units of the return: how unsure they are. The lower of the two counts."),
            Metric("spread", "Policy", "Exploration: mean standard deviation of the commands, in the range -1 to 1."),
            Metric("commands at the limit", "Policy", "Share of the commands beyond 0.95 of their range. Often near 1 means that the policy only switches between extremes: more weight for jerky commands, or a lower learning rate.", 0.0, 0.3),
            Metric("memory filled", "Data", "Share of the replay memory in use.", 0.0, 1.0),
            Metric("reward per step", "Data", "Mean weighted reward for a step."),
            Metric("time to learn", "Data", "Seconds for the calculation of this update.", unit="s"),
            Metric("gradient", "Gradients", "Size of the gradient of the policy. Single peaks are harmless, a steady rise is not."),
            Metric("gradient of the critic", "Gradients", "The same for the two critics."),
        ]
        if info.has_teacher:
            found += [Metric("distance to the teacher", "Policy", "Typical distance between the commands and those of the starting gait, in the range -1 to 1."),
                      Metric("largest distance to the teacher", "Policy", "The same for the joint that is furthest off."),
                      Metric("loss: teacher before", "Loss", "Distance to the teacher before copying, to compare. Only for the start.")]
        return found

    def __init__(self, info: TaskInfo, settings: dict | None = None, losses: dict | None = None, reward_weights: dict | None = None, seed: int = 0):
        super().__init__(info, settings, losses, reward_weights, seed)
        s, inputs, outputs = self.settings, len(info.observations), len(info.actions)
        hidden, act = layer_sizes(s["policy_layers"]), s["activation"]
        self.nets = nn.ModuleDict({"actor": network([inputs, *hidden, outputs], act, self.random, 0.01)})
        if self.HEAD:
            self.nets["head"] = network([hidden[-1], outputs], act, self.random, 0.01)
        for name in ("critic 1", "critic 2"):
            self.nets[name] = network([inputs + outputs, *layer_sizes(s["critic_layers"]), 1], act, self.random, 1.0)
        for name in list(self.nets):
            if name != "head":
                self.nets[f"slow {name}"] = network([m.in_features for m in self.nets[name] if isinstance(m, nn.Linear)] + [self.nets[name][-1].out_features], act, self.random, 1.0)
                self.nets[f"slow {name}"].load_state_dict(self.nets[name].state_dict())
                self.nets[f"slow {name}"].requires_grad_(False)
        self.memory = Memory(s["memory"])
        self.seen = Normaliser(inputs)
        self.value_mean, self.value_spread = 0.0, 1.0
        self.possible = (-math.inf, math.inf)
        self.learning, self.changes = False, 0  # whether the random steps are over; changes of the networks up to now
        self.policy_from = 0  # the policy only learns after this many changes of the critics
        self.scale_known = True  # False after a start from a policy without critics that fit
        self._new_optimisers()

    @property
    def resting(self) -> bool:
        return self.learning and self.changes < self.policy_from

    # --- networks ---

    def _policy_weights(self) -> list[nn.Parameter]:
        return [*self.nets["actor"].parameters(), *(self.nets["head"].parameters() if self.HEAD else [])]

    def _critic_weights(self) -> list[nn.Parameter]:
        return [*self.nets["critic 1"].parameters(), *self.nets["critic 2"].parameters()]

    def _new_optimisers(self) -> None:
        self.optimisers = {"policy": torch.optim.Adam(self._policy_weights()), "critics": torch.optim.Adam(self._critic_weights())}

    def _see(self, x: torch.Tensor) -> torch.Tensor:
        return self.seen(x) if self.settings["normalise"] else x

    def _means(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.nets["actor"](self._see(observations)))

    def _q(self, seen: torch.Tensor, actions: torch.Tensor, slow: str = "") -> tuple[torch.Tensor, torch.Tensor]:
        """What both critics say, in their own scale."""
        x = torch.cat([seen, actions], 1)
        return self.nets[f"{slow}critic 1"](x)[:, 0], self.nets[f"{slow}critic 2"](x)[:, 0]

    def _policy(self, **more) -> Policy:
        info, act = self.info, self.settings["activation"]
        return Policy("squashed", [c.name for c in info.observations], [c.name for c in info.actions], info.states, self.version, layers=numbers(self.nets["actor"]), activation=act,
                      mean_seen=self.seen.mean_used.numpy().copy(), spread_seen=self.seen.spread_used.numpy().copy(), critic=numbers(self.nets["critic 1"]), critic_activation=act,
                      critic_sees_action=True, value_mean=self.value_mean, value_spread=self.value_spread, random=not self.learning and self.settings["random_steps"] > 0, **more)

    # --- given by SAC and TD3 ---

    def _follows(self, seen: torch.Tensor) -> torch.Tensor:
        """What the slow critics expect after a step, in units of the return."""
        raise NotImplementedError

    def _present(self, about: dict, seen: torch.Tensor) -> Batch:
        """The steps as the present policy would act."""
        raise NotImplementedError

    def _policy_part(self, batch: Batch) -> torch.Tensor:
        raise NotImplementedError

    def _after(self, batch: Batch) -> None:
        """After each change of the policy."""

    # --- learning ---

    def _scale_values(self, wanted: torch.Tensor, share: float) -> None:
        """The critics learn values with about mean 0 and spread 1. Their last layers are adapted, so that what they say stays the same."""
        old_mean, old_spread = self.value_mean, self.value_spread
        self.value_mean += share * (float(wanted.mean()) - old_mean)
        self.value_spread += share * (max(float(wanted.std()), 1e-3 * abs(self.value_mean), 1e-6) - old_spread)
        with torch.no_grad():
            for name in ("critic 1", "critic 2", "slow critic 1", "slow critic 2"):
                last = self.nets[name][-1]
                last.weight *= old_spread / self.value_spread
                last.bias.copy_((last.bias * old_spread + old_mean - self.value_mean) / self.value_spread)

    def _wanted_values(self, i: torch.Tensor) -> torch.Tensor:
        """Reward plus what follows, in units of the return. After a timeout the robot could have gone on, so something follows."""
        d = self.memory.data
        with torch.no_grad():
            return self._weighted(d["rewards"][i]) + self.settings["discount"] * ~d["ended"][i] * self._follows(self._see(d["next_observations"][i]))

    def _possible(self) -> tuple[float, float]:
        """No return can be lower or higher than if the worst or best reward in the memory came forever."""
        rewards = self._weighted(self.memory.data["rewards"][: self.memory.count])
        rest = max(1 - self.settings["discount"], 1e-4)
        return min(float(rewards.min()), 0) / rest, max(float(rewards.max()), 0) / rest

    def _lower_of_both(self, seen: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """What the more careful of the slow critics says, in units of the return. Kept inside of what is possible, so that errors cannot feed themselves."""
        return (torch.min(*self._q(seen, actions, "slow ")) * self.value_spread + self.value_mean).clamp(*self.possible)

    def _pick(self) -> torch.Tensor:
        return torch.randint(self.memory.count, (self.settings["minibatch"],), generator=self.random)

    def _learn(self, sums: dict[str, list[float]], pulls: dict[str, float]) -> None:
        """One change of the critics, and in every EVERY-th step one of the policy."""
        s, d, i = self.settings, self.memory.data, self._pick()
        put = lambda name, value: sums.setdefault(name, []).append(float(value))
        seen = self._see(d["observations"][i])
        if self.losses["critics"]["on"]:
            wanted = (self._wanted_values(i) - self.value_mean) / self.value_spread
            q1, q2 = self._q(seen, d["actions"][i])
            wrong = ((q1 - wanted) ** 2).mean() + ((q2 - wanted) ** 2).mean()
            self.optimisers["critics"].zero_grad()
            (wrong * self.losses["critics"]["weight"]).backward()
            size = nn.utils.clip_grad_norm_(self._critic_weights(), 10.0)
            if torch.isfinite(size):
                self.optimisers["critics"].step()
            put("loss: critics", wrong.detach())
            put("gradient of the critic", size)
            put("Q-values", q1.detach().mean() * self.value_spread + self.value_mean)
            put("critics apart", (q1 - q2).detach().abs().mean() * self.value_spread)
            pulls.setdefault("critics", float(size))
        self.changes += 1
        if self.changes % self.EVERY == 0 and self.changes > self.policy_from:
            critics = self._critic_weights()
            for p in critics:
                p.requires_grad_(False)
            batch = self._present(self._about(d, i), seen)
            parts = self._parts(batch, {"policy": self._policy_part, "critics": lambda _: torch.zeros(())})
            parts.pop("critics", None)
            weights = self._policy_weights()
            if "policy" not in pulls:
                pulls |= {"policy": 0.0} | self._pulls(parts, weights)
            total = self._total(parts)
            if total.requires_grad:
                self.optimisers["policy"].zero_grad()
                total.backward()
                size = nn.utils.clip_grad_norm_(weights, 10.0)
                if torch.isfinite(size):
                    self.optimisers["policy"].step()
                    put("gradient", size)
                else:
                    self._pulls(self._parts(self._present(self._about(d, i), seen), {"policy": self._policy_part, "critics": lambda _: torch.zeros(())}), weights)
            for p in critics:
                p.requires_grad_(True)
            for name, value in parts.items():
                put(f"loss: {name}", value.detach())
            put("commands at the limit", (batch.means.detach().abs() > 0.95).float().mean())
            if batch.spreads is not None:
                put("spread", batch.spreads.detach().mean())
            self._after(batch)
        with torch.no_grad():
            for name in self.nets:
                if f"slow {name}" in self.nets:
                    torch._foreach_lerp_(list(self.nets[f"slow {name}"].parameters()), list(self.nets[name].parameters()), s["target_rate"])

    def update(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        began, s = time.perf_counter(), self.settings
        self._begin()
        data = self._gather(fragments)
        self._find_mirror(data)
        n = len(data["rewards"])
        self.steps += n
        self._remember(data)
        rewards = self._weighted(data["rewards"]).double().numpy()
        found = {"memory filled": self.memory.count / self.memory.size, "reward per step": float(rewards.mean())}
        if not self.learning and self.memory.count >= min(max(s["random_steps"], 1), self.memory.size):
            self.learning = True
            if s["normalise"] and self.seen.count == 0:  # stays like this, because the memory outlives every policy
                self.seen.add(self.memory.data["observations"][: self.memory.count])
            self.scale_known = False
        if self.learning and not self.scale_known:
            self._scale_values(self._weighted(self.memory.data["rewards"][: self.memory.count]), 1.0)
            self.scale_known = True
        if self.learning:
            found |= self._compare(fragments, data, rewards)
            self.optimisers["policy"].param_groups[0]["lr"] = s["learning_rate"]
            self.optimisers["critics"].param_groups[0]["lr"] = s["critic_learning_rate"]
            self.possible = self._possible()
            self._scale_values(self._wanted_values(torch.randint(self.memory.count, (1024,), generator=self.random)), 0.05)
            sums: dict[str, list[float]] = {}
            pulls: dict[str, float] = {}
            for _ in range(max(1, round(n * s["updates_per_step"]))):
                self._learn(sums, pulls)
            found |= {name: float(np.mean(v)) for name, v in sums.items()} | {f"gradient: {name}": v for name, v in pulls.items()} | self._more()
            if "teacher" in data:
                found |= self._distance(data)
        self.version += 1
        return clean(found | {"time to learn": time.perf_counter() - began})

    def _remember(self, data: dict[str, torch.Tensor]) -> None:
        self.memory.add({k: data[k] for k in ("observations", "next_observations", "actions", "rewards", "ended", "teacher") if k in data})

    def _more(self) -> dict[str, float]:
        return {}

    def _compare(self, fragments: Sequence[Fragment], data: dict[str, torch.Tensor], rewards: np.ndarray) -> dict[str, float]:
        """What the critic expected for the newest steps, and what came."""
        expected, expected_next = self._compare_values(data)
        reached = self._advantages(fragments, rewards, expected, expected_next, 1.0) + expected
        return {"expected return": float(expected.mean()), "actual return": float(reached.mean()), "explained variance": explained_variance(expected, reached)}

    def _distance(self, data: dict[str, torch.Tensor], i: torch.Tensor | slice = slice(None)) -> dict[str, float]:
        with torch.no_grad():
            each = ((self._means(data["observations"][i]) - data["teacher"][i]) ** 2).mean(0).sqrt()
        return {"distance to the teacher": float((each**2).mean().sqrt()), "largest distance to the teacher": float(each.max())}

    def pretrain(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        """The policy learns to answer like the teacher, the critics learn the returns that this gait reaches, and the steps go into the memory."""
        s, data = self.settings, self._gather(fragments)
        if "teacher" not in data:
            raise ValueError("There is nothing to copy: these steps have no teacher.")
        self._begin()
        self._find_mirror(data)
        self._remember(data)
        if s["normalise"] and self.seen.count == 0:
            self.seen.add(data["observations"])
        order = torch.randperm(len(data["rewards"]), generator=self.random)
        aside, learn = order[: len(order) // 10], order[len(order) // 10:]
        batches = lambda which: which[torch.randperm(len(which), generator=self.random)].split(256)
        miss = lambda i: ((self._means(data["observations"][i]) - data["teacher"][i]) ** 2).mean()
        with torch.no_grad():
            before = float(miss(aside))
        optimiser = torch.optim.Adam(self.nets["actor"].parameters(), lr=1e-3)
        falling = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, s["pretrain_epochs"], eta_min=3e-5)
        for _ in range(s["pretrain_epochs"]):
            for i in batches(learn):
                optimiser.zero_grad()
                miss(i).backward()
                optimiser.step()
            falling.step()

        rewards, seen = self._weighted(data["rewards"]).double().numpy(), self._see(data["observations"])
        optimiser = torch.optim.Adam(self._critic_weights(), lr=1e-3)
        for _ in range(5):
            expected = self._compare_values(data)
            returns = torch.from_numpy(self._advantages(fragments, rewards, *expected, 1.0) + expected[0]).float()
            self._scale_values(returns, 1.0)
            wanted = (returns - self.value_mean) / self.value_spread
            for _ in range(10):
                for i in batches(order):
                    optimiser.zero_grad()
                    sum(((q - wanted[i]) ** 2).mean() for q in self._q(seen[i], data["actions"][i])).backward()
                    optimiser.step()
        for name in self.nets:
            if f"slow {name}" in self.nets:
                self.nets[f"slow {name}"].load_state_dict(self.nets[name].state_dict())
        self._new_optimisers()
        self._start_spread()
        self.learning, self.policy_from = True, self.changes + round(s["critics_first"] * s["updates_per_step"])
        self.version += 1
        with torch.no_grad():
            after = float(miss(aside))
        return clean({"loss: teacher": after, "loss: teacher before": before} | self._distance(data, aside) | self._compare(fragments, data, rewards))

    def _compare_values(self, data: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        """What the first critic says for these steps and for what followed them if the teacher goes on."""
        with torch.no_grad():
            say = lambda x, a: self._q(self._see(x), a)[0].double().numpy() * self.value_spread + self.value_mean
            return say(data["observations"], data["actions"]), say(data["next_observations"], self._means(data["next_observations"]))

    def _start_spread(self) -> None:
        """Exploration small enough not to destroy the copied gait."""

    # --- starting from a policy ---

    @classmethod
    def more_from(cls, state: dict, policy: Policy) -> dict | None:
        """Both critics and their slow copies. The file of a policy has only the first critic."""
        nets = state["nets"]
        own = [nets[n].numpy() for n in nets if n.startswith("actor.")]
        has = [a for w, b in policy.layers() for a in (w.T, b)]
        if len(own) != len(has) or not all(np.array_equal(a, b) for a, b in zip(own, has)):
            return None
        return copied({"nets": {n: v for n, v in nets.items() if "critic" in n}, "values": state["values"]} | {n: state[n] for n in ("log_temperature",) if n in state})

    def unfit(self, policy: Policy) -> str:
        if why := super().unfit(policy) or self._unfit_network(policy):
            return why
        return "" if self.HEAD == (policy._spread_head is not None) else f"{self.name} cannot go on with this policy, because it was learned by another method."

    def start_from(self, policy: Policy, exploration: float | None = None, rate: float | None = None, steps: int = 0, more: dict | None = None) -> None:
        if why := self.unfit(policy):
            raise ValueError(why)
        put_numbers(self.nets["actor"], policy.layers())
        if self.HEAD:
            put_numbers(self.nets["head"], [policy._spread_head])
        if self.settings["normalise"]:
            self.seen.like(policy, max(steps, 20_000))
        own = self.nets.state_dict()
        if more and any(own[n].shape != v.shape for n, v in more["nets"].items()):
            more = None
        if more:
            self.nets.load_state_dict(own | more["nets"])
            self.value_mean, self.value_spread = more["values"]
        elif policy.critic_activation == self.settings["activation"] and all(put_numbers(self.nets[n], policy.critic_layers()) for n in ("critic 1", "critic 2")):
            self.value_mean, self.value_spread = policy.value_mean, policy.value_spread
            with torch.no_grad():  # two equal critics would stay equal, and the lower of both would say nothing
                for p in self.nets["critic 2"].parameters():
                    p += 0.05 * p.std(correction=0) * torch.randn(p.shape, generator=self.random)
        else:
            self.scale_known = False
        for name in self.nets:
            if f"slow {name}" in self.nets and not (more and "critic" in name):
                self.nets[f"slow {name}"].load_state_dict(self.nets[name].state_dict())
        self._new_optimisers()
        self.learning, self.policy_from = True, self.changes + round(self.settings["critics_first"] * self.settings["updates_per_step"])

    # --- saving ---

    def state(self) -> dict:
        return super().state() | {"nets": {k: v.clone() for k, v in self.nets.state_dict().items()}, "optimisers": {k: copied(o.state_dict()) for k, o in self.optimisers.items()},
                                  "memory": self.memory.state(), "seen": self.seen.state(), "values": [self.value_mean, self.value_spread], "learning": self.learning, "scale_known": self.scale_known, "changes": self.changes, "policy_from": self.policy_from}

    def load(self, state: dict) -> None:
        super().load(state)
        try:
            self.nets.load_state_dict(state["nets"])
        except RuntimeError as e:
            raise ValueError("The saved networks have other sizes than the settings say.") from e
        self._new_optimisers()
        for name, optimiser in self.optimisers.items():
            optimiser.load_state_dict(copied(state["optimisers"][name]))
        self.memory.load(state["memory"])
        self.seen.load(state["seen"])
        (self.value_mean, self.value_spread), self.learning, self.changes, self.policy_from = state["values"], state["learning"], state["changes"], state["policy_from"]
        self.scale_known = state.get("scale_known", True)


class SAC(OffPolicy):
    name = "SAC"
    text = ("Remembers all steps and learns from each of them many times. Two critics say how good a command is in a situation; the policy goes where they expect more, "
            "but stays as undecided as it can afford. Needs far fewer steps than PPO, but more calculation for each, and it is less steady.")
    HEAD = True

    @classmethod
    def settings_for(cls, info: TaskInfo) -> list[Setting]:
        return super().settings_for(info) + [
            Setting("entropy_goal", "number", -1.0, "How undecided the policy should stay, for each command. -1 is a spread of about 0.1; larger explores more.", -5.0, 0.7, group="Exploration"),
            Setting("spread_after_teacher", "number", 0.1, "Exploration after copying the starting gait.", 0.007, 1.0, live=False, group="Exploration"),
        ]

    @classmethod
    def metrics_for(cls, info: TaskInfo) -> list[Metric]:
        return super().metrics_for(info) + [
            Metric("entropy", "Policy", "How undecided the policy is, summed over all commands. Settles near the goal times the number of commands."),
            Metric("temperature", "Policy", "What exploration is worth compared with the return. It sets itself. If it grows and grows, the policy cannot reach the entropy goal."),
        ]

    def _new_optimisers(self) -> None:
        super()._new_optimisers()
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.1)))
        self.optimisers["temperature"] = torch.optim.Adam([self.log_temperature], lr=1e-3)

    def policy(self) -> Policy:
        return self._policy(spread_head=numbers(self.nets["head"])[0])

    def _draw(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mean, spread, one command with exploration, and the logarithm of its probability."""
        hidden = self.nets["actor"][:-1](seen)
        inner, log = self.nets["actor"][-1](hidden), self.nets["head"](hidden).clamp(-5, 2)
        z = torch.randn(inner.shape, generator=self.random)
        action = torch.tanh(inner + log.exp() * z)
        log_prob = (-0.5 * z**2 - log - HALF_LOG_2PI - torch.log(1 - action**2 + 1e-6)).sum(-1)
        mean = torch.tanh(inner)
        return mean, log.exp() * (1 - mean**2), action, log_prob

    def _follows(self, seen: torch.Tensor) -> torch.Tensor:
        _, _, action, log_prob = self._draw(seen)
        return self._lower_of_both(seen, action) - self.log_temperature.exp() * log_prob * self.value_spread

    def _present(self, about: dict, seen: torch.Tensor) -> Batch:
        mean, spread, action, log_prob = self._draw(seen)
        return Batch(means=mean, spreads=spread, log_probs=log_prob, entropies=-log_prob, values=torch.min(*self._q(seen, action)), policy=self._means,
                     weights=[m.weight for m in self.nets["actor"] if isinstance(m, nn.Linear)] + [self.nets["head"][0].weight], **about)

    def _policy_part(self, batch: Batch) -> torch.Tensor:
        return (self.log_temperature.detach().exp() * batch.log_probs - batch.values).mean()

    def _after(self, batch: Batch) -> None:
        goal = self.settings["entropy_goal"] * len(self.info.actions)
        self._entropy = float(batch.entropies.detach().mean())
        self.optimisers["temperature"].zero_grad()
        (self.log_temperature * (self._entropy - goal)).backward()
        self.optimisers["temperature"].step()

    def _more(self) -> dict[str, float]:
        return {"entropy": getattr(self, "_entropy", math.nan), "temperature": float(self.log_temperature.detach().exp()) * self.value_spread}

    def _start_spread(self) -> None:
        with torch.no_grad():
            self.nets["head"][0].weight.zero_()
            self.nets["head"][0].bias.fill_(math.log(self.settings["spread_after_teacher"]))
            self.log_temperature.fill_(math.log(0.01))

    def start_from(self, policy: Policy, exploration: float | None = None, rate: float | None = None, steps: int = 0, more: dict | None = None) -> None:
        super().start_from(policy, exploration, rate, steps, more)
        with torch.no_grad():
            self.log_temperature.copy_(more["log_temperature"] if more else torch.tensor(math.log(0.01)))
            if exploration is not None:
                self.nets["head"][0].weight.zero_()
                self.nets["head"][0].bias.fill_(math.log(exploration))

    def state(self) -> dict:
        return super().state() | {"log_temperature": self.log_temperature.detach().clone()}

    def load(self, state: dict) -> None:
        super().load(state)
        with torch.no_grad():
            self.log_temperature.copy_(state["log_temperature"])
