"""PPO, proximal policy optimisation: many small, safe steps from fresh experience."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from polar.api import Fragment, Metric, Setting, TaskInfo, Term
from polar.losses import Batch, Mirror, beyond_the_range, find_mirror
from polar.methods.base import STEPS, Method, Normaliser, clean, common_terms, copied, explained_variance, joint_groups, layer_sizes, network, network_settings, numbers, put_numbers, share_sides, teacher_settings
from polar.policy import HALF_LOG_2PI, Policy


def clipped_policy(batch: Batch) -> torch.Tensor:
    ratio, clip = torch.exp(batch.log_probs - batch.old_log_probs), batch.settings["clip"]
    return -torch.min(ratio * batch.advantages, ratio.clamp(1 - clip, 1 + clip) * batch.advantages).mean()


def value_error(batch: Batch) -> torch.Tensor:
    return ((batch.values - batch.returns) ** 2).mean()


def less_entropy(batch: Batch) -> torch.Tensor:
    return -batch.entropies.mean()


def gaussian_kl(old_mean, old_log, mean, log) -> torch.Tensor:
    """How far a normal distribution moved, summed over the actions."""
    return (log - old_log + (torch.exp(2 * old_log) + (old_mean - mean) ** 2) / (2 * torch.exp(2 * log)) - 0.5).sum(-1)


class PPO(Method):
    name = "PPO"
    text = ("Collects steps with the present policy, sees which actions were better than the critic expected, and makes these more probable, "
            "but never moves far in one update. Robust, and the usual first choice for walking robots. Needs many steps, because it uses each of them for one update only.")
    PARTS = {"policy": clipped_policy, "value": value_error, "entropy": less_entropy, "beyond the range": beyond_the_range}
    RATES = (1e-5, 3e-3)  # borders if the learning rate follows the KL
    KINDS = ("gaussian", "categorical")
    WAITS, FORESEES = 5, 0.5  # a policy from another run rests for at most so many updates, until the critic explains so much of the returns

    @classmethod
    def settings_for(cls, info: TaskInfo) -> list[Setting]:
        few = info.discrete or len(info.actions) <= 2
        found = [
            Setting(**{**STEPS.__dict__, "standard": min(max(8 * info.max_steps, 2000), 8000), "text": "Steps that are collected with one policy before it is changed. Should hold several episodes. More is steadier but slower."}),
            Setting("minibatch", "whole", 1000 if len(info.actions) > 8 else 250, "Steps for one small change of the weights. All collected steps are split into such groups.", 16, 100_000, group="Data"),
            Setting("epochs", "whole", 10, "How often each step is used in one update. It stops earlier if the policy has moved too far.", 1, 100, group="Data"),
            Setting("learning_rate", "number", 3e-4, "Size of the changes of the policy, to begin with. If KL is always at its limit or the return collapses, use less.", 1e-6, 1e-1, group="Learning"),
            Setting("learning_rate_by_kl", "switch", True, "Makes the learning rate smaller when the policy moves too far in an update, and larger when it hardly moves.", group="Learning"),
            Setting("critic_learning_rate", "number", 1e-3, "The same for the critic. It may be larger, because the critic does not move the robot.", 1e-6, 1e-1, group="Learning"),
            Setting("clip", "number", 0.2, "How far the probability of an action may change before it has no more effect: 0.2 is 20 %.", 0.01, 1.0, group="Learning"),
            Setting("kl_limit", "number", 0.02, "How far the whole policy may move in one update (KL). Beyond that, only the critic goes on learning until the next steps are collected.", 1e-4, 1.0, group="Learning"),
            Setting("gradient_limit", "number", 0.5, "Larger gradients are cut down to this size, for policy and critic separately.", 0.01, 1000.0, group="Learning"),
            Setting("discount", "number", info.discount, "How much a reward counts one step later. 0.99 at 50 steps per second looks about 2 seconds ahead.", 0.0, 1.0, group="Return"),
            Setting("gae_lambda", "number", 0.95, "How far a surprise is passed back to earlier actions. 1 trusts only the rewards (much noise), 0 only the critic (wrong as long as it is bad).", 0.0, 1.0, group="Return"),
        ]
        if not info.discrete:
            found += [
                Setting("spread_start", "number", 0.5 if few else 0.2, "Exploration at the start: standard deviation of the commands, whose range is -1 to 1. With many joints small values are enough, because all of them move at once.", 0.001, 2.0, live=False, group="Exploration"),
                Setting("spread_after_teacher", "number", 0.2 if few else 0.1, "Exploration after copying the starting gait. Too much, and the noise destroys the gait before anything is learned.", 0.001, 2.0, live=False, group="Exploration"),
                Setting("spread_lowest", "number", 0.05, "Exploration never becomes smaller than this. Raise it during a run if the return stands still.", 0.001, 2.0, group="Exploration"),
                Setting("spread_memory", "number", 0.0, "How long chance pushes a joint in the same direction. At 0 it is new in every step, and a robot with slow or smoothed joints hardly moves by it. A few hundredths of a second already try out whole movements.", 0.0, 1.0, unit="s", group="Exploration"),
            ]
        if isinstance(find_mirror(info), Mirror):
            found.append(Setting("symmetric", "switch", info.mirrored is not None, "Left and right share their weights: a mirrored situation, half a step later, gets the mirrored commands. Half as many weights to learn, and every step teaches both sides. Switch it off if the robot shall limp, turn, or is not the same on both sides.", live=False, group="Networks", before=False))
        return found + network_settings() + teacher_settings(info)

    @classmethod
    def terms_for(cls, info: TaskInfo) -> list[Term]:
        found = [
            Term("policy", 1.0, "Makes actions that were better than expected more probable, but only up to the clip. Small and noisy around zero; its height says little about success."),
            Term("value", 1.0, "How wrong the critic is about the return, squared and in its own scale. Should fall and then stay low. It rises for a while when the policy finds something new."),
            Term("entropy", 0.01 if info.discrete else 0.0005, "Rewards exploration: minus the entropy. If the spread sinks to its lowest value early, give it more weight; if the spread grows and the return does not, less."),
        ]
        if not info.discrete:
            found.append(Term("beyond the range", 0.1, "Keeps commands inside of -1 to 1. Outside, the robot cannot follow and nothing is learned there. Zero most of the time."))
        return found + common_terms(info)

    @classmethod
    def metrics_for(cls, info: TaskInfo) -> list[Metric]:
        found = [
            Metric("KL", "Policy", "How far the policy moved in this update. Usual: 0.005 to 0.02. Always higher: smaller learning rate or fewer epochs. Near zero: larger learning rate.", 0.003, 0.03),
            Metric("clipped", "Policy", "Share of the steps where the policy moved further than the clip allows. Usual: 0.05 to 0.3. Higher: the updates are too large.", 0.03, 0.3),
            Metric("entropy", "Policy", "How undecided the policy is. Falls slowly while it learns. A sudden fall means that it stopped exploring: more weight for entropy. For continuous commands it may be negative."),
            Metric("epochs used", "Policy", "How often the steps were really used before the policy had moved to the KL limit. If it is 1 or 2 all the time, use a smaller learning rate.", 3, None),
            Metric("learning rate", "Policy", "The one used in this update for the policy."),
            Metric("explained variance", "Critic", "How much of the differences between returns the critic foresees. 1 is perfect, 0 is no better than a constant, below 0 is worse. Should rise above 0.5. If not: larger critic, more epochs, or it lacks an observation.", 0.5, 1.0),
            Metric("expected return", "Critic", "Mean of what the critic expected (discounted), to compare with the actual return."),
            Metric("actual return", "Critic", "Mean discounted return that was reached from the same steps. Expected far above actual: the critic is too optimistic, often after a change of the reward."),
            Metric("surprise", "Critic", "Spread of the advantages, in units of the reward: how different from expected the actions turned out. Near zero, nothing can be learned."),
            Metric("reward per step", "Data", "Mean weighted reward for a step."),
            Metric("time to learn", "Data", "Seconds for the calculation of this update.", unit="s"),
            Metric("gradient", "Gradients", "Size of the gradient of the policy before it is cut at the limit. Single peaks are harmless, a steady rise is not."),
            Metric("gradient of the critic", "Gradients", "The same for the critic."),
        ]
        if not info.discrete:
            found += [Metric(f"spread{which}", "Policy", text) for which, text in (("", "Exploration: mean standard deviation of all commands, in the range -1 to 1. Should fall slowly."), (": smallest", "The joint with the least exploration."), (": largest", "The joint with the most exploration. If it grows, this joint has little effect on the reward."))]
            found += [Metric(f"spread: {g}", "Policy", f"Exploration of {g}, mean of all legs.") for g in joint_groups([a.name for a in info.actions])]
        if info.has_teacher:
            found += [
                Metric("distance to the teacher", "Policy", "Typical distance between the commands and those of the starting gait, in the range -1 to 1. After copying below 0.05. Grows when the policy finds its own way."),
                Metric("largest distance to the teacher", "Policy", "The same for the joint that is furthest off."),
                Metric("loss: teacher before", "Loss", "Distance to the teacher before copying, to compare. Only for the start."),
            ]
        return found

    def __init__(self, info: TaskInfo, settings: dict | None = None, losses: dict | None = None, reward_weights: dict | None = None, seed: int = 0):
        super().__init__(info, settings, losses, reward_weights, seed)
        s, inputs, outputs = self.settings, len(info.observations), len(info.actions)
        self.actor = network([inputs, *layer_sizes(s["policy_layers"]), outputs], s["activation"], self.random, 0.01)
        self.critic = network([inputs, *layer_sizes(s["critic_layers"]), 1], s["activation"], self.random, 1.0)
        self.log_spread = None if info.discrete else nn.Parameter(torch.full((outputs,), math.log(s["spread_start"])))
        self._ties = []
        if s.get("symmetric"):
            self._ties = [share_sides(self.actor, self.mirror, True), share_sides(self.critic, self.mirror, False)]
            if self.log_spread is not None:
                self.log_spread.register_hook(lambda g: (g + g[self.mirror.action_from]) / 2)
        self.seen = Normaliser(inputs)
        self.value_mean, self.value_spread, self._values_known = 0.0, 1.0, False
        self.rate = s["learning_rate"]
        self.back_to = 0.0  # the learning rate that belongs to the policy it began with, until it is reached again
        self.waits = 0  # so many updates the policy may still rest while the critic learns
        self._new_optimiser()

    @property
    def resting(self) -> bool:
        return self.waits > 0

    def _new_optimiser(self) -> None:
        self.optimiser = torch.optim.Adam([{"params": self._policy_weights()}, {"params": list(self.critic.parameters())}], lr=self.rate, eps=1e-5)

    def _policy_weights(self) -> list[nn.Parameter]:
        return [*self.actor.parameters()] + ([] if self.log_spread is None else [self.log_spread])

    def _changed(self, settings: dict) -> None:
        if "learning_rate" in settings:
            self.rate, self.back_to = settings["learning_rate"], 0.0

    def policy(self) -> Policy:
        info = self.info
        return Policy("categorical" if info.discrete else "gaussian", [c.name for c in info.observations], [c.name for c in info.actions], info.states, self.version,
                      layers=numbers(self.actor), activation=self.settings["activation"], spread=None if info.discrete else self.log_spread.detach().exp().numpy().copy(),
                      mean_seen=self.seen.mean_used.numpy().copy(), spread_seen=self.seen.spread_used.numpy().copy(),
                      critic=numbers(self.critic), critic_activation=self.settings["activation"], value_mean=self.value_mean, value_spread=self.value_spread,
                      memory=math.exp(-1 / (info.steps_per_second * s)) if (s := self.settings.get("spread_memory", 0.0)) > 0 else 0.0)

    def _both_sides(self, observations: torch.Tensor) -> torch.Tensor:
        """With the mirrored ones, so that mean and spread are the same on both sides."""
        return torch.cat([observations, self.mirror.observations(observations)]) if self._ties else observations

    def _tie(self) -> None:
        for tie in self._ties:
            tie()

    # --- what the networks say ---

    def _see(self, x: torch.Tensor) -> torch.Tensor:
        return self.seen(x) if self.settings["normalise"] else x

    def _means(self, observations: torch.Tensor) -> torch.Tensor:
        """Mean commands, or probabilities."""
        out = self.actor(self._see(observations))
        return out.softmax(-1) if self.info.discrete else out

    def _log_probs(self, out: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.info.discrete:
            return out.log_softmax(-1).gather(1, actions[:, None])[:, 0]
        return (-0.5 * ((actions - out) * torch.exp(-self.log_spread)) ** 2 - self.log_spread - HALF_LOG_2PI).sum(-1)

    def _entropies(self, out: torch.Tensor) -> torch.Tensor:
        if self.info.discrete:
            logs = out.log_softmax(-1)
            return -(logs.exp() * logs).sum(-1)
        return (self.log_spread + 0.5 + HALF_LOG_2PI).sum().expand(len(out))

    def _kl(self, old: torch.Tensor, old_log: torch.Tensor | None, out: torch.Tensor) -> torch.Tensor:
        if self.info.discrete:
            a, b = old.log_softmax(-1), out.log_softmax(-1)
            return (a.exp() * (a - b)).sum(-1)
        return gaussian_kl(old, old_log, out, self.log_spread)

    def _batch(self, data: dict[str, torch.Tensor], i: torch.Tensor, out: torch.Tensor | None = None) -> Batch:
        x = data["seen"][i]
        out = self.actor(x) if out is None else out
        return Batch(means=out.softmax(-1) if self.info.discrete else out, spreads=None if self.info.discrete else self.log_spread.exp().expand_as(out),
                     log_probs=self._log_probs(out, data["actions"][i]), old_log_probs=data["log_probs"][i], entropies=self._entropies(out),
                     values=self.critic(x)[:, 0], returns=data["returns"][i], advantages=data["advantages"][i],
                     weights=[m.weight for m in self.actor if isinstance(m, nn.Linear)], policy=self._means, **self._about(data, i))

    # --- learning ---

    def _scale_values(self, returns: np.ndarray) -> None:
        """The critic learns returns with mean 0 and spread 1. Its last layer is adapted, so that what it says stays the same."""
        old_mean, old_spread = self.value_mean, self.value_spread
        share = 0.2 if self._values_known and not self.waits else 1.0
        mean = old_mean + share * (returns.mean() - old_mean)
        square = (1 - share) * (old_spread**2 + old_mean**2) + share * (returns**2).mean()
        self.value_mean, self.value_spread = float(mean), float(max(math.sqrt(max(square - mean**2, 0)), 1e-3 * abs(mean), 1e-6))
        self._values_known = True
        with torch.no_grad():
            last = self.critic[-1]
            last.weight *= old_spread / self.value_spread
            last.bias.copy_((last.bias * old_spread + old_mean - self.value_mean) / self.value_spread)

    def _expect(self, data: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            say = lambda x: self.critic(self._see(x))[:, 0].double().numpy() * self.value_spread + self.value_mean
            return say(data["observations"]), say(data["next_observations"])

    def _learn_values(self, data: dict[str, torch.Tensor], batch: int, epochs: int, optimiser: torch.optim.Optimizer) -> None:
        for _ in range(epochs):
            for i in torch.randperm(len(data["seen"]), generator=self.random).split(batch):
                optimiser.zero_grad()
                ((self.critic(data["seen"][i])[:, 0] - data["returns"][i]) ** 2).mean().backward()
                optimiser.step()

    def _teach_critic(self, fragments: Sequence[Fragment], data: dict[str, torch.Tensor], rewards: np.ndarray) -> None:
        """The returns that the policy of these steps reaches. The policy stays as it is."""
        optimiser = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        for _ in range(5):  # what follows after the end of a piece is only known from the critic, so it takes a few rounds
            expected, expected_next = self._expect(data)
            returns = self._advantages(fragments, rewards, expected, expected_next, 1.0) + expected
            self._scale_values(returns)
            data["returns"] = torch.from_numpy((returns - self.value_mean) / self.value_spread).float()
            self._learn_values(data, 256, 10, optimiser)

    def _critic_first(self, fragments: Sequence[Fragment], data: dict[str, torch.Tensor], rewards: np.ndarray, foreseen: float) -> dict[str, float]:
        """After a start from a policy: as long as the critic does not know what this policy reaches, its advice is noise and would only spoil it. Empty if the policy can learn now."""
        if foreseen > self.FORESEES:  # as when the rewards are the same as before
            self.waits = 0
            return {}
        data["seen"] = self._see(data["observations"])
        self._teach_critic(fragments, data, rewards)
        self._tie()
        self.waits -= 1
        self.version += 1
        return {"KL": 0.0, "epochs used": 0.0, "learning rate": self.rate, "explained variance": foreseen} | self._spreads()

    def update(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        began, s = time.perf_counter(), self.settings
        self._begin()
        data = self._gather(fragments)
        self._find_mirror(data)
        n = len(data["rewards"])
        self.steps += n
        first = self.seen.count == 0
        if first and s["normalise"]:
            self.seen.add(self._both_sides(data["observations"]))  # nothing was learned yet, so nothing has to stay the same
        rewards = self._weighted(data["rewards"]).double().numpy()
        expected, expected_next = self._expect(data)
        advantages = self._advantages(fragments, rewards, expected, expected_next, s["gae_lambda"])
        reached = self._advantages(fragments, rewards, expected, expected_next, 1.0) + expected
        returns = advantages + expected
        if self.waits and (found := self._critic_first(fragments, data, rewards, explained_variance(expected, reached))):
            return clean(found | {"expected return": float(expected.mean()), "actual return": float(reached.mean()), "surprise": float(advantages.std()), "reward per step": float(rewards.mean()), "time to learn": time.perf_counter() - began})
        self._scale_values(returns)
        data["seen"] = self._see(data["observations"])
        data["returns"] = torch.from_numpy((returns - self.value_mean) / self.value_spread).float()
        data["advantages"] = torch.from_numpy((advantages - advantages.mean()) / (advantages.std() + 1e-8)).float()
        with torch.no_grad():
            old = self.actor(data["seen"])
            old_log = None if self.info.discrete else self.log_spread.detach().clone()

        weights, values = self._policy_weights(), list(self.critic.parameters())
        sums: dict[str, list[float]] = {}
        pulls: dict[str, float] = {}
        sizes, value_sizes = [], []
        moving, used = True, 0.0
        lowest = 0.0 if self.log_spread is None else math.log(s["spread_lowest"])
        for group, rate in zip(self.optimiser.param_groups, (self.rate, s["critic_learning_rate"])):
            group["lr"] = rate
        pieces = max(1, n // s["minibatch"])
        for _ in range(s["epochs"]):
            for i in torch.randperm(n, generator=self.random).chunk(pieces):
                out = None
                if moving:
                    out = self.actor(data["seen"][i])
                    with torch.no_grad():
                        moving = float(self._kl(old[i], old_log, out).mean()) <= 1.5 * s["kl_limit"]
                self.optimiser.zero_grad()
                if moving:
                    batch = self._batch(data, i, out)
                    parts = self._parts(batch, self.PARTS)
                    if not pulls:
                        pulls = self._pulls(parts, weights + values)
                    for name, value in parts.items():
                        sums.setdefault(name, []).append(float(value.detach()))
                    total = self._total(parts)
                    used += 1 / pieces
                elif self.losses["value"]["on"]:
                    total = ((self.critic(data["seen"][i])[:, 0] - data["returns"][i]) ** 2).mean() * self.losses["value"]["weight"]
                else:
                    break
                if not total.requires_grad:
                    continue
                total.backward()
                size, value_size = (float(nn.utils.clip_grad_norm_([p for p in ps if p.grad is not None], s["gradient_limit"])) for ps in (weights, values))
                if not math.isfinite(size + value_size):
                    self._not_a_number(batch if moving else None, weights + values)
                    continue
                if moving:
                    sizes.append(size)
                value_sizes.append(value_size)
                self.optimiser.step()
                if self.log_spread is not None:
                    with torch.no_grad():
                        self.log_spread.copy_(self.log_spread.clamp(max=0.7).maximum(old_log.clamp(max=lowest)))

        with torch.no_grad():
            out = self.actor(data["seen"])
            kl = float(self._kl(old, old_log, out).mean())
            ratio = torch.exp(self._log_probs(out, data["actions"]) - data["log_probs"])
            found = {f"loss: {name}": float(np.mean(v)) for name, v in sums.items()} | {f"gradient: {name}": v for name, v in pulls.items() if name in sums}
            found |= {"KL": kl, "clipped": float(((ratio - 1).abs() > s["clip"]).float().mean()), "entropy": float(self._entropies(out).mean()), "epochs used": used, "learning rate": self.rate,
                      "explained variance": explained_variance(expected, reached), "expected return": float(expected.mean()), "actual return": float(reached.mean()),
                      "surprise": float(advantages.std()), "reward per step": float(rewards.mean()),
                      "gradient": float(np.mean(sizes)) if sizes else 0.0, "gradient of the critic": float(np.mean(value_sizes)) if value_sizes else 0.0}
            found |= self._spreads()
            if "teacher" in data and not self.info.discrete:
                found |= self._distance(out, data["teacher"])
        if s["learning_rate_by_kl"]:
            if kl > s["kl_limit"]:
                self.rate = max(self.rate / (1.5 if used > s["epochs"] / 2 else 3), self.RATES[0])
                self.back_to = 0.0
            elif kl < s["kl_limit"] / 4:
                self.rate = min(self.rate * 1.5, self.RATES[1])
            elif self.rate < self.back_to and kl < s["kl_limit"] / 2:  # the careful start is over
                self.rate = min(self.rate * 1.5, self.back_to)
        if self.log_spread is not None:  # a person has raised the lowest value: only now, as it is not a step of learning and would slow it down
            with torch.no_grad():
                self.log_spread.clamp_(min=lowest)
        if not first and s["normalise"]:
            self.seen.add(self._both_sides(data["observations"]), self.actor[0], self.critic[0])
        self._tie()
        self.version += 1
        return clean(found | {"time to learn": time.perf_counter() - began})

    def _not_a_number(self, batch: Batch | None, weights: list[nn.Parameter]) -> None:
        """This change of the weights was left out. If a person's part of the loss is the reason, it rests until the next update."""
        if batch is not None:
            fresh = self._batch_again(batch)
            self._pulls(self._parts(fresh, self.PARTS), weights)

    def _batch_again(self, batch: Batch) -> Batch:
        """The same steps, calculated anew, because the gradients of a batch can be asked for only once."""
        x = self._see(batch.observations)
        out = self.actor(x)
        return replace(batch, means=out.softmax(-1) if self.info.discrete else out, spreads=None if self.info.discrete else self.log_spread.exp().expand_as(out),
                       log_probs=self._log_probs(out, batch.actions), entropies=self._entropies(out), values=self.critic(x)[:, 0])

    def _spreads(self) -> dict[str, float]:
        if self.log_spread is None:
            return {}
        spread = self.log_spread.detach().exp()
        found = {"spread": float(spread.mean()), "spread: smallest": float(spread.min()), "spread: largest": float(spread.max())}
        return found | {f"spread: {g}": float(spread[i].mean()) for g, i in joint_groups([a.name for a in self.info.actions]).items()}

    @staticmethod
    def _distance(means: torch.Tensor, teacher: torch.Tensor) -> dict[str, float]:
        each = ((means - teacher) ** 2).mean(0).sqrt()
        return {"distance to the teacher": float((each**2).mean().sqrt()), "largest distance to the teacher": float(each.max())}

    def pretrain(self, fragments: Sequence[Fragment]) -> dict[str, float]:
        """The policy learns to answer like the teacher, the critic learns the returns that this gait reaches. A tenth of the steps is kept aside to see how far off it is."""
        s, data = self.settings, self._gather(fragments)
        if "teacher" not in data:
            raise ValueError("There is nothing to copy: these steps have no teacher.")
        self._begin()
        self._find_mirror(data)
        if s["normalise"]:
            self.seen.add(self._both_sides(data["observations"]), *([self.actor[0], self.critic[0]] if self.seen.count else []))
        data["seen"] = self._see(data["observations"])
        order = torch.randperm(len(data["seen"]), generator=self.random)
        aside, learn = order[: len(order) // 10], order[len(order) // 10:]

        def miss(i: torch.Tensor) -> torch.Tensor:
            out = self.actor(data["seen"][i])
            if self.info.discrete:
                return -(out.log_softmax(-1) * data["teacher"][i]).sum(-1).mean()
            return ((out - data["teacher"][i]) ** 2).mean()

        epochs, size = s["pretrain_epochs"], 256
        with torch.no_grad():
            before = float(miss(aside))
        optimiser = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        falling = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs, eta_min=3e-5)
        for _ in range(epochs):
            for i in learn[torch.randperm(len(learn), generator=self.random)].split(size):
                optimiser.zero_grad()
                miss(i).backward()
                optimiser.step()
            falling.step()

        rewards = self._weighted(data["rewards"]).double().numpy()
        self._teach_critic(fragments, data, rewards)
        expected, expected_next = self._expect(data)
        reached = self._advantages(fragments, rewards, expected, expected_next, 1.0) + expected

        if self.log_spread is not None:
            with torch.no_grad():
                self.log_spread.fill_(math.log(s["spread_after_teacher"]))
        self._tie()
        self._new_optimiser()
        with torch.no_grad():
            found = {"loss: teacher": float(miss(aside)), "loss: teacher before": before, "explained variance": explained_variance(expected, reached),
                     "expected return": float(expected.mean()), "actual return": float(reached.mean())}
            if not self.info.discrete:
                found |= self._distance(self.actor(data["seen"][aside]), data["teacher"][aside])
        self.version += 1
        return clean(found | self._spreads())

    # --- starting from a policy ---

    @classmethod
    def exploring_like(cls, policy: Policy, exploration: float | None, settings: dict) -> dict:
        if policy.kind == "categorical":
            if exploration is not None:
                raise ValueError("This policy chooses between actions. How much it explores is part of its network and cannot be set.")
            return {}
        low = float(policy.spread.min()) if exploration is None else exploration
        return {"spread_lowest": max(float(f"{low * 0.995:.3g}"), 0.001)} if low < settings.get("spread_lowest", 0) else {}  # else it would jump up after the first update

    def unfit(self, policy: Policy) -> str:
        if why := super().unfit(policy) or self._unfit_network(policy):
            return why
        if self._ties:  # what sharing would change
            put, now = [m for m in self.actor if isinstance(m, nn.Linear)], numbers(self.actor)
            put_numbers(self.actor, policy.layers())
            self._ties[0]()
            off = max(float(np.abs(a - b).max()) for (w, c), (v, d) in zip(numbers(self.actor), policy.layers()) for a, b in ((w, v), (c, d)))
            put_numbers(self.actor, now)
            if off > 1e-3 * max(float(m.weight.detach().abs().max()) for m in put):
                return 'Left and right are different in this policy, so "symmetric" has to be off.'
        return ""

    def start_from(self, policy: Policy, exploration: float | None = None, rate: float | None = None, steps: int = 0, more: dict | None = None) -> None:
        if why := self.unfit(policy):
            raise ValueError(why)
        put_numbers(self.actor, policy.layers())
        if self.log_spread is not None:
            with torch.no_grad():
                self.log_spread.copy_(torch.tensor(policy.spread if exploration is None else np.full(len(policy.spread), exploration)).log())
        if self.settings["normalise"]:
            self.seen.like(policy, max(steps, 20_000) * (2 if self._ties else 1))
        if policy.critic_activation == self.settings["activation"] and put_numbers(self.critic, policy.critic_layers()):
            self.value_mean, self.value_spread, self._values_known = policy.value_mean, policy.value_spread, True
        self._tie()
        self.waits = self.WAITS
        if self.settings["learning_rate_by_kl"]:  # a policy that explores little moves far by a small change. The optimiser is new, and its first steps are its largest
            self.back_to = min(rate or self.settings["learning_rate"], self.settings["learning_rate"])
            self.rate = min(max(self.back_to / 3, self.RATES[0]), self.settings["learning_rate"])
        self._new_optimiser()

    # --- saving ---

    def state(self) -> dict:
        return super().state() | {
            "waits": self.waits,
            "actor": {k: v.clone() for k, v in self.actor.state_dict().items()}, "critic": {k: v.clone() for k, v in self.critic.state_dict().items()},
            "log_spread": None if self.log_spread is None else self.log_spread.detach().clone(), "seen": self.seen.state(),
            "values": [self.value_mean, self.value_spread, self._values_known], "rate": [self.settings["learning_rate"], self.rate, self.back_to], "optimiser": copied(self.optimiser.state_dict())}

    def load(self, state: dict) -> None:
        super().load(state)
        try:
            self.actor.load_state_dict(state["actor"])
            self.critic.load_state_dict(state["critic"])
        except RuntimeError as e:
            raise ValueError("The saved networks have other sizes than the settings say.") from e
        if self.log_spread is not None:
            with torch.no_grad():
                self.log_spread.copy_(state["log_spread"])
        self.seen.load(state["seen"])
        self.value_mean, self.value_spread, self._values_known = state["values"]
        self.waits = state.get("waits", 0)
        if state["rate"][0] == self.settings["learning_rate"]:  # else a person has set another one in the meantime
            self.rate, self.back_to = [*state["rate"], 0.0][1:3]
        self._new_optimiser()
        self.optimiser.load_state_dict(copied(state["optimiser"]))
