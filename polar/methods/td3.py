"""TD3, twin delayed deterministic policy gradient: like SAC, but the policy gives one command, and the noise is added."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from polar.api import Setting, TaskInfo
from polar.losses import Batch
from polar.methods.sac import OffPolicy
from polar.policy import Policy


class TD3(OffPolicy):
    name = "TD3"
    text = ("Remembers all steps and learns from each of them many times, like SAC. The policy gives exactly one command for each situation; exploration is noise of a fixed size on top of it. "
            "Simple and quick, but it depends more on the right amount of noise.")
    EVERY = 2

    @classmethod
    def exploring_like(cls, policy: Policy, exploration: float | None, settings: dict) -> dict:
        return {"spread": float(f"{policy.spread.mean() if exploration is None else exploration:.4g}")}

    @classmethod
    def settings_for(cls, info: TaskInfo) -> list[Setting]:
        return super().settings_for(info) + [
            Setting("spread", "number", 0.1, "Exploration: standard deviation of the noise on the commands, in the range -1 to 1.", 0.0, 1.0, group="Exploration"),
            Setting("target_noise", "number", 0.2, "Noise on the commands that the critics imagine for the next step. Keeps them from believing in narrow peaks.", 0.0, 1.0, group="Learning"),
        ]

    def policy(self) -> Policy:
        return self._policy(spread=np.full(len(self.info.actions), self.settings["spread"], np.float32))

    def _follows(self, seen: torch.Tensor) -> torch.Tensor:
        action = torch.tanh(self.nets["slow actor"](seen))
        noise = (torch.randn(action.shape, generator=self.random) * self.settings["target_noise"]).clamp(-0.5, 0.5)
        return self._lower_of_both(seen, (action + noise).clamp(-1, 1))

    def _present(self, about: dict, seen: torch.Tensor) -> Batch:
        mean = torch.tanh(self.nets["actor"](seen))
        return Batch(means=mean, spreads=torch.full_like(mean, self.settings["spread"]), values=self._q(seen, mean)[0], policy=self._means,
                     weights=[m.weight for m in self.nets["actor"] if isinstance(m, nn.Linear)], **about)

    def _policy_part(self, batch: Batch) -> torch.Tensor:
        return -batch.values.mean()
