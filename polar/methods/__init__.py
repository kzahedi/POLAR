"""The methods that can be chosen. PyTorch is only loaded when they are asked for."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from polar.methods.base import Method


def methods() -> list[type[Method]]:
    from polar.methods.ppo import PPO
    from polar.methods.sac import SAC
    from polar.methods.table import QTable
    from polar.methods.td3 import TD3

    return [PPO, QTable, SAC, TD3]


def method(name: str) -> type[Method]:
    for m in methods():
        if m.name.lower() == name.lower():
            return m
    raise ValueError(f'There is no method "{name}". There are: {", ".join(m.name for m in methods())}.')
