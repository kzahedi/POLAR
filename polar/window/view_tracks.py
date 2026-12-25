"""The tracks that Episodes and Live share."""

from __future__ import annotations

import numpy as np

from . import theme
from .view_model import Steps
from .view_parts import brief
from .view_timeline import Track

MOST_LINES = 8


def tracks_of(r: Steps, feet: tuple[list[str], np.ndarray], joint: int, signal: int, jumps: list[int] = (), observations: bool = True) -> list[Track]:
    """`joint` and `signal`: the command and the signal that get a track of their own."""
    out = [Track("Reward", "lines", r.weighted, r.reward_names, height=20 + 14 * max(len(r.reward_names), 2), colours=theme.SERIES + [theme.MUTED] * max(len(r.reward_names) - 8, 0))]
    if r.known:
        out.append(Track("Value", "lines", np.stack([r.values, r.came], 1), ["expected", "came"], height=52, colours=[theme.ACCENT, theme.SERIES[3]]))
        out.append(Track("Advantage", "area", r.advantage[:, None], height=48, marks=list(jumps)))
    names, down = feet
    if names:
        out.append(Track("On the ground", "bars", down, [brief(n).removeprefix("contact").strip() for n in names], height=11 * len(names), colours=[theme.SERIES[2]]))
    n = len(r.action_names)
    if r.discrete:
        chosen = np.asarray(r.actions).astype(int)[:, None] == np.arange(n)
        out.append(Track("Action", "bars", chosen, r.action_names, height=max(14 * n, 30), colours=[theme.SERIES[0]]))
        if r.means.shape[1:] == (n,):
            out.append(Track("Probability", "lines", r.means, r.action_names, height=max(14 * n + 14, 48), low=0, high=1))
    else:
        joint = min(joint, n - 1)
        spread = r.spreads[:, joint] if r.spreads.shape == r.means.shape else None
        out.append(Track(brief(r.action_names[joint]), "lines", np.stack([r.means[:, joint], r.actions[:, joint]], 1), ["mean", "chosen"], height=54, colours=[theme.SERIES[0], theme.FAINT], spread=spread))
        if n > 1:
            out.append(Track("Commands", "heat", r.actions, r.action_names, height=max(min(4 * n + 6, 100), 40), limit=1.0))
    if observations:
        if len(r.observation_names) <= MOST_LINES:
            out.append(Track("Observations", "lines", r.observations, r.observation_names, height=14 * len(r.observation_names) + 18))
        else:
            out.append(Track("Observations", "heat", r.observations, r.observation_names, height=124, limit=1.0))
    if r.signal_names:
        k = min(signal, len(r.signal_names) - 1)
        out.append(Track("Signal", "lines", r.signals[:, [k]], [brief(r.signal_names[k])], height=46, colours=[theme.SERIES[6]]))
    return out
