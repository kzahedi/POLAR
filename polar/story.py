"""Picks the parts of a video that tell how a robot learned, from what the run has written down. No Qt in here.

It goes by the return, and by how many episodes ended before their time was up, so it works for any task."""

from __future__ import annotations

import numpy as np

from polar.run.folder import Problem
from polar.rundata import RunData

PROGRESS = 0.2  # of the way from the first return to the best: the first that can be seen
LASTS = 0.2  # if fewer of the episodes than this end early, the robot can do it
NEAR = 0.08  # of the whole way: a middle stage that is closer than this to its neighbours shows nothing new


def suggest(run: RunData) -> list[dict]:
    """Up to five parts, the earliest first: {"policy", "stage", "explained"}."""
    from polar.video import copies, curve

    saved = [int(p.stem) for p in run.policies()]
    if not saved:
        if (run.folder / "policies" / "last.npz").exists():
            return [_part("newest", "now", "What it has learned so far.")]
        raise Problem(f'"{run.name}" has no saved policy yet')
    start = _part(str(saved[0]), "before learning", ("It copies the starting gait and has learned nothing yet." if copies(run.config, run.task) else "It has not learned anything yet.") if saved[0] == 0 else "The beginning.")
    updates, returns = curve(run)
    if len(updates) < 2:
        return [start]
    returns = calm(updates, returns)
    best, name = _best(run, updates, returns, saved)
    before = updates <= best
    updates, returns = updates[before], returns[before]
    saved = [s for s in saved if saved[0] < s < best]
    found = {saved_at: part for saved_at, part in _between(run, updates, returns, saved)} if saved and len(updates) > 2 else {}
    end = [] if best <= int(start["policy"]) else [_part(name, "best", "The best it has learned.")]
    return [start, *(found[u] for u in sorted(found)), *end]


def suggest_all(found: list) -> list[dict]:
    """For several runs that go on from each other: the beginning, and what the robot can do after each of them."""
    from polar.groups import saved

    parts = [suggest(RunData(found[0].run))[0] | {"run": found[0].run.name}]
    for k, lesson in enumerate(found, 1):
        if lesson.end is None:
            last = suggest(RunData(lesson.run))[-1]["policy"]
        else:
            last = str(max((s for s in saved(lesson.run) if s <= lesson.end), default="last"))
        if (lesson.run.name, last) != (parts[-1]["run"], parts[-1]["policy"]):
            parts.append(_part(last, f"lesson {k}", "") | {"run": lesson.run.name, "caption": f"Lesson {k} of {len(found)}"})
    return parts


def _part(policy: str, stage: str, explained: str) -> dict:
    return {"policy": policy, "stage": stage, "explained": explained}


def _best(run: RunData, updates: np.ndarray, returns: np.ndarray, saved: list[int]) -> tuple[int, str]:
    """The update of the best policy and what it is called."""
    best = run.status.get("best") or {}
    if "update" in best:
        if int(best["update"]) in saved:
            return int(best["update"]), str(int(best["update"]))
        if (run.folder / "policies" / "best.npz").exists():
            return int(best["update"]), "best"
    top = updates[int(np.argmax(returns))]
    near = min(saved, key=lambda s: abs(s - top))
    return near, str(near)


def _between(run: RunData, updates: np.ndarray, returns: np.ndarray, saved: list[int]):
    """The first progress, the first time that it lasts, and a middle stage, as (update, part)."""
    low, high = returns[0], returns[-1]
    way = max(high - low, 1e-9)
    at = lambda update: float(np.interp(update, updates, returns))
    later = lambda update: next((s for s in saved if s >= update), saved[-1])
    taken: list[int] = []
    if high > low and (u := lasting(updates, returns >= low + PROGRESS * way)) is not None:
        taken.append(later(u))
        yield taken[-1], _part(str(taken[-1]), "first progress", "The first real progress.")
    early = _early(run, updates)
    begin = early[: max(len(early) // 50, 1)].mean()
    if begin > 0.5 and (u := lasting(updates, early <= LASTS)) is not None and (s := later(u)) not in taken:
        taken.append(s)
        reasons = [e["ended"] for e in run.episodes if e.get("ended") and not e.get("teacher")]
        fell = sum("fell" in r for r in reasons) > len(reasons) / 2
        yield s, _part(str(s), "first time to the end", "For the first time it hardly ever falls." if fell else "For the first time most attempts last to the end.")
    last = max(taken, default=saved[0])
    if (u := lasting(updates, returns >= (at(last) + high) / 2)) is not None:
        s = later(u)
        if s > last and at(s) - at(last) > NEAR * way and high - at(s) > NEAR * way:
            yield s, _part(str(s), "in the middle", "Better, but not at its best yet.")


def _early(run: RunData, updates: np.ndarray) -> np.ndarray:
    """The share of the episodes that ended before their time was up, for each update."""
    ended: dict[int, list[bool]] = {}
    for e in run.episodes:
        if not e.get("teacher"):
            ended.setdefault(e["update"], []).append(bool(e.get("ended")))
    return calm(updates, np.array([np.mean(ended[u]) for u in updates.tolist()]))


def calm(updates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The mean of the neighbours: few at the beginning, where much happens in a short time, and more later."""
    total = np.cumsum(np.insert(values.astype(float), 0, 0.0))
    n = len(values)
    half = np.maximum(2, np.arange(n) // 20)
    a, b = np.maximum(np.arange(n) - half, 0), np.minimum(np.arange(n) + half + 1, n)
    return (total[b] - total[a]) / (b - a)


def lasting(updates: np.ndarray, good: np.ndarray) -> int | None:
    """The first update from which on it is nearly always so. A lucky moment does not count."""
    n = len(good)
    for i in np.flatnonzero(good):
        if n - i >= 3 and good[i : i + max(5, i // 5)].mean() > 0.9:
            return int(updates[i])
    return None
