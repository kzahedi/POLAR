"""Whether a run still gets better. No Qt in here."""

from __future__ import annotations

import numpy as np

from polar.rundata import RunData

WIDTH = 400  # updates that are looked at, the later half against the earlier one
GAIN = 0.01  # less than this share of the return in half of them is no progress any more
ONLY_AROUND = {"simulators", "until", "options/test_every", "options/stop_when_level"}  # changes that leave alone what is learned


def last_change(changes: list[dict]) -> int:
    """The update of the last change that has something to do with the learning."""
    return max((c.get("update", 0) for c in changes if any(p not in ONLY_AROUND and not p.startswith("deleted/") for p in c.get("what", {}))), default=0)


def level(updates: np.ndarray, returns: np.ndarray, since: int = 0) -> dict | None:
    """If the return has stopped growing: over how many updates, and from what to what. None: it grows, or it is too early to say."""
    updates, returns = np.asarray(updates, float), np.asarray(returns, float)
    if len(updates) < 8:
        return None
    width = max(WIDTH, 8 * float(np.median(np.diff(updates[-9:]))))
    now = updates[-1]
    if now - max(since, updates[0]) < width:
        return None
    before, lately = returns[(updates > now - width) & (updates <= now - width / 2)], returns[updates > now - width / 2]
    if min(len(before), len(lately)) < 4:
        return None
    before, lately = float(np.mean(before)), float(np.mean(lately))
    return None if lately - before >= GAIN * abs(lately) else {"updates": int(width), "before": before, "now": lately}


def of_run(run: RunData, since: int = 0) -> dict | None:
    """The tests without exploration count, if there are enough of them, else the return while learning."""
    since = max(since, last_change(run.changes))
    for rows, name in ((run.tests, "return"), (run.metrics, "return")):
        points = [(r["update"], v) for r in rows if (v := r["values"].get(name)) is not None and r["update"] > since]
        if len(points) >= 8:
            return level(*zip(*points), since)
    return None
