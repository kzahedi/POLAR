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


def seconds_left(run: RunData, now: float) -> float | None:
    """How long a working run still needs at the speed of its last updates. None: nobody knows, because it has only begun or has no end, or its last update is too long ago."""
    until, rows = run.config.get("until"), run.metrics[-31:]
    if run.status.get("state") != "running" or not until or len(rows) < 11:
        return None  # the very first updates are slow, a time from them would only frighten
    times, steps = np.diff([r["time"] for r in rows]), np.diff([r["steps"] for r in rows])
    usual = float(np.median(times))
    if usual <= 0 or now - rows[-1]["time"] > max(60.0, 10 * usual):
        return None
    good = (times > 0) & (times <= 5 * usual) & (steps > 0)  # without pauses, and times when it was stopped
    if not good.any():
        return None
    return max(0.0, until - run.status.get("steps", rows[-1]["steps"])) * float(times[good].sum() / steps[good].sum())
