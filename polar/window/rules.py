"""Simple rules that say in plain words what looks wrong during the learning, and what usually helps. No Qt in here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polar import progress
from polar.window import words
from polar.window.columns import TEST, Columns


@dataclass(frozen=True)
class Warning:
    what: str
    helps: str
    metric: str = ""  # the curve that shows it
    serious: bool = False


def _find(names: list[str], *wanted: str) -> str:
    """The first metric that is called like this, whatever the method writes around it."""
    for w in wanted:
        for n in names:
            if n.lower() == w:
                return n
        for n in names:
            if w in n.lower() and not n.startswith(("reward: ", "measure: ")):
                return n
    return ""


def look(data: Columns, method: dict, weights: dict[str, float], since: int = 0) -> list[Warning]:
    names = list(data.metrics.columns)
    usual = {m["name"]: (m.get("low"), m.get("high")) for m in method.get("metrics", [])}
    out: list[Warning] = []

    def tail(name: str, n: int = 10) -> np.ndarray:
        return data.curve(name)[1][-n:] if name else np.empty(0)

    kl = _find(names, "kl")
    y = tail(kl, 5)
    if len(y) == 5:
        most = (usual.get(kl) or (None, None))[1] or 0.02
        now = float(np.median(y))
        if now > 2 * most:
            out.append(Warning(f"The policy changes too much per update: KL {words.number(now)}, usual is up to {words.number(most)}.", "A smaller learning rate, fewer epochs, or more steps per update.", kl, True))

    ev = _find(names, "explained variance")
    y = tail(ev)
    returns = data.episodes["return"][-200:]
    alike = len(returns) > 20 and np.nanstd(returns) < 0.02 * abs(np.nanmean(returns))  # nothing differs, so there is nothing to explain
    if len(y) == 10 and np.median(y) < 0 and not alike:
        out.append(Warning(f"The critic predicts worse than a constant would: explained variance {words.number(float(np.median(y)))}.", "Normal in the first updates. Later: a larger critic, more epochs, or rewards of a more even size.", ev))

    entropy = _find(names, "entropy")
    x, y = data.curve(entropy) if entropy else (np.empty(0),) * 2
    if len(y) >= 40:
        now, before = float(np.median(y[-5:])), float(np.median(y[-25:-20]))
        whole = float(np.ptp(y)) or 1.0
        steady = abs(before - float(np.median(y[-40:-35]))) / whole
        if before - now > 0.3 * whole and before - now > 0.3 and steady < 0.15:
            out.append(Warning(f"The policy has suddenly stopped exploring: entropy fell from {words.number(before)} to {words.number(now)} in 20 updates.", "A larger weight of the entropy term, or a smaller learning rate.", entropy, True))

    _, y = data.curve("return")
    if len(y) >= 60:
        width = max(10, len(y) // 20)
        level = np.convolve(y, np.ones(width) / width, "valid")
        best = int(level.argmax())
        lost = float(level[best] - level[-1])
        noise = float(np.std(np.diff(y))) / np.sqrt(2)
        if len(level) - best > 2 * width and lost > 0.15 * max(float(np.ptp(level)), 1e-9) and lost > 2 * noise:
            since = int(data.metrics["update"][-1] - data.metrics["update"][-(len(level) - best)])
            out.append(Warning(f"The return has been falling for about {since:,} updates: {words.number(float(level[best]))} then, {words.number(float(level[-1]))} now.", "Go back to the best saved policy, and learn with a smaller learning rate.", "return", True))

    tested, learned = (data.curve(n, "update") for n in (TEST + "return", "return"))
    x, y = tested if (tested[0] > since).sum() >= 8 else learned
    level = progress.level(x[x > since], y[x > since], since)
    if level and not any(w.metric == "return" for w in out):
        out.append(Warning(f"The return has stopped growing: {words.number(level['before'])} before and {words.number(level['now'])} now, over {level['updates']:,} updates.", "More of the same will hardly make it better. Change something, or end the run.", "return"))

    rewards = {n: abs(w * data.recent("reward: " + n)) for n, w in weights.items() if w}
    rewards = {n: v for n, v in rewards.items() if np.isfinite(v)}
    total = sum(rewards.values())
    if len(rewards) >= 3 and total > 0:
        name = max(rewards, key=rewards.get)
        if rewards[name] > 0.85 * total:
            out.append(Warning(f"One reward term decides nearly everything: {name} makes {rewards[name] / total:.0%} of the reward.", "The other terms have hardly any effect. Raise their weights, or lower this one.", "rewards"))

    critic = _find(names, "loss: value", "loss: critic", "value loss", "critic loss")
    _, y = data.curve(critic) if critic else (0, np.empty(0))
    if len(y) >= 60:
        now, before = float(np.median(y[-10:])), float(np.median(y[-60:-40]))
        if before > 0 and now > 3 * before:
            out.append(Warning(f"The loss of the critic is growing: {words.number(before)} before, {words.number(now)} now.", "Often the returns grew because the robot got better. If not: a smaller learning rate.", critic))

    y, wanted = data.metrics["steps per second"], data.metrics["simulators"]
    if len(y) >= 40:
        each = y / np.maximum(wanted, 1)
        each = each[np.isfinite(each)]
        if len(each) >= 40:
            now, normal = float(np.median(each[-5:])), float(np.median(each[:-5][-200:]))
            if now < 0.6 * normal:
                out.append(Warning(f"The simulators are slower than usual: {words.number(now)} steps per second each, usually {words.number(normal)}.", "Another program may be keeping the computer busy, or there are more simulators than free cores.", "steps per second"))
    return sorted(out, key=lambda w: not w.serious)
