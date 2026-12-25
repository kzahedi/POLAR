"""Runs a saved policy for some episodes without exploration, in a process of its own, and answers with one line of JSON.

It reads one line from its input: {"folder", "policy", "episodes", "seed"}, and if wanted "conditions" (see polar/conditions.py) and
"tell": then a line {"done": number} comes after each episode, before the answer. When its input ends, whoever asked is gone, and it stops.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import traceback
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from polar import conditions
from polar.run.folder import read_json


def trial(folder: Path, policy_file: str, episodes: int, seed: int, given: dict | None = None, tell: Callable[[int], None] = lambda done: None) -> dict:
    from polar.policy import Policy
    from polar.task import load_task, make_env, settings_of

    config = read_json(folder / "config.json")
    weights = config["rewards"]
    task = load_task(config["task"]["file"])
    env = make_env(task, settings_of(task, config), **({"alter": partial(conditions.apply, given=given, ahead=task.ahead)} if given else {}))
    try:
        names = [r.name for r in env.info.rewards]
        policy = None if policy_file == "teacher" else Policy.load(folder / "policies" / policy_file)
        found = []
        for k in range(episodes):
            observation, sums, length, rng = env.reset(seed + k), np.zeros(len(names)), 0, np.random.default_rng(seed + k)
            while True:
                action = env.teacher() if policy is None else policy.act(observation, env.state(), rng, False)[0]
                step = env.step(action)
                observation, sums, length = step.observation, sums + step.rewards, length + 1
                if step.ended or step.timeout:
                    break
            rewards = dict(zip(names, sums.tolist()))
            found.append({"seed": seed + k, "return": sum(weights.get(n, 0.0) * v for n, v in rewards.items()), "length": length, "ended": step.ended, "rewards": rewards, "measures": {n: float(v) for n, v in env.measures().items()}})
            tell(k + 1)
    finally:
        env.close()
    return {"policy": policy_file, "version": getattr(policy, "version", None), "episodes": found}


def main() -> None:
    answer_to = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # whatever a task prints does not get into the answer
    given = json.loads(sys.stdin.readline())

    def leave(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit

    def tell(done: int) -> None:
        print(json.dumps({"done": done}), file=answer_to, flush=True)

    def watch() -> None:
        sys.stdin.read()
        os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, leave)
    threading.Thread(target=watch, daemon=True).start()
    try:
        answer = trial(Path(given["folder"]), given["policy"], given["episodes"], given["seed"], given.get("conditions"), tell if given.get("tell") else lambda done: None)
    except Exception as e:
        traceback.print_exc()
        answer = {"problem": f"{type(e).__name__}: {e}"}
    print(json.dumps(answer), file=answer_to, flush=True)
    os._exit(0)  # the watching thread may still hold the input


if __name__ == "__main__":
    main()
