"""Svenja learns to walk from a random network, in four lessons. See doc/tutorial.md.

    python examples/svenja_lessons.py 1

begins the first lesson. When it has finished, begin the second one, and so on. Each goes on from the last policy of the one before.
"""

import sys

from polar.commands import Commands
from polar.run.folder import Problem

NAME = "svenja-lesson"
WALK = {
    "forward": 1.0, "tripod rhythm": 1.6, "stepping on the spot": 2.0, "upright": 1.0,
    "sliding feet": -1.5, "dragged feet": -0.3, "high feet": -0.6, "rocking body": -0.2, "swinging body": -1.0, "rolling body": -1.0,
    "joints at their stops": -1.0, "jerky joints": -0.5, "off course": -1.0, "failed": -300,
}
LESSONS = {  # rewards, updates, exploration at the start
    1: (dict.fromkeys(WALK, 0.0) | {"upright": 1.0, "stepping on the spot": 2.0, "joints at their stops": -1.0, "jerky joints": -0.5, "failed": -50}, 211, None),
    2: (WALK, 500, 0.15),
    3: (WALK | {"stepping on the spot": 0.0}, 300, 0.06),
    4: (WALK | {"stepping on the spot": 0.0, "sliding feet": -4.0}, 800, 0.06),
}


def begin(lesson: int, seed: int = 3, simulators: int = 3) -> dict:
    rewards, updates, exploration = LESSONS[lesson]
    settings = {"spread_lowest": 0.015}  # so that she can become precise
    if lesson == 1:
        settings["pretrain_steps"] = 0  # without copying the calculated walk: the network is random
        start = {}
    else:
        start = {"from_run": f"{NAME}-{lesson - 1}", "from_policy": "last", "exploration": exploration}
    return Commands().new_run(task="svenja", method="PPO", name=f"{NAME}-{lesson}", settings=settings, losses={"entropy": 0.0}, rewards=rewards,
                              seed=seed, simulators=simulators, until=updates * 8000, start=True, **start)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in "1234":
        sys.exit(__doc__)
    try:
        begin(int(sys.argv[1]))
    except Problem as e:
        sys.exit(f"{e}.")
    print(f"Lesson {sys.argv[1]} is learning. Watch it in the window of POLAR, or with: polar status {NAME}-{sys.argv[1]}")
