"""Small helpers for the tests of runs."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Callable

from polar.commands import Commands
from polar.run.folder import read_json


def wait_for(what: Callable[[], object], seconds: float = 30, text: str = "") -> object:
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if found := what():
            return found
        time.sleep(0.05)
    raise AssertionError(f"It did not happen within {seconds} seconds: {text}")


def children(pid: int) -> list[int]:
    """The simulators of a runner. Python starts one more helper process, which is left out."""
    lines = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout.splitlines()
    found = [line.split(None, 2) for line in lines]
    return [int(p) for p, parent, command in found if int(parent) == pid and "spawn_main" in command]


def is_there(pid: int) -> bool:
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def status(c: Commands, run: str) -> dict:
    return read_json(Path(c.folder) / run / "status.json")


def kill_all(c: Commands) -> None:
    """After a test nothing may go on."""
    for folder in c.runs():
        try:
            c.stop(str(folder))
        except Exception:
            if pid := read_json(folder / "status.json").get("pid"):
                os.kill(pid, 9)


TASK = '''
import os, sys, time
from pathlib import Path
from polar.api import Channel
from polar.task import Task, end, measure, observation, reward

HERE = Path(__file__).parent

class Follow(Task):
    """The agent has to say the number that it sees. A task that can crash and be slow when a test wants it."""
    name = "Follow"
    seconds = 2
    steps_per_second = 50
    actions = [Channel("answer")]

    def prepare(self):
        if os.environ.get("POLAR_TEST_NO_TORCH") and "torch" in sys.modules:
            raise RuntimeError("torch is loaded in a simulator")

    def begin(self):
        self.seen = self.rng.uniform(-1, 1)
        self.missed = 0.0

    def move(self, what):
        if (HERE / "slow").exists():
            time.sleep(0.004)
        if (HERE / "crash once").exists():
            (HERE / "crash once").unlink(missing_ok=True)
            os._exit(3)
        if (HERE / "crash").exists():
            raise RuntimeError("the leg fell off")
        self.miss = abs(float(what[0]) - self.seen)
        self.missed += self.miss
        self.seen = self.rng.uniform(-1, 1)

    @observation(-1, 1)
    def number(self):
        return self.seen

    @reward(1.0)
    def close(self):
        return 1 - self.miss

    @measure(0, 1)
    def average_miss(self):
        return self.missed / max(1, self.steps)

    def teacher(self):
        return [self.seen]
'''
