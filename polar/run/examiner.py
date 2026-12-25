"""Tests the policy of a run now and then without exploration, beside the learning and with one of its simulators.

The learning never sees these steps. It only changes a little by chance, as with another number of simulators, since each of them goes on
with its own unfinished episode. Each result is one line in tests.jsonl.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from polar.run import changes
from polar.run.folder import append, last_line, plain, replace

if TYPE_CHECKING:
    from polar.run.runner import Runner

EPISODES = 5
SEED = 1_000_000  # the same starts as in Commands.test_policy, so the results can be compared
PATIENCE = 600.0  # seconds, then a test counts as stuck
TRIES = 3  # so many failures in a row, then no more tests until the next start


class Examiner:
    def __init__(self, run: Runner):
        self.run, self.file = run, run.folder / "tests.jsonl"
        self.done: int | None = last_line(self.file).get("update")  # the update that was tested last
        self.update = 0  # the one that is tested now
        self.loan = 0
        self.process: subprocess.Popen | None = None
        self.failures, self.trouble = 0, ""
        self._since = self._steps = 0.0

    def connections(self) -> list:
        return [self.process.stdout] if self.process else []

    def has_to_do(self, at_end: bool = False) -> bool:
        """At the end the last policy is tested whatever its number."""
        if self.loan:
            return True
        every = changes.option(self.run.config, "test_every")
        if not every or self.trouble or not self.run.copied or self.done == self.run.update:
            return False
        return at_end or self.done is None or self.run.update // every > self.done // every

    def look_after(self, resting: bool) -> None:
        """Takes a result, or begins a test when it is time for one. Never waits."""
        if self.process:
            if self.run.stopping or time.monotonic() - self._since > PATIENCE:
                late = not self.run.stopping
                self.drop()
                if late:
                    self._failed(f"no result after {PATIENCE:.0f} seconds")
            elif _readable(self.process.stdout):
                self._take()
        elif self.loan:
            if self.run.stopping:
                self.drop()
            elif self.run.spare:
                self._start()
        elif not resting and self.has_to_do(bool(self.run.ending)) and (loan := self.run.borrow()):
            self.loan, self.update, self._steps = loan, self.run.update, self.run.steps
            file = self.run.folder / "policies" / f"{self.update:08d}.npz"
            if not file.exists():
                replace(file, self.run.policy.save)

    def drop(self) -> None:
        """Ends a test without a result. It is made anew later."""
        if self.process:
            for pipe in (self.process.stdin, self.process.stdout):
                try:
                    pipe.close()  # the end of its input tells it to stop
                except OSError:
                    pass
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        self.run.loans.pop(self.loan, None)
        self.loan = 0

    def _start(self) -> None:
        self._since = time.monotonic()
        self.process = subprocess.Popen([sys.executable, "-m", "polar.run.trial"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        given = {"folder": str(self.run.folder), "policy": f"{self.update:08d}.npz", "episodes": EPISODES, "seed": SEED}
        try:
            self.process.stdin.write(json.dumps(given) + "\n")
            self.process.stdin.flush()  # stays open
        except OSError:
            pass  # it has already ended; that is noticed when its answer is read

    def _take(self) -> None:
        line = self.process.stdout.readline()
        self.drop()
        try:
            result = json.loads(line)
        except ValueError:
            result = {"problem": "it ended without a result"}
        if "problem" in result:
            return self._failed(result["problem"])
        self.failures, self.done = 0, self.update
        found = result["episodes"]
        mean = lambda numbers: float(np.mean(numbers)) if len(numbers) else None
        good = lambda numbers: [v for v in numbers if v is not None and np.isfinite(v)]
        config, ends = self.run.config, {}
        for e in found:
            ends[e["ended"] or "time is up"] = ends.get(e["ended"] or "time is up", 0) + 1
        terms = np.array([mean([e["rewards"][n] for e in found]) for n in self.run.names])
        values = {"return": float(terms @ self.run.weights), "episode length": mean([e["length"] for e in found])}
        values |= {f"reward: {n}": float(t) * config["rewards"].get(n, 0.0) for n, t in zip(self.run.names, terms)}
        values |= {f"measure: {n}": v for n in found[0]["measures"] if (v := mean(good([e["measures"].get(n) for e in found]))) is not None}
        append(self.file, [plain({"update": self.update, "steps": int(self._steps), "time": time.time(), "episodes": len(found), "ends": ends, "seconds": round(time.monotonic() - self._since, 1), "values": values})])
        if self.run.best.add_test(self.update, terms, len(found), self.run.weights):
            folder = self.run.folder / "policies"
            replace(folder / "best.npz", lambda new: shutil.copyfile(folder / f"{self.update:08d}.npz", new))
        self.run.tell(now=True)

    def _failed(self, why: str) -> None:
        self.failures += 1
        self.run.say(f"The test of update {self.update} did not work: {why}")
        if self.failures >= TRIES:
            self.trouble = why


def _readable(pipe) -> bool:
    from multiprocessing.connection import wait

    return bool(wait([pipe], timeout=0))
