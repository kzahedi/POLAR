"""Tests of a saved policy that a person or Claude asks for, also under other conditions and as a series over one of them. No Qt in here.

They run in a process of their own with one simulator, which is borrowed from a run that works. Their results are kept in
policy_tests.jsonl. The automatic tests of a run are something else, see polar/run/examiner.py: their lines in tests.jsonl are a
curve, and a run that goes on from an older state cuts it there.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from polar import conditions
from polar.run.folder import Lock, Problem, append, plain
from polar.rundata import Lines

FILE = "policy_tests.jsonl"
SEED = 1_000_000  # the same starts as in the automatic tests


class Cancelled(Problem):
    pass


class Going:
    """A test that this program does now."""

    def __init__(self, what: str, walks: int):
        self.what, self.walks, self.done, self.began = what, walks, 0, time.time()
        self.lock, self.cancelled, self.process = threading.Lock(), False, None

    def start(self, process: subprocess.Popen | None) -> None:
        with self.lock:
            self.process = process
            if self.cancelled and process:
                _hang_up(process)

    def cancel(self) -> None:
        with self.lock:
            self.cancelled = True
            if self.process:
                _hang_up(self.process)

    def check(self) -> None:
        if self.cancelled:
            raise Cancelled("The test was cancelled")


_going: dict[Path, Going] = {}


def _hang_up(process: subprocess.Popen) -> None:
    try:
        process.stdin.close()  # the end of its input tells it to stop
    except OSError:
        pass


def going(folder: Path) -> dict | None:
    """The test of a run that this program does now: {"what", "walks", "done", "seconds"}."""
    g = _going.get(Path(folder).resolve())
    return {"what": g.what, "walks": g.walks, "done": g.done, "seconds": round(time.time() - g.began, 1)} if g else None


def cancel(folder: Path) -> bool:
    """Whether there was one to cancel. It ends within a moment, and its simulator is given back."""
    if g := _going.get(Path(folder).resolve()):
        g.cancel()
    return bool(g)


def kept(folder: Path, last: int = 20) -> list[dict]:
    """The results, the oldest first."""
    return Lines(Path(folder) / FILE).new()[-max(1, int(last)):]


def test(folder: Path, policy: str, file: Path | None, episodes: int, seed: int, given: dict[str, float], over: str = "", values: list[float] | None = None, by: str = "person") -> dict:
    """One line for policy_tests.jsonl, which is also written there. `file` None: the starting gait. `over` and `values`: a series over this condition, one row for each value.

    A series that is cancelled keeps the rows that are done.
    """
    from polar.live import Loan

    folder = Path(folder).resolve()
    lock = Lock(folder, "trial.lock")
    if not lock.take():
        raise Problem("Another test of this run is going on. Try again when it is done")
    values = values or [None]
    under = conditions.said(given)
    g = _going[folder] = Going(f"{policy}, {over}" if over else f"{policy}, {under}" if under else policy, episodes * len(values))
    loan, rows, version = Loan(folder), [], None
    try:
        loan.take()
        with tempfile.TemporaryDirectory(prefix="polar-test-") as place:
            name = "teacher"
            if file:  # a copy, because "last" is written anew while a run learns, and a series is about one policy
                name = str(shutil.copyfile(file, Path(place) / "policy.npz"))
            for k, value in enumerate(values):
                g.check()
                now = given if value is None else conditions.only_unusual(given | {over: value})
                found = _trial({"folder": str(folder), "policy": name, "episodes": episodes, "seed": seed, "conditions": now, "tell": True}, g, k * episodes)
                version = found["version"]
                rows.append({"value": value, "mean": mean(found["episodes"]), "episodes": found["episodes"]})
    except Cancelled:
        if not rows:
            raise
    finally:
        _going.pop(folder, None)
        lock.free()
        loan.give_back()
    line = {"time": time.time(), "by": by, "policy": policy, "update": version, "episodes": episodes, "seed": seed, "conditions": given, "series": over, "rows": rows}
    line = plain(line | ({"cancelled": True} if len(rows) < len(values) else {}))
    append(folder / FILE, [line])
    return line


def mean(episodes: list[dict]) -> dict:
    """What several walks have in common."""
    ends: dict[str, int] = {}
    for e in episodes:
        ends[e["ended"] or "time is up"] = ends.get(e["ended"] or "time is up", 0) + 1
    middle = lambda values: float(np.mean([v for v in values if v is not None and np.isfinite(v)] or [np.nan]))
    out = {"return": middle(e["return"] for e in episodes), "length": middle(e["length"] for e in episodes), "ends": ends}
    for part in ("rewards", "measures"):
        out[part] = {n: middle(e[part].get(n) for e in episodes) for n in episodes[0][part]}
    return out


def _trial(given: dict, g: Going, before: int) -> dict:
    with tempfile.TemporaryFile("w+") as said:
        process = subprocess.Popen([sys.executable, "-m", "polar.run.trial"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=said, text=True)
        result = None
        try:
            process.stdin.write(json.dumps(given) + "\n")
            process.stdin.flush()  # not closed: its end tells the other side to stop
            g.start(process)
            for line in process.stdout:
                result = json.loads(line)
                if "done" not in result:
                    break
                g.done, result = before + result["done"], None
        except (OSError, ValueError):
            result = None  # it was cancelled or broke off, which is said below
        finally:
            g.start(None)
            _hang_up(process)
            process.stdout.close()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        g.check()
        said.seek(0)
        last = said.read().strip().splitlines()[-1:]
    if result is None:
        raise Problem(f"The test ended without a result. {' '.join(last)}")
    if "problem" in result:
        raise Problem(f'The test did not work: {result["problem"]}')
    return result
