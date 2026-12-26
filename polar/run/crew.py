"""The simulators of a run: starts them, hands out the pieces of work, replaces those that crash."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from polar.api import Fragment, TaskInfo
from polar.run import actor
from polar.run.folder import Problem

PATIENCE = 120.0  # seconds for the start or for a piece, then a simulator counts as stuck
CLOSING = 15.0  # seconds to close properly
TRIES = 5  # so many crashes without a single good piece in between are too many


@dataclass
class Simulator:
    number: int
    process: mp.Process
    pipe: object
    task_version: int
    solver_iterations: int  # with which it was started, or which it was told last
    ready: bool = False
    takes_solver_iterations: bool = False  # while it works; known as soon as it is ready
    closing: bool = False
    work: actor.Work | None = None
    since: float = 0.0  # of the present activity
    policy: object = None  # the one it has. Its version is not enough: copying the teacher changes the policy before the first update


class Crew:
    """Nobody else talks to the simulators. `wanted` may change at any time."""

    def __init__(self, task: str, settings: dict, info: TaskInfo, folder: Path, say: Callable[[str], None], solver_iterations: int = 0):
        self.solver_iterations = solver_iterations
        self.task, self.settings, self.info, self.folder, self.say = task, settings, info, folder, say
        self.wanted = 0
        self.members: list[Simulator] = []
        self.lost: list[actor.Work] = []  # pieces to be done again
        self.crashes = 0  # altogether
        self.failures = 0  # since the last good piece
        self.trouble = ""  # what the last crash said
        self.slowest = 0.0
        self._not_before = 0.0
        self._task_version = 0

    # -- what the learner sees

    @property
    def working(self) -> int:
        return sum(m.ready and not m.closing for m in self.members)

    @property
    def busy(self) -> list[Simulator]:
        return [m for m in self.members if m.work]

    def free(self) -> list[Simulator]:
        return [m for m in self.members if m.ready and not m.closing and not m.work]

    def connections(self) -> list:
        return [m.pipe for m in self.members] + [m.process.sentinel for m in self.members]

    def new_task_settings(self, settings: dict, info: TaskInfo) -> None:
        """Each simulator finishes its piece, then a new one with the new settings takes its place."""
        self.settings, self.info = settings, info
        self._task_version += 1

    def new_solver_iterations(self, iterations: int) -> None:
        """Each simulator hears it with its next piece, so that no piece is calculated in two ways, and begins a new episode. One with an older YARS is replaced after its piece."""
        self.solver_iterations = iterations

    def give(self, member: Simulator, work: actor.Work, policy) -> None:
        work.policy = policy if member.policy is not policy else None
        work.solver_iterations = self.solver_iterations if member.solver_iterations != self.solver_iterations else None
        member.policy, member.work, member.since = policy, work, time.monotonic()
        member.solver_iterations = self.solver_iterations
        self._send(member, work)

    def look_after(self) -> list[tuple[int, Fragment]]:
        """Takes what has arrived, buries the dead, starts and closes simulators. Never waits."""
        arrived = [piece for m in list(self.members) for piece in self._hear(m)]
        self._stuck()
        staying = [m for m in self.members if not m.closing]
        for m in staying:
            deaf = m.ready and not m.takes_solver_iterations and m.solver_iterations != self.solver_iterations
            if (m.task_version != self._task_version or deaf) and not m.work:
                self._dismiss(m)
        staying = [m for m in staying if not m.closing]
        staying.sort(key=lambda m: (m.work is not None, m.ready, -m.number))  # first those that have nothing to do
        for m in staying[: max(0, len(staying) - self.wanted)]:
            if not m.work:
                self._dismiss(m)
        while len(self.members) < self.wanted and time.monotonic() >= self._not_before:
            self._start()
        return arrived

    def close(self) -> None:
        """Ends all of them, kindly first."""
        for m in self.members:
            self._dismiss(m)
        until = time.monotonic() + CLOSING
        for m in list(self.members):
            m.process.join(max(0.0, until - time.monotonic()))
            self._bury(m)

    # -- single simulators

    def _start(self) -> None:
        number = min(set(range(len(self.members) + 1)) - {m.number for m in self.members})
        spawn = mp.get_context("spawn")
        ours, theirs = spawn.Pipe()
        process = spawn.Process(target=actor.main, args=(theirs, self.task, self.settings, self.info, number, str(self.folder), self.solver_iterations), name=f"polar simulator {number + 1}")
        process.start()
        theirs.close()  # so that both sides notice when the other one is gone
        self.members.append(Simulator(number, process, ours, self._task_version, self.solver_iterations, since=time.monotonic()))

    def _send(self, m: Simulator, what) -> None:
        try:
            m.pipe.send(what)
        except OSError:
            pass  # it has just crashed; its end is noticed in the next round

    def _dismiss(self, m: Simulator) -> None:
        if not m.closing:
            m.closing, m.since = True, time.monotonic()
            self._send(m, None)

    def _hear(self, m: Simulator) -> list[tuple[int, Fragment]]:
        gone, arrived = not m.process.is_alive(), []  # asked first, so that nothing it still sent gets lost
        try:
            while m.pipe.poll():
                kind, content = m.pipe.recv()
                if kind == "ready":
                    m.ready, m.takes_solver_iterations = True, bool(content)
                elif kind == "piece":
                    self.slowest = max(self.slowest, time.monotonic() - m.since)
                    m.work, m.since, self.failures = None, time.monotonic(), 0
                    arrived.append(content)
                elif kind == "problem":
                    self.trouble = content
        except (EOFError, OSError):
            gone = True
        except Exception as e:  # half a message
            self.trouble, gone = f"{type(e).__name__}: {e}", True
        if gone:
            self._bury(m)
        return arrived

    def _stuck(self) -> None:
        now = time.monotonic()
        for m in list(self.members):
            limit = CLOSING if m.closing else max(PATIENCE, 20 * self.slowest)
            if (m.work or not m.ready or m.closing) and now - m.since > limit:
                self.trouble = f"no answer for {limit:.0f} seconds"
                self._bury(m)

    def _bury(self, m: Simulator) -> None:
        self.members.remove(m)
        try:
            os.killpg(m.process.pid, signal.SIGTERM if m.process.is_alive() and not m.closing else signal.SIGKILL)
        except OSError:
            pass  # nothing left of it
        m.process.join(3)
        if m.process.is_alive():
            m.process.kill()
            m.process.join(3)
        try:
            os.killpg(m.process.pid, signal.SIGKILL)  # also what it started
        except OSError:
            pass
        m.pipe.close()
        if m.work:
            m.work.seed = (*m.work.seed, 1)  # the same piece with other chances, in case these led to the crash
            self.lost.append(m.work)
        if m.closing:
            return
        self.crashes += 1
        self.failures += 1
        self._not_before = time.monotonic() + (self.failures - 1) * 1.0
        self.say(f"Simulator {m.number + 1} ended unexpectedly and is replaced. {self.trouble}")
        if self.failures >= TRIES:
            raise Problem(f"The simulator crashed {TRIES} times in a row. The last time it said: {self.trouble or 'nothing'}")
