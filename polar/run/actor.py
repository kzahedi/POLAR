"""One simulator in a process of its own. It gets pieces of work from the learner and sends back what it experienced. No torch in here."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polar.api import Env, Fragment, TaskInfo

TEACHER_NOISE = 0.1  # the most; each episode of the teacher gets its own amount from 0 up to this


@dataclass
class Work:
    """A piece of work. The answer depends only on this and on where the robot is now."""

    piece: int
    steps: int
    seed: tuple[int, ...]
    policy: object | None = None  # None: still the same
    teacher: bool = False  # the starting gait controls the robot, not the policy
    record: bool = False  # save the next whole episode step by step
    solver_iterations: int | None = None  # from this piece on. None: still the same


class Recording:
    """An episode step by step."""

    def __init__(self, version: int):
        self.version, self.rows, self.signal_names = version, [], None

    def add(self, observation, state, action, look: dict, rewards, signals: dict) -> None:
        if self.signal_names is None:
            self.signal_names = list(signals)
        mean = look.get("mean") if look.get("mean") is not None else look.get("probabilities")
        spread = look.get("spread")
        mean = np.zeros(0) if mean is None else np.asarray(mean, np.float32)
        spread = np.zeros_like(mean) if spread is None else np.asarray(spread, np.float32)
        value = look.get("value")
        self.rows.append((observation, action, mean, spread, rewards, np.nan if value is None else float(value), state, [signals.get(n, np.nan) for n in self.signal_names]))

    def save(self, path: Path, ended: str) -> None:
        names = ("observations", "actions", "means", "spreads", "rewards", "values", "states", "signals")
        columns = {n: np.array(c) for n, c in zip(names, zip(*self.rows))}
        columns = {n: c.astype(np.float32) if c.dtype == np.float64 else c for n, c in columns.items()}
        with open(path, "wb") as f:
            np.savez_compressed(f, **columns, signal_names=np.array(self.signal_names, dtype=str), ended=np.array(ended), version=np.array(self.version))


class Actor:
    """Keeps the robot between the pieces, so episodes can be longer than a piece."""

    def __init__(self, env: Env, number: int, folder: Path):
        self.env, self.info, self.number, self.folder = env, env.info, number, folder
        self.policy = None
        self.recording: Recording | None = None
        self.observation = None  # None: the next step begins an episode
        self.by_teacher = False

    def work(self, w: Work) -> Fragment:
        began = time.perf_counter()
        self.policy = w.policy or self.policy
        if w.solver_iterations is not None:
            self.env.set_solver_iterations(w.solver_iterations)
            self.observation = None  # an episode is not calculated in two ways, and only a new start can be repeated exactly
        rng = np.random.default_rng(w.seed)
        if forget := getattr(self.policy, "forget", None):
            forget()  # the chance in a piece depends on its number only. The robot goes on from where this simulator left it
        if w.teacher != self.by_teacher:
            self.observation, self.by_teacher = None, w.teacher
        rows, episodes = [], []
        record = w.record
        for _ in range(w.steps):
            if self.observation is None:
                self._begin(int(rng.integers(2**31)), rng, record)
                record = False
            row, ended = self._step(rng)
            rows.append(row)
            if ended is not None:
                episodes.append(self._finish(ended))
        columns = list(zip(*rows))
        return Fragment(
            observations=np.array(columns[0], np.float32),
            actions=np.array(columns[1], np.int64 if self.info.discrete else np.float32),
            log_probs=np.array(columns[2], np.float32),
            rewards=np.array(columns[3], np.float32),
            ended=np.array(columns[4], bool),
            timeout=np.array(columns[5], bool),
            next_observations=np.array(columns[6], np.float32),
            states=np.array(columns[7], np.int64),
            next_states=np.array(columns[8], np.int64),
            teacher=np.array(columns[9], np.int64 if self.info.discrete else np.float32) if self.info.has_teacher else None,
            version=getattr(self.policy, "version", 0),
            actor=self.number,
            seconds=time.perf_counter() - began,
            episodes=episodes,
        )

    def _begin(self, seed: int, rng: np.random.Generator, record: bool) -> None:
        self.observation = np.asarray(self.env.reset(seed), np.float32)
        self.state = self.env.state()
        self.sums, self.length = np.zeros(len(self.info.rewards)), 0
        self.noise = rng.uniform(0, TEACHER_NOISE)
        self.recording = Recording(getattr(self.policy, "version", 0)) if record else None

    def _step(self, rng: np.random.Generator) -> tuple[tuple, str | None]:
        observation, state = self.observation, self.state
        teacher = self.env.teacher() if self.info.has_teacher else None
        if self.by_teacher:
            action, log_prob = self._teacher_action(teacher, rng), 0.0
        else:
            action, log_prob = self.policy.act(observation, state, rng, True)
        step = self.env.step(action)
        rewards, after = np.asarray(step.rewards, np.float32), np.asarray(step.observation, np.float32)
        if not (np.isfinite(rewards).all() and np.isfinite(after).all()):
            raise ArithmeticError("The simulator reported a number that is not finite")
        self.state = self.env.state()
        self.sums += rewards
        self.length += 1
        if self.recording:
            self.recording.add(observation, state, action, self.policy.look(observation, state), rewards, self.env.signals())
        self.observation = after
        ended = step.ended if step.ended else "" if step.timeout else None
        return (observation, action, log_prob, rewards, bool(step.ended), bool(step.timeout and not step.ended), after, state, self.state, teacher), ended

    def _teacher_action(self, teacher, rng: np.random.Generator):
        if self.info.discrete:
            return int(rng.integers(len(self.info.actions))) if rng.random() < self.noise else int(teacher)
        return np.clip(teacher + rng.normal(0, self.noise, len(teacher)), -1, 1).astype(np.float32)

    def _finish(self, ended: str) -> dict:
        names = [r.name for r in self.info.rewards]
        episode = {"length": self.length, "ended": ended, "rewards": dict(zip(names, self.sums.tolist())), "measures": {k: float(v) for k, v in self.env.measures().items()}}
        if self.recording:
            path = self.folder / "recordings" / f".{self.number}-{time.time_ns()}.part"
            self.recording.save(path, ended)
            episode["recording"], self.recording = path.name, None
        self.observation = None
        return episode


def _end_with_parent() -> None:
    """If the learner is gone, whatever happened to it, this process closes its simulator and ends too."""
    mp.parent_process().join()
    os.kill(os.getpid(), signal.SIGTERM)  # closes in the main thread
    time.sleep(5)
    os.killpg(os.getpgrp(), signal.SIGKILL)  # it hangs: everything that belongs to it


def main(pipe, task: str, settings: dict, info: TaskInfo, number: int, folder: str, solver_iterations: int = 0) -> None:
    """The actor process."""
    os.setpgrp()  # so that the learner can end this process with everything it started

    def leave(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit

    signal.signal(signal.SIGTERM, leave)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_end_with_parent, daemon=True).start()
    env = None
    try:
        from polar.task import load_task, make_env

        env = make_env(load_task(task), settings, solver_iterations=solver_iterations)
        if [c.name for c in env.info.observations] != [c.name for c in info.observations]:
            raise ValueError("The observations of the simulator are not those of the task")
        actor = Actor(env, number, Path(folder))
        pipe.send(("ready", env.takes_solver_iterations))
        while (work := _next(pipe)) is not None:
            pipe.send(("piece", (work.piece, actor.work(work))))
    except Exception as e:
        _tell(pipe, e)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if env is not None:
            env.close()


def _next(pipe) -> Work | None:
    try:
        return pipe.recv()
    except (EOFError, ConnectionResetError):
        return None  # the learner is gone


def _tell(pipe, e: Exception) -> None:
    traceback.print_exc()
    try:
        pipe.send(("problem", f"{type(e).__name__}: {e}"))
    except OSError:
        pass  # nobody there any more
