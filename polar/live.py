"""python -m polar.live <folder of a run> [--policy newest]: shows a policy at work, with the robot in a window of YARS.

A process of its own, so that neither the window nor the learning ever waits for it. Commands come in on stdin and
signals go out on stdout, one line of JSON each. If stdin ends, whoever started it is gone, and it ends too. While
the run works, it uses one of the simulators of the run and gives it back at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from polar.api import Env
from polar.policy import Policy

TOLD = 0.04  # seconds between two messages
WAITING = 3000  # steps that are kept if nobody reads; the oldest go first
PUSH_SECONDS, PUSH_SIZE = 0.3, 0.8


def short(values) -> list:
    """Numbers for JSON. What is not finite becomes 0."""
    return np.round(np.nan_to_num(np.asarray(values, float), posinf=0, neginf=0), 4).tolist()


def policy_file(folder: Path, which: str) -> Path:
    """"newest", "best", the number of an update or a file."""
    policies = folder / "policies"
    if which == "newest":
        saved = sorted(p for p in policies.glob("*.npz") if p.stem.isdigit())
        return policies / "last.npz" if (policies / "last.npz").exists() or not saved else saved[-1]
    if which == "best":
        return policies / "best.npz"
    return policies / f"{int(which):08d}.npz" if which.isdigit() else Path(which)


class Out:
    """Writes in a thread of its own. If the other side does not read, steps are dropped and nothing waits."""

    def __init__(self, file):
        self.file, self.lock = file, threading.Lock()
        self.steps: deque[dict] = deque(maxlen=WAITING)
        self.words: deque[dict] = deque(maxlen=200)
        self.now: dict = {}
        self.ending = False
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def step(self, step: dict) -> None:
        with self.lock:
            self.steps.append(step)

    def show(self, now: dict) -> None:
        """The inside of the policy at this moment. Only the newest counts."""
        with self.lock:
            self.now = now

    def say(self, kind: str, **what) -> None:
        with self.lock:
            self.words.append({"kind": kind} | what)

    def _write(self) -> None:
        while True:
            ending = self.ending
            with self.lock:
                words, steps, now = list(self.words), list(self.steps), self.now
                self.words.clear()
                self.steps.clear()
                self.now = {}
            lines = [json.dumps(w) for w in words]
            if steps or now:
                lines.append(json.dumps({"kind": "steps", "steps": steps, "now": now}))
            try:
                if lines:
                    self.file.write("\n".join(lines) + "\n")
                    self.file.flush()
            except (OSError, ValueError):
                return  # nobody is there any more
            if ending:
                return
            time.sleep(TOLD)

    def close(self) -> None:
        self.ending = True
        self.thread.join(1.0)


class Player:
    """The robot, the policy and what a person changes about them."""

    def __init__(self, env: Env, folder: Path, which: str, out: Out, seed: int = 0):
        self.env, self.folder, self.out = env, folder, out
        self.rng = np.random.default_rng(seed or None)
        self.which, self.policy, self._file, self._time = which, None, None, 0.0
        self.changes: dict = {}
        self.explore, self.still = 0, []  # still: numbers of commands that keep their last value
        self.total = self.episode = 0
        self.pushed = 0  # steps that are left of a push
        self.command = np.zeros(len(env.info.actions), np.float32)
        self.signal_names: list[str] = []
        try:  # a run that is older than its task may know other reward terms, and whoever shows this goes by the run
            known = [r["name"] for r in json.loads((folder / "task.json").read_text())["rewards"]]
        except (OSError, ValueError, KeyError):
            known = [r.name for r in env.info.rewards]
        today = {r.name: i for i, r in enumerate(env.info.rewards)}
        self._terms = [today.get(n, len(today)) for n in known]
        self.load()
        self.begin()

    # What a person can do

    def load(self) -> None:
        """Reads the policy if there is a new one."""
        file = policy_file(self.folder, self.which)
        try:
            when = file.stat().st_mtime
            if (file, when) == (self._file, self._time):
                return
            self.policy, self._file, self._time = Policy.load(file), file, when
        except (OSError, ValueError, KeyError) as e:
            if self.policy is None:
                raise FileNotFoundError(f"There is no policy to show yet ({file.name})") from e
            return self.out.say("note", text=f"{file.name} cannot be read, the policy stays as it is")
        self.out.say("policy", version=self.policy.version, file=file.name)
        self._change()

    def _change(self) -> None:
        """The policy as the experiments want it."""
        c, p = self.changes, self.policy
        hold = {int(k): float(v) for k, v in c.get("hold", {}).items()}
        off, neurons = [int(i) for i in c.get("observations", [])], [(int(a), int(b)) for a, b in c.get("neurons", [])]
        p = p.without(observations=off, neurons=neurons, hold=hold) if p.kind != "table" and (hold or off or neurons) else p.without() if p.kind != "table" else p
        p.exploration = float(max(self.explore, 1))
        self.acting = p

    def experiment(self, text: str = "", explore: int = 0, still: list[int] = (), **changes) -> None:
        """Everything that is changed now; what is not named goes back to normal."""
        self.changes, self.explore, self.still = changes, int(explore), [int(i) for i in still]
        self._change()
        if text:
            self.mark(text)

    def push(self) -> str:
        """If the task can push its robot it does, otherwise all commands are off for a moment."""
        if hasattr(self.env, "push"):
            self.env.push()
            text = "push"
        else:
            self.pushed = max(int(PUSH_SECONDS * self.env.info.steps_per_second), 1)
            self.off = self.rng.uniform(-PUSH_SIZE, PUSH_SIZE, len(self.command)).astype(np.float32)
            text = "commands disturbed"
        self.mark(text)
        return text

    def mark(self, text: str, quiet: bool = False) -> None:
        """For the timelines. Quiet: an episode ended, nobody did anything."""
        self.out.say("mark", step=self.total, text=text, quiet=quiet)

    # The robot

    def begin(self) -> None:
        self.load()
        self.observation = np.asarray(self.env.reset(int(self.rng.integers(2**31))), np.float32)
        self.state = self.env.state()
        self.length = 0
        self.command[:] = 0
        self.episode += 1

    def _action(self, look: dict):
        action, _ = self.acting.act(self.observation, self.state, self.rng, self.explore > 0)
        if self.env.info.discrete:
            by_chance = self.pushed or (self.explore > 1 and self.rng.random() < 0.25)
            return int(self.rng.integers(len(self.env.info.actions))) if by_chance else int(action)
        action = np.array(action, np.float32)
        if self.still:
            action[self.still] = self.command[self.still]
        self.command = action
        return np.clip(action + self.off, -1, 1) if self.pushed else action

    def step(self) -> None:
        look = self.acting.look(self.observation, self.state)
        action = self._action(look)
        self.pushed = max(self.pushed - 1, 0)
        s = self.env.step(action)
        signals = self.env.signals()
        if not self.signal_names:
            self.signal_names = list(signals)
            self.out.say("signals", names=self.signal_names)
        self.total += 1
        self.length += 1
        value = float(look.get("value", np.nan))
        done = s.ended or ("time is up" if s.timeout else "")
        self.out.step({"step": self.total, "episode": self.episode, "observation": short(self.observation), "action": action if isinstance(action, int) else short(action),
                       "mean": short(look["mean"]), "spread": short(look["spread"]), "value": round(value, 4) if np.isfinite(value) else None, "rewards": short(np.append(s.rewards, 0.0)[self._terms]),
                       "signals": short([signals.get(n, 0.0) for n in self.signal_names]), "state": int(self.state), "ended": done, "failed": bool(s.ended)})
        self.observation, self.state = np.asarray(s.observation, np.float32), self.env.state()
        if done:
            self.mark(done, quiet=True)
            self.begin()

    def show(self) -> None:
        """The inside of the policy for the present observation."""
        p, x = self.acting, self.observation
        look = p.look(x, self.state)
        now = {"step": self.total, "version": p.version, "state": int(self.state), "observation": short(x)}
        if p.kind != "table":
            usual = p.spread_seen
            now |= {"layers": [short(a) for a in look["layers"]], "influence": [short(r) for r in p.influence(x) * usual], "attention": short(p.attention(x) * usual)}
        if "probabilities" in look:
            now["probabilities"] = short(look["probabilities"])
        self.out.show(now)


class Loan:
    """One simulator of the run, or if it rests, of another run that works. So there are never more of them than the
    person has set. The run also takes it back by itself when this process is gone. Until it is given back, the folder of the
    run counts as in use and stays where it is, also if nothing had to be borrowed."""

    def __init__(self, folder: Path):
        from polar.run.folder import IN_USE, Lock

        self.folder, self.number, self.socket = folder, 0, ""
        self.using = Lock(folder, IN_USE)
        try:
            self.using.take(2, shared=True)
        except OSError:
            pass  # a folder that cannot be written cannot be moved either

    def take(self) -> bool:
        from polar.run.control import ask
        from polar.run.folder import WORKING, Problem, read_json, true_status

        def works(folder: Path) -> dict | None:
            status = true_status(folder)
            return status if status.get("state") in WORKING and status.get("socket") else None

        if own := works(self.folder):
            self.socket = own["socket"]
            self.number = ask(self.socket, "lend", {"pid": os.getpid()})["loan"]
            return True
        yars = lambda folder: (folder / "task.json").exists() and read_json(folder / "task.json").get("uses_yars", True)
        if not yars(self.folder):
            return False
        others = [w for p in self.folder.resolve().parent.iterdir() if p != self.folder.resolve() and (p / "config.json").exists() and yars(p) and (w := works(p))]
        for status in sorted(others, key=lambda w: -w.get("working", 0)):  # the one that misses it least
            try:
                self.number = ask(status["socket"], "lend", {"pid": os.getpid()})["loan"]
            except Problem:
                continue  # it has lent all, or has just ended
            self.socket = status["socket"]
            return True
        return False

    def give_back(self) -> None:
        self.using.free()
        if not self.number:
            return
        from polar.run.control import ask
        from polar.run.folder import Problem

        number, self.number = self.number, 0
        try:
            ask(self.socket, "give_back", {"loan": number}, seconds=10)
        except Problem:
            pass  # the run has ended in the meantime


def play(player: Player, commands: queue.Queue) -> None:
    """Until "end" comes, or nothing can come any more."""
    dt = 1.0 / player.env.info.steps_per_second
    speed, going, single = 1.0, True, 0
    due = shown = time.monotonic()
    while True:
        changed = False
        while True:
            try:
                rest = 1.0 if not going and not single else max(due - time.monotonic(), 0)
                message = commands.get(timeout=rest) if rest > 0 else commands.get_nowait()
            except queue.Empty:
                break
            if message is None:
                return
            do, given = message.get("do"), message.get("with") or {}
            changed = True
            try:
                if do == "end":
                    return
                elif do == "speed":
                    speed = min(max(float(given["factor"]), 0.05), 4.0)
                elif do == "pause":
                    going = False
                elif do == "go":
                    going = True
                elif do == "step":
                    going, single = False, single + int(given.get("steps", 1))
                elif do == "again":
                    player.mark("new start")
                    player.begin()
                elif do == "policy":
                    player.which = str(given["which"])
                    player.load()
                elif do == "experiment":
                    player.experiment(**given)
                elif do == "push":
                    player.push()
                else:
                    player.out.say("note", text=f'"{do}" is not known here')
            except (KeyError, TypeError, ValueError, IndexError, FileNotFoundError) as e:
                player.out.say("note", text=f'"{do}" did not work: {e}')
            due = max(due, time.monotonic()) if going else time.monotonic()
        if going or single:
            player.step()
            single = max(single - 1, 0)
            now = time.monotonic()
            due = max(due + dt / speed, now - 0.1)  # what was lost for longer is not caught up with
            changed = changed or bool(not going and not single)
        if changed or (going and time.monotonic() - shown >= TOLD):
            player.show()
            shown = time.monotonic()


def _listen(commands: queue.Queue, waiting: threading.Event) -> None:
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if waiting.is_set() and message.get("do") == "end":
            break
        commands.put(message)
    if waiting.is_set():  # for a simulator or for YARS to start: nothing worth keeping yet
        os.kill(os.getpid(), signal.SIGTERM)
    commands.put(None)


def main(arguments: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="polar.live", description=__doc__.splitlines()[0])
    a.add_argument("folder", type=Path)
    a.add_argument("--policy", default="newest", help='"newest" follows the learning, "best", the number of an update, or a file')
    a.add_argument("--no-window", action="store_true", help="YARS without its window")
    a.add_argument("--seed", type=int, default=0)
    given = a.parse_args(arguments)

    def leave(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, leave)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    out = Out(os.fdopen(os.dup(sys.stdout.fileno()), "w"))
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # whatever else prints must not get between the lines
    commands: queue.Queue = queue.Queue()
    waiting = threading.Event()
    waiting.set()
    threading.Thread(target=_listen, args=(commands, waiting), daemon=True).start()
    env, loan, code = None, Loan(given.folder), 0
    try:
        from polar.run.folder import read_json
        from polar.task import load_task, make_env, settings_of

        config = read_json(given.folder / "config.json")
        task = load_task(config["task"]["file"])
        yars = read_json(given.folder / "task.json").get("uses_yars", True)
        if yars:
            out.say("note", text="Waiting for a simulator of the run")
            borrowed = loan.take()
            out.say("note", text="Borrowed one simulator of the run. The robot starts" if borrowed else "The robot starts")
        env = make_env(task, settings_of(task, config), window=yars and not given.no_window)
        out.say("ready", dt=1.0 / env.info.steps_per_second, borrowed=bool(loan.number), push=hasattr(env, "push"))
        player = Player(env, given.folder, given.policy, out, given.seed)
        waiting.clear()
        play(player, commands)
    except SystemExit:
        pass
    except Exception as e:  # noqa: BLE001 - whatever went wrong is told to the person
        import traceback

        traceback.print_exc()
        out.say("problem", text=str(e) or type(e).__name__)
        code = 1
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if env is not None:
            env.close()
        loan.give_back()
        out.say("end")
        out.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
