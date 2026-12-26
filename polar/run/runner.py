"""The process of a run: the learner in the main thread, and its simulators in processes of their own."""

from __future__ import annotations

import os
import shutil
import signal
import time
import traceback
from collections import deque
from datetime import datetime
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np

from polar import begin
from polar.api import Fragment
from polar.run import changes
from polar.run.actor import Work
from polar.run.control import Control, Request, socket_path
from polar.run.crew import Crew
from polar.run.examiner import Examiner
from polar.run.folder import Aside, Lock, Problem, append, cut, last_line, read_json, replace, tidy, write_json

PIECE = 250  # steps
POLICY_UPDATES, POLICY_SECONDS = 10, 5.0  # a policy is kept every so many updates, but not more often than that. So is each that was the best
RECORDING_SECONDS, ROOM = 15.0, 2e9  # an episode is recorded this often, while the disk has so many bytes left
SURE_EPISODES, SURE_UPDATES = 20, 50  # for the best policy


class Best:
    """Finds the best policy without falling for a lucky episode.

    A policy counts by the mean return of at least 20 episodes. If one update has fewer, those of neighbouring updates
    are taken together, and the policy in the middle of them is the one that is kept. The sums of the reward terms are
    remembered unweighted, so a new weight changes the past in the same way as the present.
    """

    tested = False  # chosen by tests without exploration. From the first of them on, episodes with exploration do not count any more

    def __init__(self):
        self.window: deque = deque()  # (version, policy, sums of the terms (episodes, terms))
        self.version, self.terms, self.episodes = -1, None, 0

    def add(self, version: int, policy, sums: np.ndarray, weights: np.ndarray):
        """A better policy than the best one up to now, or None."""
        if self.tested:
            return None
        self.window.append((version, policy, sums))
        count = sum(len(s) for *_, s in self.window)
        while len(self.window) > 1 and (count - len(self.window[0][2]) >= SURE_EPISODES or len(self.window) > SURE_UPDATES):
            count -= len(self.window.popleft()[2])
        if count < SURE_EPISODES and (len(self.window) < SURE_UPDATES or not count):
            return None
        terms = np.concatenate([s for *_, s in self.window]).mean(axis=0)
        if self.terms is not None and terms @ weights <= self.terms @ weights:
            return None
        version, policy, _ = self.window[len(self.window) // 2]
        self.version, self.terms, self.episodes = version, terms, count
        return policy

    def add_test(self, version: int, terms: np.ndarray, episodes: int, weights: np.ndarray) -> bool:
        """Whether this is the best test up to now."""
        if self.tested and terms @ weights <= self.terms @ weights:
            return False
        self.tested, self.version, self.terms, self.episodes = True, version, terms, episodes
        self.window.clear()
        return True

    def to_json(self, weights: np.ndarray) -> dict | None:
        return None if self.terms is None else {"update": self.version, "return": float(self.terms @ weights), "episodes": self.episodes, "tested": self.tested}


class Runner:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder).resolve()
        if not (self.folder / "config.json").exists():
            raise Problem(f"{self.folder} is not the folder of a run: it has no config.json")
        self.config = read_json(self.folder / "config.json")
        self.state, self.message = "starting", ""
        self.update = self.steps = self.episodes = self.next_piece = 0
        self.copied = False  # the teacher has been copied, or there is nothing to copy
        self.copied_steps = 0
        self.pieces: dict[int, Fragment] = {}  # for the next update
        self.lines: dict[str, list[dict]] = {"metrics": [], "episodes": []}  # not in the files yet
        self.fresh: list[dict] = []  # episodes since the last update
        self.best = Best()
        self.stopping = self.paused = False
        self.loans: dict[int, dict] = {}
        self.rate = 0.0
        self.ending = ""  # why it is done; the last policy may still be tested
        self._loan = 0
        self.full = False  # the disk
        self._told = self._saved = self._recorded = self._policy_saved = -1e9
        self._last_written = -1e9
        self._save_seconds = 0.0
        self._since, self._since_steps, self._pause_began = time.monotonic(), 0, 0.0

    # -- beginning and end

    def run(self) -> int:
        lock = Lock(self.folder)
        if not lock.take(1.0):
            raise Problem(f'"{self.folder.name}" is already working')
        self.control = self.crew = None
        try:
            for name in ("policies", "recordings"):
                (self.folder / name).mkdir(exist_ok=True)
            tidy(self.folder)
            tidy(self.folder / "policies")
            self.control = Control(socket_path(self.folder))
            for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(s, self._asked_to_stop)
            self.tell(now=True)
            self._prepare()
            self._loop()
        except (Problem, ValueError) as e:
            if not isinstance(e, Problem):
                traceback.print_exc()
            self._failed(str(e))
        except Exception as e:
            traceback.print_exc()
            self._failed(f"{type(e).__name__}: {e}")
        finally:
            if self.crew:
                self.examiner.drop()
                self.crew.close()
            if self.state not in ("problem", "finished"):
                self.state, self.message = "stopped", ""
            if (waits := self.config.get("next")) and self.state != "finished":
                self.message = f"{self.message} {waits} waits until this run has gone on and finished.".strip()
            self.loans = {}
            self.tell(now=True, ended=True)
            self.say(f"{self.state} after {self.update} updates and {self.steps} steps. {self.message}")
            lock.free()  # before the last answers, so that whoever gets one can start again at once
            if self.control:
                for request in self._answers_at_end:
                    request.done({"state": self.state})
                self.control.close()
            if self.state == "finished" and self.config.get("next"):
                begin.start_next(self.folder, self.say)
        return 1 if self.state == "problem" else 0

    _answers_at_end: list[Request] = []

    def _asked_to_stop(self, *_) -> None:
        self.stopping = True
        self.control.ring()

    def _failed(self, text: str) -> None:
        self.state, self.message = "problem", text

    def say(self, text: str) -> None:
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}", flush=True)

    def _prepare(self) -> None:
        from polar.methods import method
        from polar.task import describe, load_task, settings_of

        c = self.config
        self.task_class = load_task(c["task"]["file"])
        if (settings := settings_of(self.task_class, c)) != c["task"]["settings"]:  # written down, so that it stays like this
            c = self.config = c | {"task": c["task"] | {"settings": settings}}
            write_json(self.folder / "config.json", c)
        self.info = describe(self.task_class, c["task"]["settings"])
        method_class = method(c["method"]["name"])
        if why := method_class.fits(self.info):
            raise Problem(f'{c["method"]["name"]} does not fit this task: {why}')
        write_json(self.folder / "task.json", self.info.to_json())
        self._same_task_file()
        self.names = [r.name for r in self.info.rewards]
        rewards = {t.name: 0.0 for t in self.info.rewards} | c["rewards"]  # a run that is older than a reward goes on without it
        self.method = method_class(self.info, c["method"]["settings"], c["losses"], rewards, c["seed"])
        self._describe_method()
        self.goal_copy = int(c["method"]["settings"].get("pretrain_steps") or 0) if self.info.has_teacher and not c.get("from") else 0
        self._load()
        self.copied = self.copied or not self.goal_copy
        self._new_policy()
        self.crew = Crew(c["task"]["file"], c["task"]["settings"], self.info, self.folder, self.say, changes.option(c, "solver_iterations"))
        self.examiner = Examiner(self)
        self.began = self.update
        self.say(f"{self.folder.name}: {self.about['name']} on {self.info.name}, from step {self.steps}")

    def _same_task_file(self) -> None:
        """The run keeps a copy of its task file. If the file has been changed since, that is written down and the old copy stays too."""
        copy, now = self.folder / "task.py", self.task_class.file().read_bytes()
        self.new_task_file = copy.exists() and not begin.same_task(copy.read_bytes(), now)
        if self.new_task_file:
            last = last_line(self.folder / "metrics.jsonl")
            old = f"task until step {last.get('steps', 0)}.py"
            if (self.folder / old).exists():
                (self.folder / old).rename(Aside(self.folder).place(old))
            copy.rename(self.folder / old)
            changes.record(self.folder, self.config, {"task file": [old, "task.py"]}, "polar", "The file of the task was changed", last.get("steps", 0), last.get("update", 0))
        copy.write_bytes(now)

    def _describe_method(self) -> None:
        self.about = self.method.description()
        write_json(self.folder / "method.json", self.about)

    # -- saving

    @property
    def weights(self) -> np.ndarray:
        return np.array([self.config["rewards"].get(n, 0.0) for n in self.names])

    def save(self) -> None:
        """Everything to go on exactly. The lines for the files are part of it, so after a crash they are neither missing nor doubled."""
        import torch

        began = time.monotonic()
        value = {"method": self.method.state(), "update": self.update, "steps": self.steps, "episodes": self.episodes, "next_piece": self.next_piece, "copied": self.copied, "copied_steps": self.copied_steps, "pieces": self.pieces, "fresh": self.fresh, "best": self.best, "reward_names": self.names, "lines": self.lines, "settings": self.config["method"]["settings"]}

        def write(new: Path) -> None:
            with open(new, "wb") as f:
                torch.save(value, f)
                f.flush()
                os.fsync(f.fileno())

        replace(self.folder / "state.pt", write)
        self._saved = time.monotonic()
        self._save_seconds = self._saved - began
        self._write_lines()

    def _write_lines(self) -> None:
        for name, lines in self.lines.items():
            append(self.folder / f"{name}.jsonl", lines)
        self.lines = {n: [] for n in self.lines}

    def _load(self) -> None:
        path = self.folder / "state.pt"
        if path.exists():
            import torch

            s = torch.load(path, weights_only=False, map_location="cpu")
            self.method.load(s.pop("method"))
            lines, settings, names = s.pop("lines"), s.pop("settings"), s.pop("reward_names", self.names)
            # what was changed while it stood still, since a method may have moved such a value itself
            self.method.change({n: v for n, v in self.config["method"]["settings"].items() if settings.get(n) != v})
            for name, value in s.items():
                setattr(self, name, value)
            if self.new_task_file or names != self.names:
                self.best = Best()  # the same reward may mean something else now
                self.pieces, self.fresh = {}, []  # and there may be other rewards than when these steps were taken
        elif self.config.get("from"):
            self.say(f"It begins with the policy of {begin.take_over(self.folder, self.config, self.method)}")
        # what came after the last saved state is learned again, so it must not be there twice. It is put aside, not deleted
        aside = Aside(self.folder)
        cut(self.folder / "metrics.jsonl", lambda line: path.exists() and line["update"] <= self.update, aside)
        cut(self.folder / "episodes.jsonl", lambda line: line["episode"] < self.episodes, aside)
        cut(self.folder / "changes.jsonl", lambda line: True, aside)
        cut(self.folder / "tests.jsonl", lambda line: path.exists() and line["update"] <= self.update, aside)
        if path.exists():
            for name, key in (("metrics", "update"), ("episodes", "episode")):
                last = last_line(self.folder / f"{name}.jsonl").get(key, -1)
                append(self.folder / f"{name}.jsonl", [line for line in lines[name] if line[key] > last])
        for p in (self.folder / "policies").glob("[0-9]*.npz"):
            if int(p.stem) > self.update:
                aside.put(p)
        for p in (self.folder / "recordings").iterdir():
            if not p.stem.isdigit() or int(p.stem) >= self.episodes:
                aside.put(p)

    def _new_policy(self) -> None:
        self.policy = self.method.policy()
        self.policy.version = self.update
        weights = [w for pair in self.policy.layers() for w in pair] if self.policy.kind != "table" else [self.policy.table()]
        if not all(np.isfinite(w).all() for w in weights):
            raise Problem("The learning went wrong: the policy has numbers that are not finite. Often the learning rate is too large. Start goes on from the last saved state; change the settings first")

    def _keep_policies(self, now: bool = False) -> None:
        folder, t = self.folder / "policies", time.monotonic()
        number = folder / f"{self.update:08d}.npz"
        if now or (self.update % POLICY_UPDATES == 0 and t - self._policy_saved >= POLICY_SECONDS):
            replace(number, self.policy.save)
            self._policy_saved = t
        if t - self._last_written >= 1 or now:
            replace(folder / "last.npz", self.policy.save)
            self._last_written = t

    # -- the work

    def _loop(self) -> None:
        self._begin_state()
        self._keep_policies(now=self.update == 0)
        self._since = time.monotonic()
        while True:
            for request in self.control.waiting():
                self._command(request)
            self._loans()
            resting = self.stopping or self.paused
            self.crew.wanted = 0 if self.stopping else self.config["simulators"] - len(self.loans)
            if self.stopping and not self.crew.busy:
                break
            for number, fragment in self.crew.look_after():
                self._arrived(number, fragment)
            self.examiner.look_after(resting)
            if self.ending and not resting:
                if not self.examiner.has_to_do(at_end=True):
                    self.state, self.message = "finished", self.ending
                    break
            elif not resting:
                if not self.crew.busy and not self.crew.lost and self._gathered() >= self._goal():
                    self._learn()
                    if self.copied and self.steps >= (self.config.get("until") or np.inf):
                        self.ending = f"It has done its {self.steps} steps. With a larger number it can go on"
                    elif self.copied and changes.option(self.config, "stop_when_level") and self.update % 25 == 0 and (level := self._level()):
                        self.ending = f"It has levelled off: its return was {level['before']:.4g} and is {level['now']:.4g} after {level['updates']} updates. Start lets it go on"
                if self.ending:
                    continue
                self._hand_out()
            self._message()
            self.tell()
            wait([self.control.wake, *self.crew.connections(), *self.examiner.connections()], timeout=1.0)
        self._keep_policies(now=True)
        self.save()

    def _begin_state(self) -> None:
        self.state = "paused" if self.paused else "running" if self.copied else "copying"
        self.tell(now=True)

    def _goal(self) -> int:
        return self.method.wanted() if self.copied else self.goal_copy

    def _gathered(self) -> int:
        return sum(map(len, self.pieces.values()))

    def _hand_out(self) -> None:
        missing = self._goal() - self._gathered() - sum(m.work.steps for m in self.crew.busy) - sum(w.steps for w in self.crew.lost)
        for member in self.crew.free():
            if self.crew.lost:
                work = self.crew.lost.pop(0)
            elif missing > 0:
                work = Work(self.next_piece, min(PIECE, missing), (self.config["seed"], self.next_piece), teacher=not self.copied)
                self.next_piece += 1
                missing -= work.steps
            else:
                break
            if time.monotonic() - self._recorded >= RECORDING_SECONDS:
                work.record, self._recorded = shutil.disk_usage(self.folder).free > ROOM, time.monotonic()
                if not work.record and not self.full:
                    self.say("The disk is nearly full. No more episodes are recorded until there is room; nothing is deleted")
                self.full = not work.record
            self.crew.give(member, work, self.policy)

    def _arrived(self, number: int, fragment: Fragment) -> None:
        self.pieces[number] = fragment
        if self.copied:
            self.steps += len(fragment)
        else:
            self.copied_steps += len(fragment)
        self._since_steps += len(fragment)
        for e in fragment.episodes:
            line = {"episode": self.episodes, "steps": self.steps, "update": self.update + self.copied, "actor": fragment.actor, "length": e["length"], "return": sum(self.config["rewards"].get(n, 0.0) * v for n, v in e["rewards"].items()), "ended": e["ended"], "rewards": e["rewards"], "measures": e["measures"]}
            if not self.copied:
                line["teacher"] = True
            if e.get("recording"):
                line["recording"] = f"{self.episodes:08d}.npz"
                (self.folder / "recordings" / e["recording"]).rename(self.folder / "recordings" / line["recording"])
            self.episodes += 1
            self.fresh.append(line)
            self.lines["episodes"].append(line)

    def _learn(self) -> None:
        fragments = [self.pieces[n] for n in sorted(self.pieces)]
        copying = not self.copied
        if copying:
            self.message = f"The policy learns from {self._gathered()} steps of the teacher"
            self.tell(now=True)
            values = self.method.pretrain(fragments)
            self.copied = True
        else:
            values = self.method.update(fragments)
            self.update += 1
        acted = self.policy
        self._new_policy()
        self.pieces = {}
        self.rate = self._since_steps / max(1e-6, time.monotonic() - self._since)
        self._since, self._since_steps = time.monotonic(), 0
        self.lines["metrics"].append({"update": self.update, "steps": self.steps, "time": time.time(), "values": self._always() | values})
        sums = np.array([[e["rewards"][n] for n in self.names] for e in self.fresh]).reshape(-1, len(self.names))
        self.fresh = []
        if not copying and (better := self.best.add(acted.version, acted, sums, self.weights)) is not None:
            for name in (f"{better.version:08d}", "best"):  # the next best one replaces only "best"
                replace(self.folder / "policies" / f"{name}.npz", better.save)
        self._keep_policies(now=copying)
        if time.monotonic() - self._saved >= 20 * self._save_seconds:
            self.save()
        else:
            self._write_lines()
        if copying:
            self._begin_state()

    def _level(self) -> dict | None:
        """Only what it did since it was started counts, so that a person can let it go on."""
        from polar import progress
        from polar.rundata import RunData

        return progress.of_run(RunData(self.folder), self.began)

    def _always(self) -> dict:
        """The values that every method has."""
        values = {"steps per second": self.rate, "simulators": self.crew.working}
        if self.fresh:
            mean = lambda numbers: float(np.mean(numbers))
            values |= {"return": mean([e["return"] for e in self.fresh]), "episode length": mean([e["length"] for e in self.fresh])}
            values |= {f"reward: {n}": mean([e["rewards"][n] for e in self.fresh]) * self.config["rewards"].get(n, 0.0) for n in self.names}
            for name in self.fresh[0]["measures"]:
                if good := [v for e in self.fresh if (v := e["measures"].get(name)) is not None and np.isfinite(v)]:
                    values[f"measure: {name}"] = mean(good)
        return values

    # -- what others see and want

    def _message(self) -> None:
        if self.config["simulators"] <= len(self.loans) and not self.paused:
            self.message = f"It waits while the policy of update {self.examiner.update} is tested" if self.examiner.loan else "It waits: all simulators are lent"
        elif self.examiner.trouble:
            self.message = f"The tests do not work: {self.examiner.trouble}"
        elif not self.copied:
            self.message = f"The teacher walks ahead: {self._gathered()} of {self.goal_copy} steps"
        elif self.method.problems:
            self.message = "Left out of the loss: " + "; ".join(f"{n} ({why})" for n, why in self.method.problems.items())
        elif getattr(self.method, "resting", False):
            self.message = "The policy rests until the critic knows it. It begins to learn after a few updates"
        elif self.crew.crashes:
            self.message = f"Simulators that crashed and were replaced: {self.crew.crashes}"
        else:
            self.message = ""

    def tell(self, now: bool = False, ended: bool = False) -> None:
        """Writes status.json, about once a second."""
        if not now and time.monotonic() - self._told < 0.95:
            return
        self._told = time.monotonic()
        best = self.best.to_json(self.weights) if hasattr(self, "names") else None
        write_json(self.folder / "status.json", {"state": self.state, "update": self.update, "steps": self.steps, "episodes": self.episodes, "simulators": self.config["simulators"], "working": self.crew.working if self.crew and not ended else 0, "lent": len(self.loans), "steps_per_second": 0.0 if ended or self.paused else round(self.rate, 1), "pid": 0 if ended else os.getpid(), "socket": "" if ended else str(self.control.path), "message": self.message, "best": best, "time": time.time()})

    def _command(self, r: Request) -> None:
        command = getattr(self, f"_do_{r.do}", None)
        if command is None:
            return r.problem(f'"{r.do}" is not known here')
        try:
            command(r, **r.given)
        except (Problem, ValueError) as e:  # both in plain words
            r.problem(str(e))
        except TypeError as e:
            r.problem(f'"{r.do}" was given something it does not know: {e}')
        except Exception as e:
            traceback.print_exc()
            r.problem(f"{type(e).__name__}: {e}")

    def _do_pause(self, r: Request) -> None:
        if not self.paused:
            self.paused, self._pause_began = True, time.monotonic()
            self._begin_state()
        r.done({"state": self.state})

    def _do_continue(self, r: Request) -> None:
        if self.paused:
            self.paused = False
            self._since += time.monotonic() - self._pause_began
            self._begin_state()
        r.done({"state": self.state})

    def _do_stop(self, r: Request) -> None:
        self.stopping = True
        self._answers_at_end = [*self._answers_at_end, r]

    def _do_change(self, r: Request, by: str = "person", why: str = "", **change) -> None:
        old = self.config
        new, what = changes.apply(old, self.info.to_json(), self.about, change, begun=True)
        parts = {path.split("/")[0] for path in what}
        if "task" in parts:
            from polar.task import describe

            info = describe(self.task_class, new["task"]["settings"])
            if not changes.same_shape(info.to_json(), self.info.to_json()):
                raise Problem(changes.OTHER_SHAPE)
            self.info = info
            write_json(self.folder / "task.json", info.to_json())
            self.crew.new_task_settings(new["task"]["settings"], info)
        if "options/solver_iterations" in what:
            self.crew.new_solver_iterations(new["options"]["solver_iterations"])
        if parts & {"settings", "losses", "rewards"}:
            changed = lambda part, values: {n: values[n] for n in values if any(p.startswith(f"{part}/{n}/") or p == f"{part}/{n}" for p in what)} or None
            losses = changed("losses", new["losses"])
            self.method.change(changed("settings", new["method"]["settings"]), losses and {n: {"weight": t["weight"], "on": t["on"]} for n, t in losses.items()}, changed("rewards", new["rewards"]))
        self._changed(new, what, by, why)
        r.done({"what": what})

    def _do_add_loss(self, r: Request, file: str, weight: float | None = None, by: str = "person", why: str = "") -> None:
        weight = None if weight is None else changes.number("weight", weight)
        name = self.method.add_loss(str(Path(file).resolve()))
        if weight is not None:
            self.method.change(losses={name: {"weight": weight, "on": True}})
        new = self.config | {"losses": self.config["losses"] | {name: {"weight": self.method.losses[name]["weight"], "on": True, "file": str(Path(file).resolve())}}}
        self._describe_method()
        self._changed(new, changes.difference(self.config, new) or {f"losses/{name}/file": ["", "loaded again"]}, by, why)
        r.done({"name": name})

    def _changed(self, config: dict, what: dict, by: str, why: str) -> None:
        self.config = config
        if what:
            changes.record(self.folder, config, what, by, why, self.steps, self.update)

    def _do_next(self, r: Request, name: str = "", by: str = "person", why: str = "") -> None:
        self.config = begin.put_next(self.folder, self.config, name, by, why, {"steps": self.steps, "update": self.update})
        r.done()

    def _do_lend(self, r: Request, pid: int = 0) -> None:
        if len(self.loans) >= self.config["simulators"]:
            self.examiner.drop()  # a person goes first; the test is made later
        if len(self.loans) >= self.config["simulators"]:
            raise Problem("All simulators of this run are lent already")
        self._loan += 1
        self.loans[self._loan] = {"pid": pid, "request": r}  # answered as soon as one has closed

    def _do_give_back(self, r: Request, loan: int = 0) -> None:
        loan = loan or max(self.loans, default=0)
        if loan not in self.loans:
            raise Problem("Nothing is lent")
        if waiting := self.loans.pop(loan)["request"]:
            waiting.problem("It was given back before it was there")
        r.done()

    def borrow(self) -> int:
        """For a test of its own. 0: there is none to spare."""
        if len(self.loans) >= self.config["simulators"]:
            return 0
        self._loan += 1
        self.loans[self._loan] = {"pid": 0, "request": None}
        return self._loan

    @property
    def spare(self) -> bool:
        """Whether the simulators that were lent have really closed."""
        return len(self.crew.members) <= max(0, self.config["simulators"] - len(self.loans))

    def _loans(self) -> None:
        for number, loan in list(self.loans.items()):
            if loan["pid"] and not alive(loan["pid"]):
                self.say("A program that had borrowed a simulator is gone; the run takes it back")
                del self.loans[number]
            elif loan["request"] and self.spare:
                loan["request"].done({"loan": number})
                loan["request"] = None

    def _do_save_policy(self, r: Request) -> None:
        self._keep_policies(now=True)
        r.done({"file": f"{self.update:08d}.npz"})


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True
