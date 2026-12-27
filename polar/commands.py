"""Everything a person or Claude can do with runs, without Qt. The window, MCP and the command line all use this.

All commands take and give plain data that fits into JSON. What a person did wrong comes as a Problem with a sentence to show.
`run` is always the name of a run or its folder; empty means the one that is working, or else the newest.
Commands may take seconds (start, stop, test_policy), so a window should not call them in its main thread.
"""

from __future__ import annotations

import fnmatch
import inspect
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from polar import begin, home, manage, progress, rundata, tester
from polar.run import changes
from polar.run.control import ask
from polar.run.folder import NOT_STARTED, WORKING, Aside, Lock, Problem, append, plain, read_json, thin_out, true_status, write_json

SETTINGS = home.home() / "settings.json"
NAMES = ("status", "tasks", "task", "methods", "method", "new_run", "start", "pause", "continue", "stop", "settings", "change", "add_loss", "metrics", "episodes", "policies", "policy", "test_policy", "tests", "random_starts", "log", "delete", "lend", "give_back")
NAMES += ("about_run", "mark", "rename", "archive", "archived", "bring_back", "delete_run")  # whole runs
NAMES += ("make_video", "video_progress", "cancel_video", "videos", "suggest_parts")
NAMES += ("check",)
NAMES += ("test_series", "cancel_test", "policy_tests", "export_policy")
NAMES += ("plan", "start_after", "queue")


def root_folder() -> Path:
    """Where POLAR keeps everything it makes: "root" in ~/.polar/settings.json, else ~/POLAR, or POLAR_HOME if that is set."""
    root = Path(read_json(SETTINGS).get("root") or home.root()).expanduser()
    if root.parts[:2] == ("/", "Volumes") and len(root.parts) > 2 and not Path(*root.parts[:3]).exists():
        raise Problem(f"The drive {root.parts[2]} is not connected, and POLAR keeps its runs there ({root})")
    return root


def runs_folder() -> Path:
    """"runs" in the root folder, or "runs" in ~/.polar/settings.json."""
    own = read_json(SETTINGS).get("runs")
    return Path(own).expanduser() if own else root_folder() / "runs"


def videos_folder(runs: Path) -> Path:
    """"videos" in the root folder, or next to the runs if they are elsewhere."""
    return (root_folder() if Path(runs) == runs_folder() else Path(runs).resolve().parent) / "videos"


def _short(value: Any) -> Any:
    """Numbers with five digits, which are quicker to read."""
    if isinstance(value, dict):
        return {k: _short(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_short(v) for v in value]
    return float(f"{value:.5g}") if isinstance(value, float) else value


class Commands:
    def __init__(self, folder: str | Path | None = None):
        self.folder = Path(folder).expanduser() if folder else runs_folder()

    def do(self, name: str, given: dict | None = None) -> Any:
        """A command by its name, as it comes over a socket."""
        if name not in NAMES:
            raise Problem(f'There is no command "{name}"; there are: {", ".join(NAMES)}')
        command = getattr(self, "continue_" if name == "continue" else name)
        try:
            bound = inspect.signature(command).bind(**(given or {}))
        except TypeError as e:
            raise Problem(f'"{name}" was not called in the right way: {e}') from None
        return command(*bound.args, **bound.kwargs)

    # -- which run

    def runs(self) -> list[Path]:
        return rundata.runs(self.folder)

    def path(self, run: str = "") -> Path:
        run = str(run)
        if not run:
            found = self.runs()
            if not found:
                raise Problem("There is no run yet. Make one with new_run")
            return next((p for p in found if true_status(p)["state"] in WORKING), found[0])
        path = Path(run).expanduser()
        if not path.is_absolute():
            path = self.folder / run
        if not (path / "config.json").exists():
            raise Problem(f'There is no run "{run}"; there are: {", ".join(p.name for p in self.runs()[:20]) or "none"}')
        return path

    def story(self, name: str) -> list:
        """The lessons, if this is no run but the common name of runs that go on from each other: "svenja-final" for svenja-final-1, svenja-final-2 and so on."""
        from polar import groups

        return [] if not name or (self.folder / name / "config.json").exists() else groups.story(self.runs(), str(name))

    def _about(self, folder: Path) -> tuple[dict, dict, dict]:
        return tuple(read_json(folder / f"{n}.json") for n in ("config", "task", "method"))

    def _send(self, folder: Path, do: str, given: dict | None = None, seconds: float = 300.0) -> Any:
        status = true_status(folder)
        until = time.monotonic() + 5
        while status["state"] == "starting" and not status.get("socket") and time.monotonic() < until:
            time.sleep(0.1)
            status = true_status(folder)
        if not status.get("socket"):
            raise Problem(f'"{folder.name}" is not working now, it is {status["state"]}')
        return ask(status["socket"], do, given, seconds)

    # -- looking

    def status(self, run: str = "") -> dict:
        """Without a run: all of them, the newest first. With one: how it is, with its last values."""
        if not run:
            from polar.groups import groups

            of = {p: name for name, members in groups(self.runs()).items() for p in members}
            short = lambda p, s: {"run": p.name, "task": (c := read_json(p / "config.json"))["task"]["file"], "method": c["method"]["name"], **{k: s.get(k) for k in ("state", "update", "steps", "episodes", "simulators", "working", "steps_per_second", "message")}, "until": c.get("until")} | ({"group": g} if (g := of.get(p)) else {}) | manage.marks(p)
            return {"folder": str(self.folder), "runs": [_short(short(p, true_status(p))) for p in self.runs()[:50]]}
        folder = self.path(run)
        config = read_json(folder / "config.json")
        last = rundata.RunData(folder).metrics[-1:]
        return _short({"run": folder.name, "folder": str(folder), "task": config["task"]["file"], "method": config["method"]["name"], "until": config.get("until")} | {k: config[k] for k in ("like", "from", "next") if config.get(k)} | true_status(folder) | manage.marks(folder) | {"last": last[0]["values"] if last else {}})

    def tasks(self) -> dict:
        from polar.task import tasks

        return {"tasks": [{"name": name, "file": str(path), "text": text} for name, path, text in tasks()]}

    def task(self, task: str, settings: dict | None = None) -> dict:
        """What the agent sees, does and gets: observations, actions, rewards with weights, measures, ends, settings."""
        return self._task(task, settings)[1].to_json() | {"file": self._task_file(task)}

    def _task_file(self, task: str) -> str:
        """The name of a built-in task stays, a file gets its full path."""
        path = Path(task).expanduser()
        return str(path.resolve()) if path.suffix == ".py" else task

    def _task(self, task: str, settings: dict | None = None) -> tuple:
        from polar.task import describe, load_task

        try:
            task_class = load_task(self._task_file(task))
            return task_class, describe(task_class, settings or {})
        except Exception as e:
            raise Problem(f'The task "{task}" cannot be used: {e if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"}') from e

    def methods(self, task: str = "") -> dict:
        """The methods. With a task also whether they fit: "problem" is empty or says why not."""
        from polar.methods import methods

        info = self._task(task)[1] if task else None
        return {"methods": [{"name": m.name, "text": m.text} | ({"problem": m.fits(info)} if info else {}) for m in methods()]}

    def method(self, method: str, task: str, task_settings: dict | None = None) -> dict:
        """Settings, loss terms and metrics of a method for this task, with explanations."""
        return self._method(method).describe(self._task(task, task_settings)[1])

    def _method(self, name: str):
        from polar.methods import method

        try:
            return method(name)
        except ValueError as e:
            raise Problem(str(e)) from None

    def settings(self, run: str = "") -> dict:
        """Everything that can be set, with the present values, limits and explanations."""
        folder = self.path(run)
        config, task, method = self._about(folder)
        now = lambda items, values: [{"name": i["name"], "value": values.get(i["name"], i["standard"])} | {k: i[k] for k in ("standard", "text", "unit", "low", "high", "choices", "live", "group") if i.get(k) not in (None, "", [])} for i in items]
        texts = {t["name"]: t.get("text", "") for t in method["losses"]}
        return {
            "run": folder.name,
            "settings": now(method["settings"], config["method"]["settings"]),
            "losses": [{"name": n, **t, "text": texts.get(n, "")} for n, t in config["losses"].items()],
            "rewards": [{"name": t["name"], "weight": config["rewards"].get(t["name"], 0.0), "standard": t["weight"], "text": t.get("text", "")} for t in task["rewards"]],
            "simulators": {"value": config["simulators"], "low": 1, "high": changes.most_simulators()},
            "until": config.get("until"),
            "options": [{k: v for k, v in o.items() if k != "before"} | {"value": changes.option(config, o["name"])} for o in changes.options(task)],
            "task": now(task["settings"], config["task"]["settings"]),
        }

    def metrics(self, run: str = "", names: list[str] | str | None = None, points: int = 30, since: int = 0) -> dict:
        """Curves by name, "reward: *" for a group. If there are more updates than points, neighbours are averaged."""
        folder = self.path(run)
        lines = [m for m in rundata.RunData(folder).metrics if m["update"] >= since]
        there = list(dict.fromkeys(n for m in lines for n in m["values"]))
        names = [names] if isinstance(names, str) else names or ["return", "episode length", "reward: *", "measure: *"]
        chosen = list(dict.fromkeys(n for wanted in names for n in there if n == wanted or fnmatch.fnmatchcase(n.lower(), wanted.lower())))
        if lines and not chosen:
            raise Problem(f'There is no metric {", ".join(names)}; there are: {", ".join(there)}')
        points = max(1, min(int(points), 1000))
        groups = np.array_split(np.arange(len(lines)), min(points, len(lines))) if lines else []

        def mean(group, name: str) -> float | None:
            values = [v for i in group if (v := lines[i]["values"].get(name)) is not None]
            return float(np.mean(values)) if values else None

        return _short({"run": folder.name, "updates": [lines[g[-1]]["update"] for g in groups], "steps": [lines[g[-1]]["steps"] for g in groups], "values": {n: [mean(g, n) for g in groups] for n in chosen}, "averaged": bool(groups) and len(groups) < len(lines), "names": there})

    def episodes(self, run: str = "", last: int = 20) -> dict:
        folder = self.path(run)
        found = rundata.RunData(folder).episodes
        return _short({"run": folder.name, "all": len(found), "episodes": found[-max(1, int(last)) :]})

    def policies(self, run: str = "") -> dict:
        """The saved policies: "last", "best", and those of single updates by their number."""
        folder = self.path(run)
        return {"run": folder.name, "best": true_status(folder).get("best"), "policies": [n for n in ("last", "best") if (folder / "policies" / f"{n}.npz").exists()] + [str(int(p.stem)) for p in rundata.RunData(folder).policies()]}

    def _policy_file(self, folder: Path, policy: str | int) -> Path:
        name = str(policy).removesuffix(".npz")
        path = folder / "policies" / (f"{int(name):08d}.npz" if name.isdigit() else f"{name}.npz")
        if not path.exists() or path.parent != folder / "policies":
            raise Problem(f'There is no policy "{policy}"; there are: {", ".join(self.policies(str(folder))["policies"]) or "none yet"}')
        return path

    def policy(self, run: str = "", policy: str = "last", layer: int | None = None, critic: bool = False, strongest: int = 30, rows: int = 100) -> dict:
        """What a policy looks like. A network: its layers with the strongest connections; `layer` (1, 2, …) gives all weights of one. A table: p(a|s) with labels, the states that were visited most first."""
        from polar.policy import Policy

        folder = self.path(run)
        p = Policy.load(self._policy_file(folder, policy))
        about = {"run": folder.name, "policy": str(policy), "kind": p.kind, "update": p.version}
        if p.kind == "table":
            visits, order = p.visits(), slice(None)
            if visits is not None:
                visits = np.asarray(visits)
                visits = visits.sum(axis=1) if visits.ndim == 2 else visits
                order = np.argsort(-visits, kind="stable")
            table, q = np.asarray(p.table())[order], np.asarray(p.q())[order]
            states = np.array(p.state_names, dtype=object)[order]
            found = [{"state": s, "p": table[i].tolist(), "q": q[i].tolist()} | ({} if visits is None else {"visits": int(visits[order][i])}) for i, s in enumerate(states[: int(rows)])]
            return _short(plain(about | {"actions": list(p.action_names), "states": len(states), "rows": found}))
        layers = p.critic_layers() if critic else p.layers()
        names = [list(p.critic_input_names() if critic else p.observation_names)]
        names += [[f"hidden {k} neuron {i + 1}" for i in range(w.shape[1])] for k, (w, _) in enumerate(layers[:-1], 1)]
        names += [["value"] if critic else list(p.action_names)]
        about |= {"part": "critic" if critic else "policy", "sizes": [len(names[0]), *(w.shape[1] for w, _ in layers)], "weights": int(sum(w.size + b.size for w, b in layers))}
        if layer is not None:
            if not 1 <= int(layer) <= len(layers):
                raise Problem(f"There are the layers 1 to {len(layers)}, but no {layer}")
            w, b = layers[int(layer) - 1]
            return _short(plain(about | {"layer": int(layer), "from": names[int(layer) - 1], "to": names[int(layer)], "weights_from_to": w, "bias": b}))
        about["layers"] = []
        for k, (w, b) in enumerate(layers):
            order = np.argsort(-np.abs(w), axis=None)[: max(0, int(strongest))]
            pairs = zip(*np.unravel_index(order, w.shape))
            about["layers"].append({"layer": k + 1, "from": w.shape[0], "to": w.shape[1], "mean_size": np.abs(w).mean(), "largest": np.abs(w).max(), "strongest": [[names[k][i], names[k + 1][j], w[i, j]] for i, j in pairs]})
        spread = getattr(p, "spread", None)
        if spread is not None and not critic:
            about["spread"] = dict(zip(p.action_names, np.broadcast_to(np.asarray(spread, float), (len(p.action_names),)).tolist()))
        return _short(plain(about))

    def log(self, run: str = "", last: int = 40) -> dict:
        """The changes, with who and why, and the messages of the run."""
        folder, last = self.path(run), max(1, int(last))
        text = (folder / "runner.log").read_text(errors="replace") if (folder / "runner.log").exists() else ""
        return {"run": folder.name, "changes": rundata.RunData(folder).changes[-last:], "messages": text.splitlines()[-last:]}

    def check(self, run: str = "", task: str = "", task_settings: dict | None = None) -> dict:
        """What is suspicious about the robot of a run, and whether its parts went through each other in the recordings. With `task`: about its robot before there is a run; that can also be a robot file."""
        from polar import check
        from polar.task import load_task, settings_of

        folder = None if task else self.path(run)
        try:
            if task.endswith(".json"):
                return _short(check.of_robot(Path(task).expanduser().resolve()))
            if folder:
                config = read_json(folder / "config.json")
                task = config["task"]["file"]
                task_settings = settings_of(load_task(task), config)
            found = check.of_task(self._task(task, task_settings)[0], task_settings, folder)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            raise Problem(f"The robot cannot be checked: {type(e).__name__}: {e}") from e
        return _short(plain(({"run": folder.name} if folder else {}) | found))

    # -- doing

    def new_run(self, task: str = "", method: str = "", name: str = "", settings: dict | None = None, losses: dict | None = None, rewards: dict | None = None, task_settings: dict | None = None, simulators: int | None = None, seed: int | None = None, until: int | None = None, start: bool = False, options: dict | None = None, random_starts: int = 1,
                like: str = "", from_run: str | None = None, from_policy: str = "", exploration: float | None = None, after: str = "", by: str = "person") -> dict:
        """Makes the folder of a run. What is not given gets its standard value, or that of the run `like`. `random_starts`: so many runs that differ only in their random numbers, to see what was luck; each begins when the one before is finished.

        from_run, from_policy: begins with this policy ("best", "last" or the number of an update) instead of a new one; exploration as it was there, or `exploration`. after: begins when that run has finished.
        """
        many = changes.number("random_starts", random_starts, 1, 20, whole=True)
        if exploration is not None and not (from_run or like):
            raise Problem('"exploration" belongs to the policy of another run. For a new policy it is a setting of the method')
        if after:
            begin.can_wait_for(self, after)
        plan, given = begin.plan(self, task, method, like, from_run, from_policy, task_settings, settings), set(settings or {})
        change = {"settings": settings, "losses": losses, "rewards": rewards, "task": task_settings, "simulators": simulators, "until": until, "options": options}
        config, _ = changes.apply(plan.config, plan.info.to_json(), plan.about, change, begun=False)
        config["seed"] = changes.number("seed", config["seed"] if seed is None else seed, 0, whole=True)
        begin.explore(plan, config, self._method(config["method"]["name"]), exploration, given)
        info, about = self._check(config, plan.start)
        if like and not name:
            name = begin.next_name(config["like"], manage.taken(self.folder))
        name = self._name(name, task)
        if many > 1:
            names = [self._name(f"{name} seed {config['seed'] + k}", task) for k in range(many)]
            for k in reversed(range(many)):  # the first one is made last, so that it is the newest
                more = {"seed": config["seed"] + k, "group": name} | ({"next": names[k + 1]} if k + 1 < many else {})
                self._make(names[k], config | more | {"created": datetime.now().isoformat(timespec="microseconds")}, plan, info, about, by)
            name = names[0]
        else:
            self._make(name, config, plan, info, about, by)
        if after:
            try:
                begin.start_after(self, name, after, by, "")
            except Problem as e:
                raise Problem(f"{name} is made, but it does not wait for {after}: {e}") from e
        return (self.start(name) if start and not after else self.status(name)) | ({"notes": plan.notes} if plan.notes else {})

    def _make(self, name: str, config: dict, plan: begin.Plan, info, about: dict, by: str) -> None:
        folder = self.folder / name
        folder.mkdir(parents=True)
        for part in ("policies", "recordings"):
            (folder / part).mkdir()
        shutil.copyfile(plan.task_class.file(), folder / "task.py")
        if plan.own_file:
            config = config | {"task": config["task"] | {"file": str((folder / "task.py").resolve())}}  # the other run may change its copy
        if plan.start:
            plan.start.write(folder)
        begin.remember(folder, plan, config, by)
        write_json(folder / "task.json", info.to_json())
        write_json(folder / "method.json", about)
        write_json(folder / "status.json", NOT_STARTED | {"simulators": config["simulators"], "time": time.time()})
        write_json(folder / "config.json", config)  # last: with it the folder counts as a run

    def _name(self, name: str, task: str) -> str:
        taken = manage.taken(self.folder)
        if not name:
            begin = re.sub(r"[^\w-]+", "-", Path(task).stem).strip("-") or "run"
            return next(n for i in range(1, 100_000) if (n := f"{begin}-{i}").lower() not in taken and not (self.folder / n).exists())
        manage.check_name(name)
        if name.lower() in taken or (self.folder / name).exists():
            raise Problem(taken.get(name.lower()) or f'There is already a run "{name}"')
        return name

    # -- whole runs, see polar/manage.py. They all want the exact name

    def about_run(self, run: str) -> dict:
        """Size, updates and best result, also of a run in the archive."""
        return _short(manage.about(manage.find(self.folder, run)))

    def mark(self, run: str, note: str | None = None, star: bool | None = None) -> dict:
        """A note or a star, also while the run works."""
        return manage.mark(manage.find(self.folder, run), note, star)

    def rename(self, run: str, to: str, by: str = "person") -> dict:
        return manage.rename(self.folder, manage.find(self.folder, run, archive=False), to, by)

    def archive(self, run: str) -> dict:
        """Takes a run out of the list. Everything is kept, and bring_back brings it back."""
        return manage.archive(self.folder, manage.find(self.folder, run, archive=False))

    def archived(self) -> dict:
        return {"folder": str(manage.archive_folder(self.folder)), "runs": [_short({"run": p.name} | {k: v for k, v in true_status(p).items() if k in ("state", "update", "steps")} | manage.marks(p)) for p in manage.archived(self.folder)]}

    def bring_back(self, run: str) -> dict:
        return manage.bring_back(self.folder, manage.find(self.folder, run, archive=True))

    def delete_run(self, run: str) -> dict:
        """Puts a whole run into the Trash, from the list or the archive. Whoever calls this has asked the person before."""
        return _short(manage.delete(self.folder, manage.find(self.folder, run)))

    def _check(self, config: dict, start: begin.Start | None = None) -> tuple:
        """Builds the method once, which finds whatever does not fit together, also with the policy it begins with."""
        info = self._task(config["task"]["file"], config["task"]["settings"])[1]
        try:
            built = self._method(config["method"]["name"])(info, config["method"]["settings"], config["losses"], config["rewards"], config["seed"])
        except ValueError as e:
            raise Problem(str(e)) from None
        if start and (why := built.unfit(start.policy)):
            raise Problem(f"The run cannot begin with the policy of {start.name}. {why}")
        return info, built.description()

    def start(self, run: str = "") -> dict:
        """Starts a run or goes on with it where it stopped. Comes back when it works, or with the reason why not."""
        folder = self.path(run)
        status, config = true_status(folder), read_json(folder / "config.json")
        if status["state"] == "paused":
            return self.continue_(str(folder))
        if status["state"] in WORKING:
            raise Problem(f'"{folder.name}" is already working')
        if config.get("until") and status["steps"] >= config["until"]:
            raise Problem(f'"{folder.name}" has done its {config["until"]} steps. Set "until" to a larger number first')
        with open(folder / "runner.log", "ab") as log:
            process = subprocess.Popen([sys.executable, "-m", "polar", "run", str(folder.resolve())], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        until = time.monotonic() + 30
        while time.monotonic() < until:
            now = read_json(folder / "status.json")
            if process.poll() is not None:
                if now.get("state") == "problem" or process.returncode:
                    raise Problem(f'"{folder.name}" could not start: {now.get("message") or " ".join(self.log(str(folder), 3)["messages"])}')
                break
            if now.get("pid") == process.pid and now["state"] != "starting":
                break
            time.sleep(0.05)
        return self.status(str(folder))

    def pause(self, run: str = "") -> dict:
        return self._send(self.path(run), "pause")

    def continue_(self, run: str = "") -> dict:
        """After a pause. A run that is stopped is started."""
        folder = self.path(run)
        if true_status(folder)["state"] not in WORKING:
            return self.start(str(folder))
        return self._send(folder, "continue")

    def stop(self, run: str = "") -> dict:
        """Saves everything and ends its simulators. Start goes on from there."""
        folder = self.path(run)
        if true_status(folder)["state"] in WORKING:
            self._send(folder, "stop")
        return self.status(str(folder))

    def change(self, run: str = "", settings: dict | None = None, losses: dict | None = None, rewards: dict | None = None, simulators: int | None = None, until: int | None = None, task: dict | None = None, options: dict | None = None, by: str = "person", why: str = "") -> dict:
        """Changes whatever is given, during a run from the next update on. Loss terms: {"entropy": 0.01} or {"entropy": {"weight": 0.01, "on": true}}. Gives back what is different: {path: [old, new]}."""
        folder = self.path(run)
        if by not in ("person", "claude", "polar"):
            raise Problem('"by" can be person, claude or polar')
        change = {k: v for k, v in {"settings": settings, "losses": losses, "rewards": rewards, "simulators": simulators, "until": until, "task": task, "options": options}.items() if v not in (None, {})}
        if not change:
            raise Problem("Nothing to change was given")
        config, about_task, about_method = self._about(folder)
        changes.apply(config, about_task, about_method, change, begun=False)  # a wrong name is noticed here, without waiting for the learner
        if true_status(folder)["state"] in WORKING:
            return self._send(folder, "change", change | {"by": by, "why": why})
        lock = Lock(folder)
        if not lock.take(2):
            return self._send(folder, "change", change | {"by": by, "why": why})
        try:
            return {"what": self._change_resting(folder, change, by, why)}
        finally:
            lock.free()

    def _change_resting(self, folder: Path, change: dict, by: str, why: str) -> dict:
        config, task, method = self._about(folder)
        begun = (folder / "state.pt").exists()
        new, what = changes.apply(config, task, method, change, begun)
        if set(change) & {"settings", "losses", "task"}:
            info, about = self._check(new, None if begun else begin.start_of(folder, new))
            if begun and not changes.same_shape(plain(info.to_json()), task):
                raise Problem(changes.OTHER_SHAPE)
            write_json(folder / "task.json", info.to_json())
            write_json(folder / "method.json", about)
        if what:
            status = true_status(folder)
            changes.record(folder, new, what, by, why, status["steps"], status["update"])
            write_json(folder / "status.json", status | {"simulators": new["simulators"]})
        return what

    def delete(self, what: str, run: str = "", keep: int = 0, by: str = "person", why: str = "") -> dict:
        """Deletes data of a run for good, which POLAR never does by itself: "recordings", "policies" (last and best stay) or "set aside". `keep`: so many files stay, the newest and some of the whole time before."""
        folder, keep = self.path(run), changes.number("keep", keep, 0, whole=True)
        if what not in ("recordings", "policies", Aside.NAME):
            raise Problem(f'"{what}" cannot be deleted; what can be: recordings, policies, {Aside.NAME}')
        if what == Aside.NAME and keep:
            raise Problem(f'"keep" only works for recordings and policies. "{Aside.NAME}" is deleted as a whole')
        files = [p for p in (folder / what).rglob("*") if p.is_file()] if what == Aside.NAME else [p for p in (folder / what).glob("[0-9]*.npz") if p.stem.isdigit()]
        sizes = {p: p.stat().st_size for p in files}
        if what == Aside.NAME:
            shutil.rmtree(folder / what, ignore_errors=True)
        elif keep:
            thin_out(files, keep, keep // 3)
        else:
            for p in files:
                p.unlink(missing_ok=True)
        gone = [p for p in files if not p.exists()]
        if gone:
            status = true_status(folder)
            append(folder / "changes.jsonl", [{"time": time.time(), "steps": status["steps"], "update": status["update"], "by": by, "what": {f"deleted/{what}": [len(files), len(files) - len(gone)]}} | ({"why": why} if why else {})])
        return {"run": folder.name, "deleted": len(gone), "left": len(files) - len(gone), "megabytes": round(sum(sizes[p] for p in gone) / 1e6, 1)}

    def plan(self, task: str = "", method: str = "", like: str = "", from_run: str | None = None, from_policy: str = "", task_settings: dict | None = None, settings: dict | None = None) -> dict:
        """What new_run would make from this, with everything that can be set, before `settings` are changed in it. Makes nothing. "problem" says why it would not work with them."""
        plan, problem = begin.plan(self, task, method, like, from_run, from_policy, task_settings, settings), ""
        try:
            config, _ = changes.apply(plan.config, plan.info.to_json(), plan.about, {"settings": settings}, begun=False)
            self._check(config, plan.start)
        except Problem as e:
            problem = str(e)
        return begin.describe(plan, manage.taken(self.folder)) | {"problem": problem}

    def start_after(self, run: str, after: str = "", by: str = "person", why: str = "") -> dict:
        """The run begins by itself when the run `after` has finished, also while that one works. If others wait for it already, it comes after them. Empty: it does not wait any more."""
        return begin.start_after(self, run, after, by, why)

    def queue(self) -> dict:
        """Which run waits for which, in the order in which they will begin."""
        return {"queue": begin.queue(self.runs())}

    def add_loss(self, file: str, run: str = "", weight: float | None = None, by: str = "person", why: str = "") -> dict:
        """A loss term of your own: a Python file with `def loss(batch): ...`. The same file again loads it anew."""
        path = Path(file).expanduser().resolve()
        if not path.is_file():
            raise Problem(f"There is no file {file}")
        folder = self.path(run)
        if true_status(folder)["state"] in WORKING:
            return self._send(folder, "add_loss", {"file": str(path), "weight": weight, "by": by, "why": why})
        config, *_ = self._about(folder)
        info = self._task(config["task"]["file"], config["task"]["settings"])[1]
        try:
            built = self._method(config["method"]["name"])(info, config["method"]["settings"], config["losses"], config["rewards"], config["seed"])
            name = built.add_loss(str(path))
        except ValueError as e:
            raise Problem(str(e)) from None
        weight = built.losses[name]["weight"] if weight is None else changes.number("weight", weight)
        new = config | {"losses": config["losses"] | {name: {"weight": weight, "on": True, "file": str(path)}}}
        write_json(folder / "method.json", built.description())
        status = true_status(folder)
        changes.record(folder, new, changes.difference(config, new), by, why, status["steps"], status["update"])
        return {"name": name}

    def lend(self, run: str = "", pid: int = 0) -> dict:
        """Takes one simulator away from a working run, so that somebody else can use one. If `pid` ends, the run takes it back."""
        return self._send(self.path(run), "lend", {"pid": pid})

    def give_back(self, run: str = "", loan: int = 0) -> bool:
        return self._send(self.path(run), "give_back", {"loan": loan})

    def test_policy(self, run: str = "", policy: str = "best", episodes: int = 5, seed: int = tester.SEED, conditions: dict | None = None, by: str = "person") -> dict:
        """Lets a saved policy control the robot without exploration and gives back returns, reward terms and measures. "teacher" tests the starting gait. The same seed gives the same starts. `conditions` for a robot in YARS: {"friction": 0.5, "slope": 5}. If a run works, it lends one of its simulators for it. The result is kept, see policy_tests."""
        folder = self.path(run)
        line = self._test(folder, policy, episodes, seed, conditions, by)
        return _short({"run": folder.name, "policy": str(policy), "update": line["update"], "conditions": line["conditions"], "mean": line["rows"][0]["mean"], "episodes": line["rows"][0]["episodes"]})

    def test_series(self, condition: str, values: list | None = None, run: str = "", policy: str = "best", episodes: int = 2, seed: int = tester.SEED, conditions: dict | None = None, by: str = "person") -> dict:
        """The same policy at several values of one condition, each time from the same starts. `conditions`: what else is different all the time."""
        folder = self.path(run)
        line = self._test(folder, policy, episodes, seed, conditions, by, condition, values)
        return _short({"run": folder.name, "policy": str(policy), "update": line["update"], "conditions": line["conditions"], "condition": condition, "table": [{"value": r["value"], **r["mean"]} for r in line["rows"]], "cancelled": line.get("cancelled", False)})

    def _test(self, folder: Path, policy: str, episodes: int, seed: int, given: dict | None, by: str, over: str = "", values: list | None = None) -> dict:
        from polar import conditions

        episodes, seed = changes.number("episodes", episodes, 1, 100, whole=True), changes.number("seed", seed, 0, 2**31 - 200, whole=True)
        task = read_json(folder / "task.json")
        given = conditions.checked(given, task)
        if over:
            values = conditions.series(over, values, task)
            given.pop(over, None)
        if policy == "teacher" and not task.get("has_teacher"):
            raise Problem("This task has no starting gait")
        return tester.test(folder, str(policy), None if policy == "teacher" else self._policy_file(folder, policy), episodes, seed, given, over, values, by)

    def cancel_test(self, run: str = "") -> dict:
        """Ends the test of a policy that is going on. Of a series the values that are done are kept."""
        folder = self.path(run)
        return {"run": folder.name, "cancelled": tester.cancel(folder)}

    def policy_tests(self, run: str = "", last: int = 10) -> dict:
        """The tests that a person or Claude asked for, the oldest first, and how far one is that is going on."""
        folder = self.path(run)
        rows = [{**{k: v for k, v in t.items() if k != "rows"}, "rows": [{"value": r["value"], **r["mean"]} for r in t["rows"]]} for t in tester.kept(folder, last)]
        return _short({"run": folder.name, "going_on": tester.going(folder), "tests": rows})

    def export_policy(self, run: str = "", policy: str = "best", to: str = "") -> dict:
        """A folder with everything that is needed to use a policy without POLAR: weights, inputs, commands, and an example that needs only numpy."""
        from polar.export import export

        folder = self.path(run)
        return export(folder, self._policy_file(folder, policy), Path(to).expanduser() if to else None, self.folder.resolve().parent / "exports")

    def tests(self, run: str = "", names: list[str] | str | None = None, last: int = 40) -> dict:
        """The tests without exploration that the run makes by itself, the oldest first, and whether it still gets better."""
        folder = self.path(run)
        data = rundata.RunData(folder)
        names = [names] if isinstance(names, str) else names or ["return", "episode length", "measure: *"]
        chosen = lambda values: {n: v for n, v in values.items() if any(fnmatch.fnmatchcase(n.lower(), w.lower()) for w in names)}
        rows = [{"update": t["update"], "ends": t["ends"]} | chosen(t["values"]) for t in data.tests[-max(1, int(last)):]]
        return _short({"run": folder.name, "every": changes.option(data.config, "test_every"), "all": len(data.tests), "best": true_status(folder).get("best"), "levelled_off": progress.of_run(data), "tests": rows})

    def random_starts(self, run: str = "", names: list[str] | str | None = None) -> dict:
        """Runs that differ only in their random numbers: the mean, the lowest and the highest of their tests at each update that all of them have reached."""
        folder = self.path(run)
        group = read_json(folder / "config.json").get("group")
        if not group:
            raise Problem(f'"{folder.name}" is a single run. Several random starts are made with new_run and "random_starts"')
        data = sorted((d for p in self.runs() if (d := rundata.RunData(p)).config.get("group") == group), key=lambda d: d.config["seed"])
        names = [names] if isinstance(names, str) else names or ["return", "episode length", "measure: *"]
        tests = [{t["update"]: t["values"] for t in d.tests} for d in data if d.tests]
        rows = []
        for update in sorted(set.intersection(*map(set, tests))) if tests else []:
            row = {}
            for name in tests[0][update]:
                values = [v for t in tests if (v := t[update].get(name)) is not None]
                if values and any(fnmatch.fnmatchcase(name.lower(), w.lower()) for w in names):
                    row[name] = {"mean": float(np.mean(values)), "lowest": min(values), "highest": max(values)}
            rows.append({"update": update, "values": row})
        return _short({"group": group, "runs": [{"run": d.name, "seed": d.config["seed"], "state": true_status(d.folder)["state"], "update": d.status.get("update", 0), "tests": len(d.tests)} for d in data], "compared": len(tests), "tests": rows})

    # -- videos

    def suggest_parts(self, run: str = "") -> dict:
        """Which policies tell how the robot learned: before learning, the first progress, the first time to the end, a middle stage, the best."""
        from polar.story import suggest, suggest_all

        if lessons := self.story(run):
            return {"run": run, "parts": suggest_all(lessons)}
        folder = self.path(run)
        return {"run": folder.name, "parts": suggest(rundata.RunData(folder))}

    def make_video(self, run: str = "", parts: list | None = None, seconds: float = 12.0, fps: int = 25, views: list[str] | str | None = None, slow: float = 1.0, turns: float = 0.5, title: str = "", out: str = "", preview: bool = False) -> dict:
        """Begins to film the policies of these parts and comes back at once; video_progress tells how far it is. A part: {"policy": "20", "run"?, "caption"?, "explained"?}, or in words as for `polar video`. Without parts it picks some itself. `turns`: how often the view "low" goes round the robot in each part. `preview`: one picture of the first part. The work ends together with the program that began it."""
        from polar import video_job

        return video_job.begin(self, run, parts, seconds, fps, views, slow, turns, title, out, preview)

    def video_progress(self) -> dict:
        """The video that is being made, or the last one: what happens now, and how much of each part is done."""
        from polar import video_job

        return video_job.progress(self)

    def cancel_video(self) -> dict:
        """Ends the work on a video. Its simulator is closed and nothing half finished is left."""
        from polar import video_job

        return video_job.cancel(self)

    def videos(self) -> dict:
        """The finished videos, the newest first."""
        from polar import video_job

        return video_job.finished(self)
