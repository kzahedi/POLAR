"""How a run begins: with the settings of another run, with a policy that another run has learned, and after another run has finished. No Qt in here."""

from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polar.run import changes
from polar.run.folder import WORKING, Lock, Problem, append, read_json, true_status, write_json

if TYPE_CHECKING:
    from polar.commands import Commands

POLICY, MORE = "start.npz", "start.pt"  # a run keeps its own copy of what it began with, so the other run may go on or be deleted
NETWORK = ("policy_layers", "critic_layers", "activation", "normalise", "symmetric")  # settings that a policy brings along
WAITS = "It begins when {first} has finished: done all its steps, or levelled off. If {first} is stopped or has a problem, it waits until {first} has gone on and finished."


# ---- What a new run is made of ---------------------------------------------------------------------------------------


class Plan:
    """A run that does not exist yet: its config, and where it comes from."""

    def __init__(self) -> None:
        self.config: dict = {}
        self.task_class: type | None = None
        self.info = None
        self.about: dict = {}  # the description of its method
        self.notes: list[str] = []  # what a person should know, in whole sentences
        self.original: dict | None = None  # the config that the run it is like would have today
        self.task_before: dict = {}  # settings of the task without what a person has changed; the standard is left out
        self.own_file = False  # the task file is a copy in the folder of a run
        self.start: Start | None = None


class Start:
    """A policy to begin with, read at once, because a working run replaces its files."""

    def __init__(self, file: Path, says: dict, state: Path | None = None):
        from polar.policy import Policy

        self.data, self.says, self.state, self.more = file.read_bytes(), says, state, None
        self.policy = Policy.load(io.BytesIO(self.data))
        self.says["update"] = says.get("update", self.policy.version)
        self.source: dict = {}  # the config of the run that it comes from
        self.had: dict[str, dict] = {}
        self.inherited = False  # like a run that began with it

    @property
    def name(self) -> str:
        return f'update {self.says["update"]} of {self.says["run"]}'

    def sees(self, names: list[str]) -> None:
        """For a task that observes more than the one in which it was learned."""
        self.policy, self.state = self.policy.with_inputs(names), None
        self.data = self.policy.packed()

    def read_more(self, method: type) -> None:
        """What only the saved state of the run knows, if it still belongs to this policy."""
        if self.state is None or not self.state.exists() or method.more_from.__func__ is _base().more_from.__func__:
            return
        import torch

        found = torch.load(self.state, weights_only=False, map_location="cpu", mmap=True)
        self.more = found.get("more") if self.state.name == MORE else method.more_from(found["method"], self.policy) if found["method"]["method"] == method.name else None

    def write(self, folder: Path) -> None:
        (folder / POLICY).write_bytes(self.data)
        if self.more:
            import torch

            torch.save({"more": self.more}, folder / MORE)


def _base() -> type:
    from polar.methods.base import Method

    return Method


def _had(folder: Path) -> tuple[dict, dict[str, dict]]:
    """The config of a run, and all its values by part, also those that are missing in its config: then the run worked with what was the standard when it last began."""
    config, task, method = (read_json(folder / f"{n}.json") for n in ("config", "task", "method"))
    standard = lambda items: {i["name"]: i["standard"] for i in items}
    return config, {
        "settings": standard(method.get("settings", [])) | config["method"]["settings"],
        "task": standard(task.get("settings", [])) | config["task"]["settings"],
        "losses": {t["name"]: {"weight": t["weight"], "on": t.get("on", True)} for t in method.get("losses", [])} | config["losses"],
        "rewards": {t["name"]: t["weight"] if t.get("on", True) else 0.0 for t in task.get("rewards", [])} | config["rewards"],
    }


def _carry(kind: str, had: dict, items: list[dict], who: str, notes: list[str]) -> dict:
    """The values of the other run for what there is today."""
    found = {}
    for item in items:
        name = item["name"]
        old = item["standard"] if item.get("before") is None else item["before"]
        if name not in had:
            notes.append(f'{who} is older than the {kind} "{name}". It stays as it was then: {_said(old)}.')
            found[name] = old
            continue
        try:
            found[name] = changes.setting(item, had[name])
        except Problem as e:
            notes.append(f"{who} had {_said(had[name])} there, which is not possible any more: {e}. It is {_said(old)} now.")
            found[name] = old
    if gone := [n for n in had if n not in found]:
        notes.append(f"Not there any more, so it is left out: {kind} {', '.join(gone)}.")
    return found


def _said(value: Any) -> str:
    return {True: "on", False: "off"}.get(value, str(value)) if isinstance(value, bool) else str(value)


def same_task(a: bytes, b: bytes) -> bool:
    """Whether two task files say the same. solver_iterations was called iterations once, and a run must not lose its best policy over that."""
    today = lambda text: re.sub(rb"(?m)^(\s+)iterations(\s*=)", rb"\1solver_iterations\2", text)
    return today(a) == today(b)


def _file_of(folder: Path, config: dict, notes: list[str]) -> tuple[str, bool]:
    """The task file that belongs to the present state of a run, and whether it is the copy in its folder."""
    name, copy = config["task"]["file"], folder / "task.py"
    own = Path(name)
    if own.suffix != ".py":  # built in
        from polar.task import load_task

        try:
            if copy.exists() and not same_task(copy.read_bytes(), load_task(name).file().read_bytes()):
                notes.append(f"The task {name} is part of POLAR and has changed since {folder.name} last began. The new run uses it as it is today.")
        except FileNotFoundError:
            return str(copy), True
        return name, False
    if own.resolve().parent == folder.resolve():
        return str(copy), True
    if own.is_file() and (not copy.exists() or same_task(own.read_bytes(), copy.read_bytes())):  # the same, and what lies beside it is found
        return name, False
    notes.append(f"The task file {own.name} {'was changed' if own.is_file() else 'is gone'} since {folder.name} last began. The new run uses the copy that {folder.name} kept.")
    return str(copy), True


def _standard(commands: Commands, plan: Plan, task: str, method: type, task_settings: dict) -> dict:
    """What a run gets if nothing is said about it."""
    plan.task_class, info = commands._task(task, task_settings)
    if why := method.fits(info):
        raise Problem(f"{method.name} does not fit this task: {why}")
    plan.info, plan.about = info, method.describe(info)
    return {
        "format": "polar-run", "version": 1, "created": datetime.now().isoformat(timespec="microseconds"),
        "task": {"file": commands._task_file(task), "settings": {s.name: s.standard for s in info.settings} | task_settings},
        "method": {"name": method.name, "settings": {s["name"]: s["standard"] for s in plan.about["settings"]}},
        "losses": {t["name"]: {"weight": t["weight"], "on": t["on"]} for t in plan.about["losses"]},
        "rewards": {t.name: t.weight if t.on else 0.0 for t in info.rewards},
        "simulators": 2, "seed": 1, "until": 10_000_000 if info.uses_yars else 1_000_000,
        "options": {o["name"]: o["standard"] for o in changes.options(info.to_json())},
    }


def _known(had: dict, items) -> dict:
    """Settings of the task that it still has. The others are named in the notes later."""
    names = {s.name for s in items}
    return {n: v for n, v in had.items() if n in names}


def plan(commands: Commands, task: str = "", method: str = "", like: str = "", from_run: str | None = None, from_policy: str = "", task_settings: dict | None = None, given: dict | None = None) -> Plan:
    """A new run before anything else is changed in it. `given`: settings of the method that a person has chosen, which a policy does not replace."""
    from polar.task import load_task

    p, wanted = Plan(), dict(task_settings or {})
    if not like:
        if not task:
            raise Problem('A new run needs a task, or another run that it shall be like. Give "task" or "like"')
        kind = commands._method(method or "PPO")
        p.start = _start(commands, from_run, from_policy, kind) if from_run else None
        base = {}
        if p.start and p.start.source["task"]["file"] == commands._task_file(task):  # the policy knows its body, so the task is set as it was there
            base = _known(p.start.had["task"], commands._task(task)[1].settings)
        p.config, p.task_before = _standard(commands, p, task, kind, base | wanted), base
        if p.start:
            brings = {n: p.start.had["settings"][n] for n in NETWORK if n in p.start.had["settings"] and n in p.config["method"]["settings"]}
            p.config["method"]["settings"] |= brings
    else:
        folder = commands.path(like)
        config, had = _had(folder)
        name = config["method"]["name"]
        if method and method.lower() != name.lower():
            raise Problem(f"{folder.name} learns with {name}, so a run like it does too. For {method}, make a new run without \"like\"")
        kind, notes = commands._method(name), p.notes
        file, p.own_file = (commands._task_file(task), False) if task else _file_of(folder, config, notes)
        try:
            items = load_task(file).settings
            carried = _carry("setting of the task", had["task"], [s.__dict__ for s in items], folder.name, notes)
            p.config, p.task_before = _standard(commands, p, file, kind, carried | wanted), carried
        except (Problem, OSError, ValueError) as e:
            if p.own_file and not task:
                raise Problem(f"The copy of the task file that {folder.name} kept cannot be used alone: {e}. Give a task file with \"task\"") from e
            raise e if isinstance(e, Problem) else Problem(str(e)) from e
        c = p.config
        c["method"]["settings"] = _carry("setting", had["settings"], p.about["settings"], folder.name, notes)
        for n, old in had["losses"].items():
            if old.get("file") and Path(old["file"]).is_file():
                c["losses"][n] = dict(old)
            elif old.get("file"):
                notes.append(f"The file of the loss term {n} is gone ({old['file']}), so the new run does not have this term.")
            elif n not in c["losses"]:
                notes.append(f"Not there any more, so it is left out: loss term {n}.")
        for n in c["losses"]:
            c["losses"][n] = dict(had["losses"][n]) if n in had["losses"] else c["losses"][n] | {"on": False}
        for n in c["rewards"]:
            if n not in had["rewards"]:
                notes.append(f"{folder.name} is older than the reward term {n}. Its weight is 0.")
            c["rewards"][n] = had["rewards"].get(n, 0.0)
        if gone := [n for n in had["rewards"] if n not in c["rewards"]]:
            notes.append(f"Not there any more, so it is left out: reward term {', '.join(gone)}.")
        c |= {k: config[k] for k in ("until", "seed") if config.get(k) is not None}
        c["simulators"] = min(config.get("simulators", 2), changes.most_simulators())
        c["options"] = {n: changes.option(config, n) for n in c["options"]}
        c["like"] = folder.name
        if from_run is None and config.get("from") and (folder / POLICY).exists():
            p.start = Start(folder / POLICY, dict(config["from"]), folder / MORE)
            p.start.source, p.start.had, p.start.inherited = config, had, True
        elif from_run:
            p.start = _start(commands, from_run, from_policy, kind)
        p.original = json.loads(json.dumps(c))
        if wanted:  # what was carried over, without what is wanted now
            p.original["task"]["settings"] = carried
    if p.start:
        _begin_with(p, kind, set(given or {}))
    return p


def _start(commands: Commands, run: str, policy: str, method: type) -> Start:
    """A policy of another run, with what this run knew about it."""
    folder = commands.path(run)
    config, had = _had(folder)
    if config["method"]["name"] != method.name:
        raise Problem(f'{folder.name} learned with {config["method"]["name"]}. Its policies can only go on with this method, not with {method.name}')
    policy = str(policy or "best")
    says = {"run": folder.name, "policy": policy.removesuffix(".npz")}
    start = Start(commands._policy_file(folder, policy), says, folder / "state.pt")
    start.source, start.had = config, had
    line = _metrics_of(folder, start.policy.version)
    says["steps"] = line.get("steps", 0)
    says["rate"] = line.get("values", {}).get("learning rate") or had["settings"].get("learning_rate")
    return start


def _metrics_of(folder: Path, update: int) -> dict:
    from polar.rundata import Lines

    return next((m for m in reversed(Lines(folder / "metrics.jsonl").new()) if m["update"] == update), {})


def _begin_with(p: Plan, method: type, given: set) -> None:
    """Nothing is copied from a teacher any more, and a critic that is new must not spoil the policy."""
    config, start = p.config, p.start
    config["from"] = start.says
    names, has = [c.name for c in p.info.observations], start.policy.observation_names
    if len(names) > len(has) and set(has) < set(names) and start.policy.kind != "table":
        start.sees(names)
        p.notes.append(f"The policy does not know {', '.join(n for n in names if n not in has)} yet. They have no effect at first, so it begins with what it can do and learns what they are for.")
    settings = config["method"]["settings"]
    if settings.get("pretrain_steps"):
        if "pretrain_steps" in given:
            raise Problem('A run begins either with a policy or by copying the teacher. Leave out "pretrain_steps" or the policy')
        settings["pretrain_steps"] = 0
    if "like" not in config and method.name in ("SAC", "TD3") and config["losses"].get("teacher", {}).get("on"):
        config["losses"]["teacher"]["on"] = False  # it would pull the policy back to the starting gait
    then = start.had["task"]
    if other := [f"{n} {_said(then[n])} → {_said(v)}" for n, v in config["task"]["settings"].items() if n in then and then[n] != v]:
        p.notes.append(f"The task is set differently than when the policy learned: {', '.join(other)}. It may have to learn some of its movements anew.")


def explore(p: Plan, config: dict, method: type, exploration: float | None, given: set) -> None:
    """After all changes to the config: exploration begins as it was in the policy, or as a person says."""
    if not p.start:
        if exploration is not None:
            raise Problem(f'{config["like"]} did not begin with a policy, so "exploration" has no meaning. It is a setting of the method')
        return
    p.start.read_more(method)
    if exploration is not None:
        exploration = changes.number("exploration", exploration, 0.001, 1000 if p.start.policy.kind == "table" else 2)
        config["from"]["exploration"] = exploration
    elif p.start.inherited:
        return  # its settings are taken over already
    settings = config["method"]["settings"]
    try:
        settings |= {n: v for n, v in method.exploring_like(p.start.policy, exploration, settings).items() if n not in given}
    except ValueError as e:
        raise Problem(str(e)) from None


def take_over(folder: Path, config: dict, method) -> str:
    """Gives a new method the policy that its run begins with. Returns its name for the log."""
    start = start_of(folder, config)
    more = None
    if (folder / MORE).exists():
        import torch

        more = torch.load(folder / MORE, weights_only=False, map_location="cpu")["more"]
    says = start.says
    method.start_from(start.policy, says.get("exploration"), says.get("rate"), says.get("steps") or 0, more)
    return start.name


def start_of(folder: Path, config: dict) -> Start | None:
    if not config.get("from"):
        return None
    if not (folder / POLICY).exists():
        raise Problem(f"The file {POLICY} with the policy that this run begins with is gone from its folder")
    return Start(folder / POLICY, dict(config["from"]))


def next_name(name: str, taken) -> str:
    """svenja-16 -> svenja-17, also if there are only later ones."""
    begin, _ = re.fullmatch(r"(.*?[- ])(\d+)", name).groups() if re.fullmatch(r"(.*?[- ])(\d+)", name) else (f"{name}-", "")
    numbers = [int(t[len(begin):]) for t in [*taken, name] if t.lower().startswith(begin.lower()) and t[len(begin):].isdigit()]
    return f"{begin[:70]}{max(numbers, default=1) + 1}"


def remember(folder: Path, p: Plan, config: dict, by: str) -> None:
    """The first line of the log of a run says where it comes from and what is different there."""
    what = {}
    if p.original:
        what = {"like": [None, config["like"]]} | changes.difference(p.original, config)
        if p.original["seed"] != config["seed"]:
            what["seed"] = [p.original["seed"], config["seed"]]
    if p.start:
        what["begins with"] = [None, p.start.name]
    if what:
        append(folder / "changes.jsonl", [{"time": time.time(), "steps": 0, "update": 0, "by": by, "what": what}])


def describe(p: Plan, taken) -> dict:
    """For the dialog: everything that can be set, with the values it has before a person changes any, as JSON."""
    c = p.config
    items = lambda found, values: [i | {"value": values.get(i["name"], i["standard"])} for i in found]
    texts = {t["name"]: t.get("text", "") for t in p.about["losses"]}
    said = None
    if p.start:
        policy = p.start.policy
        said = c["from"] | {"kind": policy.kind, "spread": float(policy.spread.mean()) if policy.kind in ("gaussian", "squashed") and policy._spread_head is None else None}
    return {
        "like": c.get("like", ""), "task": c["task"]["file"], "task_name": p.info.name, "method": c["method"]["name"], "name": next_name(c["like"], taken) if c.get("like") else "",
        "settings": items(p.about["settings"], c["method"]["settings"]),
        "losses": [{"name": n, "text": texts.get(n, ""), **t} for n, t in c["losses"].items()],
        "rewards": [{"name": t.name, "text": t.text, "weight": c["rewards"][t.name]} for t in p.info.rewards],
        "task_settings": items([s.__dict__ | {"choices": list(s.choices)} for s in p.info.settings], p.task_before),
        "options": items(changes.options(p.info.to_json()), c["options"]),
        "simulators": c["simulators"], "seed": c["seed"], "until": c["until"], "from": said, "notes": p.notes,
    }


# ---- One after the other ---------------------------------------------------------------------------------------------


def _done(config: dict, status: dict) -> bool:
    return bool(config.get("until")) and status.get("steps", 0) >= config["until"]


def queue(folders: list[Path]) -> list[dict]:
    """Which run waits for which: [{"run", "after", "state"}], where state is that of the one it waits for. In the order in which they will begin."""
    found = {}
    configs = {p.name: read_json(p / "config.json") for p in folders}
    if not any(c.get("next") for c in configs.values()):
        return []
    status = {p.name: true_status(p) for p in folders}
    for name, c in configs.items():
        then = c.get("next")
        if then in configs and status[name]["state"] != "finished" and status[then]["state"] not in WORKING and not _done(configs[then], status[then]):
            found[name] = then
    ordered, first = [], [n for n in found if n not in found.values()]
    for name in first:
        while name in found and len(ordered) < len(found):
            ordered.append({"run": found[name], "after": name, "state": status[name]["state"]})
            name = found[name]
    return ordered


def candidates(folders: list[Path], folder: Path) -> list[str]:
    """After which runs this one could begin: those that work, or wait themselves. Nothing if it works itself or has done its steps."""
    now = true_status(folder)
    if now["state"] in WORKING or _done(read_json(folder / "config.json"), now):
        return []
    links = {q["after"]: q["run"] for q in queue(folders)}
    behind = {folder.name}
    while (last := next((r for a, r in links.items() if a in behind and r not in behind), None)):
        behind.add(last)
    working = [p.name for p in folders if true_status(p)["state"] in WORKING]
    return [n for n in dict.fromkeys(working + list(links.values())) if n not in behind]


def _set_next(commands: Commands, folder: Path, name: str, by: str, why: str) -> None:
    """A working run writes its config itself, so it is told."""
    given = {"name": name, "by": by, "why": why}
    lock = Lock(folder)
    if true_status(folder)["state"] in WORKING or not lock.take(2):
        try:
            commands._send(folder, "next", given)
        except Problem as e:
            if "not known here" in str(e):
                raise Problem(f"{folder.name} was started by an older POLAR, which cannot do this while it works. Stop it and let it go on, then it can") from None
            raise
        return
    try:
        put_next(folder, read_json(folder / "config.json"), name, by, why, true_status(folder))
    finally:
        lock.free()


def put_next(folder: Path, config: dict, name: str, by: str, why: str, status: dict) -> dict:
    """The new config, saved and written down."""
    old = config.get("next") or None
    if (name or None) == old:
        return config
    new = {k: v for k, v in config.items() if k != "next"} | ({"next": name} if name else {})
    changes.record(folder, new, {"next": [old, name or None]}, by, why, status.get("steps", 0), status.get("update", 0))
    return new


def can_wait_for(commands: Commands, after: str) -> Path:
    first = commands.path(after)
    status = true_status(first)
    if status["state"] == "finished" or _done(read_json(first / "config.json"), status):
        raise Problem(f"{first.name} has finished already. A run that shall follow it can start now")
    last = commands.path(_last(commands, first.name))
    _set_next(commands, last, read_json(last / "config.json").get("next", ""), "", "")  # changes nothing, but tells now whether it can be done, before a new run is made for it
    return first


def _last(commands: Commands, name: str) -> str:
    """The end of the queue that begins with this run."""
    links = {q["after"]: q["run"] for q in queue(commands.runs())}
    while name in links:
        name = links[name]
    return name


def start_after(commands: Commands, run: str, after: str, by: str, why: str) -> dict:
    """Puts a run at the end of the queue behind another one, or takes it out of the queue."""
    if not run:
        raise Problem("Say which run shall wait")
    folder = commands.path(run)
    links = {q["after"]: q["run"] for q in queue(commands.runs())}
    before = next((a for a, r in links.items() if r == folder.name), "")
    if not after:
        if not before:
            raise Problem(f"{folder.name} does not wait for another run")
        _take_out(commands, folder, before, by, why)
        return {"run": folder.name, "after": "", "queue": queue(commands.runs())}
    first, now = can_wait_for(commands, after), true_status(folder)
    if first == folder:
        raise Problem("A run cannot wait for itself")
    if now["state"] in WORKING:
        raise Problem(f"{folder.name} is working already")
    if _done(read_json(folder / "config.json"), now):
        raise Problem(f'{folder.name} has done all its steps. Set "until" to a larger number first')
    if before == first.name:
        return {"run": folder.name, "after": before, "queue": queue(commands.runs())}
    behind = folder.name
    while behind in links:
        behind = links[behind]
        if behind == first.name:
            raise Problem(f"{first.name} already begins after {folder.name}")
    if before:
        _take_out(commands, folder, before, by, why)
    last = _last(commands, first.name)
    _set_next(commands, commands.path(last), folder.name, by, why)
    return {"run": folder.name, "after": last, "queue": queue(commands.runs())}


def _take_out(commands: Commands, folder: Path, before: str, by: str, why: str) -> None:
    """The gap is closed: what waited for this run waits for the one before it."""
    behind = read_json(folder / "config.json").get("next", "")
    _set_next(commands, commands.path(before), behind, by, why)
    if behind:
        _set_next(commands, folder, "", by, why)


def start_next(folder: Path, say) -> None:
    """Called by a run that has just finished, when its simulators are closed. One after the other, so together they do not use more simulators than one of them."""
    from polar.commands import Commands

    commands, config, passed = Commands(folder.parent), read_json(folder / "config.json"), {folder.name}
    name = config.get("next", "")
    while name and name not in passed:
        passed.add(name)
        then = read_json(folder.parent / name / "config.json")
        if not then:
            say(f"{name} should be next, but it is gone")
            break
        status = true_status(folder.parent / name)
        if status["state"] in WORKING:
            say(f"{name} should be next, but it is working already")
            break
        if _done(then, status):
            say(f"{name} should be next, but it has done all its steps")
            name = then.get("next", "")
            continue
        try:
            commands.start(name)
            say(f"{name} is next")
        except Problem as e:
            say(f"{name} should be next, but: {e}")
        break
    lock = Lock(folder)
    if lock.take(1):  # it has had its turn; if this run goes on one day, it does not begin again
        try:
            write_json(folder / "config.json", {k: v for k, v in read_json(folder / "config.json").items() if k != "next"})
        finally:
            lock.free()
