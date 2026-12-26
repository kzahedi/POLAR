"""Puts a policy into a folder in which it can be used without POLAR: numbers, names, ranges, words, and an example in Python that needs only numpy. No Qt in here."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from polar import rates
from polar.policy import Policy
from polar.run.folder import Problem, plain, read_json

EXAMPLE = Path(__file__).with_name("export_example.py")
FILES = {"policy.json": "names, units and ranges of the inputs and commands, and the steps between them in words", "weights.npz": "the numbers of the policy", "policy.py": "an example in Python that needs only numpy",
         "examples.json": "some inputs with the answers of POLAR, to check a program of your own", "task.py": "the task as it was when the run was made. It says how the inputs are calculated"}


def export(folder: Path, file: Path, to: Path | None, exports: Path) -> dict:
    """`to`: a new or empty folder. If it is not given, one with the name of the run and the number of the update is made in `exports`."""
    p, task, config = Policy.load(file), read_json(folder / "task.json"), read_json(folder / "config.json")
    channels = lambda names, there: [{"name": n, "low": -1.0, "high": 1.0, "unit": ""} | {k: v for k, v in there.get(n, {}).items() if k in ("low", "high", "unit")} for n in names]
    named = lambda key: {c["name"]: c for c in task.get(key, [])}
    about = {
        "format": "polar-policy", "version": 1, "run": folder.name, "update": p.version, "task": task.get("name", ""), "steps_per_second": task.get("steps_per_second"),
        "kind": p.kind, "activation": p.activation, "layers": len(p.layers()),
        "inputs": channels(p.observation_names, named("observations")), "commands": channels(p.action_names, named("actions")), "states": p.state_names,
        "steps": _steps(p, config, task),
        "task_settings": {s["name"]: {"value": config["task"].get("settings", {}).get(s["name"], s["standard"]), "unit": s.get("unit", ""), "text": s.get("text", "")} for s in task.get("settings", [])},
    }
    if task.get("uses_yars"):
        solver = rates.chosen(config)
        about |= {k: v for k, v in (("physics_per_second", task.get("physics_per_second")), ("solver_iterations", solver or task.get("robot_solver_iterations"))) if v}
        about["simulated"] = rates.sentence(task, solver)
    numbers = {"p": p.table()} if p.kind == "table" else {"mean": p.mean_seen, "spread": p.spread_seen}
    for k, (w, b) in enumerate(p.layers(), 1):
        numbers |= {f"layer {k} weights": w, f"layer {k} bias": b}
    if to and to.exists() and (not to.is_dir() or any(to.iterdir())):
        raise Problem(f"{to} is there already and not empty. Choose a new folder")
    if not to:
        name = f"{folder.name} update {p.version}"
        to = next(t for i in range(1, 10_000) if not (t := exports / (name if i == 1 else f"{name} {i}")).exists())
    to.mkdir(parents=True, exist_ok=True)
    np.savez(to / "weights.npz", **numbers)
    write = lambda name, value: (to / name).write_text(json.dumps(plain(value), indent=1, ensure_ascii=False), encoding="utf-8")
    write("examples.json", _examples(p))
    write("policy.json", about)
    shutil.copyfile(EXAMPLE, to / "policy.py")
    if (folder / "task.py").exists():
        shutil.copyfile(folder / "task.py", to / "task.py")
    (to / "README.md").write_text(_words(about, to), encoding="utf-8")
    return {"run": folder.name, "update": p.version, "folder": str(to), "files": sorted(f.name for f in to.iterdir())}


def _steps(p: Policy, config: dict, task: dict) -> list[str]:
    """What happens from the robot to the network and from there to the motors, in words."""
    rate = f"{task['steps_per_second']:g} times per second" if task.get("steps_per_second") else "in each step"
    if p.kind == "table":
        return [f"Find the number of the state among \"states\", counted from 0, {rate}. How a state follows from the values of the robot is written in task.py.", "Take the action with the largest probability in the row of this state."]
    steps = [f"Read all inputs in the order of \"inputs\", {rate}.",
             "Scale each input: 2 * (value - low) / (high - low) - 1. Cut it off at -5 and 5.",
             "Normalise it with what was usual while it learned: (input - mean) / spread. Cut it off at -10 and 10.",
             f"Run it through {len(p.layers())} layers: input * weights + bias, and after each but the last {'tanh' if p.activation == 'tanh' else 'the larger of 0 and the value (ReLU)'}."]
    if p.kind == "categorical":
        return steps + ["Take the action with the largest output."]
    if p.kind == "squashed":
        steps.append("Put the outputs through tanh.")
    steps.append("Cut each action off at -1 and 1.")
    from polar.task import load_task, settings_of

    try:
        its = load_task(config["task"]["file"])
        steps += its(settings_of(its, config)).explain_commands()
    except Exception as e:  # noqa: BLE001 - the rest of the policy is still worth having
        steps.append(f"The task may change the action in its function command, see task.py. It could not be loaded to say more ({type(e).__name__}).")
    return steps + ["Give it to the motors in their units: low + (command + 1) / 2 * (high - low)."]


def _examples(p: Policy, many: int = 8) -> list[dict]:
    g = np.random.default_rng(0)
    if p.kind == "table":
        return [{"inputs": [], "state": int(s), "action": p.act(None, int(s), explore=False)[0]} for s in g.integers(len(p.state_names), size=many)]
    seen = [(p.mean_seen + p.spread_seen * g.normal(size=len(p.mean_seen))).astype(np.float32) for _ in range(many)]
    return [{"inputs": x, "state": -1, "action": p.act(x, explore=False)[0]} for x in seen]


def _words(about: dict, to: Path) -> str:
    def table(rows: list[dict]) -> str:
        return "\n".join(["| Number | Name | Low | High | Unit |", "|---|---|---|---|---|"] + [f"| {i} | {r['name']} | {r['low']:g} | {r['high']:g} | {r['unit']} |" for i, r in enumerate(rows)])

    choices = about["kind"] in ("table", "categorical")
    parts = [f"# {about['run']}, update {about['update']}", f"A policy for the task \"{about['task']}\", learned with POLAR. It acts without exploration here.",
             "## Files\n\n" + "\n".join(f"- `{n}`: {t}" for n, t in FILES.items() if (to / n).exists()),
             "## From the robot to the motors\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(about["steps"], 1)),
             "To check it, run `python policy.py`. It compares its answers with those of POLAR."]
    if about.get("simulated"):
        parts.append(f"## The simulator\n\nHow the robot was simulated in YARS while the policy learned, from large to small. {about['simulated']}.")
    if about["kind"] != "table":
        parts.append("## Inputs\n\n" + table(about["inputs"]))
    parts.append("## Actions to choose from\n\n" + "\n".join(f"{i}. {c['name']}" for i, c in enumerate(about["commands"])) if choices else "## Commands\n\n" + table(about["commands"]))
    if about["task_settings"]:
        parts.append("## Settings of the task\n\nThe robot of the policy was built with them.\n\n" + "\n".join(f"- {n.replace('_', ' ')}: {s['value']} {s['unit']}".rstrip() + f". {s['text']}" for n, s in about["task_settings"].items()))
    return "\n\n".join(parts) + "\n"
