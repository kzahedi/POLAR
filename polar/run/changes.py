"""Checks what a person or Claude wants to set, with answers in plain words, and works out what changes."""

from __future__ import annotations

import copy
import math
import os
import time
from pathlib import Path
from typing import Any

from polar.run.folder import Problem, append, write_json

OTHER_SHAPE = "This changes what the agent sees, does or gets. Make a new run with it"
PARTS = ("settings", "losses", "rewards", "simulators", "until", "task")


def most_simulators() -> int:
    return max(1, (os.cpu_count() or 3) - 2)


def _names(names) -> str:
    return ", ".join(names) or "none"


def _find(kind: str, name: str, items: list[dict]) -> dict:
    for item in items:
        if item["name"] == name:
            return item
    raise Problem(f'There is no {kind} "{name}"; there are: {_names(i["name"] for i in items)}')


def _group(kind: str, given: Any) -> dict:
    if not isinstance(given, dict):
        raise Problem(f'"{kind}" must be names with values, such as {{"name": 1}}')
    return given


def number(name: str, value: Any, low: float | None = None, high: float | None = None, whole: bool = False) -> float | int:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            pass
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Problem(f'"{name}" must be a number, not {value!r}')
    if whole:
        if value != int(value):
            raise Problem(f'"{name}" must be a whole number, not {value}')
        value = int(value)
    if low is not None and value < low:
        raise Problem(f'"{name}" must be at least {low:g}, not {value:g}')
    if high is not None and value > high:
        raise Problem(f'"{name}" must be at most {high:g}, not {value:g}')
    return value


def setting(item: dict, value: Any) -> Any:
    """The value for a setting, checked."""
    name, kind = item["name"], item["kind"]
    if kind in ("number", "whole"):
        return number(name, value, item.get("low"), item.get("high"), kind == "whole")
    if kind == "switch":
        if not isinstance(value, bool):
            raise Problem(f'"{name}" is a switch: true or false, not {value!r}')
    elif kind == "choice":
        if value not in item["choices"]:
            raise Problem(f'"{name}" cannot be {value!r}; it can be: {_names(map(str, item["choices"]))}')
    elif not isinstance(value, str):
        raise Problem(f'"{name}" must be a text, not {value!r}')
    return value


def apply(config: dict, task: dict, method: dict, change: dict, begun: bool) -> tuple[dict, dict]:
    """The new config and what is different: {path: [old, new]}. `begun`: the run has already learned something, so what fixes its shape cannot change any more."""
    if unknown := set(change) - set(PARTS):
        raise Problem(f"\"{sorted(unknown)[0]}\" cannot be changed; what can be changed: {_names(PARTS)}")
    new = copy.deepcopy(config)
    for part, items, values in (("setting", method["settings"], new["method"]["settings"]), ("setting of the task", task["settings"], new["task"]["settings"])):
        key = "settings" if part == "setting" else "task"
        for name, value in _group(key, change.get(key) or {}).items():
            item = _find(part, name, items)
            if begun and not item.get("live", True):
                raise Problem(f'"{name}" can only be set before a run learns. Make a new run with it')
            values[name] = setting(item, value)
    for name, value in _group("rewards", change.get("rewards") or {}).items():
        _find("reward term", name, task["rewards"])
        new["rewards"][name] = number(name, value)
    for name, value in _group("losses", change.get("losses") or {}).items():
        _find("loss term", name, [{"name": n} for n in new["losses"]])
        value = {"on": value} if isinstance(value, bool) else value if isinstance(value, dict) else {"weight": value}
        if unknown := set(value) - {"weight", "on"}:
            raise Problem(f'A loss term has "weight" and "on", but no "{sorted(unknown)[0]}"')
        if "weight" in value:
            new["losses"][name]["weight"] = number(name, value["weight"])
        if "on" in value:
            if not isinstance(value["on"], bool):
                raise Problem(f'"on" of "{name}" must be true or false')
            new["losses"][name]["on"] = value["on"]
    if change.get("simulators") is not None:
        new["simulators"] = number("simulators", change["simulators"], 1, most_simulators(), whole=True)
    if change.get("until") is not None:
        new["until"] = number("until", change["until"], 1, whole=True)
    return new, difference(config, new)


def difference(old: dict, new: dict) -> dict[str, list]:
    """{"rewards/sliding feet": [-0.3, -0.5], …}"""
    paths = {}
    for path, a, b in (("settings", old["method"]["settings"], new["method"]["settings"]), ("task", old["task"]["settings"], new["task"]["settings"]), ("rewards", old["rewards"], new["rewards"])):
        paths |= {f"{path}/{n}": [a.get(n), b[n]] for n in b if a.get(n) != b[n]}
    for name, term in new["losses"].items():
        before = old["losses"].get(name, {})
        paths |= {f"losses/{name}/{k}": [before.get(k), v] for k, v in term.items() if before.get(k) != v}
    return paths | {k: [old.get(k), new[k]] for k in ("simulators", "until") if old.get(k) != new[k]}


def same_shape(a: dict, b: dict) -> bool:
    """Whether a policy for one task (as JSON) also fits the other."""
    names = lambda t: [[c["name"] for c in t[k]] for k in ("observations", "actions", "rewards")] + [list(t["states"])]
    return names(a) == names(b)


def record(folder: Path, config: dict, what: dict, by: str, why: str, steps: int, update: int) -> None:
    """Saves the new config and writes down who changed what."""
    write_json(folder / "config.json", config)
    line = {"time": time.time(), "steps": steps, "update": update, "by": by, "what": what}
    append(folder / "changes.jsonl", [line | ({"why": why} if why else {})])
