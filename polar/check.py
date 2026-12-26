"""Looks at a robot and says what is suspicious about it, in plain words: what it is, what it means and what to do. Without YARS and without Qt.

A false alarm does more harm than a finding that is missing: whoever is warned for nothing does not read the next warning.
So every rule here has a wide margin.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from polar.body import Axis, Body, Joint, inside, load, number, turns
from polar.yars import YarsError, find_yars

GRAVITY = 9.81
DEEP = 0.01  # parts may go into each other by this share of the size of the smaller one: a simulator lets them do that a little when they touch
POSES = 200  # so many are tried to find out which parts can meet
FAR = 30  # times weaker or stronger than other joints
UNEVEN = 300  # times heavier than the part at the other side of a joint
SPARE = 3  # a joint counts as too weak only if it lacks this factor, since a leg can also lean on its neighbours
EVERY = 10  # steps of a recording
RECORDINGS = 3  # the newest ones


@dataclass(frozen=True)
class Finding:
    kind: str
    serious: bool
    what: str  # a short sentence
    means: str
    do: str


def _some(names: list[str], most: int = 3) -> str:
    names = list(dict.fromkeys(names))
    if len(names) > most:
        return ", ".join(names[:most]) + f" and {len(names) - most} more"
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _length(metres: float) -> str:
    return f"{metres:.2g} m" if metres >= 1 else f"{metres * 100:.1f} cm" if metres >= 0.001 else f"{metres * 1000:.1g} mm"


def _about(value: float) -> str:
    """With two digits that count."""
    return f"{float(f'{value:.2g}'):,g}"


# ---- The robot alone -------------------------------------------------------------------------------------------------


def look(body: Body, robot: dict, environment: dict, folder: Path, switch: str = "", simulator: dict | None = None) -> list[Finding]:
    """All that is suspicious about a robot, the serious things first. switch: the setting of the task that lets its parts collide."""
    found = [*_files(body, robot, folder), *_frequencies(robot, simulator or {}), *_joints(body), *_masses(body), *_collisions(body, switch), *_strength(body), *_grip(body, environment)]
    return sorted(found, key=lambda f: not f.serious)


def _files(body: Body, robot: dict, folder: Path) -> list[Finding]:
    def names(value: Any, key: str) -> list[str]:
        if isinstance(value, dict):
            return ([value[key]] if isinstance(value.get(key), str) else []) + [n for v in value.values() for n in names(v, key)]
        return [n for v in value for n in names(v, key)] if isinstance(value, list) else []

    files = list(dict.fromkeys(names(robot, "filename")))
    out, missing = [], [n for n in files if not (folder / n).is_file()]
    if missing:
        out.append(Finding("missing files", True, f"Files of the robot are missing: {_some(missing)}", "YARS cannot build the robot without the shapes of its parts.", "Put the files beside the robot file, or correct their names in it."))
    elif body.unread:
        out.append(Finding("unread shapes", False, f"Shapes cannot be read: {_some(body.unread)}", "POLAR could not check these parts, and YARS may not be able to use them either.", "Save the shapes as PLY files in text form."))
    try:
        yars = find_yars().parent
        looked = {(folder / n).parent for n in files} | {(yars.parent if yars.name == "bin" else yars) / "meshes"}
        if unseen := [n for n in names(robot, "mesh_name") if not any((place / n).is_file() for place in looked)]:
            out.append(Finding("missing pictures", False, f"Shapes for the window of YARS are missing: {_some(unseen)}", "The robot can learn without them, but it cannot be shown in Live or in a video.", "Put these files beside the other shapes of the robot."))
    except YarsError:
        pass  # without YARS nobody knows what else it brings
    if body.nowhere:
        out.append(Finding("joints to nowhere", True, f"Joints name parts that do not exist: {_some([f'{j} ({p})' for j, p in body.nowhere])}", "YARS cannot build the robot.", "Correct the names of the parts in these joints."))
    return out


def _frequencies(robot: dict, simulator: dict) -> list[Finding]:
    """YARS looks at this while it starts, and ends if it does not fit."""
    controller = inside(robot, "controller")
    if not controller:
        return []
    physics, decisions = (int(number(d.get("frequency")) or 0) for d in (simulator, controller))
    decisions = decisions or 10  # what YARS takes if the file does not say it
    if physics <= 0 or decisions < 0 or physics % decisions == 0:
        return []
    fits = " or ".join(str(n * decisions) for n in (physics // decisions, physics // decisions + 1) if n)
    return [Finding("uneven frequencies", True, "The physics steps cannot be shared out evenly among the decisions of the policy", f"The robot file wants {physics} physics steps and {decisions} decisions per second, that is {physics / decisions:.3g} physics steps for each decision. YARS needs a whole number there and ends as soon as it is started.", f'Change the "frequency" of the "simulator" in the robot file, for example to {fits}, or that of the "controller".')]


def _axes(body: Body) -> list[tuple[Joint, Axis]]:
    return [(j, a) for j in body.joints for a in j.axes]


def _joints(body: Body) -> list[Finding]:
    out, axes = [], _axes(body)
    span = lambda a: None if a.low is None or a.high is None else a.high - a.low
    if wrong := [a.name for _, a in axes if (s := span(a)) is not None and s < 0]:
        out.append(Finding("range the wrong way round", True, f"The range of joints is the wrong way round: {_some(wrong)}", "The smallest angle is larger than the largest one. YARS then ignores the range, and the joint can turn all the way round.", 'Exchange "min" and "max" of the "deflection" of these joints.'))
    if empty := [a.name for _, a in axes if a.active and span(a) == 0]:
        out.append(Finding("empty range", True, f"Joints cannot move: {_some(empty)}", "Their smallest and largest angle are the same, so whatever the policy commands does nothing.", 'Give these joints a range with "deflection", or make them fixed.'))
    if blind := [a.name for _, a in axes if a.active and span(a) is None and a.kind in ("angular", "positional")]:
        out.append(Finding("no range", True, f"Joints have no range: {_some(blind)}", "Their commands mean a place in the range, so without one they mean nothing.", 'Give these joints a range with "deflection".'))
    if free := [a.name for j, a in axes if a.turning and span(a) is None and a.kind in ("force", "velocity") and not _is_wheel(body, j, a)]:
        out.append(Finding("no limit", False, f"Joints have no limit: {_some(free)}", "They can turn all the way round. That is right for wheels, but these parts do not look like wheels.", 'Give these joints a range with "deflection" if they shall not turn round and round.'))
    if idle := [a.name for _, a in axes if a.active and (a.force is None or a.force <= 0)]:
        out.append(Finding("no strength", True, f"Joints have motors without strength: {_some(idle)}", "Whatever the policy commands, these joints do not push.", 'Give them a strength with "force_max".'))
    return out


def _middle(body: Body, solids: set[int]) -> tuple[np.ndarray, float]:
    """The centre of mass at the start, and the mass."""
    parts = [p for p in body.parts if p.solid in solids]
    mass = sum(p.mass for p in parts)
    places = [p.shape.place[1] if p.shape else p.place[1] for p in parts]
    return sum(p.mass * x for p, x in zip(parts, places)) / mass if mass > 0 else np.mean(places, 0), mass


def _is_wheel(body: Body, j: Joint, a: Axis) -> bool:
    """Whether one of the two sides is balanced around the axis."""
    for solid in (j.source, j.destination):
        if solid >= 0 and (sizes := [p.shape.size for p in body.parts if p.solid == solid and p.shape]):
            if np.linalg.norm(np.cross(a.way, _middle(body, {solid})[0] - j.place)) < 0.05 * max(sizes):
                return True
    return False


def _masses(body: Body) -> list[Finding]:
    mass, name = {}, {}
    for p in body.parts:
        mass[p.solid] = mass.get(p.solid, 0.0) + p.mass
        name.setdefault(p.solid, p.name)
    out, none = [], [s for s, m in mass.items() if m <= 0]
    if none:
        many = len(none) > 1 or any(mass[s] < 0 for s in none)
        out.append(Finding("no mass", many, f"Parts have no mass: {_some([name[s] for s in none])}", "For YARS a part without mass hangs still in the air, whatever pulls at it. That is right for the base of an arm that is fixed to the ground, and wrong for everything that shall move.", 'Give these parts a mass with "mass_kg", unless they shall stand still.'))
    uneven = []
    for j in body.joints:
        if min(j.source, j.destination) >= 0:
            a, b = sorted((body.mass[body.group[s]], name[s]) for s in (j.source, j.destination))
            if a[0] > 0 and b[0] > UNEVEN * a[0]:
                uneven.append((b[0] / a[0], a[1], b[1]))
    if uneven:
        factor, light, heavy = max(uneven)
        out.append(Finding("uneven masses", False, f"The masses are very uneven: {heavy} is {_about(factor)} times heavier than {light}", "A simulator calculates joints between very light and very heavy parts badly. They tremble or come apart.", "Make the light parts heavier or the heavy ones lighter, as far as the robot allows it."))
    return out


STILL = np.eye(3), np.zeros(3)


def _allowed(body: Body, i: int, k: int) -> float:
    return DEEP * min(body.parts[i].shape.size, body.parts[k].shape.size)


def _collisions(body: Body, switch: str) -> list[Finding]:
    out, name = [], lambda pair: " with ".join(body.parts[i].name for i in pair)
    begin = {pair: d for pair in body.pairs(moving=False) if (d := body.depth(*pair, STILL, STILL)) > _allowed(body, *pair)}
    if not body.selves and (meet := can_meet(body)):
        do = f'Switch on "{switch}" in the settings of the task' if switch else 'Write "selfCollide": true into the "body" of the robot file'
        out.append(Finding("no collisions", True, "Parts of the body can pass through each other", f"Nothing stops them from being in the same place, for example {_some([name(p) for p in meet])}. A policy learns to use that and moves as no real body can.", f"{do}. That has to be done before a run learns, so one that has begun needs a new run."))
    if begin:
        deepest = max(begin, key=begin.get)
        means = "YARS pushes them apart with great force as soon as it starts." if body.selves else "As long as parts can pass through each other that does no harm. As soon as they collide, YARS pushes these apart with great force."
        out.append(Finding("overlap at the start", body.selves, f"Parts are inside each other at the start: {_some([name(p) for p in begin])}", f"The deepest are {name(deepest)}, by {_length(begin[deepest])}. No joint connects them. {means}", "Move these parts apart in the robot file, or make them smaller."))
    return out


def can_meet(body: Body) -> list[tuple[int, int]]:
    """Parts that get into each other in some pose the joints allow, those that do so most easily first."""
    poses, found = body.poses(POSES), []
    for i, k in body.pairs():
        a, b = body.parts[i], body.parts[k]
        first, second = poses[body.group[a.solid]], poses[body.group[b.solid]]
        if body.tree_of[body.group[a.solid]] != body.tree_of[body.group[b.solid]]:
            continue  # nobody knows how these two can lie to each other
        gap = (first[0] @ a.shape.place[1] + first[1]) - (second[0] @ b.shape.place[1] + second[1])
        for n in np.flatnonzero(np.linalg.norm(gap, axis=1) < a.shape.radius + b.shape.radius):
            if body.depth(i, k, (first[0][n], first[1][n]), (second[0][n], second[1][n])) > _allowed(body, i, k):
                found.append((int(n), (i, k)))
                break
    return [pair for _, pair in sorted(found)]


def _outside(body: Body) -> list[tuple[Joint, set[int]]]:
    """For each joint of the tree the solids that hang on it, seen from the heaviest group."""
    hangs = {to: {to} for _, _, to, _ in body.tree}
    for _, at, to, _ in reversed(body.tree):
        if at in hangs:
            hangs[at] |= hangs[to]
    return [(j, {s for s in range(body.solids) if body.group[s] in hangs[to]}) for j, _, to, _ in body.tree]


def _feet(body: Body) -> dict[int, np.ndarray]:
    """The solids that stand on the ground at the start, with their lowest point."""
    lowest = {}
    for p in body.parts:
        if p.shape:
            points = p.shape.points @ p.shape.place[0].T + p.shape.place[1]
            low = points[points[:, 2] < points[:, 2].min() + 1e-3 * p.shape.size].mean(0)
            if p.solid not in lowest or low[2] < lowest[p.solid][2]:
                lowest[p.solid] = low
    if not lowest:
        return {}
    ground = min(p[2] for p in lowest.values())
    size = max(p.shape.size for p in body.parts if p.shape)
    return {s: p for s, p in lowest.items() if p[2] < ground + 0.05 * size}


def _strength(body: Body) -> list[Finding]:
    if body.loops:
        return []  # several joints share the load there
    out, rows, feet = [], [], _feet(body)
    weight = sum(max(0.0, m) for m in body.mass.values()) * GRAVITY
    for j, solids in _outside(body):
        middle, mass = _middle(body, solids)
        size = max([p.shape.size for p in body.parts if p.solid in solids and p.shape] or [0.0])
        down = np.cross(middle - j.place, (0, 0, -mass * GRAVITY))
        stands = [np.cross(feet[s] - j.place, (0, 0, weight / len(feet))) for s in solids if s in feet and not body.held]
        for a in j.axes:
            if a.active and a.turning and a.force and a.force > 0:
                rows.append({"name": a.name, "force": a.force, "load": mass * GRAVITY * max(size / 2, float(np.linalg.norm(middle - j.place))), "lifts": abs(float(a.way @ down)), "carries": abs(float(a.way @ (down + sum(stands)))) if stands else 0.0})
    if too_weak := [r for r in rows if r["force"] * SPARE < max(r["lifts"], r["carries"])]:
        worst = max(too_weak, key=lambda r: max(r["lifts"], r["carries"]) / r["force"])
        what = "carry the robot when it stands" if worst["carries"] >= worst["lifts"] else "lift what hangs on it"
        out.append(Finding("too weak for the weight", True, f"Joints are too weak for the weight they carry: {_some([r['name'] for r in too_weak])}", f"{worst['name']} can push with {worst['force']:.3g} Nm. To {what} it needs about {_about(max(worst['lifts'], worst['carries']))} Nm.", 'Make these joints stronger ("force_max" in the robot file, or a setting of the task), or the robot lighter.'))
    rows.sort(key=lambda r: r["force"])
    jumps = [b["force"] / a["force"] for a, b in zip(rows, rows[1:])]
    if jumps and max(jumps) >= FAR:
        k = int(np.argmax(jumps)) + 1
        weak, strong = rows[:k], rows[k:]
        middle = lambda some, what: float(np.median([what(r) for r in some]))
        force, share = lambda r: r["force"], lambda r: r["force"] / max(r["load"], 1e-9)
        if middle(strong, share) >= FAR * middle(weak, share):  # a finger may be weaker than an arm, because it carries less
            few, others, word = (weak, strong, "weaker") if len(weak) <= len(strong) else (strong, weak, "stronger")
            if {r["name"] for r in few} == {r["name"] for r in too_weak}:
                return out  # said already, and with more weight
            factor = middle(strong, force) / middle(weak, force)
            out.append(Finding("uneven strength", False, f"Joints are {_about(factor)} times {word} than the others: {_some([r['name'] for r in few])}", f"They have {_about(middle(few, force))} Nm, the others {_about(middle(others, force))} Nm. The difference is much larger than that of the weights they move, so it may be a slip in the robot file.", 'Compare "force_max" of these joints with the others.'))
    return out


def _grip(body: Body, environment: dict) -> list[Finding]:
    out, feet = [], _feet(body)
    if not feet or body.held:
        return out
    if environment.get("ground", 0) == 0 and not any(isinstance(v, (dict, list)) and v for k, v in environment.items() if k != "gravitation"):
        out.append(Finding("no ground", True, "There is no ground", "The robot falls without end.", 'Write "ground": {} into the "environment" of the robot file.'))
    friction, name = {}, {}
    for p in body.parts:
        friction.setdefault(p.solid, p.friction)
        name.setdefault(p.solid, p.name)
    heaviest = body.group[max(range(body.solids), key=lambda s: body.mass[body.group[s]])]
    smooth = [s for s in feet if friction[s] <= 0]
    moved = [s for s in smooth if body.group[s] != heaviest]
    if smooth and (moved or len(smooth) == len(feet)):  # a trunk that glides on a smooth skid beside its wheels is meant to
        out.append(Finding("no friction", len(smooth) == len(feet), f"Feet have no friction: {_some([name[s] for s in moved or smooth])}", "They slide on the ground as on ice, so the robot cannot push itself off with them.", 'Give these parts a friction with "friction_value", about 1.'))
    low, high = (np.array([f(p.shape.points @ p.shape.place[0].T + p.shape.place[1], 0) for p in body.parts if p.shape]) for f in (np.min, np.max))
    low, high = low.min(0), high.max(0)
    icy = []
    for p in Body({"body": {k: v for k, v in environment.items() if k != "ground"}}, Path()).parts:
        if p.friction <= 0 and p.shape:
            points = p.shape.points @ p.shape.place[0].T + p.shape.place[1]
            a, b = points.min(0), points.max(0)
            if (a[:2] < high[:2]).all() and (b[:2] > low[:2]).all() and b[2] <= low[2] + 0.05 * (high[2] - low[2]):
                icy.append(p.name)
    if icy:
        out.append(Finding("smooth ground", True, f"The robot stands on something without friction: {_some(icy)}", "Its feet slide there as on ice.", 'Give it a friction with "friction_value", about 1.'))
    return out


# ---- What happened in a run ------------------------------------------------------------------------------------------


def places(body: Body, robot: dict, names: list[str], signals: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """The movements since the start of all parts whose place and turn are among the signals."""
    column = {n: i for i, n in enumerate(names)}
    sensors: dict[tuple[str, str], tuple[str, dict]] = {}
    for s in robot.get("sensors") or []:
        if s.get("#tag") in ("position", "orientation") and all((s.get("coordinates") or {}).get(a) for a in "xyz"):
            sensors.setdefault((str(inside(s, "object").get("name")), s["#tag"]), (str(s["name"]).removeprefix("sensor "), s))
    out = {}
    for i, p in enumerate(body.parts):
        both = [sensors.get((p.name, tag)) for tag in ("position", "orientation")]
        if not p.shape or None in both or any(f"{n} {k}" not in column for n, _ in both for k in (1, 2, 3)):
            continue
        at, turn = (signals[:, [column[f"{n} {k}"] for k in (1, 2, 3)]] for n, _ in both)
        turn = turns(np.radians(turn) if both[1][1].get("type", "deg") == "deg" else turn) @ p.place[0].T
        out[i] = turn, at - turn @ p.place[1]
    return out


def crossings(body: Body, robot: dict, recording: Path) -> tuple[int, dict[tuple[int, int], list[float]]]:
    """How many moments of a recorded episode were looked at, and how deep parts were in each other whenever they were. None could be looked at if the robot does not report where its parts are."""
    with np.load(recording, allow_pickle=False) as z:
        if "signals" not in z.files:
            return 0, {}
        names, signals = [str(n) for n in z["signal_names"]], z["signals"][::EVERY].astype(float)
    where = places(body, robot, names, signals)
    pairs = [(i, k) for i, k in body.pairs() if i in where and k in where]
    if not pairs:
        return 0, {}
    out = {}
    for i, k in pairs:
        (a, b), (c, d) = where[i], where[k]
        gap = (a @ body.parts[i].shape.place[1] + b) - (c @ body.parts[k].shape.place[1] + d)
        close = np.flatnonzero(np.linalg.norm(gap, axis=1) < body.parts[i].shape.radius + body.parts[k].shape.radius)
        if depths := [x for n in close if (x := body.depth(i, k, (a[n], b[n]), (c[n], d[n])))]:
            out[i, k] = depths
    return len(signals), out


# ---- Everything together ---------------------------------------------------------------------------------------------


class Checker:
    """Remembers what it has already looked at, since a look takes up to some seconds. Several threads may ask."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.robots: dict[str, tuple[Body, dict, list[Finding]]] = {}
        self.recordings: dict[tuple[str, str, int], tuple[int, dict]] = {}

    def robot(self, file: Path, build: Callable[[dict], None] = lambda robot: None, switch: str = "") -> tuple[str, Body, dict, list[Finding]]:
        whole = load(file)["yars"]
        robot = whole["robots"][0]
        robot = robot.get("robot", robot)
        build(robot)
        environment, simulator = whole.get("environment") or {}, inside(whole, "simulator")
        key = hashlib.sha256(json.dumps([str(file), switch, robot, environment, simulator], sort_keys=True, default=str).encode()).hexdigest()
        with self.lock:
            if key not in self.robots:
                body = Body(robot, file.parent)
                _forget(self.robots, 8)
                self.robots[key] = body, robot, look(body, robot, environment, file.parent, switch, simulator)
            return key, *self.robots[key]

    def task(self, task_class: type, settings: dict | None = None) -> tuple[str, Body, dict, list[Finding]] | None:
        """The robot as this task builds it. None if the task has no robot of YARS."""
        task = task_class(settings)
        if not task.robot:
            return None
        return self.robot(task.robot_file(), task.build, _switch(task_class, task, settings or {}))

    def recorded(self, key: str, body: Body, robot: dict, files: list[Path]) -> tuple[dict | None, list[Finding]]:
        """What the newest recordings of a run show. None if the robot does not report where its parts are."""
        moments, deep, looked = 0, {}, 0
        for file in files[-RECORDINGS:]:
            with self.lock:
                try:
                    known = (key, str(file), file.stat().st_mtime_ns)
                    if known not in self.recordings:
                        found = crossings(body, robot, file)
                        _forget(self.recordings, 200)
                        self.recordings[known] = found
                except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                    continue  # deleted or broken; nothing to say about it
                n, found = self.recordings[known]
            moments, looked = moments + n, looked + bool(n)
            for pair, depths in found.items():
                deep.setdefault(pair, []).extend(depths)
        if not moments:
            return None, []
        rows = [{"parts": [body.parts[i].name for i in pair], "share": len(d) / moments, "deepest_m": max(d), "too_deep": sum(x > _allowed(body, *pair) for x in d)} for pair, d in deep.items()]
        rows.sort(key=lambda r: -r["deepest_m"])
        bad, out = [r for r in rows if r["too_deep"] > 1], []
        if bad:
            each = "; ".join(f"{' with '.join(r['parts'])} in {max(1, round(100 * r['share']))} % of the time, up to {_length(r['deepest_m'])} deep" for r in bad[:3])
            if body.selves:
                means, do = "They collide, but the simulator does not calculate exactly enough to keep them apart.", "Raise the solver iterations of the run, or make the joints slower."
            else:
                means, do = "The policy already makes use of it, so its movement is one that no real body can do.", "Let the parts collide, and begin a new run with that. What this one learned may need another movement then."
            out.append(Finding("went through each other", True, "Parts went into each other while it learned", f"In the last {f'{looked} recordings' if looked > 1 else 'recording'}: {each}. {means}", do))
        return {"recordings": looked, "moments": moments, "deepest_m": max([r["deepest_m"] for r in rows], default=0.0), "pairs": [{k: v for k, v in r.items() if k != "too_deep"} for r in rows]}, out


def _forget(known: dict, most: int) -> None:
    while len(known) >= most:
        known.pop(next(iter(known)))


def _switch(task_class: type, task: Any, settings: dict) -> str:
    """The setting of the task that lets the parts of the body collide, if it has one: found by trying."""
    try:
        first = load(task.robot_file())["yars"]["robots"][0]
        first = first.get("robot", first)
        for s in task.settings:
            if s.kind == "switch":
                robot = copy.deepcopy(first)
                task_class(settings | {s.name: not getattr(task, s.name)}).build(robot)
                if Body(robot | {"body": {"selfCollide": inside(robot, "body").get("selfCollide")}, "actuators": []}, Path()).selves:
                    return s.name
    except Exception:  # noqa: BLE001 - a setting that does not go with the others is no help, and no fault of the robot
        pass
    return ""


CHECKER = Checker()


def of_robot(file: Path) -> dict:
    """A robot file by itself."""
    return _told(file.name, CHECKER.robot(file)[3])


def of_task(task_class: type, settings: dict | None = None, folder: Path | None = None) -> dict:
    """The robot of a task, and with the folder of a run also what its recordings show. "robot" is empty if there is none to check."""
    there = CHECKER.task(task_class, settings)
    if there is None:
        return _told("", [])
    key, body, robot, findings = there
    recorded, more = CHECKER.recorded(key, body, robot, sorted((folder / "recordings").glob("[0-9]*.npz"))) if folder else (None, [])
    return _told(Path(task_class.robot).name, more + findings) | ({"recorded": recorded} if folder else {})


def _told(robot: str, findings: list[Finding]) -> dict:
    return {"robot": robot, "findings": [asdict(f) for f in sorted(findings, key=lambda f: not f.serious)]}


def as_text(found: dict) -> str:
    """For the terminal."""
    if not found["robot"]:
        return "This task has no robot of YARS, so there is nothing to check."
    if not found["findings"]:
        return f"Nothing suspicious about {found['robot']}." + (f" {recorded_text(found['recorded'])}" if found.get("recorded") else "")
    return "\n\n".join(f"{'Serious' if f['serious'] else 'Worth a look'}: {f['what']}.\n  {f['means']}\n  What to do: {f['do'].rstrip('.')}." for f in found["findings"])


def recorded_text(recorded: dict) -> str:
    many = f"the last {recorded['recordings']} recordings" if recorded["recordings"] > 1 else "the last recording"
    if recorded["deepest_m"] <= 0:
        return f"In {many} no parts went into each other."
    return f"In {many} parts touched, and went into each other by at most {_length(recorded['deepest_m'])}."
