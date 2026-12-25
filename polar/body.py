"""The body of a robot as its YARS file describes it: parts with their shapes, joints, and how deep two parts are inside each other. Without YARS and without Qt.

All shapes are kept where they are at the start, in the coordinates of the world. A movement is then a turn and a shift of what was there at the start.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

AXES = "xyz"
SHAPES = ("box", "sphere", "cylinder", "capsule", "ply")
FINE = 12  # triangles are cut until none is longer than this share of the part, so that their corners cover the surface


# ---- Reading what YARS reads -----------------------------------------------------------------------------------------


def load(file: str | Path) -> dict:
    """A file of YARS. One object can take the rest of what it says from another file with "$include"."""
    file = Path(file)

    def whole(value: Any, folder: Path) -> Any:
        if isinstance(value, dict):
            if isinstance(value.get("$include"), str):
                place = folder / value["$include"]
                value = whole(json.loads(place.read_text()), place.parent) | {k: v for k, v in value.items() if k != "$include"}
            return {k: whole(v, folder) for k, v in value.items()}
        return [whole(v, folder) for v in value] if isinstance(value, list) else value

    return whole(json.loads(file.read_text()), file.parent)


def inside(d: dict, element: str) -> dict:
    """What an object says about one thing: {"pose": {"x": 1}} and {"pose_x": 1} are the same for YARS."""
    found = d.get(element)
    found = found[0] if isinstance(found, list) and found else found
    begin = element + "_"
    return {k[len(begin):]: v for k, v in d.items() if k.startswith(begin)} | (found if isinstance(found, dict) else {})


def number(value: Any, standard: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return standard


def yes(value: Any) -> bool:
    return value is True or value == "true"


def _children(d: dict, tags: tuple[str, ...]) -> Iterator[tuple[str, dict]]:
    """Children of these kinds: one object, a list of them, or a list in which each says what it is."""
    for tag, value in d.items():
        for v in value if isinstance(value, list) else [value]:
            if isinstance(v, dict) and (kind := v.get("#tag", tag)) in tags:
                yield kind, v


def turns(radians: np.ndarray) -> np.ndarray:
    """Matrices (..., 3, 3) for turns about x, then y, then z, as YARS means them."""
    a = np.asarray(radians, float)
    (sx, sy, sz), (cx, cy, cz) = np.moveaxis(np.sin(a), -1, 0), np.moveaxis(np.cos(a), -1, 0)
    rows = [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, -sy, cy * sx, cy * cx]
    return np.stack(rows, -1).reshape(*a.shape[:-1], 3, 3)


def _pose(d: dict) -> tuple[np.ndarray, np.ndarray]:
    p = inside(d, "pose")
    angles = np.array([number(p.get(k), 0.0) for k in ("alpha", "beta", "gamma")])
    return turns(angles if p.get("type") == "rad" else np.radians(angles)), np.array([number(p.get(k), 0.0) for k in AXES])


def _after(first: tuple, then: tuple) -> tuple[np.ndarray, np.ndarray]:
    """One movement (turn, shift) after another."""
    return then[0] @ first[0], (then[0] @ first[1][..., None])[..., 0] + then[1]


def _back(movement: tuple) -> tuple[np.ndarray, np.ndarray]:
    turn = np.swapaxes(movement[0], -1, -2)
    return turn, -(turn @ movement[1][..., None])[..., 0]


# ---- Shapes ----------------------------------------------------------------------------------------------------------


def _around(rings: list[tuple[float, float]], n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """A closed surface around the z axis from (radius, height) of its rings, from the bottom to the top."""
    a = np.arange(n) * 2 * np.pi / n
    points = [(0.0, 0.0, rings[0][1])] + [(r * np.cos(x), r * np.sin(x), z) for r, z in rings for x in a] + [(0.0, 0.0, rings[-1][1])]
    last, faces = len(points) - 1, []
    for i in range(n):
        j = (i + 1) % n
        faces += [(0, 1 + j, 1 + i), (last, last - n + i, last - n + j)]
        for k in range(len(rings) - 1):
            a, b, c, d = 1 + k * n + i, 1 + k * n + j, 1 + (k + 1) * n + i, 1 + (k + 1) * n + j
            faces += [(a, b, d), (a, d, c)]
    return np.array(points), np.array(faces)


def _surface(tag: str, d: dict, folder: Path) -> tuple[np.ndarray, np.ndarray]:
    size = lambda name: number(inside(d, "dimension").get(name), 0.0)
    if tag == "ply":
        return read_ply(folder / str(d.get("filename", "")))
    if tag == "box":
        points = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * (size("width"), size("depth"), size("height"))
        return points, np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    r, h = size("radius"), size("height") / 2
    if tag == "cylinder":
        return _around([(r, -h), (r, h)])
    bow = np.linspace(0.12, np.pi / 2, 5)
    lower = [(r * np.sin(b), -r * np.cos(b)) for b in bow]
    h = h if tag == "capsule" else 0.0
    return _around([(a, z - h) for a, z in lower] + [(a, h - z) for a, z in reversed(lower)][0 if h else 1 :])


def read_ply(file: Path) -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles of a PLY file in text form, the only one that YARS reads."""
    lines = file.read_text().splitlines()
    count = lambda what: next(int(line.split()[2]) for line in lines if line.startswith(f"element {what}"))
    first, n, m = lines.index("end_header") + 1, count("vertex"), count("face")
    points = np.array([[float(x) for x in line.split()[:3]] for line in lines[first : first + n]])
    faces = [[int(x) for x in line.split()[1:]] for line in lines[first + n : first + n + m]]
    return points, np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])


def _cut(corners: np.ndarray, longest: float) -> np.ndarray:
    """Halves triangles until no side is longer."""
    for _ in range(14):
        sides = np.linalg.norm(corners[:, [1, 2, 0]] - corners, axis=2)
        k, long = sides.argmax(1), sides.max(1) > longest
        if not long.any():
            break
        t, k = corners[long], k[long]
        i = np.arange(len(t))
        a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
        middle = (a + b) / 2
        corners = np.concatenate([corners[~long], np.stack([a, middle, c], 1), np.stack([middle, b, c], 1)])
    return corners


class Shape:
    """A closed surface, turned so that its box is as small as possible."""

    def __init__(self, points: np.ndarray, faces: np.ndarray):
        middle = points.mean(0)
        axes = np.linalg.svd(points - middle, full_matrices=False)[2]
        points = (points - middle) @ axes.T
        self.place = axes.T, middle  # from here to where it is at the start
        self.low, self.high = points.min(0), points.max(0)
        self.size = float(np.linalg.norm(self.high - self.low))
        self.corners = points[faces]
        fine = _cut(self.corners, self.size / FINE)
        normals = np.cross(fine[:, 1] - fine[:, 0], fine[:, 2] - fine[:, 0])
        big = np.linalg.norm(normals, axis=1) > 1e-12
        self.middles, self.normals = fine[big].mean(1), normals[big] / np.linalg.norm(normals[big], axis=1)[:, None]
        self.points = np.unique(np.round(np.concatenate([fine.reshape(-1, 3), self.middles]), 9), axis=0)
        self.radius = float(np.linalg.norm(self.points, axis=1).max())  # around `middle`

    def depth(self, points: np.ndarray) -> float:
        """How far the deepest of these points is below the surface, 0 if all are outside."""
        p = points[((points > self.low) & (points < self.high)).all(1)]
        if not len(p):
            return 0.0
        v = self.corners[None] - p[:, None, None]  # whoever is inside sees the surface all around
        a, b, c = v[:, :, 0], v[:, :, 1], v[:, :, 2]
        x, y, z = (np.sqrt((w * w).sum(-1)) for w in (a, b, c))
        across = a[..., 0] * (b[..., 1] * c[..., 2] - b[..., 2] * c[..., 1]) + a[..., 1] * (b[..., 2] * c[..., 0] - b[..., 0] * c[..., 2]) + a[..., 2] * (b[..., 0] * c[..., 1] - b[..., 1] * c[..., 0])
        around = np.arctan2(across, x * y * z + (a * b).sum(-1) * z + (b * c).sum(-1) * x + (c * a).sum(-1) * y).sum(1) / (2 * np.pi)
        p = p[np.abs(around) > 0.5]
        if not len(p):
            return 0.0
        near = ((p[:, None] - self.middles[None]) ** 2).sum(-1).argmin(1)
        return float(np.abs(((p - self.middles[near]) * self.normals[near]).sum(1)).max())


# ---- The robot -------------------------------------------------------------------------------------------------------


@dataclass
class Part:
    name: str
    mass: float
    friction: float
    solid: int  # parts of a composite are one solid
    place: tuple[np.ndarray, np.ndarray]  # turn and shift at the start
    shape: Shape | None  # None if its file cannot be read


@dataclass
class Axis:
    name: str
    turning: bool  # or sliding
    way: np.ndarray  # its direction at the start
    index: int
    kind: str  # angular, positional, force or velocity
    active: bool
    force: float | None
    low: float | None  # in degrees or m; None without a range
    high: float | None


@dataclass
class Joint:
    name: str
    kind: str
    source: int  # solids, -1 for the world
    destination: int
    turn: np.ndarray  # its own axes
    place: np.ndarray
    axes: list[Axis] = field(default_factory=list)


class Body:
    """`robot` is what the file says about one robot, `folder` is that of the file."""

    def __init__(self, robot: dict, folder: Path):
        self.selves = yes(inside(robot, "body").get("selfCollide"))
        self.parts: list[Part] = []
        self.nowhere: list[tuple[str, str]] = []  # joints and the parts they name in vain
        self.unread: list[str] = []
        start, solids = _pose(robot), 0
        for tag, d in _children(robot.get("body") or {}, (*SHAPES, "composite")):
            whole = d if tag == "composite" else None
            for kind, child in _children(d.get("geometry", d), SHAPES) if whole else [(tag, d)]:
                self._add(kind, child, whole or child, solids, start, folder)
            solids += 1
        self.solids = solids
        self.solid = {p.name: p.solid for p in reversed(self.parts)}
        self.joints = [j for a in robot.get("actuators") or [] if isinstance(a, dict) for j in self._joint(a)]
        self._connect()

    def _add(self, tag: str, d: dict, whole: dict, solid: int, start: tuple, folder: Path) -> None:
        place = _after(_pose(d), start)
        try:
            points, faces = _surface(tag, d, folder)
            shape = Shape(points @ place[0].T + place[1], faces)
        except (OSError, ValueError, IndexError, StopIteration):
            shape = None
            self.unread.append(str(d.get("name", "")))
        friction = inside(inside(whole, "physics"), "friction").get("value")
        self.parts.append(Part(str(d.get("name", "")), number(inside(inside(d, "physics"), "mass").get("kg"), 1.0), number(friction, 1.0 if tag == "box" else 0.5), solid, place, shape))

    def _joint(self, a: dict) -> Iterator[Joint]:
        name, tag = str(a.get("name", "")), a.get("#tag", "")
        ends = []
        for end in ("source", "destination"):
            part = inside(a, end).get("name")
            if part is not None and part not in self.solid:
                self.nowhere.append((name, str(part)))
                return
            ends.append(-1 if part is None else self.solid[part])
        own = _pose(a)
        if not yes(inside(a, "pose").get("global")) and (source := inside(a, "source").get("name")) is not None:
            own = _after(own, next(p.place for p in self.parts if p.name == source))
        joint = Joint(name, tag, *ends, *own)
        if tag in ("hinge", "slider"):
            joint.axes = [self._axis(name, a, tag == "hinge", 0, own[0], a.get("mode", "active"))]
        elif tag == "generic":
            for group in ("translational", "rotational"):
                given = inside(a, group)
                there = [(k, given[k]) for k in AXES if isinstance(given.get(k), dict)]
                joint.axes += [self._axis(f"{name} {k}", d, group == "rotational", AXES.index(k), own[0], d.get("mode", "active")) for k, d in there]
        yield joint

    def _axis(self, name: str, d: dict, turning: bool, index: int, turn: np.ndarray, mode: str) -> Axis:
        span = inside(d, "deflection")
        return Axis(name, turning, turn[:, index], index, str(d.get("type", "")), mode == "active", number(inside(d, "force").get("max")), number(span.get("min")), number(span.get("max")))

    def _connect(self) -> None:
        """Which solids cannot move against each other, and a tree of joints from the heaviest group outwards."""
        group = list(range(self.solids))
        self.linked = {frozenset((j.source, j.destination)) for j in self.joints}
        for j in self.joints:
            if (j.kind == "fixed" or (j.kind == "generic" and not j.axes)) and min(j.source, j.destination) >= 0:
                old, new = group[j.source], group[j.destination]
                group = [new if g == old else g for g in group]
        self.group = group
        self.mass = {g: 0.0 for g in group}
        for p in self.parts:
            self.mass[group[p.solid]] += p.mass
        self.held = any(m <= 0 for m in self.mass.values()) or any(min(j.source, j.destination) < 0 for j in self.joints)  # it does not stand on its feet
        self.tree: list[tuple[Joint, int, int, bool]] = []  # joint, from, to, and whether that is from its source to its destination
        self.tree_of: dict[int, int] = {}
        joints = [j for j in self.joints if j.axes and min(j.source, j.destination) >= 0]
        self.loops = False
        for root in sorted(self.mass, key=self.mass.get, reverse=True):
            if root in self.tree_of:
                continue
            self.tree_of[root], open_ = root, [root]
            while open_:
                at = open_.pop(0)
                for j in list(joints):
                    a, b = group[j.source], group[j.destination]
                    if at not in (a, b):
                        continue
                    joints.remove(j)
                    to = b if at == a else a
                    if to in self.tree_of:
                        self.loops = self.loops or to != at
                        continue
                    self.tree_of[to] = root
                    self.tree.append((j, at, to, at == a))
                    open_.append(to)

    def pairs(self, moving: bool = True) -> list[tuple[int, int]]:
        """Parts between which there is no joint, by their numbers. moving: only those that can move against each other."""
        n = [i for i, p in enumerate(self.parts) if p.shape]
        def free(a: Part, b: Part) -> bool:
            return a.solid != b.solid and frozenset((a.solid, b.solid)) not in self.linked and not (moving and self.group[a.solid] == self.group[b.solid])
        return [(i, k) for i in n for k in n if i < k and free(self.parts[i], self.parts[k])]

    def poses(self, n: int, seed: int = 0) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """For each group n movements away from the start, with all joints anywhere in their ranges."""
        rng = np.random.default_rng(seed)
        still = np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3))
        out = {root: still for root in self.tree_of.values()}
        for j, at, to, forwards in self.tree:
            angles, way = np.zeros((n, 3)), np.zeros((n, 3))
            for a in j.axes:
                low, high = (a.low, a.high) if a.low is not None and a.high is not None else (-180.0, 180.0) if a.turning else (0.0, 0.0)
                chosen = low + (high - low) * (1 - np.cos(np.pi * rng.random(n))) / 2  # often near the ends, where parts meet
                (angles if a.turning else way)[:, a.index] = np.radians(chosen) if a.turning else chosen
            if j.kind == "generic":  # YARS counts its angles the other way round and turns about z first
                own = np.swapaxes(_generic(angles), -1, -2), way
            else:
                own = turns(angles), way
            move = _after(_after(_back((j.turn, j.place)), own), (j.turn, j.place))
            out[to] = _after(move if forwards else _back(move), out[at])
        return out

    def depth(self, i: int, k: int, first: tuple, second: tuple) -> float:
        """How deep two parts are in each other, in m, if they made these movements since the start."""
        a, b = self.parts[i].shape, self.parts[k].shape
        middle = lambda s, m: m[0] @ s.place[1] + m[1]
        if np.linalg.norm(middle(a, first) - middle(b, second)) > a.radius + b.radius:
            return 0.0
        to_b = _after(_after(a.place, first), _back(_after(b.place, second)))
        to_a = _back(to_b)
        return max(b.depth(a.points @ to_b[0].T + to_b[1]), a.depth(b.points @ to_a[0].T + to_a[1]))


def _generic(angles: np.ndarray) -> np.ndarray:
    """Turns about x, y and z, each about its own axis as the ones before left it."""
    one = lambda k: turns(angles * np.eye(3)[k])
    return one(0) @ one(1) @ one(2)
