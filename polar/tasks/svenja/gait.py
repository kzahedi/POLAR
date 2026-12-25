"""How the ant walks: where her feet touch the ground, how much they slide, how long and how even her steps are.

The definitions are those with which Svenja was judged in the earlier experiments with evolution, so results can be
compared. One differs: sliding is always compared with the real speed of the body, there with at most 0.5 m/s.
"""

from math import cos, hypot, radians, sin, sqrt
from pathlib import Path

import numpy as np

FEET = ("front left", "front right", "centre left", "centre right", "rear left", "rear right")
TRIPODS = ((0, 3, 4), (1, 2, 5))  # the legs that move together
WARM = 2.0  # s; the start from standing does not count
STEADY = 0.06  # s; a foot that touches or leaves the ground for a shorter time only trembles
ON_GROUND = 0.02  # m; a foot that touches something higher up touches another leg. One that stands is at most 6 mm above the ground
STANDS = 0.1  # s; a foot has landed only if it was in the air for longer, and it stands only after that time


def corners(file: Path) -> np.ndarray:
    """The points of a foot that can ever be the lowest one, as long as it is tilted by less than about 75 degrees."""
    lines = file.read_text().splitlines()
    count = next(int(line.split()[2]) for line in lines if line.startswith("element vertex"))
    first = lines.index("end_header") + 1
    points = np.array([[float(x) for x in line.split()[:3]] for line in lines[first : first + count]])
    k = np.arange(8000) + 0.5  # directions spread evenly over a ball
    up, around = 1 - 2 * k / len(k), np.pi * (1 + sqrt(5)) * k
    flat = np.sqrt(1 - up * up)
    ways = np.stack([flat * np.cos(around), flat * np.sin(around), up], 1)[up < -0.25]
    return points[np.unique(np.argmax(ways @ points.T, 1))]


def turned(degrees: np.ndarray) -> np.ndarray:
    """Matrices (feet, 3, 3) for turns about x, then y, then z, as YARS reports them."""
    out = np.empty((len(degrees), 3, 3))
    for i, (x, y, z) in enumerate(degrees.tolist()):
        x, y, z = radians(x), radians(y), radians(z)
        a, b, c, d, e, f = cos(x), sin(x), cos(y), sin(y), cos(z), sin(z)
        out[i] = ((e * c, e * d * b - f * a, e * d * a + f * b), (f * c, f * d * b + e * a, f * d * a - e * b), (-d, c * b, c * a))
    return out


class Gait:
    """Follows one episode, step by step."""

    def __init__(self, meshes: Path, steps_per_second: float, legs_collide: bool = False):
        self.legs_collide = legs_collide
        shapes = [corners(meshes / f"Tarsus_{pair}_{side}.ply") for pair in "FCR" for side in "LR"]
        self.rate = steps_per_second
        most = max(map(len, shapes))
        self.shapes = np.stack([np.concatenate([s, np.repeat(s[:1], most - len(s), 0)]) for s in shapes])

    def begin(self, y: float, contact: list[bool], places: np.ndarray, turns: np.ndarray) -> None:
        self.y = y
        self.steps = self.counted = 0
        self._touch(places, turned(turns))
        contact = self._on_ground(contact)
        self.down = list(contact)
        self.since, self.landed, self.landed_at, self.high = [-1.0] * 6, [0.0] * 6, [0.0] * 6, [0.0] * 6
        self.on_ground = [0] * 6
        self.times: list[list[float]] = [[] for _ in FEET]
        self.lengths: list[list[float]] = [[] for _ in FEET]
        self.landings: list[list[float]] = [[] for _ in FEET]
        self.liftings: list[list[float]] = [[] for _ in FEET]
        self.lifts, self.lifted = 0.0, 0
        self.slid, self.passed = 0.0, 0.0
        self.pair_slid, self.pair_passed = [0.0] * 3, [0.0] * 3
        self.all, self.any, self.strength, self.swings = [0, 0], [0, 0], [0.0, 0.0], [0, 0]
        self.y_warm = y
        self.now = contact
        self.slide = np.zeros(6)  # m/s, how fast the lowest point of each foot moves over the ground now

    def _touch(self, places: np.ndarray, matrices: np.ndarray) -> None:
        """Finds the lowest point of each foot."""
        heights = np.matmul(self.shapes, matrices[:, 2, :, None])[:, :, 0]
        lowest = heights.argmin(1)
        self.point = self.shapes[np.arange(6), lowest]
        world = np.matmul(matrices, self.point[:, :, None])[:, :, 0] + places
        self.at, self.bottom = world[:, :2], world[:, 2]

    def _on_ground(self, contact: list[bool]) -> list[bool]:
        """If legs can touch each other, only contacts near the ground count."""
        return [c and h < ON_GROUND for c, h in zip(contact, self.bottom.tolist())] if self.legs_collide else contact

    def step(self, y: float, contact: list[bool], places: np.ndarray, turns: np.ndarray) -> None:
        """One step: how far the body has come, which feet touch the ground, where they are and how they are turned."""
        self.steps += 1
        t, self.y = self.steps / self.rate, y
        counts = t > WARM
        if counts:
            if not self.counted:
                self.y_warm = y
            self.counted += 1
        matrices = turned(turns)
        # How far the point has moved on that was the lowest one in the step before
        moved = (np.matmul(matrices[:, :2], self.point[:, :, None])[:, :, 0] + places[:, :2] - self.at).tolist()
        slide = [hypot(a, b) * self.rate for a, b in moved]
        self._touch(places, matrices)
        self.now = contact = self._on_ground(contact)
        bottom, against = self.bottom.tolist(), max(0.1, self.speed())
        sliding = standing = 0
        for i, now in enumerate(contact):
            if now != self.down[i]:
                if now and t - self.since[i] > STANDS:  # a real landing, not a foot that trembles
                    if counts and self.landed_at[i] > 0:
                        self.times[i].append(t - self.landed_at[i])
                        self.lengths[i].append(y - self.landed[i])
                    if counts:
                        self.landings[i].append(t)
                        if self.since[i] > WARM:
                            self.liftings[i].append(self.since[i])
                        self.lifts += self.high[i]
                        self.lifted += 1
                    self.landed_at[i], self.landed[i] = t, y
                self.since[i], self.high[i], self.down[i] = t, 0.0, now
            if not now:
                self.high[i] = max(self.high[i], bottom[i])
            elif counts:
                self.on_ground[i] += 1
                if t - self.since[i] > STANDS:
                    sliding += slide[i]
                    standing += 1
                    self.pair_slid[i // 2] += slide[i]
                    self.pair_passed[i // 2] += against
        if counts:
            if standing:
                self.slid += sliding / standing
                self.passed += against
            for g in (0, 1):
                self._coordinate(g)
        self.slide = np.array(slide)

    def steady(self, foot: int) -> int:
        """1 if a foot stands firmly, -1 if it swings clear of the ground, 0 if it trembles, hovers or drags."""
        if self.steps / self.rate - self.since[foot] < STEADY:
            return 0
        return 1 if self.down[foot] else -1 if self.bottom[foot] > 0.01 else 0

    def _coordinate(self, g: int) -> None:
        """Wosnitza et al. 2013: the time in which all three legs of a tripod swing, of that in which any of them does."""
        in_air = sum(not self.down[i] for i in TRIPODS[g])
        if in_air:
            self.any[g] += 1
            self.all[g] += in_air == 3
        elif self.any[g]:
            if self.any[g] > 5:
                self.strength[g] += self.all[g] / self.any[g]
                self.swings[g] += 1
            self.any[g] = self.all[g] = 0

    # ---- The episode up to now

    def speed(self) -> float:
        return max(0.0, (self.y - self.y_warm) * self.rate / self.counted) if self.counted else 0.0

    def slipping(self, pair: int | None = None) -> float:
        """How fast standing feet move, compared with the body (which counts as at least 0.1 m/s)."""
        slid, passed = (self.slid, self.passed) if pair is None else (self.pair_slid[pair], self.pair_passed[pair])
        return slid / passed if passed else 3.0

    def step_length(self) -> float:
        """The mean of all feet. A foot without a whole step counts as 0."""
        return sum(sum(a) / len(a) if a else 0.0 for a in self.lengths) / 6

    def after_middle(self, pair: int, lifting: bool = False) -> float:
        """How much later than the middle foot of the same tripod a front (0) or hind (2) foot lands or lifts, as a share of the time of a step. Below 0 is earlier; nan without steps."""
        of, late = self.liftings if lifting else self.landings, []
        rounds = [x for a in self.times for x in a]
        if not rounds:
            return float("nan")
        whole = sum(rounds) / len(rounds)
        for legs in TRIPODS:
            foot, middle = next(i for i in legs if i // 2 == pair), next(i for i in legs if i // 2 == 1)
            for t in of[foot]:
                near = min((t - m for m in of[middle]), key=abs, default=whole)
                if abs(near) < whole / 2:
                    late.append(near / whole)
        return sum(late) / len(late) if late else float("nan")

    def ground(self) -> float:
        return sum(self.on_ground) / 6 / max(1, self.counted)

    def tripod(self) -> float:
        return sum(s / n / 2 if n else 0.0 for s, n in zip(self.strength, self.swings))

    def lift(self) -> float:
        return self.lifts / self.lifted if self.lifted else 0.0

    def uneven(self) -> float:
        return (_variation(self.times) + _variation(self.lengths)) / 2


def _variation(of_feet: list[list[float]]) -> float:
    """Standard deviation compared with the mean, at most 1. A foot with fewer than three steps counts as 1."""
    total = 0.0
    for a in of_feet:
        mean = sum(a) / len(a) if a else 0.0
        total += 1.0 if len(a) < 3 or mean <= 0 else min(1.0, sqrt(sum((x - mean) ** 2 for x in a) / len(a)) / mean)
    return total / len(of_feet)
