"""Balancing a pole on a cart. The usual small test for every method of learning; it needs no simulator."""

from math import cos, radians, sin

from polar.api import Channel, Setting
from polar.task import Task, Video, action, end, measure, observation, reward, state

GRAVITY, CART, POLE, HALF = 9.81, 1.0, 0.1, 0.5  # m/s², kg, kg, half the length of the pole in m
FORCE = 10.0  # N
TRACK, FALLEN = 2.4, radians(12)  # m to each side, and the angle at which the pole counts as fallen
STEP = 0.02  # s


class Pole(Task):
    """A pole stands on a cart. The agent pushes the cart so that the pole does not fall and the cart stays on its track."""

    name = "Pole on a cart"
    video = Video("to balance the pole")
    seconds = 10
    steps_per_second = 1 / STEP
    settings = (
        Setting("control", "choice", "left or right", "Push with full force to the left or to the right, or with any force. Only with left or right a table can learn it.", choices=("left or right", "any force"), live=False),
        Setting("start", "number", 0.05, "How far cart and pole are moved out of balance at the start, in m, m/s, radians and radians/s", 0, 0.2, live=False),
    )

    def set_up(self) -> None:
        if self.control == "any force":
            self.actions = [Channel("force", -FORCE, FORCE, "N")]
            return
        self.actions = [action("push left", -FORCE), action("push right", FORCE)]
        self.states = [
            state("cart place", -TRACK, -0.8, 0.8, TRACK, labels=("cart on the left", "cart in the middle", "cart on the right")),
            state("cart speed", -3, -0.5, 0.5, 3, labels=("rolls left", "hardly rolls", "rolls right")),
            state("pole angle", -12, -6, -1, 0, 1, 6, 12, labels=("pole leans far left", "pole leans left", "pole nearly upright, to the left", "pole nearly upright, to the right", "pole leans right", "pole leans far right")),
            state("pole speed", -180, -60, -20, 20, 60, 180, labels=("tips left fast", "tips left", "hardly tips", "tips right", "tips right fast")),
        ]

    def begin(self) -> None:
        self.x, self.v, self.a, self.w = self.rng.uniform(-self.start, self.start, 4).tolist()
        self.far = 0.0

    def move(self, what) -> None:
        force = what if self.control != "any force" else float(what[0]) * FORCE
        # Barto, Sutton and Anderson 1983, without friction
        s, c, total = sin(self.a), cos(self.a), CART + POLE
        push = (force + POLE * HALF * self.w * self.w * s) / total
        turn = (GRAVITY * s - c * push) / (HALF * (4 / 3 - POLE * c * c / total))
        speed_up = push - POLE * HALF * turn * c / total
        self.x += STEP * self.v
        self.v += STEP * speed_up
        self.a += STEP * self.w
        self.w += STEP * turn
        self.far += abs(self.x)

    @observation(-TRACK, TRACK, "m")
    def cart_place(self) -> float:
        return self.x

    @observation(-3, 3, "m/s")
    def cart_speed(self) -> float:
        return self.v

    @observation(-12, 12, "degrees")
    def pole_angle(self) -> float:
        return self.a * 57.29577951308232

    @observation(-180, 180, "degrees/s")
    def pole_speed(self) -> float:
        return self.w * 57.29577951308232

    @reward(1.0)
    def balanced(self) -> float:
        """1 for each step in which the pole still stands."""
        return 1.0

    @reward(-0.2)
    def away_from_the_middle(self) -> float:
        """0 in the middle of the track, 1 at its ends."""
        return (self.x / TRACK) ** 2

    @end
    def pole_fell(self) -> bool:
        return abs(self.a) > FALLEN

    @end
    def left_the_track(self) -> bool:
        return abs(self.x) > TRACK

    @measure(0, 10, "s", goal=(9.9, None))
    def time_balanced(self) -> float:
        """How long the pole stood"""
        return self.time

    @measure(0, TRACK, "m", goal=(None, 0.5))
    def distance_from_the_middle(self) -> float:
        """Average distance of the cart from the middle of the track"""
        return self.far / max(1, self.steps)
