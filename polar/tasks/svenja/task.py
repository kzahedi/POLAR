"""Svenja, a simulated ant with six legs and 24 joints, learns to walk like a real one: long, even steps, feet that stand still on the ground, and a calm body."""

from math import cos, exp, hypot, pi, radians, sin
from pathlib import Path

import numpy as np

from polar.api import Setting
from polar.task import Clock, Command, Foot, Highlight, Rate, Task, Video, end, measure, observation, reward
from polar.tasks.svenja.gait import FEET, TRIPODS, Gait

PAIRS = ("front", "centre", "rear")
# When a leg shall be in the air, as shares of its round: front, centre, rear
SWINGS = {
    "together": ((0.05, 0.45),) * 3,
    # Real desert ants: the middle leg of a tripod lands first and lifts last, then comes the hind leg, right after it the
    # front leg. In a slow walk they stand 0.59 (front), 0.66 (middle) and 0.57 (hind) of the time, and all three swing
    # together for 0.7 to 0.85 of the time in which any of them does. Wahl, Pfeffer and Wittlinger 2015.
    "one after the other": ((0.05, 0.46), (0.08, 0.42), (0.02, 0.45)),
}
LYING = 0.65  # m; if she lies on the ground, the middle of her body is at most 0.62 m high, walking it is at about 1.05 m
GROUP = tuple(0 if i in TRIPODS[0] else 1 for i in range(6))  # to which tripod each foot belongs


class Svenja(Task):
    """An ant with 24 joints walks straight on. She starts with a simple tripod rhythm, or from nothing, and shall learn long steps with feet that do not slide."""

    name = "Svenja walks"
    robot = "svenja.json"
    video = Video("to walk", tuple(Foot(f"{shown} {side}", f"contact binary {pair} {side} tarsus", "three legs that stand together" if (pair == "centre") == (side == "right") else "the other three")
                                   for side in ("left", "right") for pair, shown in (("front", "front"), ("centre", "middle"), ("rear", "hind"))),
                  (Highlight("Slipping", "standing feet slide", "{:.0f} cm per metre", 100, needs=("Step length", 0.1)),  # who falls over on the spot has not slid along a way
                   Highlight("Step length", "length of a step", "{:.1f} m", seconds=10)),  # a short clip has too few whole steps
                  {"side": ((7.0, 0.4, 1.9), (0.0, 0.0, 0.8)), "top": ((0.5, 0.0, 9.5), (0.0, 0.0, 0.0)), "low": ((6.4, 5.2, 2.6), (0.0, 0.0, 0.8))})
    discount = 0.99
    solver_iterations = 125  # half of her file: 1.7 times as many steps per second, and she walks nearly the same. From 60 on she slides more, at 30 she falls
    settings = (
        Setting("seconds", "number", 20, "Longest time of an episode", 3, 120, unit="s", live=False),
        Setting("rhythm", "number", 4.4, "Time for one step of each leg. The clock she sees, the starting gait and the reward for the tripod follow it", 1, 12, unit="s", live=False),
        Setting("top_speed", "number", 0.52, "Up to this speed the reward for walking forward rises", 0.1, 1, unit="m/s", live=False, before=0.45),
        Setting("smoothing", "number", 0.04, "Her muscles follow a new command within about this time. So quick random changes, which learning needs, do not make her tremble", 0, 1, unit="s", live=False, before=0.16),
        Setting("joint_speed", "number", 2.0, "How fast her joints can turn. An ant swings a leg forward faster than it pushes the leg back; with slow joints both take the same time, and the feet are on the ground too little", 0.1, 5, unit="rad/s", live=False, before=0.5),
        Setting("control", "choice", "torque", "What a command to a joint means. angle: where it shall turn; it goes there with all its strength, whatever the load. torque: how hard it pushes, so it gives way to a larger load, like a muscle. For torque, YARS must have its torque control corrected", choices=("angle", "torque"), live=False, before="angle"),
        Setting("stiffness", "number", 0.3, "Only for torque: how hard the starting gait pulls a joint to its place, as a share of the full strength for each degree", 0.001, 1, unit="1/degree", live=False, before=0.05),
        Setting("lower_strength", "number", 15.0, "How strong knees and ankles are, compared with the robot file. YARS multiplies the strength of hinges by the 200 physics steps per second, but not that of the hips: at 1 all joints have 1500 N m, at 15 knees and ankles have 22500 N m, more than an animal of 77 kg could have", 0.1, 100, live=False, before=1.0),
        Setting("damping", "number", 1.0, "Only for torque, and 1 is a good value: like a muscle, a joint holds the harder, the faster the load moves it, and pulls the weaker, the faster it turns itself. At 1 the full command turns a free joint at the joint speed. Without it (0) the joints rattle under her weight", 0, 5, live=False, before=0.0),
        Setting("strength", "number", 1.0, "How strong her muscles are, compared with the robot file", 0.05, 5, live=False),
        Setting("gait_kind", "choice", "low", "The starting gait. calculated: from the geometry of her legs, so that the feet stand still on the ground. low: the same with half the lift. low and quick: also with joints that turn at up to 1 rad/s, for a joint speed of 1. simple: the hips swing to and fro and lift the legs, the feet slide", choices=("calculated", "low", "low and quick", "simple"), live=False, before="simple"),
        Setting("landing", "choice", "one after the other", "What the reward for the tripod asks of the three legs that swing at the same time. together: they land in the same moment. one after the other: as in real ants, the middle leg lands first and lifts last, and it stands longest", choices=tuple(SWINGS), before="together"),
        Setting("legs_collide", "switch", True, "Her legs and body bump into each other, as in a real ant. Without it they pass through each other, and she may learn a walk that no real body can do", live=False, before=False),
        Setting("start_noise", "number", 0.1, "How different the starts are: a random change of all joints before she sets off, compared with half their range", 0, 0.5, live=False),
    )
    # Commands reach the joints late and smoothed. Seeing them halves what she cannot foresee of the next movement.
    observe = ("sensor *", "contact binary *", Command("*"), Clock("rhythm"))
    # Her body is its own mirror image, and the ranges of the joints on the left and on the right are too.
    mirrored = ("tilt sideways", "turned", "speed sideways")

    # The calculated gaits. The lowest point of each foot stands still on the ground for 0.6 of the round, 1.3 m long, while
    # the body moves on at 0.49 m/s. Each joint is a constant and four waves (cosine, sine), -1..1. The round begins with the landing.
    paths = {
        "calculated": (
            (  # front: hip to and fro, hip down, knee, ankle
                (-0.506, 0.28, 0.11, 0.033, -0.068, -0.009, -0.001, 0.004, -0.005),
                (0.169, 0.445, 0.235, 0.218, 0.063, 0.103, 0.002, -0.004, -0.055),
                (0.365, 0.447, 0.1, 0.075, -0.095, 0.006, -0.028, 0.037, 0.001),
                (0.24, -0.222, 0.454, 0.116, 0.051, 0.055, -0.139, 0.093, 0.019),
            ),
            (  # centre: hip to and fro, hip down, knee, ankle
                (0.066, 0.282, 0.083, 0.036, -0.06, -0.002, -0.004, 0.011, -0.004),
                (0.432, 0.118, 0.106, 0.124, 0.032, 0.038, -0.05, -0.052, -0.025),
                (0.855, 0.009, -0.124, 0.035, 0.001, -0.004, -0.026, 0.014, 0.013),
                (-0.293, -0.501, 0.166, 0.104, 0.149, 0.039, -0.054, 0.147, 0.047),
            ),
            (  # rear: hip to and fro, hip down, knee, ankle
                (0.49, 0.392, 0.063, 0.078, -0.088, -0.01, -0.025, -0.001, -0.002),
                (-0.523, -0.875, -0.069, 0.115, 0.175, 0.024, -0.075, 0.021, 0.01),
                (-0.042, -0.708, -0.24, -0.09, 0.262, -0.008, 0.013, -0.062, 0.042),
                (-0.051, 0.326, 0.405, 0.051, 0.159, 0.06, 0.005, -0.09, -0.003),
            ),
        ),
        "low": (
            (  # front: hip to and fro, hip down, knee, ankle
                (-0.578, 0.281, 0.119, 0.033, -0.071, -0.008, 0.001, 0.004, -0.005),
                (0.118, 0.548, 0.134, 0.129, -0.072, 0.044, 0.021, -0.032, -0.039),
                (0.334, 0.446, 0.084, 0.094, -0.075, -0, -0.037, 0.044, 0.006),
                (0.301, -0.26, 0.239, 0.096, 0.132, 0.026, -0.119, 0.151, 0.042),
            ),
            (  # centre: hip to and fro, hip down, knee, ankle
                (0.065, 0.279, 0.092, 0.039, -0.058, -0.002, -0.004, 0.011, -0.003),
                (0.484, 0.156, 0.003, 0.07, -0.012, 0.014, -0.027, -0.043, -0.024),
                (0.849, 0.016, -0.116, 0.041, 0.004, 0.001, -0.035, 0.008, 0.014),
                (-0.184, -0.52, 0.163, 0.076, 0.174, 0.046, -0.055, 0.128, 0.073),
            ),
            (  # rear: hip to and fro, hip down, knee, ankle
                (0.453, 0.396, 0.066, 0.08, -0.087, -0.009, -0.025, -0, -0.001),
                (0.135, -0.87, -0.248, 0.004, 0.173, 0.025, -0.023, 0.037, 0.016),
                (0.021, -0.694, -0.307, -0.119, 0.24, -0.008, 0.008, -0.067, 0.022),
                (-0.212, 0.406, 0.273, -0.014, 0.048, 0.001, 0.008, -0.096, -0.01),
            ),
        ),
        "low and quick": (
            (  # front: hip to and fro, hip down, knee, ankle
                (-0.538, 0.335, 0.146, 0.052, -0.128, -0.049, -0.019, -0.002, 0.012),
                (0.029, 0.546, 0.462, 0.235, -0.155, -0.049, -0.058, 0.069, -0.012),
                (0.041, 0.595, -0.063, 0.087, -0.165, -0.029, -0.059, -0.034, 0.005),
                (-0.204, 0, -0.412, 0.033, -0.027, 0.013, -0.103, -0.164, 0.036),
            ),
            (  # centre: hip to and fro, hip down, knee, ankle
                (-0.07, 0.413, 0.068, 0.036, -0.117, -0.03, -0.013, 0.003, 0.004),
                (-0.057, 0.1, 0.001, 0.065, -0.035, -0.006, -0.059, -0.067, -0),
                (0.02, -0.074, -0.117, 0.023, 0.05, 0.016, 0.013, 0.065, -0.002),
                (0.16, -0.436, 0.258, 0.106, 0.237, 0.082, 0.08, 0.268, -0.015),
            ),
            (  # rear: hip to and fro, hip down, knee, ankle
                (0.583, 0.406, 0.065, 0.095, -0.117, -0.024, -0.053, -0.014, -0.002),
                (-0.11, -0.775, -0.364, 0.033, 0.263, -0.054, 0.094, 0.024, 0.02),
                (-0.151, -0.862, -0.064, -0.129, 0.213, 0.109, -0.087, 0.007, 0.019),
                (-0.177, 0.206, 0.617, -0.046, -0.119, 0.171, -0.214, -0.022, -0.004),
            ),
        ),
    }

    # The simple gait, for front, centre and rear legs. Everything in -1..1, the range of each joint.
    middle = (-0.06, 0.01, 0.19)  # where the hip swings around; more is further forward
    swing = (0.32, 0.55, 0.49)  # how far it swings to each side
    stand = (0.24, 0.03, 0.24)  # the hip's push down on the ground
    lift = (0.35, 0.67, 0.53)  # how much less of it in the swing
    knee = (-0.12, -0.1, 0.35)
    ankle = (-0.46, 0.23, -0.04)
    early = -0.01  # by how much of a round the lift comes before the hip swings forward

    def set_up(self) -> None:
        if self.control == "torque":  # a push that must end in time needs to know how fast the joint already turns
            self.observe = (*self.observe[:1], Rate("sensor *", 60), *self.observe[1:])

    def build(self, robot: dict) -> None:
        if self.legs_collide:
            robot["body"]["selfCollide"] = True
        for joint in robot["actuators"]:
            for motor in joint.get("rotational", {"": joint}).values():
                if "velocity_max" in motor:
                    motor["velocity_max"] = self.joint_speed
                    motor["force_max"] *= self.strength * (self.lower_strength if joint["#tag"] == "hinge" else 1)
                    if self.control == "torque":
                        motor["type"] = "force"
                        motor["friction"] = self.damping
                        if joint["#tag"] == "hinge":  # in YARS a positive torque makes the angle of a hinge smaller
                            m = motor["mapping"]
                            m["min"], m["max"] = m["max"], m["min"]

    def prepare(self) -> None:
        self._x, self._y, self._z = self.find("xyz position main *")
        self._pitch, self._roll, self._yaw = self.find("xyz orientation main *")
        self._speeds = self.find("velocity main *")
        self._contacts = np.concatenate([self.find(f"contact binary {f} tarsus") for f in FEET])
        self._places = np.concatenate([self.find(f"foot {f} *") for f in FEET])
        self._turns = np.concatenate([self.find(f"turn {f} *") for f in FEET])
        self._body = np.concatenate([self.find(f"{p} contact") for p in ("head", "main", "rear")])
        self._joints = self.find("sensor *")
        names = [v.name for v in self._motor_values]
        self._motors = [[names.index(f"{f} {j}") for f in FEET] for j in ("Fe-Ma 2", "Fe-Ma 1", "Fe-Ti", "Ti-Ta")]
        joints = np.array([self.find(f"sensor {n}")[0] for n in names])
        half = [abs(self._sensor_values[j].real_high - self._sensor_values[j].real_low) / 2 for j in joints]
        self._own_joints, self._pull = joints, self.stiffness * np.array(half)
        self._push = self.damping * np.radians(half) / self.joint_speed
        # What each joint can push with, in N m. YARS multiplies the strength of hinges, her knees and ankles, by the physics steps per second.
        self._strengths = np.array([1500 * self.strength * (self.lower_strength if n.endswith(("Fe-Ti", "Ti-Ta")) else 1) for n in names])
        self._places_of_joints = np.array([self._joints.tolist().index(j) for j in joints])
        self._share = self._smoothing()
        self.gait = Gait(self.robot_file().parent / "meshes", self.steps_per_second, self.legs_collide)

    def begin(self) -> None:
        self.phase = self.rng.random()
        pose = np.clip(self._gait() + self.rng.normal(0, self.start_noise, len(self._motor_values)), -1, 1)
        for _ in range(40):  # she is dropped from a little above the ground and takes her pose
            self.drive(self._towards(pose))
        self.half_way = self.commands
        s = self.sensors
        self.gait.begin(s[self._y], *self._feet())
        self.x0, self.y0 = s[self._x], s[self._y]
        self.torque = 0.0  # N m, the average of all joints. With control by angle it is not known
        self.pace = self.aside = 0.0  # m/s forward and sideways, without the quick ups and downs
        self.touched = 0
        self.ways: list[float] = []  # her direction in each step
        self.tilt = (s[self._pitch], s[self._roll])
        self.turning = 0.0  # degrees per second
        self.angles = self.before = s[self._joints]
        self._read()

    def command(self, action: np.ndarray) -> np.ndarray:
        # Twice in a row, each with half of the time. That takes out twice as much trembling as once for the same delay.
        self.half_way = self.half_way + self._share * (action - self.half_way)
        return self.commands + self._share * (self.half_way - self.commands)

    def explain_commands(self) -> list[str]:
        out = [f"Smoothing. For each joint two values are kept, half_way and command. In each step: half_way = half_way + {self._smoothing():.6g} * (action - half_way), then command = command + {self._smoothing():.6g} * (half_way - command). At the start of an episode both are the commands with which she took her first pose. The observations \"command ...\" are this smoothed command."]
        if self.control == "torque":
            out.append("The command is a torque, not an angle: 1 is the full strength of the motor.")
            if self.damping > 0:
                out.append(f"Damping, inside of the motor: with v the command and w the speed of the joint in rad/s, the motor drives towards the speed v * {self.joint_speed / self.damping:g} rad/s and uses at most the share min(1, max(0.02, |v - {self.damping / self.joint_speed:g} * w|)) of its full strength. So a joint holds the harder, the faster the load moves it.")
        return out

    def _smoothing(self) -> float:
        """The share of the way to a new command that is gone in one step."""
        return 1 - exp(-2 / (self.steps_per_second * self.smoothing)) if self.smoothing > 0 else 1.0

    def _feet(self) -> tuple[list[bool], np.ndarray, np.ndarray]:
        s = self.sensors
        return (s[self._contacts] > 0.5).tolist(), s[self._places].reshape(6, 3), s[self._turns].reshape(6, 3)

    def _read(self) -> None:
        s = self.sensors
        self.x, self.y, self.z = s[self._x], s[self._y], s[self._z]
        self.pitch, self.roll, self.yaw = s[self._pitch], s[self._roll], s[self._yaw]
        self.vx, self.vy, self.vz = s[self._speeds].tolist()

    def _average_torque(self, turned: np.ndarray) -> float:
        """What a joint pushes with at most, on average, in N m, if the joints turned so far in this step (-1..1 is the range of each)."""
        speeds = turned[self._places_of_joints] * self.steps_per_second
        shares = np.clip(np.abs(self.commands - self._push * speeds), 0.02, 1)
        return float((shares * self._strengths).mean())

    def after_step(self) -> None:
        self.tilt, way = (self.pitch, self.roll), self.yaw
        self._read()
        self.turning = abs((self.yaw - way + 180) % 360 - 180) * self.steps_per_second
        self.gait.step(self.y, *self._feet())
        if self.time > 2:
            self.ways.append(self.yaw)
        self.pace += 0.04 * (self.vy - self.pace)  # about half a second
        self.aside += 0.04 * (self.vx - self.aside)
        angles = self.sensors[self._joints]
        self.jerk = float(np.abs(angles - 2 * self.angles + self.before).mean()) * self.steps_per_second
        if self.control == "torque":
            self.torque = self._average_torque(angles - self.angles)
        self.before, self.angles = self.angles, angles
        self.touched += bool(self.sensors[self._body].any()) and (self.z < LYING or not self.legs_collide)  # a leg against her body is no fall

    # ---- What she feels besides joints, feet and clock

    @observation(-20, 20, "degrees")
    def tilt_forward(self) -> float:
        return self.pitch

    @observation(-20, 20, "degrees")
    def tilt_sideways(self) -> float:
        return self.roll

    @observation(-60, 60, "degrees")
    def turned(self) -> float:
        return self.yaw

    @observation(-1, 1, "m/s")
    def speed_forward(self) -> float:
        a = radians(self.yaw)
        return self.vy * cos(a) - self.vx * sin(a)

    @observation(-1, 1, "m/s")
    def speed_sideways(self) -> float:
        a = radians(self.yaw)
        return self.vx * cos(a) + self.vy * sin(a)

    @observation(0.5, 1.5, "m")
    def height(self) -> float:
        return self.z

    # ---- Reward: every part is about 0 to 1 in each step, those with a negative weight are costs

    @reward(1.0)
    def forward(self) -> float:
        """Speed straight on, 1 at the top speed. Faster brings nothing more, and from a third above it less again. Backwards is below 0."""
        v = self.vy / self.top_speed
        return max(-1.0, min(1.0, v) - max(0.0, v - 1.33))

    @reward(-1.5)
    def sliding_feet(self) -> float:
        """Sliding of the feet on the ground compared with the speed of the body, half the average, half the worst foot. 0.33 if a foot slides half as fast as the body, 1 from one and a half times as fast."""
        # Whoever is within 1 cm of the ground counts as standing, so trembling or hovering feet do not get around it.
        # Standing still slides nothing, but then "forward" is missing. It rises evenly: a curve that flattens
        # early gives feet that slide much hardly any reason to slide a little less.
        g, most = self.gait, 1.5 * max(0.2, self.pace)
        slides = [min(1.0, v / most) for v, now, h in zip(g.slide.tolist(), g.now, g.bottom.tolist()) if now or h < 0.01]
        return (sum(slides) / len(slides) + max(slides)) / 2 if slides else 0.0

    @reward(-0.3)
    def dragged_feet(self) -> float:
        """Feet that move forward low over the ground. Costs nothing from 10 cm on."""
        g = self.gait
        moves = zip(g.slide.tolist(), g.bottom.tolist())
        return sum(min(1.0, v / self.top_speed) * min(1.0, max(0.0, 1 - h / 0.1)) for v, h in moves) / 6

    @reward(-0.6)
    def high_feet(self) -> float:
        """Feet that swing higher than 20 cm. An ant hardly lifts them; she needs just enough to swing clear of the ground."""
        return sum(min(1.0, max(0.0, h - 0.2) / 0.4) for h in self.gait.bottom.tolist()) / 6

    @reward(1.6)
    def tripod_rhythm(self) -> float:
        """How well the feet stand and swing in two groups of three, in time with her clock. Counts only as far as she walks."""
        # Standing still or stamping on the spot brings nothing.
        return self._in_time() * min(1.0, max(0.0, self.pace / 0.3))

    @reward(1.0, on=False)
    def stepping_on_the_spot(self) -> float:
        """The same rhythm, but it counts without walking, too: to learn how to lift and set down the feet before she walks."""
        return self._in_time()

    def _in_time(self) -> float:
        """How many feet stand and swing when they should: 0 for half of them or fewer, 1 for all."""
        # Holding one leg up all the time loses its share, and feet that tremble count as neither standing nor swinging.
        # A foot that should stand but is still in the air gets up to half, the more the lower it is: else she cannot
        # find out that it is on the right way before it touches the ground. One that lifts too early gets nothing.
        p, g, right = self.turn(self.rhythm), self.gait, 0.0
        for i, k in enumerate(GROUP):
            if g.steady(i) == (-1 if (swings := self._swings(p + 0.5 * k, i // 2)) else 1):
                right += 1
            elif not swings and not g.down[i] and (p + 0.5 * k - SWINGS[self.landing][i // 2][1]) % 1 < 0.3:
                right += 0.5 * min(1.0, max(0.0, 1 - g.bottom[i] / 0.3))
        right /= 6
        return max(0.0, 2 * right - 1)

    def _swings(self, p: float, pair: int) -> bool:
        """Each leg shall be in the air for about 0.4 of the time, in the middle of the first half of its round."""
        lifts, lands = SWINGS[self.landing][pair]
        return lifts < p % 1 < lands

    @reward(-0.2)
    def rocking_body(self) -> float:
        """How fast the body tilts and moves up and down."""
        tilting = hypot(self.pitch - self.tilt[0], self.roll - self.tilt[1]) * self.steps_per_second
        return min(1.0, tilting / 40 + abs(self.vz) / 0.6)

    @reward(-1.0, on=False)
    def swinging_body(self) -> float:
        """How fast her direction swings to and fro. A wood ant swings by less than 5 degrees in a round of steps (Reinhardt and Blickhan 2014)."""
        return min(1.0, self.turning / 25)

    @reward(-1.0, on=False)
    def rolling_body(self) -> float:
        """How fast she tilts from side to side."""
        return min(1.0, abs(self.roll - self.tilt[1]) * self.steps_per_second / 25)

    @reward(-0.5, on=False)
    def effort(self) -> float:
        """How hard her joints push, on average: 1 at 1000 N m. Legs that push against each other cost strength and bring nothing. Only for control by torque. YARS uses at least 2 % of the full strength for each joint."""
        return min(1.0, self.torque / 1000)

    @reward(-1.0, on=False)
    def joints_at_their_stops(self) -> float:
        """How far her joints are in the last tenth of their range, on average: 1 if all are at a stop. An animal hardly uses the ends; a leg that leans on its stops is stretched and cannot push."""
        return float(np.clip(10 * np.abs(self.angles) - 9, 0, 1).mean())

    @reward(-0.5)
    def jerky_joints(self) -> float:
        """Sudden changes of the speed of the joints."""
        return min(1.0, self.jerk / 0.3)

    @reward(-0.3)
    def off_course(self) -> float:
        """Turned away from straight on, or drifting sideways."""
        return min(1.0, abs(self.yaw) / 30) / 2 + min(1.0, abs(self.aside) / 0.2) / 2

    @reward(0.2)
    def upright(self) -> float:
        """Body level and at its usual height. Small, but it keeps falling from ever being worth it."""
        return max(0.0, 1 - abs(self.z - 1.05) / 0.4) * max(0.0, 1 - hypot(self.pitch, self.roll) / 30)

    @reward(-50)
    def failed(self) -> float:
        """1 in the step in which she falls, turns round or walks backwards."""
        return float(self.fell() or self.turned_round() or self.walked_backwards())

    # ---- End of an episode

    @end
    def fell(self) -> bool:
        return abs(self.pitch) > 45 or abs(self.roll) > 45 or self.touched > 50

    @end
    def turned_round(self) -> bool:
        return abs(self.yaw) > 60

    @end
    def walked_backwards(self) -> bool:
        return self.y - self.y0 < -0.5

    # ---- Measures, with the values of a real ant (Wahl, Pfeffer and Wittlinger 2015) or our own goals

    @measure(0, 3, "m", goal=(2.2, None), name="Step length")
    def step_length(self) -> float:
        """How far the body moves from one landing of a foot to the next. A real ant of her size would take about 3 m."""
        return self.gait.step_length()

    @measure(0, 1.2, goal=(None, 0.2), name="Slipping")
    def slipping(self) -> float:
        """How fast standing feet slide, compared with the speed of the body."""
        return self.gait.slipping()

    @measure(0.2, 0.9, goal=(0.5, None), name="Feet on the ground")
    def ground(self) -> float:
        """Share of the time that a foot stands. More than half in a walking ant."""
        return self.gait.ground()

    @measure(0, 1, goal=(0.5, 0.85), name="Tripod")
    def tripod(self) -> float:
        """How well three legs swing together. Real ants reach 0.5 to 0.85."""
        return self.gait.tripod()

    @measure(0, 1, goal=(None, 0.1), name="Unevenness")
    def uneven(self) -> float:
        """How much times and lengths of the steps vary."""
        return self.gait.uneven()

    @measure(0, 0.5, "m", goal=(0.15, None), name="Lift of the feet")
    def lift_height(self) -> float:
        """How high the lowest point of a foot comes in a step."""
        return self.gait.lift()

    @measure(0, 0.8, "m/s", goal=(0.35, None), name="Speed")
    def speed(self) -> float:
        """Speed straight on, without the first 2 s"""
        return self.gait.speed()

    @measure(0, 20, "s", name="Time walked")
    def time_walked(self) -> float:
        """How long the episode took"""
        return self.time

    @measure(0, 1.5, goal=(None, 0.2), name="Slipping front")
    def slipping_front(self) -> float:
        """Slipping of the front feet"""
        return self.gait.slipping(0)

    @measure(0, 1.5, goal=(None, 0.2), name="Slipping middle")
    def slipping_middle(self) -> float:
        """Slipping of the middle feet"""
        return self.gait.slipping(1)

    @measure(0, 1.5, goal=(None, 0.2), name="Slipping hind")
    def slipping_hind(self) -> float:
        """Slipping of the hind feet"""
        return self.gait.slipping(2)

    @measure(-0.1, 0.1, goal=(0.01, None), name="Front lands after middle")
    def front_lands(self) -> float:
        """How much later the front foot of a tripod lands than the middle one, as a share of a step. In a real ant the middle foot lands first; how much earlier is not known, so the goal is our own."""
        return self.gait.after_middle(0)

    @measure(-0.1, 0.1, goal=(0.01, None), name="Hind lands after middle")
    def hind_lands(self) -> float:
        """The same for the hind foot."""
        return self.gait.after_middle(2)

    @measure(-0.1, 0.1, goal=(None, -0.01), name="Front lifts after middle")
    def front_lifts(self) -> float:
        """The same for lifting. Below 0: the front foot leaves the ground before the middle one, as in a real ant."""
        return self.gait.after_middle(0, lifting=True)

    @measure(-0.1, 0.1, goal=(None, -0.01), name="Hind lifts after middle")
    def hind_lifts(self) -> float:
        """The same for the hind foot."""
        return self.gait.after_middle(2, lifting=True)

    @measure(0, 15, "degrees", name="Swaying")
    def swaying(self) -> float:
        """How much her direction swings to and fro while she walks, without the first 2 s"""
        return float(np.std(self.ways)) if len(self.ways) > 1 else float("nan")

    # ---- The starting gait

    def teacher(self) -> np.ndarray:
        """Two groups of three legs take turns."""
        return self._towards(self._gait(), (self._gait(0.02) - self._gait(-0.02)) / 0.04 if self.control == "torque" else 0.0)

    def _towards(self, pose: np.ndarray, speed: np.ndarray | float = 0.0) -> np.ndarray:
        """The commands that bring the joints to these places. As torques: the further away, the harder, like a spring, and what the planned speed needs against the damping."""
        return pose if self.control == "angle" else np.clip(self._pull * (pose - self.sensors[self._own_joints]) + self._push * speed, -1, 1)

    def _gait(self, later: float = 0.0) -> np.ndarray:
        """Where the starting gait wants the joints now, or some seconds later, -1..1 of the range of each."""
        ahead = (self.smoothing + later) / self.rhythm  # the muscles follow a command later
        out = np.zeros(len(self._motor_values))
        if self.gait_kind in self.paths:
            for i in range(6):
                a = 2 * pi * (self.turn(self.rhythm) + ahead + 0.5 * GROUP[i] - 0.45)
                waves = (1, *(f(n * a) for n in range(1, 5) for f in (cos, sin)))
                for joints, path in zip(self._motors, self.paths[self.gait_kind][i // 2]):
                    out[joints[i]] = sum(w * c for w, c in zip(waves, path))
            return np.clip(out, -1, 1)
        # The hip swings to and fro and lifts the leg on its way forward; knee and ankle keep still.
        p = 2 * pi * (self.turn(self.rhythm) + ahead)
        for i in range(6):
            a, k = p + pi * GROUP[i], i // 2
            hip, down, knee, ankle = (m[i] for m in self._motors)
            out[hip] = self.middle[k] - self.swing[k] * cos(a)
            out[down] = self.stand[k] - self.lift[k] * max(0.0, sin(a + 2 * pi * self.early))
            out[knee], out[ankle] = self.knee[k], self.ankle[k]
        return np.clip(out, -1, 1)

    def more_signals(self) -> dict[str, float]:
        g = self.gait
        out = {f"slide {f}": v for f, v in zip(FEET, g.slide.tolist())}  # m/s
        out |= {f"lowest point {f}": h for f, h in zip(FEET, g.bottom.tolist())}  # m
        return out | {f"starting gait {v.name}": a for v, a in zip(self._motor_values, self.teacher().tolist())}
