"""Svenja: her measures on an invented perfect walk, her files, and, if YARS is there, a real one."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from polar.losses import find_mirror
from polar.task import describe, load_task, make_env, settings_of
from polar.tasks.svenja.gait import TRIPODS, Gait, corners, turned

HERE = Path(__file__).parents[1] / "polar" / "tasks" / "svenja"
OLD = {s.name: s.before for s in load_task("svenja").settings if s.before is not None}  # as her file says it, with joints that turn to an angle


def walk(slide: float = 0.0, seconds: float = 20, speed: float = 0.4, period: float = 5.0, stands: float | tuple = 0.6, later: tuple = (0, 0, 0)) -> Gait:
    """Feet that stand still (or slide with a share of the body speed) and swing in two groups of three. Front, middle and hind feet can land later and stand for different times."""
    every = stands if isinstance(stands, tuple) else (stands,) * 3
    g, rate = Gait(HERE / "meshes", 50), 50
    places = np.zeros((6, 3))
    sole = -np.array([s[:, 2].min() for s in g.shapes])  # the middle of a foot is this far above its lowest point
    for n in range(round(seconds * rate) + 1):
        contact = []
        for i in range(6):
            p, stands = (n / rate / period + (0.5 if i in TRIPODS[1] else 0) - later[i // 2]) % 1, every[i // 2]
            down = p < stands
            places[i, 1] += (slide * speed if down else speed * (1 - slide * stands) / (1 - stands)) / rate
            places[i, 2] = sole[i] + (0 if down else 0.2 * np.sin(np.pi * (p - stands) / (1 - stands)))
            contact.append(down)
        if n == 0:
            g.begin(0.0, contact, places, np.zeros((6, 3)))
        else:
            g.step(n / rate * speed, contact, places, np.zeros((6, 3)))
    return g


def test_a_perfect_walk_has_perfect_measures():
    g = walk()
    assert g.slipping() == pytest.approx(0, abs=1e-9)
    assert g.speed() == pytest.approx(0.4, abs=0.001) and g.step_length() == pytest.approx(2.0, abs=0.02)
    assert g.ground() == pytest.approx(0.6, abs=0.02) and g.tripod() == pytest.approx(1)
    assert g.uneven() < 0.8 and g.lift() == pytest.approx(0.2, abs=0.01)


def test_the_order_of_the_feet():
    g = walk(period=2.0, stands=(0.58, 0.66, 0.56), later=(0.04, 0, 0.03))  # as in an ant: the middle foot lands first and leaves last
    assert g.after_middle(0) == pytest.approx(0.04, abs=0.011) and g.after_middle(2) == pytest.approx(0.03, abs=0.011)
    assert g.after_middle(0, lifting=True) == pytest.approx(-0.04, abs=0.011) and g.after_middle(2, lifting=True) == pytest.approx(-0.07, abs=0.011)
    assert walk(period=2.0).after_middle(0) == pytest.approx(0, abs=1e-9)
    assert np.isnan(walk(seconds=1).after_middle(0)), "nothing can be said about a walk without steps"


def test_a_foot_against_another_leg_does_not_stand():
    for collide, stands in ((False, True), (True, False)):
        g = Gait(HERE / "meshes", 50, collide)
        places = np.zeros((6, 3))
        places[:, 2] = -np.array([s[:, 2].min() for s in g.shapes])
        places[0, 2] += 0.3  # in the air, but it touches something
        g.begin(0.0, [True] * 6, places, np.zeros((6, 3)))
        assert g.now[0] == stands and all(g.now[1:])
        g.step(0.01, [True] * 6, places, np.zeros((6, 3)))
        assert g.now[0] == stands and all(g.now[1:])


@pytest.mark.skipif(not os.environ.get("POLAR_TEST_YARS"), reason="starts a real YARS, only with POLAR_TEST_YARS=1")
def test_legs_that_collide_stop_each_other():
    """The left front leg is pushed back and the left middle leg forward, so that they meet."""
    found = []
    for collide in (False, True):
        env = make_env(load_task("svenja"), {"legs_collide": collide, "start_noise": 0.0, "joint_speed": 2.0})
        try:
            env.reset(1)
            names, pose = [v.name for v in env.task._motor_values], np.zeros(24)
            for motor, way in (("front left Fe-Ma 1", -1), ("front left Fe-Ma 2", -1), ("centre left Fe-Ma 1", -1), ("centre left Fe-Ma 2", 1)):
                pose[names.index(motor)] = way
            for _ in range(75):
                env.step(pose)
            places = env.task.sensors[env.task._places].reshape(6, 3)
            found.append(places[0] - places[2])
        finally:
            env.close()
    assert np.abs(found[0] - found[1]).max() > 0.2, found


def test_sliding_is_compared_with_the_real_speed():
    for speed in (0.3, 0.9):  # also above the 0.5 m/s where the older measure stopped
        g = walk(slide=0.4, speed=speed)
        assert g.slipping() == pytest.approx(0.4, rel=0.03)
        assert [g.slipping(k) for k in range(3)] == pytest.approx([0.4] * 3, rel=0.03)


def test_few_points_of_a_foot_find_the_same_lowest_point():
    g = np.random.default_rng(0)
    for pair in "FCR":
        file = HERE / "meshes" / f"Tarsus_{pair}_L.ply"
        lines = file.read_text().splitlines()
        first = lines.index("end_header") + 1
        every = np.array([[float(x) for x in line.split()[:3]] for line in lines[first : first + int(next(x for x in lines if "element vertex" in x).split()[2])]])
        few = corners(file)
        assert len(few) < 100 < len(every)
        turns = np.stack([g.uniform(-45, 45, 300), g.uniform(-45, 45, 300), g.uniform(-180, 180, 300)], 1)
        for m in turned(turns):
            assert (few @ m[2]).min() - (every @ m[2]).min() < 0.0005  # half a millimetre


def test_the_robot_comes_with_all_its_files():
    robot = json.loads((HERE / "svenja.json").read_text())["yars"]["robots"][0]["robot"]
    for part in robot["body"]["ply"]:
        assert not Path(part["filename"]).is_absolute() and (HERE / part["filename"]).is_file()
        assert (HERE / "meshes" / part["visualisation"]["mesh_name"]).is_file()


def test_describes_herself_without_yars(monkeypatch):
    monkeypatch.setenv("POLAR_YARS", "/nothing")
    info = describe(load_task("svenja"), OLD | {"seconds": 12})
    names = [o.name for o in info.observations]
    assert len(info.actions) == 24 and not info.discrete and info.has_teacher and info.uses_yars
    assert len(names) == 62 and {"front left Fe-Ma 1", "command rear right Ti-Ta", "contact binary rear right tarsus", "clock sine", "speed forward"} <= set(names)
    assert info.max_steps == 600 and info.steps_per_second == 50
    assert (info.physics_per_second, info.solver_iterations, info.robot_solver_iterations) == (200, 125, 250)
    assert info.actions[0].unit == "degrees" and (info.actions[1].low, info.actions[1].high) == (-45, 35)


def test_with_torques_she_feels_how_fast_her_joints_turn():
    plain, info = describe(load_task("svenja"), OLD), describe(load_task("svenja"), OLD | {"control": "torque"})
    assert all((a.low, a.high, a.unit) == (-100, 100, "percent") for a in info.actions) and [a.name for a in info.actions] == [a.name for a in plain.actions]
    speeds = [o for o in info.observations if o.name not in {p.name for p in plain.observations}]
    assert len(speeds) == 24 and all(o.name.startswith("speed ") and o.unit == "degrees/s" for o in speeds)
    # Up is the same direction as for the angle: the front right hip turns to and fro from 45 to -35 degrees.
    assert next((o.low, o.high) for o in speeds if o.name == "speed front right Fe-Ma 2") == (60, -60)
    mirror = find_mirror(info)
    assert not isinstance(mirror, str)
    x = torch.randn(3, len(info.observations))
    assert torch.allclose(mirror.observations(mirror.observations(x)), x)


@pytest.mark.skipif(not os.environ.get("POLAR_TEST_YARS"), reason="starts a real YARS, only with POLAR_TEST_YARS=1")
def test_a_torque_moves_its_joint_and_gives_way_to_her_weight():
    env = make_env(load_task("svenja"), OLD | {"control": "torque", "stiffness": 0.2, "smoothing": 0.04, "joint_speed": 1, "start_noise": 0})
    t = env.task
    try:
        for k in range(24):
            moved = []
            for push in (0.15, -0.15):
                before = t._yars.reset()
                commands = np.zeros(24)
                commands[k] = push
                for _ in range(5):
                    after = t._yars.step(commands)
                moved.append((after - before)[t._own_joints])
            assert moved[0][k] > 0.01 > -0.01 > moved[1][k], t._motor_values[k].name
            assert np.abs(np.delete(moved[0], k)).max() < 0.02, "only the joint that is pushed moves"
        env.reset(4)
        for _ in range(100):
            env.step(env.teacher())
        assert t.z > 0.8
        for _ in range(100):
            env.step(np.zeros(24))
        assert t.z < 0.5, "without torque she sinks to the ground"
    finally:
        env.close()


@pytest.mark.skipif(not os.environ.get("POLAR_TEST_YARS"), reason="starts a real YARS, only with POLAR_TEST_YARS=1")
@pytest.mark.parametrize("kind", ["simple", "calculated", "standard"])
def test_walks_with_the_starting_gait(kind):
    env = make_env(load_task("svenja"), {} if kind == "standard" else OLD | {"gait_kind": kind})
    try:
        first = env.reset(4)
        signals = env.signals()
        assert -45 <= signals["front left Fe-Ma 2"] <= 35 and 0.8 < signals["height"] < 1.3
        s, paid = None, np.zeros(len(env.info.rewards))
        while not (s and (s.ended or s.timeout)):
            s = env.step(env.teacher())
            paid += s.rewards
            assert np.isfinite(s.observation).all() and np.abs(s.observation).max() <= 5
        m, weights = env.measures(), np.array([r.weight * r.on for r in env.info.rewards])
        assert s.timeout and not s.ended
        assert 1 < paid[[r.name for r in env.info.rewards].index("swinging body")] < 700  # she turns a little in each round
        assert 0.3 < m["Speed"] < 0.55 and m["Tripod"] > (0.35 if kind == "standard" else 0.5)  # with muscles her feet land less together
        # The simple gait slides so much that it earns only little more than standing still.
        least, most, more = {"simple": (1.3, 0.9, 0.0), "calculated": (1.8, 0.15, 0.1), "standard": (1.8, 0.4, 0.1)}[kind]
        assert m["Step length"] > least and m["Slipping"] < most
        assert set(m) == {x.name for x in env.info.measures}
        walking = paid @ weights
        assert np.array_equal(env.reset(4), first), "the same seed must give the same start"
        pose, paid = env.teacher(), paid * 0
        for _ in range(300):
            paid += env.step(pose).rewards
        assert walking / 1000 > paid @ weights / 300 + more, "walking must be worth more than standing still"
    finally:
        env.close()


def test_left_and_right_are_mirror_images():
    """From the axes of the joints: a turn about the axis (x, y, z) looks in the mirror like one about (x, -y, -z)."""
    joints = {}

    def collect(d):
        for v in d.values() if isinstance(d, dict) else d if isinstance(d, list) else ():
            collect(v)
        if isinstance(d, dict) and str(d.get("name", "")).startswith(("front", "centre", "rear")) and ("rotational" in d or d.get("#tag") == "hinge"):
            g = np.radians(d["pose"].get("gamma", 0))
            axes = {"x": (np.cos(g), np.sin(g), 0), "y": (-np.sin(g), np.cos(g), 0), "z": (0, 0, 1)}
            for k, axis in enumerate(sorted(d["rotational"])) if "rotational" in d else [(None, "x")]:
                joints[d["name"] + ("" if k is None else f" {k + 1}")] = np.array(axes[axis])

    collect(json.loads((HERE / "svenja.json").read_text()))
    info = describe(load_task("svenja"), OLD)
    ranges = {c.name: (c.low, c.high) for c in info.actions}
    assert set(joints) == set(ranges) and len(joints) == 24
    for name in (n for n in joints if "left" in n):
        other = name.replace("left", "right")
        same = joints[name] * (1, -1, -1) @ joints[other]
        assert abs(same) == pytest.approx(1, abs=1e-6)
        assert ranges[other] == pytest.approx(tuple(np.sign(same) * np.array(ranges[name])))
    mirror = find_mirror(info)
    x = torch.linspace(-1, 1, len(info.observations))
    assert mirror.action_sign.tolist() == [1] * 24 and torch.equal(mirror.observations(mirror.observations(x)), x)


def test_her_joints_can_be_made_faster():
    robot = json.loads((HERE / "svenja.json").read_text())["yars"]["robots"][0]
    robot = robot.get("robot", robot)
    before = json.dumps(robot)
    task = load_task("svenja")
    task(OLD).build(robot)
    assert json.dumps(robot) == before  # nothing but what her file says
    task(OLD | {"joint_speed": 1.2}).build(robot)
    assert before.count('"velocity_max": 0.5') == 24 == json.dumps(robot).count('"velocity_max": 1.2')
    assert "1.2" not in (HERE / "svenja.json").read_text().split('"velocity_max": ')[1][:4]


def test_a_late_foot_earns_more_the_lower_it_is():
    task = load_task("svenja")({})
    task.gait, task.pace, task.turn = walk(), 0.5, lambda seconds: 0.7  # group 0 stands, group 1 is in the air
    g = task.gait
    g.since = [-1.0] * 6
    g.down = [i in TRIPODS[0] for i in range(6)]
    g.bottom = np.array([0.0 if d else 0.2 for d in g.down])
    assert task.tripod_rhythm() == pytest.approx(1)
    earned = []
    for height in (0.4, 0.2, 0.1, 0.02, 0.005):
        g.down[0], g.bottom[0] = False, height
        earned.append(task.tripod_rhythm())
    assert earned == sorted(earned) and earned[0] == pytest.approx(2 / 3) and earned[-1] < 0.85


def test_legs_can_land_one_after_the_other_like_those_of_an_ant():
    from polar.tasks.svenja.task import GROUP, SWINGS

    rate, period, windows = 50, 4.4, SWINGS["one after the other"]
    in_air = lambda t, i: windows[i // 2][0] < (t / period + 0.5 * GROUP[i]) % 1 < windows[i // 2][1]
    g, places = Gait(HERE / "meshes", rate), np.zeros((6, 3))
    sole = -np.array([s[:, 2].min() for s in g.shapes])
    earned = {kind: [] for kind in SWINGS}
    tasks = {kind: load_task("svenja")({"landing": kind}) for kind in SWINGS}
    for n in range(20 * rate + 1):
        t = n / rate
        contact = [not in_air(t, i) for i in range(6)]
        places[:, 2] = sole + np.where(contact, 0, 0.15)
        g.begin(0.0, contact, places, np.zeros((6, 3))) if n == 0 else g.step(0.5 * t, contact, places, np.zeros((6, 3)))
        for kind, task in tasks.items():
            task.gait, task.pace, task.turn = g, 0.5, lambda seconds: t / seconds
            earned[kind].append(task.tripod_rhythm())
    assert 0.7 < g.tripod() < 0.85 and g.ground() == pytest.approx(0.61, abs=0.02)  # as in real ants
    assert np.mean(earned["one after the other"][rate:]) > np.mean(earned["together"][rate:]) + 0.03
    lifts, lands = zip(*windows)
    assert lands[1] < lands[2] < lands[0] and lifts[1] == max(lifts)


def test_a_foot_that_lifts_too_early_earns_nothing_for_it():
    task = load_task("svenja")({})
    task.gait, task.pace, task.turn = walk(), 0.5, lambda seconds: 0.98  # group 0 still stands, group 1 has landed
    g = task.gait
    g.since, g.down, g.bottom = [-1.0] * 6, [True] * 6, np.zeros(6)
    assert task.tripod_rhythm() == pytest.approx(1)
    for height in (0.2, 0.02):
        g.down[0], g.bottom[0] = False, height
        assert task.tripod_rhythm() == pytest.approx(2 / 3)


def test_stepping_on_the_spot_counts_without_walking():
    task = load_task("svenja")({})
    task.gait, task.turn = walk(), lambda seconds: 0.7  # group 0 stands, group 1 is in the air
    g = task.gait
    g.since, g.down = [-1.0] * 6, [i in TRIPODS[0] for i in range(6)]
    g.bottom = np.array([0.0 if d else 0.2 for d in g.down])
    for pace, walking in ((0.0, 0), (0.15, 0.5), (0.5, 1)):
        task.pace = pace
        assert task.stepping_on_the_spot() == pytest.approx(1) and task.tripod_rhythm() == pytest.approx(walking)
    g.down, g.bottom, task.pace = [True] * 6, np.zeros(6), 0.0  # she only stands
    assert task.stepping_on_the_spot() == 0
    assert not next(r for r in describe(load_task("svenja"), {}).rewards if r.name == "stepping on the spot").on, "a run asks for it, it is not a standard"


def test_only_high_feet_cost():
    task = load_task("svenja")({})
    task.gait = walk()
    paid = []
    for height in (0.0, 0.2, 0.4, 0.6, 2.0):
        task.gait.bottom = np.full(6, height)
        paid.append(task.high_feet())
    assert paid == pytest.approx([0, 0, 0.5, 1, 1])


def test_swinging_to_and_fro_costs():
    task = load_task("svenja")({})
    said = {}
    for turning in (0.0, 5.0, 12.5, 25.0, 100.0):
        task.turning = turning
        said[turning] = task.swinging_body()
    assert list(said.values()) == pytest.approx([0, 0.2, 0.5, 1, 1])
    assert not next(r for r in describe(load_task("svenja"), {}).rewards if r.name == "swinging body").on, "a run asks for it, it is not a standard"


def test_joints_at_their_stops():
    task = load_task("svenja")
    svenja = task.__new__(task)
    for angles, cost in (([0, 0.5, -0.9, 0.9], 0), ([1, -1, 1, -1], 1), ([1, 0, 0, 0], 0.25), ([-0.95, 0, 0, 0], 0.125), ([1.02, 0, 0, 0], 0.25)):
        svenja.angles = np.array(angles, dtype=float)
        assert svenja.joints_at_their_stops() == pytest.approx(cost)
    assert not next(r for r in describe(task, {}).rewards if r.name == "joints at their stops").on, "a run asks for it, it is not a standard"


def test_effort_is_what_the_joints_push_with():
    task = load_task("svenja")({"control": "torque", "lower_strength": 10.0})
    task.prepare()
    full = (1500 + 15000) / 2  # half of the joints are hips, the others knees and ankles
    given_way = np.radians(0.5) * task.steps_per_second * task.damping / task.joint_speed  # 0.5 degrees in a step
    for command, degrees, share in ((0, 0, 0.02), (1, 0, 1), (-0.5, 0, 0.5), (0, 0.5, given_way), (given_way, 0.5, 0.02), (given_way, -0.5, 2 * given_way)):
        task.commands, turned = np.full(len(task._motor_values), float(command)), np.zeros(len(task._joints))
        for v in task._motor_values:  # the sensors give -1..1 for the range of a joint, and a positive command raises that
            joint = task._sensor_values[place := task.find(f"sensor {v.name}")[0]]
            turned[task._joints.tolist().index(place)] = 2 * degrees / abs(joint.real_high - joint.real_low)
        task.torque = task._average_torque(turned)
        assert task.torque == pytest.approx(share * full)
        assert task.effort() == pytest.approx(min(1, share * full / 1000))
    assert not next(r for r in describe(load_task("svenja"), {}).rewards if r.name == "effort").on, "a run asks for it, it is not a standard"


def test_rolling_from_side_to_side_costs():
    task = load_task("svenja")({})
    task.tilt, task.pitch, said = (0.0, 2.0), 30.0, []
    for roll in (2.0, 2.1, 1.75, 2.5, 9.0):
        task.roll = roll
        said.append(task.rolling_body())
    a_second = task.steps_per_second
    assert said == pytest.approx([0, 0.1 * a_second / 25, 0.25 * a_second / 25, 0.5 * a_second / 25 if a_second < 50 else 1, 1]), "forward tilt does not count"
    assert not next(r for r in describe(load_task("svenja"), {}).rewards if r.name == "rolling body").on, "a run asks for it, it is not a standard"


def test_an_older_run_stays_as_it_was():
    task = load_task("svenja")
    old = {s.name: s.standard for s in task.settings if s.name != "legs_collide"}
    known = settings_of(task, {"task": {"settings": old}})
    assert known["legs_collide"] is False and task(None).legs_collide is True, "new runs do it in another way"
    assert {n: known[n] for n in old} == old
    oldest = settings_of(task, {"task": {}})  # it names nothing at all, so everything is as her file says it
    assert OLD.items() <= oldest.items() and oldest["damping"] == 0 and oldest["lower_strength"] == 1 and oldest["control"] == "angle" and oldest["landing"] == "together"
