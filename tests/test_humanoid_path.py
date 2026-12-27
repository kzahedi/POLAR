"""The path task: whether what the robot is told fits to the path, without YARS; and with it, that the marks do not change the robot."""

import os

import numpy as np
import pytest

from polar.losses import Mirror, find_mirror
from polar.policy import Policy
from polar.task import describe, load_task, make_env, settings_of

TASK, WALK = load_task("humanoid_path"), load_task("humanoid")
REAL = pytest.mark.skipif(not os.environ.get("POLAR_TEST_YARS"), reason="starts a real YARS, only with POLAR_TEST_YARS=1")


def on(path: str, seed: int = 0, **settings):
    t = TASK({"path": path, "stops": 0.0} | settings)
    t.rng = np.random.default_rng(seed)
    t.x, t.y, t.yaw, t.pace, t.aside, t.way, t.steps = 0.3, -0.2, 0.0, 0.0, 0.0, None, 0
    t.aim()
    return t


def test_it_sees_all_that_the_walking_robot_sees_and_what_it_is_told():
    walk, path = ([c.name for c in describe(t).observations] for t in (WALK, TASK))
    assert [n for n in path if n not in walk] == ["wanted speed forward", "wanted speed sideways", "wanted turning"]
    assert set(walk) < set(path) and isinstance(find_mirror(describe(TASK)), Mirror)


@pytest.mark.parametrize("path", ["chance", "straight", "circle", "eight", "slalom"])
def test_a_path_is_smooth_begins_under_the_robot_and_is_not_narrower_than_said(path):
    for seed in range(5):
        t = on(path, seed)
        steps = np.diff(t.way, axis=0)
        assert t.way[0] == pytest.approx([0.3, -0.2], abs=0.01) and np.hypot(*steps.T) == pytest.approx(0.05)
        assert np.abs(t.bend).max() <= 1 / t.narrowest + 1e-9
        assert np.hypot(*np.diff(t.way[[0, -1]], axis=0)[0]) > 0 and len(t.way) * 0.05 > t.top_speed * t.seconds + 3


def test_one_who_does_what_it_is_told_stays_on_the_path():
    for path in ("chance", "eight", "slalom"):
        t, far = on(path, 3), []
        for t.steps in range(1, 1000):
            forward, aside = t.wanted_speed_forward() / 50, t.wanted_speed_sideways() / 50
            a = np.radians(t.yaw)
            t.x, t.y = t.x + forward * np.cos(a) - aside * np.sin(a), t.y + forward * np.sin(a) + aside * np.cos(a)
            t.yaw = (t.yaw - np.clip(t.off, -2, 2) + 180) % 360 - 180
            t.aim()
            far.append(abs(t.beside))
            assert 0.69 < t.wanted_speed <= 1.3 and np.hypot(*t.to) == pytest.approx(1)
        assert max(far) < 0.15 and t.at * 0.05 > 12


def test_left_and_right():
    t = on("straight")
    t.y += 0.4  # to the left of it
    t.aim()
    assert t.beside == pytest.approx(0.4) and t.wanted_speed_sideways() < 0 < t.wanted_speed_forward()
    t.yaw = 20.0
    before = t.facing_the_way()
    t.aim()
    assert before == 1 > t.facing_the_way() == pytest.approx(0.4, abs=0.02)
    assert t.off == pytest.approx(20) and on("circle").heading[-1] > 90


def test_in_a_curve_the_foot_in_front_points_into_it():
    t = on("circle")  # to the left, 2 m
    t.at, t._soles = 60, np.array([[0, 0, 0], [1, 1, 1]])
    (t.x, t.y), a = t.way[60], np.radians(t.heading[60])
    t.feet = np.array([(t.x + f * np.cos(a), t.y + f * np.sin(a), 0) for f in (0.3, -0.3)])
    t.sensors = np.degrees(a) + np.array([0.3, -0.3]) / 2 * 180 / np.pi  # each along the circle at its own place
    t.look_at_the_feet()
    assert t.outwards == pytest.approx((0, 0), abs=1.5) and t.way_ahead(0.3) - t.way_ahead(0) == pytest.approx(8.6, abs=0.1)
    t.sensors = np.degrees(np.array([a, a]))
    t.look_at_the_feet()
    assert t.outwards[0] == pytest.approx(-8.6, abs=1) == t.outwards[1]


def test_hard_episodes_are_narrow_and_fast_and_older_runs_have_none():
    assert settings_of(TASK, {"task": {"settings": {}}})["hard"] == 0
    for seed in range(5):
        t, plain = on("chance", seed, hard=1.0), on("chance", seed, hard=0.0)
        assert t.wanted_speed >= 0.98 and (np.abs(t.bend) > 0.45).mean() > 0.6 and np.abs(np.diff(t.bend)).max() < 0.1
        assert np.sign(t.bend[40]) != 0 and (np.abs(plain.bend) > 0.45).mean() < 0.3
        assert not on("circle", seed, hard=1.0).is_hard
    assert 30 < sum(on("chance", s).is_hard for s in range(200)) < 90


def test_steps_suit_the_speed_as_in_people():
    t = on("straight", suited=0.4, rhythm=1.1)
    t.prepare_curves()
    lengths = []
    for t.wanted_speed in (0.7, 1.3):
        lengths.append(t.wanted_speed * t.stride()[0] / 2)
    assert lengths == pytest.approx([0.49, 0.715], abs=0.01) and t.stride() == pytest.approx((1.1, 1, 1))
    t.wanted_speed, swings = 0.7, []
    for size in (0.4, 0.0):
        t.suited = size
        swings.append(np.ptp([[(setattr(t, "phase", p), t.person()[t._order["left hip pitch"]])[1]] for p in np.arange(0, 1, 0.01)]))
    assert swings[0] < 0.85 * swings[1]
    assert (old := settings_of(TASK, {"task": {"settings": {}}}))["suited"] == 0 == old["toes_out"]


def test_the_clock_follows_the_wanted_speed():
    for suited, rounds in ((0.0, 10 / 1.1), (0.4, 10 / 1.41)):
        t = on("straight", suited=suited, rhythm=1.1)
        t.wanted_speed, t.phase, turned, last = 0.7, 0.0, 0.0, 0.0
        for t.steps in range(1, 501):
            t.phase = (t.phase + (1 / t.stride()[0] - 1 / t.rhythm) / t.steps_per_second) % 1
            now = t.turn(t.rhythm)
            turned, last = turned + (now - last) % 1, now
        assert turned == pytest.approx(rounds, rel=0.01)


def test_it_stands_first_sets_off_and_stops_at_the_end_of_a_step():
    t = TASK({"path": "straight", "stops": 1.0})
    t.rng, t.x, t.y, t.yaw, t.pace, t.way, t.steps = np.random.default_rng(0), 0.0, 0.0, 0.0, 0.0, None, 0
    t.phase, t.share, t.waiting = 0.06, 0.0, True
    t.prepare_curves()
    t.aim()
    assert t.wanted_speed == 0 and t.person()[t._order["left knee"]] == 9
    seen = []
    for t.steps in range(1, 900):
        t.run_the_clock()
        t.aim()
        seen.append((t.wanted_speed, t.turn(t.rhythm), t.waiting, t.walks()))
    speed, clock, waiting, share = np.array(seen, float).T
    assert speed.max() > 1 and np.abs(np.diff(speed)).max() < 0.05, "it speeds up and slows down gently"
    held = waiting > 0
    assert held[0] and not held.all() and held[200:].any(), "it stands first, walks, and stands again"
    assert np.abs((clock[held] - 0.06 + 0.25) % 0.5 - 0.25).max() < 1e-6, "with both feet on the ground"
    assert np.abs((np.diff(clock) + 0.5) % 1 - 0.5).max() < 0.03 and share[held][-1] < 0.3 < 0.95 < share.max()
    t.share = 0.0
    for t.down, right in (([True, True], 1), ([True, False], 0)):
        assert t.rhythm_of_steps() == right, "standing is right only now"


def test_it_is_told_to_slow_down_in_narrow_curves():
    for pull, radius, speed in ((0.7, 1.0, 0.837), (0.7, 4.0, 1.3), (0.0, 1.0, 1.3)):
        t = on("circle", narrowest=radius, curve_pull=pull)
        for t.steps in range(1, 400):
            a = np.radians(t.heading[t.at])
            t.x, t.y = t.x + t.wanted_speed / 50 * np.cos(a), t.y + t.wanted_speed / 50 * np.sin(a)
            t.aim()
        assert t.wanted_speed == pytest.approx(speed, abs=0.01)
    assert settings_of(TASK, {"task": {"settings": {}}})["curve_pull"] == 0


def test_a_policy_with_more_inputs_acts_as_before():
    rng, names = np.random.default_rng(0), ["a", "b"]
    p = Policy("gaussian", names, ["x"], layers=[(rng.normal(size=(2, 4)), rng.normal(size=4)), (rng.normal(size=(4, 1)), np.zeros(1))], critic=[(rng.normal(size=(2, 1)), np.ones(1))], mean_seen=[1, 2], spread_seen=[3, 4])
    more = p.with_inputs(["b", "new", "a"])
    for a, b, c in rng.normal(size=(5, 3)):
        assert more.act(np.array([b, c, a]), explore=False)[0] == pytest.approx(p.act(np.array([a, b]), explore=False)[0])
        assert more.value(np.array([b, c, a])) == pytest.approx(p.value(np.array([a, b])))
    with pytest.raises(ValueError, match="needs b"):
        p.with_inputs(["a", "c"])


@REAL
def test_the_speed_is_that_of_the_world_also_when_the_robot_has_turned():
    env = make_env(TASK, {"path": "straight", "start_noise": 0.0})
    try:
        env.reset(1)
        t, a, seen = env.task, np.zeros(21), []
        a[[i for i, c in enumerate(env.info.actions) if c.name.endswith(("waist yaw", "hip yaw", "hip pitch"))]] = 1  # it twists and falls over
        for _ in range(150):
            x, y = t.x, t.y
            t.drive(t.command(a))
            t._read()
            seen.append((np.hypot(t.vx - (t.x - x) * 50, t.vy - (t.y - y) * 50), abs(t.yaw), np.hypot(t.vx, t.vy)))
        off, yaw, speed = np.array(seen).T
        turned = (yaw > 40) & (speed > 0.2)
        assert turned.sum() > 10 and np.median(off[turned] / speed[turned]) < 0.3
    finally:
        env.close()


@REAL
def test_the_real_robot_begins_on_its_path():
    env = make_env(TASK, {"path": "eight", "stops": 0.0})
    try:
        env.reset(1)
        for _ in range(50):
            step = env.step(np.zeros(21))
        t = env.task
        assert not step.ended and abs(t.beside) < 0.05 and abs(t.off) < 5 and t.wanted_speed == pytest.approx(1.3)
        assert np.isfinite(step.observation).all() and np.isfinite(step.rewards).all()
    finally:
        env.close()
