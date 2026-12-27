"""The humanoid: what is known about its task without YARS, and, if YARS is there, whether the real robot agrees."""

import os

import numpy as np
import pytest

from polar.losses import Mirror, find_mirror
from polar.task import describe, load_task, make_env, settings_of
from polar.tasks.humanoid.task import CURVES, MOVES, REST, STANDS

TASK = load_task("humanoid")
REAL = pytest.mark.skipif(not os.environ.get("POLAR_TEST_YARS"), reason="starts a real YARS, only with POLAR_TEST_YARS=1")


def person(turn: float) -> dict[str, float]:
    t = TASK()
    t.prepare_curves()
    t.phase = turn
    return dict(zip((name for name, *_ in MOVES), t.person()))


def test_every_side_has_its_mirror():
    info = describe(TASK)
    assert isinstance(find_mirror(info), Mirror) and len(info.actions) == 21
    names = {c.name for c in (*info.observations, *info.actions)}
    assert set(TASK.mirrored) <= names, "a name that nothing has changes no sign"


def test_the_curves_of_a_person():
    for curve in CURVES.values():
        times = [t for t, _ in curve]
        assert times == sorted(set(times)) and times[0] == 0 and times[-1] < 100
    landing, middle, swing = person(0.0), person(0.3), person(0.72)
    assert landing["left hip pitch"] == -24 and landing["left knee"] == 5  # the leg in front, nearly straight
    assert swing["left knee"] > 55 > 20 > middle["left knee"], "the knee bends when the leg swings"
    assert landing["left shoulder pitch"] > 0 > landing["right shoulder pitch"], "the arm of the other side swings forward"
    for turn in (0.1, 0.45, 0.9):  # half a stride later, the right side does what the left one did
        a, b = person(turn), person((turn + 0.5) % 1)
        assert all(a[n] == pytest.approx(b[n.replace("left", "right")]) for n in a if n.startswith("left"))


def test_the_arms_swing_further_back_than_forward():
    swing = [person(turn)["left shoulder pitch"] for turn in np.arange(0, 1, 0.01)]  # a pitch grows to the back
    assert max(swing) > 20 and -13 < min(swing) < -5
    assert settings_of(TASK, {"task": {"settings": {}}})["arms_back"] == 0


def test_a_twist_of_the_waist_costs_only_beyond_that_of_a_person():
    t = TASK()
    t.prepare_curves()
    t._moved, t.angles = np.arange(21), np.zeros(21)
    for turned, cost in ((0, 0), (-8, 0), (15.5, 0.5), (-15.5, 0.5), (40, 1)):
        t.angles[t._order["waist yaw"]] = turned
        assert t.twisting_waist() == pytest.approx(cost)


def test_a_hard_landing_costs_once():
    t = TASK()
    t.steps, t.sinks, t.landed, costs = 200, [0.0, 0.0], [], []
    heights = [0.030, 0.021, 0.012, 0.003, 0.0, 0.0]  # 0.45 m/s
    for a, b in zip(heights, heights[1:]):
        t.bottom, t.down = np.array([b, 0.0]), [b == 0, True]
        t.feel_the_landing(np.array([a, 0.0]), [a == 0, True])
        costs.append(t.hard_landing())
    assert costs == pytest.approx([0, 0, 0, 0.5, 0]) and t.landing_speed() == pytest.approx(0.45)


def test_the_legs_are_compared_more_strictly_than_in_older_runs():
    t, old = TASK(), TASK({"likeness": settings_of(TASK, {"task": {"settings": {}}})["likeness"]})
    t.unlike = old.unlike = 4.0
    assert old.like_a_person() == pytest.approx(0.90, abs=0.01) and t.like_a_person() == pytest.approx(0.72, abs=0.01)


def test_standing_on_both_feet_brings_nothing_for_the_rhythm():
    t, got = TASK(), []
    t.down = [True, True]
    for t.phase in np.arange(0.005, 1, 0.01):
        got.append(t.rhythm_of_steps())
    assert np.mean(got) == pytest.approx(0, abs=0.03)
    for t.phase in np.arange(0.005, 1, 0.01):
        t.down = [(t.phase + k) % 1 < STANDS for k in (0, 0.5)]
        assert t.rhythm_of_steps() == pytest.approx(1)


def test_a_foot_that_rolls_over_its_toes_does_not_slide():
    t = TASK()
    t._place, t._tilt, t._speed = np.arange(3), np.arange(3, 6), np.arange(6, 9)
    t._feet, t._soles, t._contact = np.array([[9, 10, 11], [12, 13, 14]]), np.array([[15, 16, 17], [18, 19, 20]]), np.array([21, 22])
    t._torso = np.arange(3)
    for moves, slides in ((0.0, 0.0), (0.01, 0.5)):
        for k, pitch in enumerate((10.0, 12.0)):  # degrees; the toes of both feet stay at x = 1, or move by 1 cm
            a, t.sensors = np.radians(pitch), np.ones(23)
            t.sensors[9:15] = (1 + k * moves - 0.125 * np.cos(a) + 0.025 * np.sin(a), 0, 0.05) * 2
            t.sensors[15:21] = (0, pitch, 0) * 2
            t._read(first=k == 0)
        assert t.slide == pytest.approx([slides] * 2, abs=1e-6)


def feet(t, yaws, places):
    """Lets the task look at two feet, the robot at 0, 0."""
    t._soles, t.sensors, t.x, t.y = np.array([[0, 0, 0], [1, 1, 1]]), np.array(yaws, float), 0.0, 0.0
    t.feet = np.array([(*p, 0) for p in places], float)
    t.look_at_the_feet()
    return t


def test_feet_shall_point_forwards_and_be_under_the_body():
    t = feet(TASK({"toes_out": 0.0}), (0, 0), ((0.2, 0.07), (-0.2, -0.07)))
    assert t.outwards == (0, 0) and t.apart == pytest.approx(0.14) and t.feet_turned_away() == t.feet_apart() == 0
    feet(t, (-20, 20), ((0.2, 0.17), (-0.2, -0.17)))  # as humanoid-path-6 walked
    assert t.outwards == (-20, -20) and t.feet_turned_away() == pytest.approx(2 / 3) and t.feet_apart() == pytest.approx(0.7)
    assert feet(t, (10, -10), ((0, 0.1), (0, -0.1))).outwards == (10, 10)
    assert feet(t, (0, 0), ((0.2, -0.05), (-0.2, 0.05))).apart < 0 and t.feet_apart() == 1, "crossed"
    for t.down, jumps in (([False, False], 1), ([True, False], 0), ([True, True], 0)):
        assert t.jumping() == jumps


def test_rest_keeps_the_soles_level_and_older_runs_stay_stretched():
    assert sum(REST[n] for n in ("hip pitch", "knee", "ankle pitch")) == 0
    assert settings_of(TASK, {"task": {"settings": {}}})["bent"] == 0 and TASK().bent == 1
    assert settings_of(TASK, {"task": {"settings": {}}})["hip_turn"] == 15 and TASK().hip_turn == 35


@REAL
def test_it_stands_and_is_its_own_mirror_image():
    env = make_env(TASK, {"start_noise": 0.0})
    try:
        env.reset(1)
        for _ in range(500):
            step = env.step(np.zeros(21))
        assert not step.ended and abs(env.task.pitch) < 1 and abs(env.task.x - env.task.x0) < 0.02

        m = find_mirror(env.info)
        waves = np.random.default_rng(0).uniform((0.3, 0), (1.5, 6), (21, 2))
        seen = []
        for mirrored in (False, True):
            env.reset(1)
            env.task.phase = 0.7 if mirrored else 0.2
            for k in range(10):
                a = 0.35 * np.sin(2 * np.pi * waves[:, 0] * k / 50 + waves[:, 1]) * k / 20
                step = env.step(a[m.action_from.numpy()] * m.action_sign.numpy() if mirrored else a)
            seen.append(step.observation)
        image = seen[0][m.observation_from.numpy()]
        assert np.abs(image * m.observation_sign.numpy() - seen[1]).max() < 0.05  # when a foot lands, the solver takes one contact after the other, which is not quite the same on both sides
        assert (np.abs(image - seen[1]) > 0.1).sum() > 10, "with wrong signs this test would notice it"
    finally:
        env.close()
