"""The humanoid: what is known about its task without YARS, and, if YARS is there, whether the real robot agrees."""

import os

import numpy as np
import pytest

from polar.losses import Mirror, find_mirror
from polar.task import describe, load_task, make_env
from polar.tasks.humanoid.task import CURVES, MOVES, STANDS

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


def test_standing_on_both_feet_brings_nothing_for_the_rhythm():
    t, got = TASK(), []
    t.down = [True, True]
    for t.phase in np.arange(0.005, 1, 0.01):
        got.append(t.rhythm_of_steps())
    assert np.mean(got) == pytest.approx(0, abs=0.03)
    for t.phase in np.arange(0.005, 1, 0.01):
        t.down = [(t.phase + k) % 1 < STANDS for k in (0, 0.5)]
        assert t.rhythm_of_steps() == pytest.approx(1)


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
        assert np.abs(image * m.observation_sign.numpy() - seen[1]).max() < 0.02
        assert (np.abs(image - seen[1]) > 0.1).sum() > 10, "with wrong signs this test would notice it"
    finally:
        env.close()
