"""Task files, their description, and the pole."""

import json
import time

import numpy as np
import pytest

from polar.task import describe, load_task, make_env, state, tasks

OWN = '''
from polar.api import Channel, Setting
from polar.task import Clock, Task, end, measure, observation, reward, state

class Walker(Task):
    """A dot on a line."""
    seconds, steps_per_second = 2, 10
    settings = (Setting("goal", "number", 1.0, "Where to go", 0, 5), Setting("beat", "number", 1.0))
    actions = [Channel("push")]
    observe = [Clock("beat")]
    states = [state("place", -1, 0, 1, labels=("left", "right")), state("speed", 0, 1, 2, 3)]
    def begin(self): self.p = 0.0; self.phase = 0.25
    def move(self, what): self.p += what[0] / 10
    def speed(self): return 1.5
    @observation(-2, 2, "m")
    def place(self): return self.p
    @reward(2.0, text="Near the goal")
    def near(self): return -abs(self.p - self.goal)
    @end
    def too_far(self): return abs(self.p) > 0.5
    @measure(0, 1, goal=(0.5, None), name="Way")
    def way(self): return self.p
'''


def test_the_own_task_of_a_person(tmp_path):
    (tmp_path / "walker.py").write_text(OWN)
    task = load_task(tmp_path / "walker.py")
    info = describe(task, {"goal": 2})
    assert json.loads(json.dumps(info.to_json()))["name"] == "Walker"
    assert [o.name for o in info.observations] == ["clock sine", "clock cosine", "place"]
    assert info.max_steps == 20 and info.ends == ("too far",) and info.text == "A dot on a line."
    assert (info.rewards[0].name, info.rewards[0].weight, info.rewards[0].text) == ("near", 2.0, "Near the goal")
    assert info.measures[0].name == "Way" and info.measures[0].goal == (0.5, None)
    assert info.states == ("left, speed 0 to 1", "left, speed 1 to 2", "left, speed 2 to 3", "right, speed 0 to 1", "right, speed 1 to 2", "right, speed 2 to 3")
    env = make_env(task, {"goal": 2})
    assert env.reset(0) == pytest.approx([1, 0, 0], abs=1e-6)
    s = env.step(np.array([7.0]))  # more than 1 counts as 1
    assert env.task.p == pytest.approx(0.1) and s.rewards == pytest.approx([-1.9])
    assert s.observation[2] == pytest.approx(0.05)
    assert env.state() == 4 and env.measures() == {"Way": pytest.approx(0.1)} and env.signals()["place"] == pytest.approx(0.1)
    ends = [env.step(np.array([1.0])) for _ in range(5)]
    assert [s.ended for s in ends] == [""] * 4 + ["too far"]
    env.reset(0)
    ends = [env.step(np.array([0.0])) for _ in range(20)]
    assert [s.timeout for s in ends] == [False] * 19 + [True]


def test_wrong_things_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="pole, svenja"):
        load_task("nothing")
    with pytest.raises(ValueError, match="no setting 'speed'"):
        describe(load_task("pole"), {"speed": 1})
    with pytest.raises(ValueError, match="left or right, any force"):
        describe(load_task("pole"), {"control": "down"})
    with pytest.raises(ValueError, match="must rise"):
        state("angle", 3, 1)
    (tmp_path / "empty.py").write_text("x = 1")
    with pytest.raises(ValueError, match="no class"):
        load_task(tmp_path / "empty.py")


def test_all_built_in_tasks_describe_themselves():
    assert [n for n, _, _ in tasks()] == ["humanoid", "humanoid_path", "pole", "svenja"]
    assert all(text for _, _, text in tasks())


def test_the_pole_follows_the_laws_of_motion():
    """Checked against the equations written down in another way: forces on cart and pole must add up."""
    env = make_env(load_task("pole"), {"control": "any force"})
    env.reset(3)
    t = env.task
    for force in np.random.default_rng(0).uniform(-1, 1, 30):
        v, w, a = t.v, t.w, t.a
        env.step(np.array([force]))
        speed_up, turn = (t.v - v) / 0.02, (t.w - w) / 0.02
        assert 1.1 * speed_up + 0.05 * (turn * np.cos(a) - w * w * np.sin(a)) == pytest.approx(10 * force)
        assert (4 / 3) * 0.5 * turn + speed_up * np.cos(a) == pytest.approx(9.81 * np.sin(a))


def test_a_simple_rule_balances_the_pole_and_chance_does_not():
    env, g = make_env(load_task("pole")), np.random.default_rng(0)
    for seed in range(5):
        o, s = env.reset(seed), None
        while not (s and (s.ended or s.timeout)):
            s = env.step(int(0.3 * o[0] + 0.5 * o[1] + 3 * o[2] + 2 * o[3] > 0))
            o = s.observation
        assert s.timeout and not s.ended
    lengths = []
    for seed in range(50):
        env.reset(seed)
        s = env.step(0)
        while not s.ended:
            s = env.step(int(g.integers(2)))
        lengths.append(env.task.steps)
    assert 15 < np.mean(lengths) < 30  # the well known 22 steps of chance
    assert np.array_equal(env.reset(7), env.reset(7)) and not np.array_equal(env.reset(7), env.reset(8))


def test_a_table_learns_the_pole():
    task = load_task("pole")
    info, env, g = describe(task), make_env(task), np.random.default_rng(0)
    assert len(info.states) == len(set(info.states)) == 270
    assert info.states[0] == "cart on the left, rolls left, pole leans far left, tips left fast"
    q, lengths = np.zeros((270, 2)), []
    for episode in range(3000):
        env.reset(episode)
        now, end = env.state(), False
        while not end:
            a = int(g.integers(2)) if g.random() < 0.3 * (1 - episode / 2500) else int(q[now].argmax())
            s, after = env.step(a), env.state()
            goal = s.rewards[0] - 0.2 * s.rewards[1] + (0 if s.ended else 0.99 * q[after].max())
            q[now, a] += max(0.03, 0.5 * (1 - episode / 3000)) * (goal - q[now, a])
            now, end = after, bool(s.ended or s.timeout)
        lengths.append(env.task.steps)
    assert np.mean(lengths[:200]) < 100 and np.mean(lengths[-300:]) > 400
    assert describe(task, {"control": "any force"}).states == ()


def test_the_pole_is_fast():
    env, start = make_env(load_task("pole")), time.perf_counter()
    for episode in range(200):
        env.reset(episode)
        while not env.step(episode % 2).ended:
            pass
    assert time.perf_counter() - start < 1
