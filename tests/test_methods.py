"""Learning is right in its parts (returns, saving, copying a teacher), and every method really learns to balance the pole."""

import io
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from polar.api import Channel, Fragment, TaskInfo, Term
from polar.methods import method, methods
from polar.methods.base import gae, joint_groups, layer_sizes
from polar.task import describe, load_task, make_env

ANY = {"control": "any force"}


class Walker:
    """An actor without processes: keeps its robot between pieces."""

    def __init__(self, env, number: int = 0):
        self.env, self.number, self.episode = env, number, 0
        self.random = np.random.default_rng(100 + number)
        self._begin()

    def _begin(self) -> None:
        self.episode += 1
        self.seen, self.total = self.env.reset(1000 * self.number + self.episode), 0

    def piece(self, policy, steps: int = 250) -> Fragment:
        rows, episodes = [], []
        for _ in range(steps):
            state = self.env.state()
            action, log_prob = policy.act(self.seen, state, self.random, True)
            s = self.env.step(action)
            rows.append((self.seen, action, log_prob, s.rewards, bool(s.ended), s.timeout, s.observation, state, self.env.state()))
            self.seen, self.total = s.observation, self.total + 1
            if s.ended or s.timeout:
                episodes.append({"length": self.total})
                self._begin()
        o, a, l, r, e, t, n, st, ns = (np.array(c) for c in zip(*rows))
        return Fragment(o, a, l, r, e, t, n, st, ns, None, policy.version, self.number, 0.0, episodes)


def learn(m, walkers: list[Walker], steps: int) -> None:
    """Until the method has made this many steps."""
    while m.steps < steps:
        policy, pieces = m.policy(), []
        while sum(map(len, pieces)) < m.wanted():
            pieces.append(walkers[len(pieces) % len(walkers)].piece(policy, min(250, m.wanted())))
        m.last = m.update(pieces)
        assert not m.problems and all(math.isfinite(v) for v in m.last.values())


def balance(policy, env, starts: int = 10) -> float:
    """Mean seconds that the pole stands, without exploration, from new starts."""
    total = 0
    for seed in range(starts):
        seen = env.reset(50_000 + seed)
        while True:
            s = env.step(policy.act(seen, env.state(), None, False)[0])
            seen, total = s.observation, total + 1
            if s.ended or s.timeout:
                break
    return total * 0.02 / starts


def robot(teacher: bool = True, observations: int = 32, joints: int = 24) -> TaskInfo:
    sides = [f"{pair} {side}" for pair in ("front", "centre", "rear") for side in ("left", "right")]
    names = [f"{leg} joint {j}" for leg in sides for j in "ABCD"][:joints]
    seen = [Channel(f"sensor {n}") for n in names] + [Channel(f"contact {leg}") for leg in sides]
    return TaskInfo("robot", tuple((seen + [Channel("clock sine"), Channel("clock cosine")])[-observations:]), tuple(Channel(n) for n in names), False, (),
                    (Term("forward", 1.0), Term("sliding", -0.5)), (), ("fell",), 0.99, 50, 1000, has_teacher=teacher)


def invented(m, pieces: int = 4, steps: int = 250, seed: int = 0, teacher: bool = True) -> list[Fragment]:
    """Experience of a robot that does not exist. The teacher is a tripod rhythm, right half a cycle after left, some joints mirrored."""
    g, info, policy, found = np.random.default_rng(seed), m.info, m.policy(), []
    n_o, n_a = len(info.observations), len(info.actions)
    for k in range(pieces):
        phase = np.arange(steps + 1) * 2 * np.pi / 60 + k
        both = np.stack([_tripod(p, n_a) for p in phase])
        o = np.concatenate([both + g.normal(0, 0.02, both.shape), g.normal(0, 0.3, (steps + 1, max(0, n_o - n_a - 2))), np.sin(phase)[:, None], np.cos(phase)[:, None]], 1)[:, -n_o:].astype(np.float32)
        acts = [policy.act(x, -1, g, True) for x in o[:-1]]
        a = np.stack([x[0] for x in acts])
        rewards = np.stack([-((a - both[:-1]) ** 2).mean(1), g.random(steps)], 1).astype(np.float32)
        ended, timeout = np.zeros(steps, bool), np.zeros(steps, bool)
        ended[60], timeout[170] = True, True
        found.append(Fragment(o[:-1], a, np.array([x[1] for x in acts]), rewards, ended, timeout, o[1:], np.full(steps, -1), np.full(steps, -1), both[:-1].astype(np.float32) if teacher else None, policy.version, k % 2, 0.1))
    return found


def _tripod(phase: float, joints: int) -> np.ndarray:
    out = np.zeros(joints)
    for i in range(joints):
        leg, joint = divmod(i, 4)
        right = leg % 2 == 1
        shift = np.pi * ((leg // 2 + right) % 2)
        out[i] = 0.5 * np.sin(phase + shift + joint) * (-1 if right and joint == 0 else 1)
    return out


# --- returns ---


def test_gae_by_hand():
    """Discount 0.5, lambda 0.5, so 0.25 of a surprise goes back by one step. End after step 1, timeout after step 3, cut after step 5."""
    rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    values = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    after = np.array([1.0, 9.0, 2.0, 4.0, 3.0, 8.0])
    ended = np.array([0, 1, 0, 0, 0, 0], bool)
    timeout = np.array([0, 0, 0, 1, 0, 0], bool)
    # surprises: 1+0.5-1=0.5; 2+0-1=1 (end: the 9 does not count); 3+1-2=2; 4+2-2=4 (timeout: the 4 counts); 5+1.5-3=3.5; 6+4-3=7 (cut)
    assert gae(rewards, values, after, ended, timeout, 0.5, 0.5) == pytest.approx([0.5 + 0.25, 1, 2 + 1, 4, 3.5 + 1.75, 7])


def test_pieces_of_several_actors_are_not_mixed_up():
    m = method("PPO")(robot(), seed=1)
    a, b = invented(m, 2)
    r = [np.asarray(f.rewards)[:, 0].astype(float) for f in (a, b)]
    v = [np.arange(250) / 100, np.ones(250)]
    together = m._advantages([a, b], np.concatenate(r), np.concatenate(v), np.concatenate(v), 0.9)
    for k, f in enumerate((a, b)):
        assert together[250 * k: 250 * (k + 1)] == pytest.approx(m._advantages([f], r[k], v[k], v[k], 0.9))


# --- describing and changing ---


@pytest.mark.parametrize("m", methods(), ids=lambda m: m.name)
def test_describes_itself(m):
    pole = load_task("pole")
    info = describe(pole) if m.name == "Q-table" else describe(pole, ANY)
    assert m.fits(info) == ""
    about = json.loads(json.dumps(m.describe(info)))
    for part in ("settings", "losses", "metrics"):
        names = [x["name"] for x in about[part]]
        assert len(set(names)) == len(names)
        assert all(x["text"] for x in about[part])
    made = m(info, {s["name"]: s["standard"] for s in about["settings"]}, {t["name"]: {"weight": t["weight"], "on": t["on"]} for t in about["losses"]}, {"balanced": 2.0})
    env = make_env(pole, {} if m.name == "Q-table" else ANY)
    learn(made, [Walker(env)], 2500)
    unknown = set(made.last) - {x["name"] for x in about["metrics"]}
    assert not unknown


def test_which_method_fits():
    pole = load_task("pole")
    assert "continuous" in method("SAC").fits(describe(pole))
    assert "continuous" in method("Q-table").fits(describe(pole, ANY))
    with pytest.raises(ValueError, match="continuous"):
        method("TD3")(describe(pole))


def test_wrong_changes_are_refused_and_nothing_is_changed():
    m = method("PPO")(robot())
    for wrong, text in (({"settings": {"clip": 7}}, "between"), ({"settings": {"policy_layers": "8"}}, "before a run"), ({"settings": {"nonsense": 1}}, "no setting"),
                        ({"settings": {"clip": 0.1}, "losses": {"nonsense": {}}}, "no part of the loss"), ({"losses": {"policy": {"weight": "x"}}}, "number"),
                        ({"settings": {"clip": 0.1}, "reward_weights": {"nonsense": 1}}, "no reward")):
        with pytest.raises(ValueError, match=text):
            m.change(**wrong)
    assert m.settings["clip"] == 0.2
    m.change({"clip": 0.1, "learning_rate": 1e-4}, {"jerky commands": {"on": True}}, {"sliding": -1.0})
    assert (m.settings["clip"], m.rate, m.losses["jerky commands"], m.reward_weights) == (0.1, 1e-4, {"weight": 0.5, "on": True}, {"forward": 1.0, "sliding": -1.0})
    assert "loss: jerky commands" in m.update(invented(m))
    assert layer_sizes("64+32, 8") == [64, 32, 8]


def test_joints_are_grouped_by_leg():
    groups = joint_groups([a.name for a in robot().actions])
    assert list(groups) == ["joint A", "joint B", "joint C", "joint D"] and groups["joint B"] == [1, 5, 9, 13, 17, 21]
    assert joint_groups(["force"]) == {}


# --- learning and saving ---


@pytest.mark.parametrize("name", ["PPO", "SAC", "TD3", "Q-table"])
def test_goes_on_exactly_after_loading(name):
    settings = {"PPO": {"epochs": 3, "learning_rate_by_kl": True}, "Q-table": {}}.get(name, {"random_steps": 500, "memory": 2000, "updates_per_step": 0.05})
    table = name == "Q-table"
    info = describe(load_task("pole")) if table else robot()
    make = lambda seed: method(name)(info, settings, None if table else {"jerky commands": {"on": True}, "left and right": {"on": True}}, seed=seed)
    walker = Walker(make_env(load_task("pole"))) if table else None
    pieces = lambda m, seed: [walker.piece(m.policy())] if table else invented(m, seed=seed)
    a = make(1)
    for k in range(3):
        a.update(pieces(a, k))
    file = io.BytesIO()
    torch.save(a.state(), file)
    file.seek(0)
    b = make(2)
    b.load(torch.load(file, weights_only=True))
    next_ones = [pieces(a, 10), pieces(a, 11)]
    for f in next_ones:
        x, y = a.update(f), b.update(f)
        x.pop("time to learn"), y.pop("time to learn")
        assert x == y
    p, q = a.policy(), b.policy()
    assert p.version == q.version == 5
    if table:
        assert (p.table() == q.table()).all() and (p.visits() == q.visits()).all()
    else:
        for (w1, b1), (w2, b2) in zip(p.layers() + p.critic_layers(), q.layers() + q.critic_layers()):
            assert (w1 == w2).all() and (b1 == b2).all()


def test_running_mean_does_not_change_the_policy():
    """New statistics change the network inside, but not what it answers; and what it learned to say about values is kept."""
    m = method("PPO")(robot(), seed=3)
    m.update(invented(m, seed=1))
    x = torch.randn(50, 32) * 0.4
    means, values = m._means(x), m._expect({"observations": x, "next_observations": x})[0]
    m.seen.add(torch.randn(3000, 32) * 0.5 + 0.2, m.actor[0], m.critic[0])
    assert torch.allclose(m._means(x), means, atol=1e-5)
    m._scale_values(np.random.default_rng(1).normal(50, 20, 1000))
    assert m._expect({"observations": x, "next_observations": x})[0] == pytest.approx(values, abs=1e-3)


@pytest.mark.parametrize("name", ["PPO", "SAC", "TD3"])
def test_copies_the_teacher(name):
    m = method(name)(robot(), seed=1)
    found = m.pretrain(invented(m, 40))
    assert found["distance to the teacher"] < 0.03 and found["largest distance to the teacher"] < 0.05
    assert found["loss: teacher"] < 0.01 * found["loss: teacher before"]
    p, g = m.policy(), np.random.default_rng(1)
    fresh = invented(m, 1, seed=99)[0]
    away = np.array([p.act(o, -1, g, True)[0] - t for o, t in zip(fresh.observations, fresh.teacher)])
    assert np.sqrt((away**2).mean()) < 0.14
    for k in range(4 if name == "PPO" else 8):  # learning from the reward does not destroy it
        after = m.update(invented(m, 32 if name == "PPO" else 4, seed=k))
        assert after["distance to the teacher"] < 0.06


def test_early_stop_and_borders():
    m = method("PPO")(robot(), {"learning_rate": 0.03, "kl_limit": 0.01, "spread_lowest": 0.19}, seed=1)
    pieces = invented(m, 32)
    found = m.update(pieces)
    assert found["epochs used"] < 2 and found["spread: smallest"] >= 0.19 - 1e-6


def test_more_exploration_does_not_slow_down_learning():
    """The jump of the spread once counted as a huge step of the policy, and the learning rate fell to its lowest value."""
    m = method("PPO")(robot(), {"learning_rate": 1e-4, "spread_start": 0.02, "spread_lowest": 0.015, "epochs": 2}, seed=1)
    m.update(invented(m, 8))
    before = m.rate
    m.change({"spread_lowest": 0.04})
    found = m.update(invented(m, 8, seed=1))
    assert found["KL"] < 0.1 and found["epochs used"] > 1 and m.rate >= before / 1.6
    assert m.policy().spread.min() >= 0.04 - 1e-6  # the next steps are collected with it


@pytest.mark.parametrize("kl, ends", [(0.008, 3e-5), (0.015, 1e-5), (0.03, 1e-5)])  # the limit is 0.02
def test_after_a_careful_start_the_learning_rate_comes_back(kl, ends):
    """A run that began with a learned policy once stayed at the lowest learning rate, because its policy moved a little too far to raise it."""
    settings = {"epochs": 2}
    old = method("PPO")(robot(), settings, seed=1)
    m = method("PPO")(robot(), settings, seed=2)
    m.start_from(old.policy(), 0.06, 3e-5, 1000)
    assert m.rate == pytest.approx(1e-5)
    m._kl = lambda *a: torch.tensor([kl])
    m.waits, rates = 0, []
    for k in range(5):
        m.update(invented(m, 2, seed=k))
        rates.append(m.rate)
        if k == 1:  # also after a stop in between
            saved, m = m.state(), method("PPO")(robot(), settings, seed=2)
            m.load(saved)
            m._kl = lambda *a: torch.tensor([kl])
    assert rates[-1] == pytest.approx(ends) and max(rates) <= 3e-5 + 1e-12


def learns(name: str, control: dict, simulators: int, steps: int) -> bool:
    """Whether the pole stands for 10 s from ten new starts, at two looks one after the other, before so many steps are used up."""
    pole = load_task("pole")
    env, m = make_env(pole, control), method(name)(describe(pole, control), seed=1)
    assert balance(m.policy(), env) < 4
    walkers, before = [Walker(make_env(pole, control), i) for i in range(simulators)], 0.0
    for k in range(1, 17):
        learn(m, walkers, steps * k // 16)
        now = balance(m.policy(), env)
        if min(before, now) > 9.5:
            return True
        before = now
    return False


@pytest.mark.parametrize("name, control, steps", [("PPO", {}, 60_000), ("PPO", ANY, 60_000), ("Q-table", {}, 200_000)], ids=["PPO left or right", "PPO any force", "Q-table"])
def test_balances_the_pole(name, control, steps):
    assert learns(name, control, 2, steps)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["SAC", "TD3"])
def test_balances_the_pole_from_memory(name):
    assert learns(name, ANY, 1, 40_000)


def test_left_and_right_share_their_weights():
    """The answer to a mirrored situation is the mirrored answer, always and exactly, also after learning, saving and loading."""
    info = replace(robot(), mirrored=())
    names = [c.name for c in info.actions]
    assert next(s for s in method("PPO").settings_for(info) if s.name == "symmetric").standard
    m = method("PPO")(info, {"epochs": 3}, seed=1)
    x = torch.randn(200, len(info.observations), generator=torch.Generator().manual_seed(2))

    def difference(m) -> float:
        with torch.no_grad():
            say = lambda x: (m._means(x), m.critic(m._see(x)))
            (a, v), (b, w) = say(x), say(m.mirror.observations(x))
            assert a.abs().max() > 0
            return float(max((m.mirror.actions(a) - b).abs().max(), (v - w).abs().max()))

    assert difference(m) < 1e-5
    weights = m.actor[2].weight.detach().clone()
    m.pretrain(invented(m, 2))
    for _ in range(3):
        m.update(invented(m, 2))
        assert difference(m) < 1e-5
    assert (m.actor[2].weight - weights).abs().max() > 0.01  # it did learn
    spread = m.log_spread.detach()
    assert torch.allclose(spread, spread[m.mirror.action_from])
    assert len(m.actor[2].weight.detach().unique()) == m.actor[2].weight.numel() // 2
    again = method("PPO")(info, {"epochs": 3}, seed=5)
    again.load(m.state())
    again.update(invented(again, 2))
    assert difference(again) < 1e-5
    p = m.policy()  # what drives the robot
    seen = x[0].numpy()
    assert p.act(m.mirror.observations(x[:1])[0].numpy(), explore=False)[0] == pytest.approx(m.mirror.actions(torch.tensor(p.act(seen, explore=False)[0])[None])[0].numpy(), abs=1e-5)
    free = method("PPO")(info, {"symmetric": False, "epochs": 3}, seed=1)
    assert difference(free) > 1e-3 and names
