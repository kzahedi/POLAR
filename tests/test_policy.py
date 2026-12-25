"""The policy in plain numpy says the same as PyTorch, comes back from its file unchanged, and can be changed for experiments."""

import math
import time

import numpy as np
import pytest
import torch

from polar.api import Channel, TaskInfo, Term
from polar.methods import method
from polar.policy import Policy

rng = np.random.default_rng(5)


def info(discrete: bool = False, observations: int = 32, actions: int = 24) -> TaskInfo:
    return TaskInfo("test", tuple(Channel(f"o{i}") for i in range(observations)), tuple(Channel(f"a{i}") for i in range(actions)), discrete, (), (Term("r", 1.0),), (), (), 0.99, 50, 1000)


def made(name: str, **more):
    """A method with random weights that are not small, and statistics that are not 0 and 1."""
    m = method(name)(info(**more), {"activation": "relu" if name == "SAC" else "tanh"}, seed=2)
    nets = [m.actor, m.critic] if name == "PPO" else m.nets.values()
    with torch.no_grad():
        for net in nets:
            for p in net.parameters():
                p += 0.1 * torch.randn(p.shape, generator=m.random)
    m.seen.add(torch.randn(500, len(m.info.observations), generator=m.random) * 0.4 + 0.1)
    m.value_mean, m.value_spread, m.learning = 7.0, 3.0, True
    return m


KINDS = [("PPO", {}), ("PPO", {"discrete": True, "actions": 5}), ("SAC", {}), ("TD3", {})]


@pytest.fixture(params=KINDS, ids=["gaussian", "categorical", "squashed with spread", "squashed"])
def both(request):
    m = made(request.param[0], **request.param[1])
    return m, m.policy()


def outputs(m, x: torch.Tensor):
    """Mean commands (or probabilities) and value from PyTorch."""
    mean = m._means(x)
    value = m.critic(m._see(x))[:, 0] if m.name == "PPO" else m._q(m._see(x), mean)[0]
    return mean, value * m.value_spread + m.value_mean


def test_same_as_torch(both):
    m, p = both
    for _ in range(20):
        o = rng.uniform(-1, 1, 32).astype(np.float32)
        x = torch.from_numpy(o)[None].requires_grad_()
        mean, value = outputs(m, x)
        seen = p.look(o)
        assert seen["mean"] == pytest.approx(mean[0].detach().numpy(), abs=1e-5)
        assert seen["value"] == pytest.approx(float(value.detach()), rel=1e-5)
        slopes = np.stack([torch.autograd.grad(mean[0, k], x, retain_graph=True)[0][0].numpy() for k in range(mean.shape[1])])
        assert p.influence(o) == pytest.approx(slopes, abs=1e-5)
        assert p.attention(o) == pytest.approx(torch.autograd.grad(value.sum(), x)[0][0].numpy(), abs=1e-4)
        if p.kind != "categorical":
            assert p.act(o, explore=False)[0] == pytest.approx(mean[0].detach().numpy(), abs=1e-5)


def test_probabilities_are_those_the_learner_calculates():
    for kind in KINDS[:2]:
        m = made(kind[0], **kind[1])
        p, r = m.policy(), np.random.default_rng(1)
        o = rng.uniform(-1, 1, (50, 32)).astype(np.float32)
        acted = [p.act(x, -1, r, True) for x in o]
        actions = torch.tensor(np.array([a for a, _ in acted]))
        logs = m._log_probs(m.actor(m._see(torch.from_numpy(o))), actions)
        assert np.array([l for _, l in acted]) == pytest.approx(logs.detach().numpy(), abs=2e-4)
    # SAC: density of tanh(normal), against the change of variables done by torch
    m = made("SAC")
    p, o = m.policy(), rng.uniform(-1, 1, 32).astype(np.float32)
    hidden = m.nets["actor"][:-1](m._see(torch.from_numpy(o)[None]))
    normal = torch.distributions.Normal(m.nets["actor"][-1](hidden), m.nets["head"](hidden).clamp(-5, 2).exp())
    squashed = torch.distributions.TransformedDistribution(normal, torch.distributions.TanhTransform())
    for _ in range(50):
        a, log = p.act(o, -1, np.random.default_rng(3), True)
        if np.abs(a).max() < 0.99:
            assert log == pytest.approx(float(squashed.log_prob(torch.from_numpy(a)[None]).sum()), abs=0.01)


def test_exploration_has_the_right_spread():
    p, r = made("PPO").policy(), np.random.default_rng(1)
    o = np.zeros(32, np.float32)
    drawn = np.array([p.act(o, -1, r, True)[0] for _ in range(5000)])
    assert drawn.mean(0) == pytest.approx(p.look(o)["mean"], abs=0.02)
    assert drawn.std(0) == pytest.approx(p.spread, rel=0.06)
    p.exploration = 2.0
    assert np.std([p.act(o, -1, r, True)[0] for _ in range(5000)], 0) == pytest.approx(2 * p.spread, rel=0.06)
    d, counts = made("PPO", discrete=True, actions=5).policy(), np.zeros(5)
    for _ in range(5000):
        counts[d.act(o, -1, r, True)[0]] += 1
    assert counts / 5000 == pytest.approx(d.look(o)["probabilities"], abs=0.03)


def test_file(both, tmp_path):
    p = both[1]
    p.save(tmp_path / "p.npz")
    q = Policy.load(tmp_path / "p.npz")
    assert [f.name for f in tmp_path.iterdir()] == ["p.npz"]
    assert (q.kind, q.version, q.observation_names, q.action_names) == (p.kind, p.version, p.observation_names, p.action_names)
    o = rng.uniform(-1, 1, 32).astype(np.float32)
    a, b = p.act(o, -1, np.random.default_rng(4), True), q.act(o, -1, np.random.default_rng(4), True)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1] and p.look(o)["value"] == q.look(o)["value"]


def test_layers_have_the_shape_that_is_shown(both):
    m, p = both
    n = len(p.action_names)
    assert [w.shape for w, _ in p.layers()] == [(32, 64), (64, 64), (64, n)]
    assert p.critic_layers()[0][0].shape[0] == len(p.critic_input_names()) == (32 if m.name == "PPO" else 32 + n)
    assert [len(a) for a in p.look(np.zeros(32, np.float32))["layers"]] == [32, 64, 64, n]


def test_without(both):
    p = both[1]
    o = rng.uniform(-1, 1, 32).astype(np.float32)
    usual = o.copy()
    usual[3] = p.mean_seen[3]
    held = o.copy()
    held[[4, 5]] = 0.7, -0.2
    assert p.without([3]).look(o)["mean"] == pytest.approx(p.look(usual)["mean"], abs=1e-5)
    assert p.without(["o3"]).look(o)["mean"] == pytest.approx(p.look(usual)["mean"], abs=1e-5)
    assert p.without(hold={4: 0.7, "o5": -0.2}).look(o)["mean"] == pytest.approx(p.look(held)["mean"], abs=1e-5)
    assert (p.without([3]).influence(o)[:, 3] == 0).all()
    before = [a.copy() for a in p.look(o)["layers"]]
    off = p.without(neurons=[(1, 7), (1, 8), (1, 9), (2, 9)])
    layers = off.look(o)["layers"]
    assert layers[1][7] == 0 and layers[2][9] == 0 and layers[1][10] == before[1][10]
    assert not np.allclose(off.look(o)["mean"], p.look(o)["mean"])
    assert all((a == b).all() for a, b in zip(before, p.look(o)["layers"]))  # the policy itself stays as it was


def test_table(tmp_path):
    q = np.array([[1.0, 2.0], [0.0, 0.0], [5.0, -5.0]])
    p = Policy("table", ["x"], ["left", "right"], ["s0", "s1", "s2"], 3, q_values=q, seen=np.array([[4, 5], [0, 0], [1, 2]]), temperature=0.5)
    p.save(tmp_path / "t.npz")
    p = Policy.load(tmp_path / "t.npz")
    assert p.table()[0, 1] == pytest.approx(1 / (1 + math.exp(-2))) and p.table()[1] == pytest.approx([0.5, 0.5]) and p.table().sum(1) == pytest.approx(1)
    assert (p.q() == q).all() and p.visits()[0].tolist() == [4, 5] and p.state_names == ["s0", "s1", "s2"]
    assert p.act(np.zeros(1), 2, None, False)[0] == 0
    assert p.look(np.zeros(1), 0)["probabilities"] == pytest.approx(p.table()[0])
    r = np.random.default_rng(1)
    assert np.mean([p.act(np.zeros(1), 0, r, True)[0] for _ in range(4000)]) == pytest.approx(p.table()[0, 1], abs=0.02)
    assert p.influence(np.zeros(1)).shape == (2, 1)
    with pytest.raises(ValueError, match="no observations"):
        p.without([0])


def test_fast():
    p, r, o = made("PPO").policy(), np.random.default_rng(1), np.zeros(32, np.float32)
    times = []
    for _ in range(2000):
        began = time.perf_counter()
        p.act(o, -1, r, True)
        times.append(time.perf_counter() - began)
    assert np.median(times) < 0.00005


def test_exploration_with_memory(tmp_path):
    """Each command is spread as before, but neighbouring steps are alike. Forgetting starts anew, and files keep it."""
    make = lambda memory: Policy("gaussian", ["a", "b"], ["x", "y"], layers=[(np.zeros((2, 2)), np.zeros(2))], spread=[0.1, 0.3], memory=memory)
    p, rng = make(0.8), np.random.default_rng(1)
    said = [p.act(np.zeros(2), -1, rng) for _ in range(40_000)]
    a = np.array([x[0] for x in said])
    assert a.std(0) == pytest.approx([0.1, 0.3], rel=0.05)
    assert np.corrcoef(a[1:, 0], a[:-1, 0])[0, 1] == pytest.approx(0.8, abs=0.02)
    assert abs(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) < 0.05
    z = a[7] / [0.1, 0.3]
    assert said[7][1] == pytest.approx(-0.5 * z @ z - np.log([0.1, 0.3]).sum() - np.log(2 * np.pi), abs=1e-4)
    p.save(tmp_path / "p.npz")
    assert Policy.load(tmp_path / "p.npz").memory == 0.8
    p.forget()
    first = [q.act(np.zeros(2), -1, np.random.default_rng(3))[0].tolist() for q in (p, make(0.0))]
    assert first[0] == first[1]
