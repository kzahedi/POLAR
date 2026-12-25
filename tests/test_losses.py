"""Gradients of every part of the loss against small differences, left and right, and people's own parts with all their mistakes."""

import math
import os

import numpy as np
import pytest
import torch
from test_methods import invented, robot

from polar.api import Channel, TaskInfo, Term
from polar.losses import COMMON, TEMPLATE, Mirror, OwnLoss, find_mirror
from polar.methods import method


def choice() -> TaskInfo:
    return TaskInfo("choice", tuple(Channel(f"{x} {s}") for x in ("touch", "contact") for s in ("left", "right")), (Channel("push left"), Channel("push right"), Channel("wait left"), Channel("wait right")), True, (), (Term("r", 1.0),), (), ("fell",), 0.99, 50, 1000, has_teacher=True)


def experience(info: TaskInfo, n: int = 40) -> dict[str, torch.Tensor]:
    g, o, a = torch.Generator().manual_seed(3), len(info.observations), len(info.actions)
    draw = lambda *shape: torch.randn(shape, generator=g, dtype=torch.float64)
    x = draw(n, o) * 0.5
    data = {"observations": x, "next_observations": x + 0.1 * draw(n, o), "rewards": draw(n, len(info.rewards)), "ended": draw(n) > 1.5, "log_probs": draw(n) * 0.1,
            "returns": draw(n), "advantages": draw(n)}
    if info.discrete:
        return data | {"actions": torch.randint(a, (n,), generator=g), "teacher": torch.softmax(5 * draw(n, a), -1)}
    return data | {"actions": draw(n, a) * 0.3, "teacher": draw(n, a) * 0.3}


def ppo(info: TaskInfo):
    m = method("PPO")(info, {"policy_layers": "8 8", "critic_layers": "8"}, seed=1)
    m.actor.double(), m.critic.double()
    with torch.no_grad():
        m.actor[-1].weight *= 300  # so that some commands are outside of the range
        if m.log_spread is not None:
            m.log_spread.data = m.log_spread.data.double() + 0.1 * torch.arange(len(m.log_spread))
    mirror(m, info)
    data = experience(info)
    data["seen"] = m._see(data["observations"])
    every = torch.arange(40)
    with torch.no_grad():  # the policy has moved a little since the steps were made
        data["log_probs"] = m._log_probs(m.actor(data["seen"]), data["actions"]) + data["log_probs"]
    weights = [*m.actor.parameters(), *m.critic.parameters()] + ([] if m.log_spread is None else [m.log_spread])
    return lambda: m._batch(data, every), m.PARTS, weights


def from_memory(name: str):
    def make(info: TaskInfo):
        m = method(name)(info, {"policy_layers": "8 8", "critic_layers": "8", "activation": "tanh"}, seed=1)
        m.nets.double()
        mirror(m, info)
        data = experience(info)

        def batch():
            m.random.manual_seed(5)
            return m._present(m._about(data, torch.arange(40)), m._see(data["observations"]))

        return batch, {"policy": m._policy_part}, m._policy_weights()

    return make


def mirror(m, info: TaskInfo) -> None:
    if not info.discrete:
        clock = invented(method("PPO")(info), 1)
        m.mirror = find_mirror(info, clock[0].observations, clock[0].teacher)
    assert isinstance(m.mirror, Mirror)


CASES = [(make, info, name) for make, info, names in (
    (ppo, robot(), ["policy", "value", "entropy", "beyond the range", *COMMON]), (ppo, choice(), ["policy", "value", "entropy", *COMMON]),
    (from_memory("SAC"), robot(), ["policy", *COMMON]), (from_memory("TD3"), robot(), ["policy", *COMMON])) for name in names]


@pytest.mark.parametrize("make, info, name", CASES, ids=[f"{k}-{n}" for k, ns in (("PPO", 8), ("PPO discrete", 7), ("SAC", 5), ("TD3", 5)) for n in range(ns)])
def test_gradient(make, info, name):
    batch, parts, weights = make(info)
    part = parts.get(name) or COMMON[name][1]
    value = part(batch())
    slopes = torch.autograd.grad(value, weights, allow_unused=True)
    assert value.dim() == 0 and sum(float(s.abs().sum()) for s in slopes if s is not None) > 1e-6
    g = np.random.default_rng(1)
    for w, s in zip(weights, slopes):
        for i in g.integers(w.numel(), size=3):
            old = float(w.data.view(-1)[i])
            two = []
            for step in (1e-6, -1e-6):
                w.data.view(-1)[i] = old + step
                two.append(float(part(batch()).detach()))
            w.data.view(-1)[i] = old
            assert (two[0] - two[1]) / 2e-6 == pytest.approx(0.0 if s is None else float(s.reshape(-1)[i]), abs=1e-6, rel=1e-4)


# --- left and right ---


def test_mirror_finds_the_signs_in_the_starting_gait():
    info = robot()
    assert "turn the same way" in find_mirror(info)
    f = invented(method("PPO")(info), 1)[0]
    m = find_mirror(info, f.observations, f.teacher)
    assert m.action_from[:8].tolist() == [4, 5, 6, 7, 0, 1, 2, 3] and m.action_sign[:8].tolist() == [-1, 1, 1, 1, -1, 1, 1, 1]
    assert m.observation_sign[-8:].tolist() == [1] * 6 + [-1, -1]
    x = torch.randn(3, 32)
    assert torch.equal(m.observations(m.observations(x)), x)


def test_mirror_from_ranges_and_reasons_why_not():
    def info(*observations, actions=(Channel("hip left", -20, 45), Channel("hip right", -45, 20), Channel("knee left", 0, 90), Channel("knee right", 0, 90))):
        return TaskInfo("x", observations, actions, False, (), (), (), (), 0.99, 50, 1000)

    m = find_mirror(info(Channel("contact left"), Channel("contact right"), Channel("roll"), Channel("height")))
    assert m.action_sign.tolist() == [-1, -1, 1, 1] and m.observation_sign.tolist() == [1, 1, -1, 1] and m.observation_from.tolist() == [1, 0, 2, 3]
    turned = (Channel("hip left", -45, 35), Channel("hip right", 45, -35), Channel("knee left", 5, -30), Channel("knee right", -30, 5))
    assert find_mirror(info(Channel("contact left"), Channel("contact right"), actions=turned)).action_sign.tolist() == [1, 1, -1, -1]
    assert "gyroscope" in find_mirror(info(Channel("contact left"), Channel("contact right"), Channel("gyroscope")))
    assert "counterpart" in find_mirror(info(Channel("contact left")))
    assert "left or right" in find_mirror(info(Channel("contact left"), actions=(Channel("force"),)))


def test_part_that_does_not_fit_is_left_out_with_a_reason():
    info = robot(teacher=False)
    about = {t["name"]: t["text"] for t in method("PPO").describe(info)["losses"]}
    assert "no teacher" in about["teacher"] and "turn the same way" in about["left and right"]
    m = method("PPO")(info, {"epochs": 1}, {"teacher": {"on": True}, "left and right": {"on": True}})
    found = m.update(invented(m, teacher=False))
    assert "no teacher" in m.problems["teacher"] and "turn the same way" in m.problems["left and right"]
    assert "loss: teacher" not in found and "loss: policy" in found


def test_symmetric_teacher_gives_a_symmetric_policy():
    m = method("PPO")(robot(), {"epochs": 1}, {"left and right": {"on": True}, "teacher": {"on": True}, "jerky commands": {"on": True}, "size of weights": {"on": True}})
    before = m.update(invented(m))["loss: left and right"]
    m.pretrain(invented(m, 30))
    found = m.update(invented(m, seed=9))
    assert found["loss: left and right"] < 0.005 and found["loss: left and right"] != before and not m.problems
    assert found["loss: jerky commands"] == pytest.approx(0.5 * 0.25 * (2 * np.pi / 60) ** 2, rel=0.5)  # half of amplitude² times (angle per step)²
    assert all(found[f"gradient: {n}"] > 0 for n in ("left and right", "teacher", "jerky commands", "size of weights", "policy", "value"))


# --- own parts ---


def write(file, text):
    old = file.stat().st_mtime_ns if file.exists() else 0
    file.write_text(text)
    os.utime(file, ns=(old + 10**9, old + 10**9))


def test_own_part(tmp_path):
    file = tmp_path / "quiet_knees.py"
    write(file, TEMPLATE.replace('"knee"', '"joint b"'))
    m = method("PPO")(robot(), {"epochs": 2})
    assert m.add_loss(file) == "quiet knees"
    assert m.losses["quiet knees"] == {"weight": 0.1, "on": True, "file": str(file)}
    found = m.update(invented(m))
    assert found["loss: quiet knees"] >= 0 and found["gradient: quiet knees"] > 0 and not m.problems
    assert {"loss: quiet knees", "gradient: quiet knees"} <= {x["name"] for x in m.description()["metrics"]}
    assert "knee" in [x["text"] for x in m.description()["losses"] if x["name"] == "quiet knees"][0]

    write(file, "def loss(batch):\n    return batch.means.mean() * 0 + 42\n")  # changed while the run goes on
    assert m.update(invented(m))["loss: quiet knees"] == 42
    again = method("PPO")(robot(), {"epochs": 2}, m.losses)  # as after a restart, from the configuration
    assert again.update(invented(again))["loss: quiet knees"] == 42


@pytest.mark.parametrize("text, said", [
    ("def loss(batch):\n    x = 1\n    return batch.nothing", "line 3"),
    ("def loss(batch):\n    return batch.means", "return one number"),
    ("def loss(batch):\n    return 'a'", "return one number"),
    ("def loss(batch):\n    return (batch.means * 0).sum() / 0", "nan"),
    ("import torch\ndef loss(batch):\n    return torch.sqrt((batch.means * 0).sum())", "gradient"),
    ("def loss(batch)\n    return 1", "line 1"),
    ("def lose(batch):\n    return 1", "no function"),
    ("import nothing_like_this", "line 1"),
], ids=["error", "no mean", "a text", "not a number", "gradient not a number", "not Python", "no function", "import"])
@pytest.mark.parametrize("name", ["PPO", "TD3"])
def test_mistakes_never_stop_the_run(name, text, said, tmp_path):
    file = tmp_path / "mine.py"
    write(file, "def loss(batch):\n    return batch.means.pow(2).mean()\n")
    m = method(name)(robot(), {"epochs": 1} if name == "PPO" else {"random_steps": 0, "updates_per_step": 0.01})
    m.add_loss(file)
    assert "loss: mine" in m.update(invented(m))
    write(file, text)
    found = m.update(invented(m, seed=1))
    assert said in m.problems["mine"] and "mine.py" in m.problems["mine"] and "loss: policy" in found
    assert all(np.isfinite(w).all() for w, _ in m.policy().layers())
    write(file, "def loss(batch):\n    return batch.means.pow(2).mean()\n")
    assert "loss: mine" in m.update(invented(m, seed=2)) and not m.problems


def test_broken_file_is_refused_when_it_is_added(tmp_path):
    file = tmp_path / "mine.py"
    write(file, "def loss(batch):\n  return (")
    m = method("PPO")(robot())
    with pytest.raises(ValueError, match="mine.py, line 2"):
        m.add_loss(file)
    with pytest.raises(ValueError, match="cannot be read"):
        m.add_loss(tmp_path / "missing.py")
    assert "mine" not in m.losses
    assert OwnLoss(tmp_path / "missing.py").problem
    write(tmp_path / "policy.py", "def loss(batch):\n  return 1")
    with pytest.raises(ValueError, match="already"):
        m.add_loss(tmp_path / "policy.py")


def test_all_metrics_are_numbers():
    m = method("PPO")(robot(), {"epochs": 1})
    assert all(isinstance(v, float) and math.isfinite(v) for v in m.update(invented(m)).values())
