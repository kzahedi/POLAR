"""The tabs Policy, Episodes and Live with invented runs: a walking robot with a network, and a pole with a table."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from polar import fake
from polar.policy import Policy
from polar.rundata import RunData

O, A = len(fake.OBSERVATIONS), len(fake.ACTIONS)


def network(g: np.random.Generator, version: int = 120, sizes=(64, 64), names=(fake.OBSERVATIONS, fake.ACTIONS), kind: str = "gaussian") -> Policy:
    """Weights as after some learning: a few strong ones, many weak ones."""
    def layers(*n):
        return [(g.standard_t(3, (a, b)) * 0.12 * (0.2 + g.random((a, 1))) * (0.3 + g.random((1, b))), g.normal(0, 0.05, b)) for a, b in zip(n, n[1:])]

    o, a = len(names[0]), len(names[1])
    return Policy(kind, names[0], names[1], version=version, layers=layers(o, *sizes, a), critic=layers(o, *sizes, 1), spread=np.full(a, 0.18), mean_seen=g.normal(0, 0.1, o), spread_seen=0.4 + 0.3 * g.random(o), value_mean=30, value_spread=18)


def changed(p: Policy, g: np.random.Generator, version: int, size: float = 0.03) -> Policy:
    move = lambda layers: [(w + g.normal(0, size, w.shape) * (g.random(w.shape) < 0.3), b) for w, b in layers]
    return Policy(p.kind, p.observation_names, p.action_names, version=version, layers=move(p.layers()), critic=move(p.critic_layers()), spread=p.spread, mean_seen=p.mean_seen, spread_seen=p.spread_seen, value_mean=30, value_spread=18)


def walk(p: Policy, g: np.random.Generator, steps: int = 1000, ended: str = "") -> dict:
    """An invented tripod gait of 1.1 s with noise."""
    t = np.arange(steps) / 50
    phase = np.array([0, 0.5, 0.5, 0, 0, 0.5])
    leg = (t[:, None] / 1.1 + phase + g.normal(0, 0.02, 6)) % 1
    down = leg < 0.62
    down[g.random(down.shape) < 0.01] ^= True
    joints = np.repeat(leg, 4, 1) * 2 * np.pi + np.tile([0, 1.2, 2.4, 0.7], 6)
    clock = t * 2 * np.pi / 5.5
    seen = np.hstack([0.5 * np.sin(joints) + g.normal(0, 0.04, joints.shape), down * 1.0, np.sin(clock)[:, None], np.cos(clock)[:, None]]).astype(np.float32)
    look = [p.look(x) for x in seen]
    means = np.array([l["mean"] for l in look])
    slip = np.clip(g.normal(0.12, 0.05, steps) + 0.3 * (g.random(steps) < 0.02), 0, None)
    rewards = np.stack([0.35 + 0.08 * np.sin(t * 11) + g.normal(0, 0.02, steps), slip, 0.1 + 0.05 * np.sin(t * 6) ** 2, np.abs(np.diff(means, axis=0, prepend=means[:1])).mean(1)], 1)
    total, came, back = rewards @ [w for _, w in fake.REWARDS], np.empty(steps), 22.0 if not ended else 0.0
    for k in range(steps - 1, -1, -1):
        came[k] = back = total[k] + 0.99 * back
    values = 0.85 * came + 3 + np.convolve(g.normal(0, 1.2, steps), np.ones(12) / 12, "same")
    signals = np.hstack([seen[:, :24] * 40, down * 1.0, np.cumsum(0.4 / 50 + g.normal(0, 0.001, (steps, 1)), 0), 0.8 + 0.03 * np.sin(t * 11)[:, None]])
    names = fake.OBSERVATIONS[:24] + [f"contact binary {l}" for l in fake.LEGS] + ["body x", "body height"]
    return dict(observations=seen, actions=(means + g.normal(0, 0.18, means.shape)).astype(np.float32), means=means, spreads=np.full(means.shape, 0.18, np.float32), rewards=rewards.astype(np.float32), values=values.astype(np.float32),
                states=np.full(steps, -1), signals=signals.astype(np.float32), signal_names=np.array(names), ended=np.array(ended), version=np.array(p.version))


def walking_run(folder: Path, recordings: int = 5) -> Path:
    g = np.random.default_rng(3)
    fake.make(folder)
    for u in range(1, 121):
        fake.update(folder, u, g)
    p = network(g)
    for u in (100, 60, 20):
        changed(p, g, u, 0.2 / u ** 0.5).save(folder / "policies" / f"{u:08}.npz")
    for n in ("00000120", "last", "best"):
        p.save(folder / "policies" / f"{n}.npz")
    lines = [json.loads(l) for l in (folder / "episodes.jsonl").read_text().splitlines()]
    for k in range(recordings):
        e, ended = lines[-2 - 9 * k], "fell" if k == 1 else ""
        n = 1000 if k != 1 else 430
        file = f"{e['episode']:08}.npz"
        np.savez_compressed(folder / "recordings" / file, **walk(p, g, n, ended))
        e.update(recording=file, ended=ended, length=n)
    (folder / "episodes.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    return folder


STATES = [f"{a}, {b}, cart {c}, {d}" for a in ("far left", "left", "a bit left", "a bit right", "right", "far right") for b in ("falls left", "nearly still", "falls right") for c in ("left", "in the middle", "right") for d in ("moves left", "stands", "moves right")]
PUSHES = ["push left", "push right"]


def table_policy(g: np.random.Generator, version: int = 80) -> Policy:
    n = len(STATES)
    lean = np.repeat(np.linspace(-1, 1, 6), 27)
    visits = (g.pareto(1.1, n) * 40).astype(int) * (g.random(n) > 0.2)
    q = 12 + np.stack([-lean, lean], 1) * 3 + g.normal(0, 1, (n, 2))
    q[visits == 0] = 0
    return Policy("table", ["pole angle", "pole speed", "cart position", "cart speed"], PUSHES, STATES, version=version, q_values=q, seen=np.stack([visits // 2, visits - visits // 2], 1), temperature=1.0)


def pole_run(folder: Path, table: bool = True) -> Path:
    g = np.random.default_rng(4)
    fake.make(folder)
    task = json.loads((folder / "task.json").read_text())
    names = ["pole angle", "pole speed", "cart position", "cart speed"]
    units = [(-12, 12, "°"), (-180, 180, "°/s"), (-2.4, 2.4, "m"), (-3, 3, "m/s")]
    task.update(name="Pole", observations=[{"name": n, "low": a, "high": b, "unit": u} for n, (a, b, u) in zip(names, units)], actions=[{"name": n, "low": -1, "high": 1, "unit": ""} for n in PUSHES], discrete=True,
                states=STATES if table else [], rewards=[{"name": "upright", "weight": 1.0, "text": "", "on": True}], measures=[], ends=["fell over"], uses_yars=False, has_teacher=False, max_steps=500)
    (folder / "task.json").write_text(json.dumps(task))
    config = json.loads((folder / "config.json").read_text())
    config["rewards"] = {"upright": 1.0}
    (folder / "config.json").write_text(json.dumps(config))
    p = table_policy(g) if table else network(g, 80, (32, 32), (names, PUSHES), "categorical")
    for n in ("00000080", "last"):
        p.save(folder / "policies" / f"{n}.npz")
    (folder / "status.json").write_text(json.dumps({"state": "stopped", "update": 80, "steps": 1000, "episodes": 9, "simulators": 1, "working": 0, "lent": 0, "steps_per_second": 0, "pid": 0, "socket": "", "message": "", "time": time.time()}))
    return folder


@pytest.fixture(scope="session")
def app():
    from PySide6.QtWidgets import QApplication

    from polar.window import theme

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture(scope="session")
def walking(tmp_path_factory) -> RunData:
    return RunData(walking_run(tmp_path_factory.mktemp("runs") / "walk"))


@pytest.fixture(scope="session")
def pole(tmp_path_factory) -> RunData:
    return RunData(pole_run(tmp_path_factory.mktemp("runs") / "pole"))


def test_groups():
    from polar.window.view_parts import groups

    parts, short = groups(fake.OBSERVATIONS)
    assert [g.name for g in parts] == [*fake.LEGS, "contacts", "clock"]
    assert short[0] == "Fe-Ma 1" and short[24] == "front left" and short[-1] == "cosine"
    assert sorted(i for g in parts for i in g.members) == list(range(O))


def test_what_really_came(walking):
    from polar.window.view_model import recording

    files = walking.recordings()
    for file in files:
        r = recording(file, walking)
        total = r.weighted.sum(1)
        t = len(r) - 1
        end = 0.0 if r.failed[-1] else r.values[-1]
        assert r.came[t] == pytest.approx(total[t] + r.discount * end)
        assert r.came[10] == pytest.approx(total[10] + r.discount * r.came[11])
        assert r.advantage[10] == pytest.approx(r.surprise[10] + r.discount * 0.95 * r.advantage[11])
        jumps = r.surprises()
        assert len(jumps) == 8 and min(np.diff(jumps)) > 20 and int(np.abs(r.surprise).argmax()) in jumps


def test_weights_of_that_time(walking):
    from polar.window.view_model import weights

    k = [r["name"] for r in walking.task["rewards"]].index("sliding feet")
    assert weights(walking)[k] == -0.5 and weights(walking, 20)[k] == -0.3 and weights(walking, 60)[k] == -0.5


def test_many_at_once_as_one_by_one():
    from polar.window.view_model import look_at_all

    for kind in ("gaussian", "squashed", "categorical"):
        p = network(np.random.default_rng(1), kind=kind)
        x = np.random.default_rng(2).normal(0, 0.5, (7, O)).astype(np.float32)
        out, value = look_at_all(p, x)
        for i in range(7):
            one = p.look(x[i])
            assert np.allclose(out[i], one["mean"], atol=1e-5) and value[i] == pytest.approx(one["value"], rel=1e-4)


def test_policy_panel_network(app, walking):
    from polar.window.policy_panel import PolicyPanel

    p = PolicyPanel()
    p.resize(1200, 760)
    p.show()
    p.show_run(walking)
    assert p.pages.currentIndex() == 1 and "7,680 weights" in p.about.text()
    w = p.policy.layers()[0][0]
    p.network.select(1, 5)
    title, rows = p.details.bars.sections[0]
    assert title == "Listens to" and rows[0][1] == pytest.approx(w[np.abs(w[:, 5]).argmax(), 5])
    p.share.setValue(100)
    p._share()
    assert p.network.shown() == np.count_nonzero(w) + sum(np.count_nonzero(x) for x, _ in p.policy.layers()[1:])
    p.share.setValue(43)
    p.net.group.buttons()[1].setChecked(True)  # all neurons that the critic listens to are seen, not only the two strongest
    p._share()
    last = p.policy.critic_layers()[-1][0]
    assert p.network.weights[-1].shape == last.shape and len(p.network._strongest(len(p.network.weights) - 1)) == np.count_nonzero(last) == 64
    assert len(p.network._strongest(0)) < 0.05 * p.network.weights[0].size
    p.net.group.buttons()[0].setChecked(True)
    p.against.setCurrentText("Update 60")
    assert "Shown is the change" in p.about.text()
    for k in (1, 2):
        p.kind.group.buttons()[k].setChecked(True)
        app.processEvents()
        assert not p.grab().isNull()
    p.kind.group.buttons()[0].setChecked(True)
    p.net.group.buttons()[1].setChecked(True)
    assert len(p.outputs) == 1


def test_policy_panel_follows_the_newest(app, tmp_path):
    from polar.window.policy_panel import PolicyPanel

    folder = walking_run(tmp_path / "walk", 1)
    run, p = RunData(folder), PolicyPanel()
    p.show_run(run)
    assert p.policy.version == 120
    new = changed(p.policy, np.random.default_rng(1), 121)
    new.save(folder / "policies" / "last.npz")
    os.utime(folder / "policies" / "last.npz", (time.time() + 5, time.time() + 5))
    p.refresh()
    assert p.policy.version == 121


def test_policy_panel_table(app, pole):
    from PySide6.QtCore import Qt

    from polar.window.policy_panel import PolicyPanel

    p = PolicyPanel()
    p.resize(900, 650)
    p.show()
    p.show_run(pole)
    assert p.pages.currentIndex() == 4
    t = p.table
    assert np.allclose(t.table.values.sum(1), 1) and t.rows.rowCount() == len(STATES)
    p.search.setText("falls left")
    assert t.rows.rowCount() == len(STATES) // 3
    t.sortByColumn(1, Qt.SortOrder.DescendingOrder)
    top = t.rows.mapToSource(t.rows.index(0, 0)).row()
    assert t.table.visits[top] == max(v for v, s in zip(t.table.visits, STATES) if "falls left" in s)
    p.numbers.group.buttons()[1].setChecked(True)
    assert np.allclose(t.table.values, p.policy.q())


def test_episodes_panel(app, walking, pole):
    from polar.window.episodes_panel import EpisodesPanel

    p = EpisodesPanel()
    p.resize(1200, 760)
    p.show()
    p.show_run(walking)
    assert p.recording is not None and [t.title for t in p.time.tracks][:4] == ["Reward", "Value", "Advantage", "On the ground"]
    p._jump(1)
    assert p.time.now == p.jumps[0] and "expected" in p.moment_2.text()
    p.joint.setCurrentIndex(7)
    assert p.influence.bars.sections[0][0].endswith(ACTIONS_SHORT)
    p.only.setChecked(False)
    assert p.model.rowCount() == 400
    p.list.selectRow(0)
    assert p.recording is None and p.empty.isVisible()
    p.show_run(pole)
    p.show_run(None)


ACTIONS_SHORT = fake.ACTIONS[7]


def test_drawing_is_fast_enough_for_live(app, walking):
    """Less than 15 ms for a frame, all three moving pictures together."""
    from polar.window.view_model import contacts, recording
    from polar.window.view_network import NetworkView
    from polar.window.view_timeline import Timeline
    from polar.window.view_tracks import tracks_of

    p, r = network(np.random.default_rng(1)), recording(walking.recordings()[0], walking)
    net, line = NetworkView(), Timeline()
    line.live = True
    net.resize(600, 760)
    line.resize(700, 760)
    net.show_network([w for w, _ in p.layers()], p.observation_names, p.action_names)
    took = []
    for t in range(12):
        began = time.perf_counter()
        net.set_activity([np.tanh(a) for a in p.look(r.observations[t])["layers"]])
        line.show_tracks(tracks_of(r, contacts(r.signal_names, r.signals, [], []), 0, 0), r.dt)
        net.grab()
        line.grab()
        took.append(time.perf_counter() - began)
    assert np.median(took) < 0.03  # twice the aim, since other programs may be busy
