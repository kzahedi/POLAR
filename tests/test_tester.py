"""Tests that a person asks for: conditions, series, cancelling, what is kept. With a small stand-in for YARS that reports the friction and the gravity it was started with."""

import json
import os
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

from polar import conditions, tester
from polar.commands import Commands
from polar.policy import Policy
from polar.run.folder import Problem, read_json
from polar.task import describe, load_task
from stubs import TASK, kill_all, status, wait_for

ROBOT = {"yars": {"simulator": {"frequency": 200}, "environment": {"name": "env", "ground": {}}, "robots": [{
    "name": "toy", "body": {"ply": [{"name": "leg", "filename": "leg.ply", "physics": {"mass_kg": 1.0, "friction_value": 0.8}}, {"name": "hip", "filename": "hip.ply", "physics": {"mass_kg": 1.0}}, {"name": "belly", "filename": "b.ply", "physics": {"friction": {"value": 0}}}]},
    "sensors": [{"#tag": "position", "name": "ground", "coordinates": {"x": True, "y": True, "z": True}}],
    "actuators": [{"#tag": "hinge", "name": "knee", "mode": "active", "deflection": {"min": -30, "max": 60}, "mapping": {"min": -1, "max": 1}, "friction": 1.0}],
    "controller": {"frequency": 50, "module": "TCPIP"},
}]}}

STAND_IN = '''#!{python}
import json, os, socket, struct, sys, time
yars = json.load(open(sys.argv[sys.argv.index("--xml") + 1]))["yars"]
friction = yars["robots"][0]["body"]["ply"][0]["physics"]["friction_value"]
g = yars["environment"].get("gravitation", {{"x": 0, "y": 0, "z": -9.81}})
text = lambda s: b"s" + struct.pack("<i", len(s)) + s.encode()
while True:
    door = socket.create_server(("127.0.0.1", 0))
    print(f"  --> port {{door.getsockname()[1]}} opened", flush=True)
    s, _ = door.accept()
    f, again = s.makefile("rb"), False
    while not again:
        while True:
            head = f.read(5)
            if len(head) < 5: time.sleep(0.01); continue
            word = f.read(struct.unpack("<i", head[1:])[0]).decode()
            if word == "RESET": again = True
            elif word == "SENSORS": s.sendall(b"D" + struct.pack("<i3d", 3, friction, g["y"], g["z"]))
            elif word == "CONFIGURATION":
                for line in ["BEGIN SENSOR", "NAME ground"] + ["EXTERNAL DOMAIN -9 9"] * 3 + ["END SENSOR", "BEGIN ACTUATOR", "NAME knee", "EXTERNAL DOMAIN -1 1", "END ACTUATOR", "END CONFIGURATION"]:
                    s.sendall(text(line))
            elif word == "ACTUATORS":
                f.read(8 * struct.unpack("<i", f.read(5)[1:])[0])
                break
    s.close(); door.close()
'''

TOY = '''
from polar.task import Task, measure, observation, reward

class Toy(Task):
    name = "Toy"
    robot = "robot.json"
    seconds = 0.4

    @observation(-1, 1)
    def one(self):
        return 1.0

    @reward(1.0)
    def alive(self):
        return 1.0

    @measure(0, 2)
    def grip(self):
        return float(self.sensors[0])

    @measure(-10, 10)
    def gravity_ahead(self):
        return float(self.sensors[1])

    @measure(-10, 10)
    def gravity_down(self):
        return float(self.sensors[2])
'''


@pytest.fixture
def c(tmp_path, monkeypatch):
    """Commands with a run "toy" that has a policy but never learned."""
    program = tmp_path / "bin" / "yars"
    program.parent.mkdir()
    program.write_text(textwrap.dedent(STAND_IN).format(python=sys.executable))
    program.chmod(0o755)
    monkeypatch.setenv("POLAR_YARS", str(program))
    (tmp_path / "robot.json").write_text(json.dumps(ROBOT))
    (tmp_path / "toy.py").write_text(TOY)
    (tmp_path / "follow.py").write_text(TASK)
    commands = Commands(tmp_path / "runs")
    commands.new_run(str(tmp_path / "toy.py"), name="toy")
    save(commands, "toy", 7)
    yield commands
    kill_all(commands)


def save(c, run, version, names=("last", "best")):
    info = read_json(c.folder / run / "task.json")
    o, a = ([x["name"] for x in info[k]] for k in ("observations", "actions"))
    p = Policy("gaussian", o, a, version=version, layers=[(np.full((len(o), len(a)), 0.1), np.zeros(len(a)))])
    for n in names:
        p.save(c.folder / run / "policies" / f"{n}.npz")


def lines(c, run="toy"):
    file = c.folder / run / tester.FILE
    return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []


def test_conditions_change_only_what_they_say():
    whole = json.loads(json.dumps(ROBOT))
    conditions.apply(whole, {"friction": 0.5}, (0, 1))
    parts = whole["yars"]["robots"][0]["body"]["ply"]
    assert parts[0]["physics"]["friction_value"] == 0.4 and parts[1]["physics"]["friction_value"] == 0.25, "Bullet takes 0.5 if nothing is said"
    assert parts[2]["physics"]["friction"]["value"] == 0
    assert whole["yars"]["robots"][0]["actuators"][0]["friction"] == 1.0, "in a motor the word means its damping"
    assert "gravitation" not in whole["yars"]["environment"]
    conditions.apply(whole, {"slope": 30.0}, (0, 2))
    g = whole["yars"]["environment"]["gravitation"]
    assert g["x"] == 0 and g["y"] == pytest.approx(-9.81 / 2) and g["z"] == pytest.approx(-9.81 * 3**0.5 / 2), "uphill it pulls back"


@pytest.mark.parametrize("given, says", [({"friction": 0}, "from 0.05 to 10"), ({"slope": "steep"}, "slope"), ({"slope": True}, "slope"), ({"friction": float("nan")}, "friction"), ({"wind": 1}, "friction, slope"), ({"push": 100}, "cannot push")])
def test_wrong_conditions_are_explained(c, given, says):
    with pytest.raises(Problem, match=says):
        c.test_policy("toy", conditions=given)
    assert not lines(c)


def test_only_robots_in_yars_have_conditions(c, tmp_path):
    c.new_run(str(tmp_path / "follow.py"), name="f")
    save(c, "f", 1)
    assert c.test_policy("f", episodes=1, conditions={})["conditions"] == {}
    with pytest.raises(Problem, match="only robots in YARS"):
        c.test_policy("f", conditions={"friction": 0.5})
    with pytest.raises(Problem, match="only robots in YARS"):
        c.test_series("friction", run="f")


def test_conditions_reach_the_simulator_and_results_are_kept(c):
    usual = c.test_policy("toy", "last", episodes=2)["mean"]
    assert usual["measures"] == {"grip": 0.8, "gravity ahead": 0, "gravity down": -9.81} and usual["ends"] == {"time is up": 2} and usual["return"] == 20
    found = c.test_policy("toy", "last", episodes=1, conditions={"friction": 0.5, "slope": 0}, by="claude")
    assert found["conditions"] == {"friction": 0.5} and found["update"] == 7
    assert found["mean"]["measures"] == {"grip": 0.4, "gravity ahead": 0, "gravity down": -9.81}
    a, b = lines(c)
    assert (a["conditions"], a["by"], a["policy"], b["by"], b["update"]) == ({}, "person", "last", "claude", 7)
    assert not (c.folder / "toy" / "tests.jsonl").exists(), "that is the curve of the automatic tests"
    said = c.policy_tests("toy")
    assert said["going_on"] is None and [t["rows"][0]["measures"]["grip"] for t in said["tests"]] == [0.8, 0.4] and "episodes" not in said["tests"][0]["rows"][0]


def test_a_series(c):
    found = c.test_series("slope", [5, -5, 0, 5], "toy", "last", episodes=1, conditions={"friction": 2, "slope": 9})
    assert [r["value"] for r in found["table"]] == [-5, 0, 5] and found["conditions"] == {"friction": 2}
    ahead = [r["measures"]["gravity ahead"] for r in found["table"]]
    assert ahead == pytest.approx([0.855, 0, -0.855], abs=1e-3) and all(r["measures"]["grip"] == 1.6 for r in found["table"])
    assert len(lines(c)) == 1 and len(lines(c)[0]["rows"]) == 3
    assert len(c.test_series("friction", run="toy", episodes=1)["table"]) == 5
    with pytest.raises(Problem, match="2 to 12"):
        c.test_series("friction", [1], "toy")
    with pytest.raises(Problem, match="no condition"):
        c.test_series("wind", [1, 2], "toy")


def begin(c, do, **given):
    """A slow test in a thread of its own."""
    results = []

    def work():
        try:
            results.append(getattr(c, do)(**given))
        except Problem as e:
            results.append(str(e))

    t = threading.Thread(target=work)
    t.start()
    return t, results


def test_cancelling(c, tmp_path):
    c.new_run(str(tmp_path / "follow.py"), name="f")
    save(c, "f", 1)
    (tmp_path / "slow").touch()  # about half a second for a walk
    assert c.cancel_test("f") == {"run": "f", "cancelled": False}
    t, results = begin(c, "test_policy", run="f", episodes=100)
    wait_for(lambda: (g := tester.going(c.folder / "f")) and g["done"] >= 1)
    assert tester.going(c.folder / "f")["walks"] == 100
    with pytest.raises(Problem, match="Another test"):
        c.test_policy("f")
    began = time.monotonic()
    assert c.cancel_test("f")["cancelled"]
    t.join(20)
    assert results == ["The test was cancelled"] and time.monotonic() - began < 15
    assert not lines(c, "f") and tester.going(c.folder / "f") is None
    (tmp_path / "slow").unlink()
    assert c.test_policy("f", episodes=1)["episodes"], "the next one is possible at once"


def test_a_cancelled_series_keeps_what_is_done(c):
    real, calls = tester._trial, []

    def trial(given, g, before):
        calls.append(given["conditions"])
        if len(calls) == 3:
            c.cancel_test("toy")
        return real(given, g, before)

    tester._trial = trial
    try:
        found = c.test_series("friction", [0.5, 1, 2], "toy", episodes=1)
    finally:
        tester._trial = real
    assert calls == [{"friction": 0.5}, {}, {"friction": 2.0}]
    assert found["cancelled"] and [r["value"] for r in found["table"]] == [0.5, 1] and lines(c)[0]["cancelled"]


def test_a_test_that_breaks_is_explained_and_ends_clean(c, tmp_path):
    c.new_run(str(tmp_path / "follow.py"), name="f")
    save(c, "f", 1)
    (tmp_path / "crash").touch()
    with pytest.raises(Problem, match="the leg fell off"):
        c.test_policy("f")
    (tmp_path / "crash").unlink()
    (tmp_path / "crash once").touch()
    with pytest.raises(Problem, match="without a result"):
        c.test_policy("f")
    assert c.test_policy("f", episodes=1)["episodes"] and len(lines(c, "f")) == 1


def test_a_series_borrows_once_and_stays_with_one_policy(c, tmp_path):
    """While the run learns, "last" is written anew all the time."""
    c.new_run(str(tmp_path / "follow.py"), name="f", simulators=1, settings={"steps_per_update": 500, "pretrain_steps": 0}, start=True)
    wait_for(lambda: status(c, "f").get("update", 0) >= 1)
    before = (c.folder / "f" / "config.json").read_bytes()
    found = tester.test(c.folder / "f", "last", c.folder / "f" / "policies" / "last.npz", 1, 1, {}, "seed", [None, None, None])
    assert len({e["return"] for r in found["rows"] for e in r["episodes"]}) == 1, "the same policy from the same start"
    wait_for(lambda: status(c, "f")["lent"] == 0 and status(c, "f")["working"] == 1)
    assert (c.folder / "f" / "config.json").read_bytes() == before
    c.stop("f")
    c.start("f")
    assert len(lines(c, "f")) == 1, "a run that goes on leaves them alone"


# ---- Use outside of POLAR


def policies():
    g = np.random.default_rng(1)
    net = lambda *n: [(g.normal(size=(a, b)), g.normal(size=b)) for a, b in zip(n, n[1:])]
    seen = {"mean_seen": g.normal(size=3), "spread_seen": 0.1 + g.random(3)}
    o, a = ["angle", "speed", "x"], ["left", "right"]
    yield "gaussian", Policy("gaussian", o, a, version=3, layers=net(3, 8, 8, 2), **seen)
    yield "relu", Policy("squashed", o, a, version=3, layers=net(3, 8, 2), activation="relu", **seen)
    yield "with its own spread", Policy("squashed", o, a, version=3, layers=net(3, 8, 2), spread_head=net(8, 2)[0], **seen)
    yield "choices", Policy("categorical", o, a, version=3, layers=net(3, 8, 2), **seen)
    yield "table", Policy("table", o, a, ["s1", "s2", "s3"], version=3, q_values=g.normal(size=(3, 2)))


@pytest.mark.parametrize("which", ["gaussian", "relu", "with its own spread", "choices", "table"])
def test_an_exported_policy_gives_the_same_answers(c, tmp_path, which):
    p = dict(policies())[which]
    folder = c.folder / "toy"
    task = read_json(folder / "task.json") | {"observations": [{"name": n, "low": lo, "high": hi, "unit": "m"} for n, lo, hi in (("angle", -10, 30), ("speed", 5, -5), ("x", 0, 1))], "actions": [{"name": "left", "low": -100, "high": 100, "unit": "percent"}, {"name": "right", "low": 0, "high": 50, "unit": "degrees"}]}
    (folder / "task.json").write_text(json.dumps(task))
    p.save(folder / "policies" / "00000003.npz")
    found = c.export_policy("toy", "3", str(tmp_path / "out"))
    assert found["files"] == ["README.md", "examples.json", "policy.json", "policy.py", "task.py", "weights.npz"]
    inputs = (np.random.default_rng(2).normal(size=(50, 3)) * 5).astype(np.float32)
    code = f"""
import json, sys
sys.path.insert(0, sys.argv[1])
from policy import Policy
import numpy as np
p, inputs = Policy(), np.array(json.loads(sys.argv[2]), np.float32)
answers = [np.asarray(p.act(x, k % 3)).tolist() for k, x in enumerate(inputs)]
units = p.in_units([-1, 2]).tolist(), p.scale([10, 5, 9]).tolist()
print(json.dumps([answers, units, [m for m in ("polar", "torch") if m in sys.modules]]))
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "out"), json.dumps(inputs.tolist())], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    answers, units, loaded = json.loads(out.stdout)
    assert answers == [np.asarray(p.act(x, k % 3, explore=False)[0]).tolist() for k, x in enumerate(inputs)], "the same to the last digit"
    assert units == [[-100, 50], [0, -1, 5]] and loaded == []
    check = subprocess.run([sys.executable, str(tmp_path / "out" / "policy.py")], capture_output=True, text=True, env=env)
    assert check.returncode == 0 and "Largest difference from POLAR: 0" in check.stdout, check.stdout + check.stderr


def test_an_export_never_overwrites(c, tmp_path):
    a, b = (c.export_policy("toy", "last")["folder"] for _ in range(2))
    assert a != b and a.startswith(str((tmp_path / "exports").resolve()))
    with pytest.raises(Problem, match="not empty"):
        c.export_policy("toy", "last", a)


def test_the_words_for_svenja_say_how_commands_are_smoothed():
    task = load_task("svenja")({"control": "torque", "damping": 1.0, "smoothing": 0.04, "joint_speed": 2.0})
    smooth, torque, damping = task.explain_commands()
    assert f"{1 - np.exp(-2 / (task.steps_per_second * 0.04)):.6g}" in smooth and "torque" in torque and "2 rad/s" in damping
    assert load_task("pole")().explain_commands() == [] and describe(load_task("svenja")).uses_yars


def test_in_the_terminal(c, monkeypatch, capsys):
    from polar import __main__, commands

    monkeypatch.setattr(commands, "runs_folder", lambda: c.folder)
    assert __main__.main(["test", "toy", "last", "--series", "friction", "--values", "0.5", "2", "--episodes", "1", "--slope", "-3"]) == 0
    out = capsys.readouterr().out
    assert "grip" in out and "0.4" in out and "1.6" in out and "ended, 0.5: 1 x time is up" in out
    assert __main__.main(["test", "toy", "--friction", "99"]) == 1 and "0.05 to 10" in capsys.readouterr().err
    assert __main__.main(["export", "toy", "last"]) == 0 and "policy.py" in capsys.readouterr().out
