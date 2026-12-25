"""What POLAR finds suspicious about a robot, each with a small invented one, and that it is silent when all is well."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from polar import check, fake, progress
from polar.body import Body, Shape, load, turns
from polar.commands import Commands
from polar.rundata import RunData
from polar.window import notify, words


def leg(name: str, x: float, y: float) -> tuple[list[dict], list[dict]]:
    """An upper part that swings to the front and back, and a lower one below it."""
    side = 1 if x > 0 else -1
    parts = [
        {"name": f"upper {name}", "dimension": {"radius": 0.03, "height": 0.3}, "pose": {"x": x + side * 0.2, "y": y, "z": 0.5, "beta": 90}, "physics": {"mass_kg": 0.3, "friction_value": 1}},
        {"name": f"lower {name}", "dimension": {"radius": 0.03, "height": 0.4}, "pose": {"x": x + side * 0.4, "y": y, "z": 0.25}, "physics": {"mass_kg": 0.3, "friction_value": 1}},
    ]
    motor = {"#tag": "hinge", "type": "angular", "mode": "active", "force_max": 40, "velocity_max": 1, "deflection": {"min": -40, "max": 40}, "mapping": {"min": -1, "max": 1}}
    joints = [  # a hinge turns about the x axis of its pose; those of a part are seen from that part
        motor | {"name": f"hip {name}", "source_name": "trunk", "destination_name": f"upper {name}", "pose": {"x": x, "y": y, "beta": 90}},
        motor | {"name": f"knee {name}", "source_name": f"upper {name}", "destination_name": f"lower {name}", "pose": {"x": 0, "y": 0, "z": side * 0.2, "gamma": 90}},
    ]
    return parts, joints


def walker(gap: float = 0.5) -> dict:
    """Four legs, `gap` m between the front and the rear ones."""
    robot = {"name": "walker", "body": {"selfCollide": True, "box": {"name": "trunk", "dimension": {"width": 0.3, "depth": gap + 0.2, "height": 0.1}, "pose_z": 0.5, "physics": {"mass_kg": 3, "friction_value": 1}}, "capsule": []}, "actuators": [], "sensors": []}
    for name, x, y in (("front left", -0.2, gap / 2), ("front right", 0.2, gap / 2), ("rear left", -0.2, -gap / 2), ("rear right", 0.2, -gap / 2)):
        parts, joints = leg(name, x, y)
        robot["body"]["capsule"] += parts
        robot["actuators"] += joints
    return robot


def found(robot: dict, folder: Path = Path("."), environment: dict | None = None) -> dict[str, check.Finding]:
    robot = copy.deepcopy(robot)
    return {f.kind: f for f in check.look(Body(robot, folder), robot, {"ground": {}} if environment is None else environment, folder)}


def joint(robot: dict, name: str) -> dict:
    return next(a for a in robot["actuators"] if a["name"] == name)


def part(robot: dict, name: str) -> dict:
    return next(p for p in robot["body"]["capsule"] if p["name"] == name)


# ---- Shapes and movements


@pytest.mark.parametrize("tag, d, inside, depth, outside", [
    ("box", {"dimension": {"width": 2, "depth": 1, "height": 4}}, (0, 0.2, 0), 0.3, (1.1, 0, 0)),
    ("sphere", {"dimension_radius": 0.5}, (0.1, 0, 0), 0.4, (0.36, 0.36, 0.36)),
    ("cylinder", {"dimension": {"radius": 0.5, "height": 3}}, (0, 0.2, 1), 0.3, (0, 0.45, 1.6)),
    ("capsule", {"dimension": {"radius": 0.5, "height": 3}}, (0, 0.2, 1), 0.3, (0, 0, 2.1)),
])
def test_how_deep_a_point_is_in_a_shape(tag, d, inside, depth, outside):
    pose = {"pose": {"x": 3, "alpha": 30, "gamma": 50}}
    body = Body({"body": {tag: d | pose | {"name": "it"}}}, Path("."))
    p = body.parts[0]
    there = lambda q: (np.array([q], float) @ p.place[0].T + p.place[1] - p.shape.place[1]) @ p.shape.place[0]
    assert p.shape.depth(there(inside)) == pytest.approx(depth, abs=0.03)
    assert p.shape.depth(there(outside)) == 0


def test_a_joint_moves_what_hangs_on_it():
    body = Body(walker(), Path("."))
    assert not body.loops and len(body.tree) == 8
    n = {p.name: p for p in body.parts}
    poses = body.poses(50)
    turn, shift = poses[body.group[n["lower front right"].solid]]
    knee = np.array([0.6, 0.25, 0.5])
    hip = poses[body.group[n["upper front right"].solid]]
    assert np.allclose(turn @ knee + shift, hip[0] @ knee + hip[1])  # both parts agree about where the knee is
    assert np.allclose(hip[0] @ [0.2, 0.25, 0.5] + hip[1], [0.2, 0.25, 0.5])  # and the hip stays at the trunk
    far = np.degrees(np.arccos(np.clip((np.trace(hip[0], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert 38 < far.max() <= 40.001


def test_a_robot_can_be_taken_from_another_file(tmp_path):
    (tmp_path / "robots").mkdir()
    (tmp_path / "robots" / "walker.json").write_text(json.dumps(walker()))
    (tmp_path / "all.json").write_text(json.dumps({"yars": {"environment": {"ground": None}, "robots": [{"$include": "robots/walker.json", "name": "other"}]}}))
    robot = load(tmp_path / "all.json")["yars"]["robots"][0]
    assert robot["name"] == "other" and len(Body(robot, tmp_path).parts) == 9
    assert check.of_robot(tmp_path / "all.json")["findings"] == []


# ---- The findings


def test_nothing_is_found_when_all_is_well():
    assert found(walker()) == {}


def test_parts_that_can_pass_through_each_other():
    robot = walker(gap=0.5)
    robot["body"]["selfCollide"] = False
    f = found(robot)["no collisions"]
    assert f.serious and "front" in f.means and "rear" in f.means and "selfCollide" in f.do
    del robot["body"]["selfCollide"]  # that means the same
    assert "no collisions" in found(robot)


def test_legs_that_cannot_reach_each_other_need_no_collisions():
    robot = walker(gap=3)
    robot["body"]["selfCollide"] = False
    assert found(robot) == {}


def test_a_cart_needs_no_collisions_no_limits_and_may_glide_on_its_trunk():
    wheel = lambda name, y: {"name": name, "dimension_radius": 0.1, "pose": {"y": y, "z": 0.1}, "physics": {"mass_kg": 0.1, "friction_value": 1}}
    motor = lambda name: {"#tag": "hinge", "type": "velocity", "mode": "active", "name": f"axle {name}", "source_name": name, "destination_name": "trunk", "force_max": 5, "velocity_max": 5, "pose": {"gamma": 90}}
    cart = {"body": {"composite": {"name": "all", "geometry": {"box": {"name": "trunk", "dimension": {"width": 0.6, "depth": 0.3, "height": 0.1}, "pose_z": 0.15, "physics_mass": 2}, "sphere": {"name": "skid", "dimension_radius": 0.05, "pose": {"x": 0.25, "z": 0.05}}}, "physics": {"friction_value": 0}},
                     "sphere": [wheel("left", 0.3), wheel("right", -0.3)]}, "actuators": [motor("left"), motor("right")]}
    assert found(cart) == {}


def test_parts_that_are_inside_each_other_at_the_start():
    robot = walker()
    robot["body"]["sphere"] = {"name": "head", "dimension_radius": 0.1, "pose": {"x": 0.35, "y": 0.25, "z": 0.5}, "physics": {"mass_kg": 0.5}}
    robot["actuators"].append({"#tag": "fixed", "name": "neck", "source_name": "trunk", "destination_name": "head"})
    f = found(robot)["overlap at the start"]
    assert f.serious and "head" in f.what and "upper front right" in f.what
    robot["body"]["sphere"]["pose"] = {"y": 0.5, "z": 0.5}
    assert found(robot) == {}


def test_parts_with_a_joint_between_them_may_overlap():
    robot = walker()
    part(robot, "upper front left")["dimension"]["height"] = 0.6  # reaches into the trunk
    body = Body(robot, Path("."))
    assert body.depth(0, 1, check.STILL, check.STILL) > 0.02
    assert "overlap at the start" not in found(robot)


def test_a_joint_that_is_much_weaker_than_the_others():
    robot = walker()
    for a in robot["actuators"]:
        a["force_max"] = 4000 if a["name"].startswith("hip") else 40
    f = found(robot)["uneven strength"]
    assert "100 times weaker" in f.what and "knee" in f.what and "hip" not in f.what
    for a in robot["actuators"]:
        a["force_max"] = 400 if a["name"].startswith("hip") else 40
    assert found(robot) == {}


def test_a_finger_may_be_weaker_than_an_arm():
    arm = {"body": {"selfCollide": True, "box": [
        {"name": "base", "dimension": {"width": 1, "depth": 1, "height": 0.2}, "pose_z": 0.1, "physics": {"mass_kg": 100, "friction_value": 1}},
        {"name": "arm", "dimension": {"width": 0.1, "depth": 1, "height": 0.1}, "pose": {"y": 0.5, "z": 0.5}, "physics": {"mass_kg": 5}},
        {"name": "finger", "dimension": {"width": 0.02, "depth": 0.1, "height": 0.02}, "pose": {"y": 1.06, "z": 0.5}, "physics": {"mass_kg": 0.02}}]}, "actuators": []}
    for name, a, b, force, y in (("shoulder", "base", "arm", 100, 0), ("knuckle", "arm", "finger", 0.1, 0.5)):
        arm["actuators"].append({"#tag": "hinge", "type": "angular", "mode": "active", "name": name, "source_name": a, "destination_name": b, "force_max": force, "pose": {"y": y, "z": 0.4 if a == "base" else 0}, "deflection": {"min": -20, "max": 20}})
    assert found(arm) == {}


def test_a_joint_that_cannot_carry_the_robot():
    robot = walker()
    joint(robot, "knee rear left")["force_max"] = 0.5  # 5.4 kg stand on four feet; that is still enough for a knee straight above its foot
    assert "too weak for the weight" not in found(robot)
    for name in ("front left", "front right", "rear left", "rear right"):  # feet far outside
        part(robot, f"lower {name}")["pose"] |= {"x": 0.9 if "right" in name else -0.9}
    f = found(robot)["too weak for the weight"]
    assert f.serious and "knee rear left" in f.what and "front" not in f.what and "0.5 Nm" in f.means


@pytest.mark.parametrize("change, kind", [
    ({"deflection": {"min": 40, "max": -40}}, "range the wrong way round"),
    ({"deflection": {"min": 10, "max": 10}}, "empty range"),
    ({"deflection": None}, "no range"),
    ({"deflection": None, "type": "force"}, "no limit"),
    ({"force_max": 0}, "no strength"),
    ({"destination_name": "tail"}, "joints to nowhere"),
])
def test_joints_that_cannot_work(change, kind):
    robot = walker()
    joint(robot, "knee rear left").update(change)
    f = found(robot)[kind]
    assert "knee rear left" in f.what
    assert f.serious == (kind != "no limit")


def test_joints_with_several_axes_are_named_with_their_axis():
    robot = walker()
    a = joint(robot, "hip rear left")
    motor = {k: a[k] for k in ("type", "mode", "force_max", "mapping")}
    a |= {"#tag": "generic", "rotational": {"x": motor | {"deflection": {"min": -10, "max": 10}}, "z": motor | {"deflection": {"min": 5, "max": 5}}}}
    assert found(robot)["empty range"].what.endswith("hip rear left z")


def test_masses():
    robot = walker()
    part(robot, "lower front left")["physics"]["mass_kg"] = 0
    f = found(robot)["no mass"]
    assert "lower front left" in f.what and not f.serious
    part(robot, "lower front right")["physics"]["mass_kg"] = 0
    assert found(robot)["no mass"].serious
    robot = walker()
    part(robot, "lower front left")["physics"]["mass_kg"] = 0.0005
    assert "600 times" in found(robot)["uneven masses"].what
    part(robot, "lower front left")["physics"]["mass_kg"] = 0.05
    assert found(robot) == {}


def test_feet_and_ground_without_friction():
    robot = walker()
    part(robot, "lower front left")["physics"]["friction_value"] = 0
    f = found(robot)["no friction"]
    assert "lower front left" in f.what and "right" not in f.what and not f.serious
    for p in robot["body"]["capsule"]:
        p["physics"]["friction_value"] = 0
    assert found(robot)["no friction"].serious
    robot = walker()
    part(robot, "upper front left")["physics"]["friction_value"] = 0  # it does not stand on that
    assert found(robot) == {}
    assert found(robot, environment={"name": "space"})["no ground"].serious
    ice = {"name": "lake", "dimension": {"width": 9, "depth": 9, "height": 0.1}, "pose_z": -0.05, "physics": {"mass_kg": 0, "friction_value": 0}}
    assert "lake" in found(robot, environment={"ground": {}, "box": ice})["smooth ground"].what
    assert found(robot, environment={"ground": {}, "box": ice | {"pose": {"x": 20}, "pose_z": 0}}) == {}


PLY = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 4\nproperty list uchar uint vertex_indices\nend_header\n0 0 0\n0.1 0 0\n0 0.1 0\n0 0 0.1\n3 0 2 1\n3 0 1 3\n3 0 3 2\n3 1 2 3\n"


def test_missing_shapes(tmp_path, monkeypatch):
    robot = walker()
    robot["body"]["ply"] = {"name": "horn", "filename": "shapes/horn.ply", "visualisation": {"mesh_name": "horn.mesh"}, "pose": {"y": 0.5, "z": 0.7}, "physics": {"mass_kg": 0.1}}
    robot["actuators"].append({"#tag": "fixed", "name": "skull", "source_name": "trunk", "destination_name": "horn"})
    program = tmp_path / "yars" / "bin" / "yars"
    monkeypatch.setattr(check, "find_yars", lambda: program)
    f = found(robot, tmp_path)["missing files"]
    assert f.serious and "shapes/horn.ply" in f.what
    (tmp_path / "shapes").mkdir()
    (tmp_path / "shapes" / "horn.ply").write_text(PLY)
    assert list(found(robot, tmp_path)) == ["missing pictures"]
    (tmp_path / "yars" / "meshes").mkdir(parents=True)
    (tmp_path / "yars" / "meshes" / "horn.mesh").write_text("")
    assert found(robot, tmp_path) == {}
    (tmp_path / "shapes" / "horn.ply").write_text("not a shape")
    assert "horn" in found(robot, tmp_path)["unread shapes"].what


# ---- A task, and what a run recorded

TASK = '''
from polar.api import Setting
from polar.task import Clock, Task, reward

class Walks(Task):
    """Invented"""
    name, robot = "Walks", "walker.json"
    observe = (Clock(1.0),)
    settings = (Setting("noise", "switch", False, "Nothing to do with it"), Setting("bump", "switch", False, "Parts bump into each other"))
    def build(self, robot):
        robot["body"]["selfCollide"] = self.bump
    @reward(1.0)
    def nothing(self): return 0.0
'''
SEEN = ("front left", "rear left")


@pytest.fixture
def runs(tmp_path) -> Commands:
    robot = walker()
    for name in SEEN:
        for tag, begin in (("position", "place"), ("orientation", "turn")):
            robot["sensors"].append({"#tag": tag, "name": f"{begin} {name}", "object_name": f"lower {name}", "coordinates": {"x": True, "y": True, "z": True}})
    (tmp_path / "walker.json").write_text(json.dumps({"yars": {"environment": {"ground": {}}, "robots": [{"robot": robot}]}}))
    (tmp_path / "walks.py").write_text(TASK)
    folder = tmp_path / "runs" / "walks-1"
    fake.make(folder)
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps(config | {"task": {"file": str(tmp_path / "walks.py"), "settings": {"bump": False}}}))
    return Commands(tmp_path / "runs")


def record(c: Commands, number: int, gap: float) -> None:
    """Two lower legs, which are 6 cm thick, stand so far apart for half of the time, and far away for the rest."""
    n = 400
    front, rear = np.tile([-0.6, 0.25, 0.25], (n, 1)), np.tile([-0.6, -0.25, 0.25], (n, 1))
    front[: n // 2, 1] = rear[0, 1] + gap
    signals, names = np.concatenate([front, np.zeros((n, 3)), rear, np.zeros((n, 3))], 1), [f"{b} {s} {k}" for s in SEEN for b in ("place", "turn") for k in (1, 2, 3)]
    np.savez(c.folder / "walks-1" / "recordings" / f"{number:08d}.npz", signals=signals.astype(np.float32), signal_names=np.array(names), ended="", version=1)


def test_the_setting_that_helps_is_named(runs):
    said = runs.do("check", {"run": "walks-1"})
    assert [f["kind"] for f in said["findings"]] == ["no collisions"] and said["recorded"] is None
    assert '"bump"' in said["findings"][0]["do"]
    file = json.loads((runs.folder / "walks-1" / "config.json").read_text())["task"]["file"]
    assert runs.check(task=file)["findings"] and not runs.check(task=file, task_settings={"bump": True})["findings"]
    assert runs.check(task="pole") == {"robot": "", "findings": []}


def test_the_terminal_says_it_too(runs, monkeypatch, capsys):
    from polar import __main__, commands

    monkeypatch.setattr(commands, "Commands", lambda: runs)
    file = json.loads((runs.folder / "walks-1" / "config.json").read_text())["task"]["file"]
    assert __main__.main(["new", file, "--name", "second"]) == 0
    said = capsys.readouterr().out
    assert said.startswith("second: ") and "Serious: Parts of the body can pass through each other" in said
    assert __main__.main(["new", "pole", "--name", "third"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2  # nothing to say about the robot
    assert __main__.main(["check", "walks-1"]) == 0
    assert "What to do: Switch on" in capsys.readouterr().out


def test_what_went_through_each_other_in_the_recordings(runs):
    record(runs, 1, gap=0.03)
    said = runs.check("walks-1")
    first, recorded = said["findings"][0], said["recorded"]
    assert first["kind"] == "went through each other" and first["serious"]
    assert "50 % of the time" in first["means"] and "cm deep" in first["means"]
    assert recorded["deepest_m"] == pytest.approx(0.03, abs=0.004) and recorded["pairs"][0]["share"] == 0.5
    assert "Serious" in check.as_text(said)


def test_parts_that_only_touch_are_no_finding(runs):
    config = runs.folder / "walks-1" / "config.json"
    config.write_text(config.read_text().replace('"bump": false', '"bump": true'))
    record(runs, 2, gap=0.057)
    said = runs.check("walks-1")
    assert said["findings"] == [] and 0 < said["recorded"]["deepest_m"] < 0.005
    assert "touched" in check.as_text(said)
    record(runs, 3, gap=0.3)
    (runs.folder / "walks-1" / "recordings" / "00000002.npz").unlink()
    assert "no parts went into each other" in check.as_text(runs.check("walks-1"))


def test_a_broken_recording_is_passed_over(runs):
    record(runs, 1, gap=0.03)
    (runs.folder / "walks-1" / "recordings" / "00000002.npz").write_bytes(b"half of it")
    assert runs.check("walks-1")["recorded"]["recordings"] == 1


def test_svenja_with_and_without_collisions():
    from polar.task import load_task

    strong = {"lower_strength": 15.0, "control": "torque", "damping": 1.0, "joint_speed": 2.0, "legs_collide": False}
    kinds = lambda settings: [f["kind"] for f in check.of_task(load_task("svenja"), settings)["findings"]]
    assert "no collisions" in kinds(strong) and '"legs_collide"' in check.of_task(load_task("svenja"), strong)["findings"][0]["do"]
    assert kinds(strong | {"legs_collide": True}) == []
    assert kinds({}) == [], "a new run is made well"
    old = {s.name: s.before for s in load_task("svenja").settings if s.before is not None}
    assert kinds(old | {"legs_collide": True}) == ["too weak for the weight"]  # as her file says it


def test_turns_are_those_of_yars():
    from polar.tasks.svenja.gait import turned

    angles = np.random.default_rng(1).uniform(-180, 180, (6, 3))
    assert np.allclose(turns(np.radians(angles)), turned(angles))


# ---- The time that is left


def curve(folder: Path, times: list[float], state: str = "running", until: int = 100_000) -> RunData:
    fake.make(folder)
    lines = [{"update": i, "steps": 1000 * i, "time": t, "values": {}} for i, t in enumerate(times, 1)]
    (folder / "metrics.jsonl").write_text("".join(json.dumps(m) + "\n" for m in lines))
    (folder / "config.json").write_text(json.dumps(json.loads((folder / "config.json").read_text()) | {"until": until}))
    (folder / "status.json").write_text(json.dumps({"state": state, "steps": 1000 * len(times)}))
    return RunData(folder)


def test_the_time_left_comes_from_the_last_updates(tmp_path):
    slow_then_quick = [10.0 * i for i in range(20)] + [190 + 2.0 * i for i in range(1, 31)]
    assert progress.seconds_left(curve(tmp_path / "a", slow_then_quick), 250) == pytest.approx(100, rel=0.01)
    with_a_break = [2.0 * i for i in range(20)] + [5000 + 2.0 * i for i in range(20)]
    assert progress.seconds_left(curve(tmp_path / "b", with_a_break), 5040) == pytest.approx(120, rel=0.01)


def test_the_time_left_is_not_told_when_nobody_knows_it(tmp_path):
    times = [2.0 * i for i in range(30)]
    assert progress.seconds_left(curve(tmp_path / "early", times[:8]), 16) is None
    assert progress.seconds_left(curve(tmp_path / "paused", times, "paused"), 60) is None
    assert progress.seconds_left(curve(tmp_path / "endless", times, until=0), 60) is None
    assert progress.seconds_left(curve(tmp_path / "silent", times), 1000) is None


@pytest.mark.parametrize("seconds, says", [(20, "less than a minute left"), (61, "about 2 min left"), (1500, "about 25 min left"), (3500, "about 1 h left"), (4500, "about 1 h 20 min left"), (7200, "about 2 h left"), (50_000, "about 14 h left"), (200_000, "about 3 days left")])
def test_the_time_left_in_words(seconds, says):
    assert words.left(seconds) == says


# ---- Messages of macOS. None is ever sent here


@pytest.fixture
def told(monkeypatch):
    """What would have been said. The work beside the window is done at once."""
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])

    def at_once(owner, work, then=None, failed=None):
        value = work()
        then and then(value)

    monkeypatch.setattr(notify, "background", at_once)
    monkeypatch.setattr(notify, "wanted", lambda: True)
    monkeypatch.setattr(notify, "LOOK", 0.0)
    monkeypatch.setattr(notify.subprocess, "run", lambda *a, **k: pytest.fail("A real message would have been sent"))
    said = []
    return said, notify.Notifier(send=lambda title, says: said.append((title, says)))


def test_a_message_when_a_run_ends_but_not_for_what_was_so_before(told, tmp_path):
    said, n = told
    a, b, c = (tmp_path / x for x in ("old", "new", "bad"))
    for f in (a, b, c):
        fake.make(f)
        (f / "status.json").write_text(json.dumps({"message": f"What {f.name} says"}))
    n.see([(a, "finished"), (b, "running"), (c, "running")])
    n.see([(a, "finished"), (b, "running"), (c, "running")])
    assert said == []
    for _ in range(3):
        n.see([(a, "finished"), (b, "finished"), (c, "problem")])
    assert said == [("new is finished", "What new says"), ("bad stopped because of a problem", "What bad says")]
    n.see([(a, "finished"), (b, "stopped"), (c, "running")])  # the person did that
    n.see([(a, "finished"), (b, "stopped"), (c, "stopped")])
    assert len(said) == 2


def test_a_run_that_breaks_off_is_told_only_if_it_stays_so(told, tmp_path):
    said, n = told
    fake.make(tmp_path / "a")
    states = lambda *all_: [n.see([(tmp_path / "a", s)]) for s in all_]
    states("running", "lost", "finished")
    assert [t for t, _ in said] == ["a is finished"]
    states("running", "lost", "lost", "lost")
    assert [t for t, _ in said] == ["a is finished", "a broke off"]


def test_a_message_when_a_run_has_levelled_off(told, tmp_path):
    said, n = told

    def grow(name: str, rows: range, value) -> Path:
        with open(tmp_path / name / "metrics.jsonl", "a") as f:
            f.writelines(json.dumps({"update": u, "steps": u, "time": u, "values": {"return": value(u)}}) + "\n" for u in rows)
        return tmp_path / name

    for name in ("rising", "flat"):
        fake.make(tmp_path / name)
    runs = [(grow("rising", range(1, 600), float), "running"), (grow("flat", range(1, 600), lambda u: 5.0), "running")]
    n.see(runs)
    n.see(runs)
    assert said == []  # one was flat before, the other still rises
    grow("rising", range(600, 1300), lambda u: 600.0)
    for _ in range(3):
        n.see(runs)
    assert len(said) == 1 and said[0][0] == "rising has levelled off" and "600" in said[0][1]


def test_messages_can_be_switched_off_and_nothing_else_is_lost(tmp_path):
    file = tmp_path / "settings.json"
    assert notify.wanted(file)
    file.write_text('{"yars": "somewhere"}')
    notify.want(False, file)
    assert not notify.wanted(file) and json.loads(file.read_text())["yars"] == "somewhere"
    notify.want(True, file)
    assert notify.wanted(file)
    file.write_text('{"yars": ')
    with pytest.raises(ValueError):
        notify.want(False, file)
    assert file.read_text() == '{"yars": '


@pytest.mark.skipif(not shutil.which("osacompile"), reason="only on a Mac")
def test_macos_understands_the_script(tmp_path):
    """Only translated, not run. A fault in it would never be seen, because a message that fails is passed over."""
    lines = [part for line in notify.SCRIPT for part in ("-e", line)]
    done = subprocess.run(["osacompile", "-o", str(tmp_path / "message.scpt"), *lines], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_texts_are_handed_over_and_not_part_of_the_script(monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "possible", lambda: True)
    monkeypatch.setattr(notify.subprocess, "run", lambda command, **_: sent.append(command))
    notify.send('a" & quit', "b")
    assert sent[0][0] == "osascript" and sent[0][-2:] == ['a" & quit', "b"] and "quit" not in " ".join(sent[0][:-2])


def test_no_message_without_a_screen_or_on_another_system(told, monkeypatch):
    assert not notify.possible()
    notify.send("a", "b")  # would fail here if it did something
    monkeypatch.setattr(notify.QGuiApplication, "platformName", staticmethod(lambda: "cocoa"))
    monkeypatch.setattr(notify.sys, "platform", "linux")
    assert not notify.possible()
    notify.send("a", "b")


# ---- In the window


def test_findings_are_shown(monkeypatch):
    from PySide6.QtWidgets import QApplication, QLabel

    from polar.window.robot_check import RobotCheck

    QApplication.instance() or QApplication([])
    f = {"kind": "x", "serious": True, "what": "Legs <pass> through", "means": "It means", "do": 'Switch on "legs"'}
    for close in (False, True):
        w = RobotCheck(None, close)
        w.show_found({"robot": "a.json", "findings": [f]})
        shown = " ".join(x.text() for x in w.findChildren(QLabel) if not x.isHidden())
        assert "Legs &lt;pass&gt; through." in shown and 'Switch on "legs".' in shown and not w.isHidden()
        w.show_found({"robot": "a.json", "findings": []})
        assert w.isHidden() == close
        w.show_found({"robot": "", "findings": []})
        assert w.isHidden()
        w.show_found("The robot cannot be checked")
        assert not w.isHidden()


def test_the_box_at_the_lower_left(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from polar.window.app import Window

    app = QApplication.instance() or QApplication([])
    now = time.time()
    curve(tmp_path / "walk", [now - 100 + 5.0 * i for i in range(20)], until=918_000)
    finding = {"kind": "x", "serious": True, "what": "Joints are too weak: a, b", "means": "", "do": ""}
    monkeypatch.setattr(Commands, "check", lambda self, run="", task="", task_settings=None: {"robot": "a.json", "findings": [finding, finding | {"serious": False}]})
    w = Window(tmp_path, Commands(tmp_path))
    w.show()
    until = time.monotonic() + 10
    while not w.controls.doubt.isVisible() and time.monotonic() < until:
        app.processEvents()
    box = w.controls
    assert "Joints are too weak." in box.doubt.text() and box.doubt.isVisible()
    assert box.left.text() == "About 1 h 20 min left" and box.left.isVisible()
    assert not box.notify.isVisible()  # nobody could see a message here
    box.doubt.linkActivated.emit("task")
    assert w.tabs.tabText(w.tabs.currentIndex()) == "Task"
    (tmp_path / "walk" / "status.json").write_text(json.dumps({"state": "stopped", "steps": 20_000}))
    w.tick()
    assert not box.left.isVisible()
    w.leaving = True
    w.close()


def test_a_look_takes_no_time_the_second_time(runs):
    runs.check("walks-1")
    begin = time.perf_counter()
    runs.check("walks-1")
    assert time.perf_counter() - begin < 0.2
