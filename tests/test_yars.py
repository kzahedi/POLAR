"""The connection to YARS, with a small stand-in that speaks the same language."""

import json
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from polar.yars import Yars, YarsError, find_yars, read_robot

ROBOT = {"yars": {"simulator": {"frequency": 100}, "robots": [{"robot": {
    "name": "toy",
    "body": {"ply": [{"name": "leg", "filename": "shapes/leg.ply"}]},
    "sensors": [
        {"#tag": "deflection", "name": "sensor knee", "domain": {"min": -30, "max": 60}, "mapping": {"min": 1, "max": -1}},
        {"#tag": "position", "name": "place", "coordinates": {"x": True, "y": True, "z": False}},
    ],
    "actuators": [{"#tag": "fixed", "name": "glue"}, {"#tag": "hinge", "name": "knee", "mode": "active", "deflection": {"min": -30, "max": 60}, "mapping": {"min": 1, "max": -1}}],
    "controller": {"frequency": 25, "module": "TCPIP"},
}}]}}

# It answers like YARS, with all its oddities. WHAT says how it misbehaves.
STAND_IN = '''#!{python}
import json, os, socket, struct, sys, time
what = os.environ.get("WHAT", "")
robot = json.load(open(sys.argv[sys.argv.index("--xml") + 1]))["yars"]["robots"][0]["robot"]
assert os.path.isabs(robot["body"]["ply"][0]["filename"])
print("noise " * 40, flush=True)
if what == "cannot start":
    print("ERROR: no such robot", flush=True); sys.exit(3)
text = lambda s: b"s" + struct.pack("<i", len(s)) + s.encode()
knee, steps = 0.0, 0
while True:
    door = socket.create_server(("127.0.0.1", 0))
    print(f"  --> port {{door.getsockname()[1]}} opened", flush=True)
    s, _ = door.accept()
    f, again = s.makefile("rb"), False
    knee = 0.0
    while not again:
        while True:
            head = f.read(5)
            if len(head) < 5: time.sleep(0.01); continue  # like YARS: it never notices that the other side is gone
            word = f.read(struct.unpack("<i", head[1:])[0]).decode()
            if word == "RESET": again = True
            elif word == "SENSORS":
                if what == "silent" and steps > 3: time.sleep(60)
                if what == "crash" and steps > 3: print("Segmentation fault", flush=True); os._exit(9)
                s.sendall(b"D" + struct.pack("<i3d", 3, knee, steps, 2.0))
            elif word == "CONFIGURATION":
                for line in ["BEGIN CONFIGURATION", "BEGIN SENSOR", "NAME " + ("other" if what == "other names" else "sensor knee"), "DIMENSION 1", "DIMENSION 1INTERNAL DOMAIN -0.5 1.0", "EXTERNAL DOMAIN 1 -1", "END SENSOR",
                             "BEGIN SENSOR", "NAME place", "DIMENSION 2", "DIMENSION 2INTERNAL DOMAIN -9 9", "EXTERNAL DOMAIN -9 9", "EXTERNAL DOMAIN -9 9INTERNAL DOMAIN -9 9", "EXTERNAL DOMAIN -9 9", "END SENSOR",
                             "BEGIN ACTUATOR", "NAME knee", "DIMENSION 1", "INTERNAL DOMAIN -0.5 1.0", "EXTERNAL DOMAIN 1 -1", "END ACTUATOR", "END CONFIGURATION"]:
                    s.sendall(text(line))
            elif word == "ACTUATORS":
                n = struct.unpack("<i", f.read(5)[1:])[0]
                knee, steps = struct.unpack("<d", f.read(8 * n))[0], steps + 1
                break
    s.close(); door.close()
'''


@pytest.fixture
def toy(tmp_path):
    robot, program = tmp_path / "toy.json", tmp_path / "bin" / "yars"
    program.parent.mkdir()
    robot.write_text(json.dumps(ROBOT))
    program.write_text(textwrap.dedent(STAND_IN).format(python=sys.executable))
    program.chmod(0o755)
    return robot, program


def test_reads_the_robot_file(toy):
    sensors, motors, rate = read_robot(toy[0])
    assert [s.name for s in sensors] == ["sensor knee", "place 1", "place 2"]
    assert (sensors[0].low, sensors[0].high, sensors[0].real_low, sensors[0].real_high) == (-1, 1, 60, -30)
    assert [m.name for m in motors] == ["knee"] and rate == 25


def test_steps_and_resets(toy):
    with Yars(*toy[:1], program=toy[1]) as y:
        assert y.reset()[0] == 0
        assert y.step(np.array([0.25])).tolist()[0] == 0.25
        first = y.step(np.array([0.5]))
        y.step(np.array([0.75]))
        assert first[0] == 0.5, "an answer must not change when the next one arrives"
        assert y.reset()[0] == 0
        process = y._process
    assert process.poll() is not None and not y.alive and not y._folder.exists()
    y.close()


@pytest.mark.parametrize("what, words", [("crash", "Segmentation fault"), ("silent", "has not answered"), ("cannot start", "no such robot"), ("other names", "other sensors")])
def test_says_what_went_wrong(toy, monkeypatch, what, words):
    monkeypatch.setenv("WHAT", what)
    with pytest.raises(YarsError, match=words):
        y = Yars(toy[0], program=toy[1], timeout=1)
        for _ in range(10):
            y.step(np.zeros(1))
    if what in ("crash", "silent"):
        assert not y.alive
        with pytest.raises(YarsError, match="closed"):
            y.step(np.zeros(1))


def test_ends_also_when_python_is_killed(toy):
    code = f"import os, signal\nfrom polar.yars import Yars\ny = Yars({str(toy[0])!r}, program={str(toy[1])!r})\nprint(y._process.pid, flush=True)\nos.kill(os.getpid(), signal.SIGKILL)"
    pid = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout)
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    raise AssertionError("YARS still runs without Python")


def test_a_window_finds_the_shapes_of_the_robot_first(toy):
    robot, program = toy
    home = program.parent.parent
    for folder, words in ((robot.parent / "shapes", "of the robot"), (home / "meshes", "of YARS")):
        folder.mkdir()
        (folder / "leg.mesh").write_text(words)
    (home / "meshes" / "sky.mesh").write_text("sky")
    (home / "ogre.cfg").write_text("settings")
    with Yars(robot, window=True, program=program) as y:
        stage = y._folder / "stage"
        assert (stage / "meshes" / "leg.mesh").read_text() == "of the robot"
        assert (stage / "meshes" / "sky.mesh").exists() and (stage / "ogre.cfg").exists()
        y.step(np.zeros(1))
    assert (home / "meshes" / "leg.mesh").read_text() == "of YARS", "closing must not touch the files of YARS"
    assert sorted(f.name for f in home.iterdir() if f.is_dir()) == ["bin", "meshes", "shapes"]


def test_a_missing_program_is_explained(monkeypatch, tmp_path):
    monkeypatch.setenv("POLAR_YARS", str(tmp_path / "nothing"))
    with pytest.raises(YarsError, match="no program"):
        find_yars()
    monkeypatch.delenv("POLAR_YARS")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    with pytest.raises(YarsError, match="POLAR_YARS"):
        find_yars()
    (tmp_path / ".polar").mkdir()
    (tmp_path / ".polar" / "settings.json").write_text(json.dumps({"yars": sys.executable}))
    assert str(find_yars()) == os.path.abspath(sys.executable)


def test_a_camera_stands_still_or_goes_round_the_robot(toy):
    robot, program = toy
    whole = json.loads(robot.read_text())
    whole["yars"]["screens"] = {"screen": {}}
    robot.write_text(json.dumps(whole))
    for camera, speed in ((((1, 2, 3), (0, 0, 1)), None), (((1, 2, 3), (0, 0, 1), 18.0), 18 / (0.1 * np.pi))):
        with Yars(robot, program=program, camera=camera) as y:
            screens = json.loads((y._folder / robot.name).read_text())["yars"]["screens"]
        assert screens["screen"]["camera"]["position"] == {"x": 1, "y": 2, "z": 3}
        assert screens.get("cameras", {}).get("orbit", {}).get("speed") == (speed and pytest.approx(speed))
