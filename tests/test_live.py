"""The player process, with the pole and without YARS."""

from __future__ import annotations

import io
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from test_panels import app, network, pole_run  # noqa: F401 - app is a fixture

from polar.live import Out, Player, play, policy_file
from polar.rundata import RunData
from polar.task import describe, load_task, make_env


def real_pole(folder: Path) -> Path:
    """An invented run of the built-in pole, with a random network."""
    pole_run(folder, table=False)
    info = describe(load_task("pole"))
    (folder / "task.json").write_text(json.dumps(info.to_json()))
    config = json.loads((folder / "config.json").read_text())
    config.update(task={"file": "pole", "settings": {}}, rewards={r.name: r.weight for r in info.rewards})
    (folder / "config.json").write_text(json.dumps(config))
    names = [c.name for c in info.observations], [c.name for c in info.actions]
    for k, name in enumerate(("00000080", "last", "best")):
        network(np.random.default_rng(k), 80 + k, (16, 16), names, "categorical").save(folder / "policies" / f"{name}.npz")
    return folder


@pytest.fixture
def folder(tmp_path) -> Path:
    return real_pole(tmp_path / "pole")


def lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def test_which_policy(folder):
    assert policy_file(folder, "newest").name == "last.npz"
    assert policy_file(folder, "best").name == "best.npz"
    assert policy_file(folder, "80").name == "00000080.npz"


def test_steps_and_experiments(folder):
    file = io.StringIO()
    out = Out(file)
    player = Player(make_env(load_task("pole")), folder, "newest", out, seed=1)
    for _ in range(5):
        player.step()
    before = player.acting.look(player.observation)["mean"]
    player.experiment("angle held", hold={"2": 0.9}, neurons=[[1, 3]])
    changed = player.acting.look(player.observation)
    assert changed["layers"][1][3] == 0 and not np.allclose(changed["mean"], before)
    player.experiment("back to normal")
    assert np.allclose(player.acting.look(player.observation)["mean"], before)
    assert player.push() == "commands disturbed"
    player.show()
    out.close()
    found = lines(file.getvalue())
    steps = [s for m in found if m["kind"] == "steps" for s in m["steps"]]
    assert [s["step"] for s in steps] == [1, 2, 3, 4, 5]
    assert {"angle held", "back to normal", "commands disturbed"} <= {m["text"] for m in found if m["kind"] == "mark"}
    now = [m["now"] for m in found if m["kind"] == "steps" and m["now"]][-1]
    assert np.shape(now["influence"]) == (2, 4) and len(now["layers"]) == 4


def test_nobody_reads(folder):
    """A window that hangs must not hold up the robot."""

    class Stuck:
        def write(self, _):
            threading.Event().wait()

        def flush(self):
            pass

    player = Player(make_env(load_task("pole")), folder, "newest", Out(Stuck()), seed=1)
    began = time.perf_counter()
    for _ in range(4000):
        player.step()
        player.show()
    assert time.perf_counter() - began < 10
    assert len(player.out.steps) <= 3000


def test_real_time_pause_and_single_steps(folder):
    player = Player(make_env(load_task("pole")), folder, "newest", Out(io.StringIO()), seed=1)
    commands: queue.Queue = queue.Queue()
    thread = threading.Thread(target=play, args=(player, commands))
    thread.start()
    time.sleep(1.0)
    real = player.total
    commands.put({"do": "pause"})
    time.sleep(0.2)
    still = player.total
    commands.put({"do": "step", "with": {"steps": 3}})
    commands.put({"do": "nonsense"})
    time.sleep(0.3)
    single = player.total
    commands.put({"do": "speed", "with": {"factor": 0.5}})
    commands.put({"do": "go"})
    time.sleep(1.0)
    half = player.total - single
    commands.put({"do": "end"})
    thread.join(2)
    assert not thread.is_alive()
    assert 38 <= real <= 60 and still - real <= 2 and single == still + 3 and 17 <= half <= 32


def start(folder: Path, *more: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "polar.live", str(folder), *more], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_process_ends_when_its_owner_is_gone(folder):
    p = start(folder)
    assert json.loads(p.stdout.readline())["kind"] in ("ready", "note", "policy")
    time.sleep(0.5)
    p.stdin.close()  # as if the window had crashed
    assert p.wait(5) == 0
    assert "end" in [m["kind"] for m in lines(p.stdout.read())]


def test_problem_is_told(folder):
    for f in (folder / "policies").glob("*.npz"):
        f.unlink()
    p = start(folder)
    found = lines(p.stdout.read())
    p.wait(5)
    assert any(m["kind"] == "problem" and "no policy" in m["text"] for m in found) and p.returncode == 1


class Runner:
    """Answers "lend" and "give_back" like the runner of a run."""

    def __init__(self, folder: Path):
        from polar.run.control import Control, socket_path
        from polar.run.folder import Lock

        self.asked: list[tuple[str, dict]] = []
        self.lock = Lock(folder)
        assert self.lock.take()
        self.control = Control(socket_path(folder))
        status = json.loads((folder / "status.json").read_text()) | {"state": "running", "socket": str(self.control.path)}
        (folder / "status.json").write_text(json.dumps(status))
        threading.Thread(target=self._answer, daemon=True).start()

    def _answer(self) -> None:
        while True:
            r = self.control.requests.get()
            self.asked.append((r.do, r.given))
            r.done({"loan": 7} if r.do == "lend" else True)


def test_borrows_and_gives_back(folder):
    """The pole says here that it needs YARS, so the simulator is borrowed, though none is started."""
    task = json.loads((folder / "task.json").read_text()) | {"uses_yars": True}
    (folder / "task.json").write_text(json.dumps(task))
    runner = Runner(folder)
    try:
        p = start(folder, "--no-window")
        time.sleep(1.5)
        p.stdin.write('{"do": "end"}\n')
        p.stdin.flush()
        assert p.wait(5) == 0
        assert [a for a, _ in runner.asked] == ["lend", "give_back"]
        assert runner.asked[0][1]["pid"] == p.pid and runner.asked[1][1] == {"loan": 7}
        p = start(folder, "--no-window")
        time.sleep(1.5)
        p.terminate()
        p.wait(5)
        assert [a for a, _ in runner.asked[2:]] == ["lend", "give_back"]
    finally:
        runner.control.close()
        runner.lock.free()


def test_a_resting_run_borrows_from_one_that_works(tmp_path):
    """Else a video of a finished run would start one simulator more than the person allows."""
    from polar.live import Loan
    from polar.run.folder import write_json

    resting, working, pole = (tmp_path / n for n in ("resting", "working", "pole"))
    for run, yars in ((resting, True), (working, True), (pole, False)):
        run.mkdir()
        write_json(run / "config.json", {})
        write_json(run / "task.json", {"uses_yars": yars})
        write_json(run / "status.json", {"state": "finished", "pid": 0, "socket": ""})
    assert not Loan(resting).take()  # nobody works
    runner = Runner(working)
    try:
        assert not Loan(pole).take() and not runner.asked  # it needs no YARS
        loan = Loan(resting)
        assert loan.take() and loan.number == 7
        loan.give_back()
        assert [a for a, _ in runner.asked] == ["lend", "give_back"]
    finally:
        runner.control.close()
        runner.lock.free()


def until(app, true, seconds: float = 15) -> bool:  # noqa: F811
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    return true()


def test_live_panel_with_the_pole(app, folder, tmp_path):  # noqa: F811
    from polar.window.live_panel import LivePanel

    panel = LivePanel()
    panel.resize(1300, 760)
    panel.show()
    panel.show_run(RunData(folder))
    panel._start_or_stop()
    try:
        assert until(app, lambda: panel.memory.n > 60)
        panel.explore.group.buttons()[2].setChecked(True)
        panel.send("push")
        assert until(app, lambda: any(w == "commands disturbed" for _, w, _ in panel.memory.marks))
        assert any(w == "exploration stronger" for _, w, _ in panel.memory.marks)
        assert panel.now["layers"] and panel.pole.isVisible()
        panel._pause()
        until(app, lambda: False, 0.4)
        n = panel.memory.n
        panel._single()
        assert until(app, lambda: panel.memory.n == n + 1, 3)
        panel.memory.save(tmp_path / "steps.csv")
        rows = (tmp_path / "steps.csv").read_text().splitlines()
        assert len(rows) == n + 2 and rows[0].startswith("step,episode") and rows[0].count(",") == rows[1].count(",")
    finally:
        panel._start_or_stop()
        assert until(app, lambda: not panel.playing, 10)
    assert panel.save.isEnabled() and "gone" in panel.about.text()
    panel._start_or_stop()
    until(app, lambda: panel.memory.n > 5)
    panel.process.kill()  # a crash
    assert until(app, lambda: not panel.playing, 5) and "unexpectedly" in panel.about.text()


def test_a_run_that_is_older_than_its_task_gets_the_rewards_that_it_knows(folder):
    info = json.loads((folder / "task.json").read_text())
    info["rewards"] = [{"name": "gone", "weight": 1}, *info["rewards"][::-1]]
    (folder / "task.json").write_text(json.dumps(info))
    file = io.StringIO()
    out = Out(file)
    player = Player(make_env(load_task("pole")), folder, "newest", out, seed=1)
    step, taken = player.env.step, []
    player.env.step = lambda a: taken.append(step(a)) or taken[-1]
    player.step()
    player.show()
    out.close()
    got = next(m["steps"][0]["rewards"] for m in lines(file.getvalue()) if m["kind"] == "steps")
    assert got == pytest.approx([0, *taken[0].rewards[::-1]], abs=1e-3)
