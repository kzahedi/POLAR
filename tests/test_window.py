"""The window with invented runs, without a screen, and without a robot."""

from __future__ import annotations

import subprocess
import sys
import json
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QWidget

from polar import fake
from polar.rundata import RunData
from polar.window import app as window_app
from polar.window import rules, theme, words
from polar.window.app import TABS, Window
from polar.window.columns import Columns, Table, smooth, thin
from polar.window.door import Door
from polar.window.new_run import NewRun


@pytest.fixture(scope="session")
def app():
    a = QApplication.instance() or QApplication([])
    theme.apply(a)
    return a


@pytest.fixture(autouse=True)
def nobody_is_asked(monkeypatch):
    """A question would wait for an answer for ever."""
    monkeypatch.setattr(Window, "ask_about", lambda self, working: "go on")


@pytest.fixture
def folder(tmp_path) -> Path:
    make(tmp_path / "walk", 60)
    return tmp_path


@pytest.fixture
def short():
    """A folder with a short name: the path of a socket may have only about 100 characters."""
    path = Path(tempfile.mkdtemp(prefix="polar-", dir="/tmp"))
    yield path
    shutil.rmtree(path)


def make(folder: Path, updates: int) -> None:
    g = np.random.default_rng(1)
    fake.make(folder)
    for u in range(1, updates + 1):
        fake.update(folder, u, g)


class Commands:
    """Writes down what the window wants."""

    def __init__(self):
        self.called: list[tuple[str, dict]] = []

    def do(self, name: str, given: dict):
        if name == "check":  # the window asks that by itself
            return {"robot": "", "findings": []}
        self.called.append((name, given))
        if name == "tasks":
            return {"tasks": [{"name": "pole", "file": "pole", "text": "A pole on a cart"}, {"name": "svenja", "file": "svenja", "text": "An ant"}]}
        if name == "methods":
            return {"methods": [{"name": "Table", "text": "p(a|s)", "problem": "It needs few states."}, {"name": "PPO", "text": "Small steps", "problem": ""}]}
        if name == "task":
            return {"observations": [1, 2], "actions": [1], "discrete": False, "rewards": [1], "max_steps": 100, "steps_per_second": 50, "uses_yars": True}
        if name == "slow":
            time.sleep(0.5)
        if name == "wrong":
            raise ValueError("That does not work")
        return {"run": given.get("name", ""), "what": {}}


def wait(app, until, seconds: float = 8.0) -> None:
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "it took too long"
        app.processEvents()
        time.sleep(0.005)


def opened(app, folder: Path, commands=None, door=None) -> Window:
    w = Window(folder, commands, door)
    w.resize(1200, 750)
    w.show()
    wait(app, lambda: w.run is not None)
    return w


def test_numbers_are_short():
    assert [words.number(v) for v in (0, 0.01234, -12.345, 1234, 1_234_567, None, float("nan"))] == ["0", "0.0123", "−12.3", "1,234", "1.23 M", "–", "–"]
    assert [words.axis_number(v, 2.5) for v in (2.5, 5.0)] == ["2.5", "5.0"]
    assert words.axis_number(250_000, 250_000) == "250 k"
    assert words.change_text({"rewards/sliding feet": [-0.3, -0.5], "losses/entropy/on": [True, False]}) == "Reward sliding feet −0.3 → −0.5; loss entropy switched on → off"


def test_columns_follow_a_run_that_went_back(tmp_path):
    make(tmp_path / "a", 30)
    run = RunData(tmp_path / "a")
    data = Columns(run)
    assert data.metrics.n == 30 and data.episodes.n == 240
    run.metrics.append({"update": 21, "steps": 21 * 8000, "time": 0, "values": {"return": 7}})
    data.update(run)
    assert data.metrics.n == 21 and data.last("return") == 7
    rows = list(run.episodes[:50])
    run.episodes.clear()
    run.episodes.extend([{**r} for r in rows] + [{**rows[0], "update": 30, "teacher": True, "return": 1e9}])
    data.update(run)
    assert data.episodes.n == 50 and data.episodes["return"].max() < 1e9


def test_table_grows_and_late_columns_are_empty_before():
    t = Table()
    for i in range(3000):
        t.add({"a": i} | ({"b": 1} if i > 2000 else {}))
    assert t["a"][-1] == 2999 and np.isnan(t["b"][:2001]).all() and (t["b"][2001:] == 1).all()


def test_smooth_and_thin():
    y = np.arange(1000.0)
    assert np.allclose(smooth(y, 21), y)  # a straight line stays where it is, also at the ends
    y[500] = 1e6
    x, few = thin(np.arange(1000.0), y, 100)
    assert len(x) <= 104 and few.max() == 1e6 and x[0] == 0 and x[-1] == 999


def test_warnings(tmp_path):
    make(tmp_path / "a", 100)
    run = RunData(tmp_path / "a")
    assert rules.look(Columns(run), run.method, run.config["rewards"]) == []
    for m in run.metrics:
        u, v = m["update"], m["values"]
        v["KL"], v["explained variance"] = 0.1, -0.5
        if u > 60:
            v["return"] -= 6 * (u - 60)
            v["loss: value"] = u
        if u > 90:
            v["entropy"] -= 5
            v["steps per second"] = 200
    said = " ".join(w.what for w in rules.look(Columns(run), run.method, {"forward": 1.0, "sliding feet": -0.001, "rocking body": -0.001}))
    for part in ("KL", "critic predicts worse", "stopped exploring", "falling", "decides nearly everything", "loss of the critic", "slower than usual"):
        assert part in said


def test_all_tabs_open_and_refresh(app, folder):
    w = opened(app, folder)
    for name in TABS:
        w.show_place("", name)
        app.processEvents()
        w.places[name].refresh()
        assert w.places[name].panel is not None and w.places[name].fault.isHidden(), name
    w.close()


def test_new_numbers_arrive(app, folder):
    w = opened(app, folder)
    fake.update(folder / "walk", 61, np.random.default_rng(5))
    wait(app, lambda: w.places["Learn"].panel.data.metrics.n == 61)
    w.close()


def test_a_killed_run_is_not_shown_as_learning(app, folder):
    (folder / "walk" / "runner.lock").touch()  # nobody holds it
    w = opened(app, folder)
    assert "Broke off" in w.controls.state.text() and w.controls.go.isVisible() and not w.working()
    status = json.loads((folder / "walk" / "status.json").read_text())
    (folder / "walk" / "status.json").write_text(json.dumps(status | {"state": "problem", "message": "The simulator crashed 5 times in a row."}))
    wait(app, lambda: "Problem" in w.controls.state.text())
    assert "5 times" in w.controls.message.text()
    w.close()


def test_empty_folder(app, tmp_path):
    w = Window(tmp_path, Commands())
    w.show()
    wait(app, lambda: w.pages.currentWidget() is w.welcome)
    make(tmp_path / "first", 3)
    wait(app, lambda: w.run is not None and w.pages.currentWidget() is not w.welcome)
    w.close()


def test_a_fault_in_a_panel_does_not_reach_the_window(app, folder):
    class Broken(QWidget):
        def refresh(self):
            raise KeyError("x")

    w = opened(app, folder)
    place = w.places["Policy"]
    place.panel = Broken()
    w.show_place("", "Policy")
    assert "KeyError" in place.fault.text() and not place.fault.isHidden()
    w.close()


def test_weights_are_applied_together_with_a_reason(app, folder):
    c = Commands()
    w = opened(app, folder, c)
    w.show_place("", "Task")
    app.processEvents()
    panel = w.places["Task"].panel
    edit = panel.weights["sliding feet"]
    edit.setText("-0.8")
    edit.edited.emit()
    assert panel.bar.isVisible() and "would have given" in panel.sum.text()
    w.places["Task"].refresh()
    assert edit.text() == "-0.8"  # what is typed survives new numbers
    panel.bar.why.setText("still slides")
    panel.bar._apply()
    wait(app, lambda: c.called)
    name, given = c.called[0]
    assert name == "change" and given["rewards"] == {"sliding feet": -0.8} and given["why"] == "still slides" and given["by"] == "person"
    edit.setText("nonsense")
    edit.edited.emit()
    assert not panel.bar.apply.isEnabled()
    config = json.loads((folder / "walk" / "config.json").read_text())
    config["rewards"]["sliding feet"] = -0.8
    (folder / "walk" / "config.json").write_text(json.dumps(config))
    panel._discard()
    wait(app, lambda: edit.text() == "-0.8" and not panel.bar.isVisible())
    w.leaving = True
    w.close()


def test_loss_terms(app, folder):
    c = Commands()
    w = opened(app, folder, c)
    w.show_place("", "Method")
    app.processEvents()
    panel = w.places["Method"].panel
    panel.losses["entropy"].on.click()
    panel.losses["value"].weight.setText("0.25")
    panel.losses["value"].weight.edited.emit()
    panel.bar._apply()
    wait(app, lambda: c.called)
    assert c.called[0][1]["losses"] == {"entropy": {"on": False}, "value": {"weight": 0.25}}
    w.leaving = True
    w.close()


def test_simulators_change_at_once_and_only_once(app, folder):
    c = Commands()
    w = opened(app, folder, c)
    w.controls.simulators.more.click()
    w.controls.simulators.more.click()
    wait(app, lambda: c.called)
    assert c.called == [("change", {"run": str(folder / "walk"), "by": "person", "why": "", "simulators": 4})]
    assert "4 wanted, 2 working" in w.controls.working.text()
    w.leaving = True
    w.close()


def test_new_run_offers_only_what_fits(app, tmp_path):
    c = Commands()
    w = Window(tmp_path, c)
    w.show()
    w.new_run()
    dialog = w.findChild(NewRun)
    wait(app, lambda: dialog.start.isEnabled())
    assert dialog.name.text() == "pole-1" and dialog.methods.currentItem().text() == "" and dialog.methods.currentRow() == 1
    assert dialog.methods.item(0).data(window_app.Qt.ItemDataRole.UserRole + 3) == "It needs few states."
    dialog._make(True)
    wait(app, lambda: [n for n, _ in c.called][-1] == "start")
    given = next(g for n, g in c.called if n == "new_run")
    assert given == {"task": "pole", "method": "PPO", "name": "pole-1", "simulators": 2, "seed": 1, "until": 10_000_000}
    w.close()


def test_closing_asks_while_a_run_is_going_on(app, folder, monkeypatch):
    c = Commands()
    w = opened(app, folder, c)
    monkeypatch.setattr(w, "ask_about", lambda working: "cancel")
    w.close()
    assert w.isVisible()
    monkeypatch.setattr(w, "ask_about", lambda working: "stop")
    w.close()
    wait(app, lambda: not w.isVisible())
    assert [n for n, _ in c.called] == ["stop"]


# The door


def ask(app, path: Path, *lines: bytes) -> list[dict]:
    """Asks from another thread, as another program would, while the window goes on."""
    out: list[dict] = []

    def work():
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(10)
            s.connect(str(path))
            answers = s.makefile("rb")
            for line in lines:
                s.sendall(line + b"\n")
                out.append(json.loads(answers.readline()))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    wait(app, lambda: not thread.is_alive(), 15)
    return out


def test_door(app, folder, short):
    c = Commands()
    path = short / "home" / "window.sock"
    w = opened(app, folder, c, path)
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700 and stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0
    shown, picture, wrong, broken, unknown = ask(app, path, b'{"do": "show", "with": {"run": "walk", "tab": "task"}}', b'{"do": "picture", "with": {"tab": "Learn"}}',
                                                 b'{"do": "wrong"}', b"nonsense", b'{"do": "show", "with": {"tab": "Nothing"}}')
    assert shown["done"] == {"run": "walk", "tab": "Task"}
    assert picture["done"]["picture"].startswith("iVBORw0KGgo") and w.tabs.tabText(w.tabs.currentIndex()) == "Task"
    assert wrong == {"problem": "That does not work"} and "problem" in broken and "There is no tab" in unknown["problem"]

    second = Door(path, lambda *_: None)
    assert not second.open
    second.close()
    assert ask(app, path, b'{"do": "show"}')[0]["done"]["run"] == "walk"  # the first one still has it
    w.leaving = True
    w.close()
    assert not path.exists()
    third = Door(path, lambda *_: None)
    assert third.open
    third.close()


def test_a_long_command_does_not_block_the_window(app, folder, short):
    w = opened(app, folder, Commands(), short / "window.sock")
    longest, last = 0.0, time.monotonic()
    done: list = []
    threading.Thread(target=lambda: done.append(_plain_ask(short / "window.sock", b'{"do": "slow"}')), daemon=True).start()
    while not done:
        app.processEvents()
        now = time.monotonic()
        longest, last = max(longest, now - last), now
        time.sleep(0.002)
    assert "done" in done[0] and longest < 0.3
    w.leaving = True
    w.close()


def _plain_ask(path: Path, line: bytes) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(10)
        s.connect(str(path))
        s.sendall(line + b"\n")
        return json.loads(s.makefile("rb").readline())


def test_a_signal_closes_the_window_without_a_question_and_the_run_goes_on(tmp_path):
    from polar.commands import Commands

    home = Path(tempfile.mkdtemp(prefix="polar", dir="/tmp"))  # short, because of the socket in it
    c = Commands(tmp_path)
    c.new_run("pole", name="p", until=100_000_000, start=True)
    window = subprocess.Popen([sys.executable, "-m", "polar.window.app", str(tmp_path)], env=os.environ | {"QT_QPA_PLATFORM": "offscreen", "HOME": str(home)}, stderr=subprocess.DEVNULL)
    try:
        for _ in range(150):
            if (home / ".polar" / "window.sock").exists() and c.status("p")["state"] == "running":
                break
            time.sleep(0.1)
        time.sleep(1.5)  # the window has seen that it is learning
        window.terminate()
        assert window.wait(8) == 0
        assert c.status("p")["state"] == "running"
    finally:
        window.kill()
        c.stop("p")
        shutil.rmtree(home)


def test_tests_without_exploration_are_shown(app, folder):
    from polar.window.compare_panel import ComparePanel
    from polar.window.learn_panel import LearnPanel

    run = RunData(next(p for p in sorted(folder.iterdir()) if (p / "metrics.jsonl").exists()))
    names = [n for n in run.metrics[-1]["values"] if n.startswith("measure: ")]
    rows = [{"update": m["update"], "steps": m["steps"], "time": m["time"], "ends": {}, "episodes": 5, "values": {"return": 100.0 + k, **{n: 0.5 for n in names}}} for k, m in enumerate(run.metrics[::10])]
    (run.folder / "tests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    run = RunData(run.folder)
    x, y = Columns(run).curve("test: return", "update")
    assert list(y) == [r["values"]["return"] for r in rows] and list(x) == [r["update"] for r in rows]
    assert "test: return" in Columns(run).names and "steps" not in Columns(run).names
    panel = LearnPanel()
    panel.resize(1200, 800)
    panel.show()
    panel.show_run(run)
    app.processEvents()
    curves = [c for c in panel.curves if c.key == "return"]
    assert any(part[0] == "test: return" for part in curves[0].parts)
    compare = ComparePanel(folder)
    compare.show_run(run)
    app.processEvents()


def test_options_of_a_run_can_be_set(app, folder):
    from polar.window.method_panel import MethodPanel

    class Told:
        def change(self, owner, run, what, why="", **_):
            self.what = what

    told, run = Told(), RunData(next(p for p in sorted(folder.iterdir()) if (p / "task.json").exists()))
    panel = MethodPanel(told)
    panel.show_run(run)
    one = panel.options.rows["test_every"]
    assert one.read() == (0, "")
    one.field.set(25)
    panel._apply("because")
    assert told.what == {"options": {"test_every": 25}}
