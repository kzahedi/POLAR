"""New runs from old ones: like another run, from a policy that was learned, and one after the other."""

import json
import os
import shutil
import signal

import numpy as np
import pytest

from polar.commands import Commands
from polar.policy import Policy
from polar.run.folder import Problem, append, read_json
from stubs import TASK, kill_all, status, wait_for

SMALL = {"steps_per_update": 2000}
# Eight joints that have to follow eight numbers exactly. One wrong step ends it, so a policy that is spoiled shows at once.
JOINTS = '''
import numpy as np
from polar.api import Channel, Setting
from polar.task import Task, end, measure, observation, reward

class Joints(Task):
    """Eight joints follow eight slow rhythms."""
    name = "Joints"
    seconds = 4
    steps_per_second = 50
    settings = (Setting("speed", "number", 1.0, "How fast", 0.1, 10, live=False), Setting("kind", "choice", "a", "Which", choices=("a", "b")))
    actions = [Channel(f"joint {i}") for i in range(8)]

    def begin(self):
        self.at, self.off, self.missed = self.rng.uniform(0, 6.28, 8), 0.0, 0.0

    def where(self):
        return 0.8 * np.sin(self.at + self.speed * self.time)

    def move(self, what):
        self.off = float(np.abs(what - self.where()).max())
        self.missed += self.off

    @reward(1.0)
    def close(self):
        return max(0.0, 1 - 3 * self.off)

    @reward(-0.1)
    def far(self):
        return self.off

    @measure(0, 1)
    def miss(self):
        return self.missed / max(1, self.steps)

    @end
    def lost(self):
        return self.off > 0.45 and self.steps > 5

    def teacher(self):
        return self.where()
''' + "".join(f'''
    @observation(-1, 1)
    def number_{i}(self):
        return float(self.where()[{i}])
''' for i in range(8))


@pytest.fixture
def c(tmp_path):
    commands = Commands(tmp_path / "runs")
    yield commands
    kill_all(commands)


@pytest.fixture(scope="module")
def there(tmp_path_factory):
    """Runs that have learned something, which the tests only look at or copy."""
    folder = tmp_path_factory.mktemp("there")
    (folder / "joints.py").write_text(JOINTS)
    c = Commands(folder / "runs")
    c.new_run(str(folder / "joints.py"), name="joints 1", settings=SMALL | {"pretrain_steps": 4000, "spread_after_teacher": 0.03, "spread_lowest": 0.01}, losses={"entropy": 0}, task_settings={"speed": 2.0}, until=60_000, seed=4, options={"test_every": 5}, start=True)
    c.new_run("pole", method="Q-table", name="table", until=60_000, start=True)
    for run in ("joints 1", "table"):
        wait_for(lambda: c.status(run)["state"] == "finished", 120, run)
    return c


@pytest.fixture
def mine(there, tmp_path):
    """Copies of them that a test may change."""
    shutil.copytree(there.folder, tmp_path / "runs")
    commands = Commands(tmp_path / "runs")
    yield commands
    kill_all(commands)


def config(c, run):
    return read_json(c.folder / run / "config.json")


def lines(c, run, name):
    path = c.folder / run / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def edit(c, run, file="config", /, **new):
    path = c.folder / run / f"{file}.json"
    path.write_text(json.dumps(read_json(path) | new))


# ---- Like another run


def test_like_takes_everything_and_remembers(c, tmp_path):
    (tmp_path / "joints.py").write_text(JOINTS)
    own = tmp_path / "quiet.py"
    own.write_text("def loss(batch):\n    return (batch.means ** 2).mean()\n")
    c.new_run(str(tmp_path / "joints.py"), name="walk-7", settings=SMALL | {"clip": 0.3}, losses={"entropy": 0.02, "beyond the range": False}, rewards={"far": -0.7}, task_settings={"speed": 3, "kind": "b"}, simulators=3, seed=9, until=123_000, options={"test_every": 12})
    c.add_loss(str(own), "walk-7", weight=0.3)
    made = c.new_run(like="walk-7")
    a, b = config(c, "walk-7"), config(c, "walk-8")
    assert made["run"] == "walk-8" and made["like"] == "walk-7" and "notes" not in made
    assert {k: v for k, v in b.items() if k not in ("created", "like")} == {k: v for k, v in a.items() if k != "created"}
    assert b["losses"]["quiet"] == {"weight": 0.3, "on": True, "file": str(own.resolve())}
    assert lines(c, "walk-8", "changes")[0]["what"] == {"like": [None, "walk-7"]}
    c.new_run(like="walk-7", name="other", losses={"quiet": 0.1}, rewards={"far": -1}, task_settings={"kind": "a"}, settings={"clip": 0.1}, simulators=1, seed=2, by="claude")
    (line,) = lines(c, "other", "changes")
    assert line["by"] == "claude" and line["what"] == {"like": [None, "walk-7"], "settings/clip": [0.3, 0.1], "task/kind": ["b", "a"], "rewards/far": [-0.7, -1], "losses/quiet/weight": [0.3, 0.1], "simulators": [3, 1], "seed": [9, 2]}
    c.start("walk-8")
    assert wait_for(lambda: c.status("walk-8")["last"].get("loss: quiet"))
    own.unlink()
    assert "gone" in c.new_run(like="walk-7")["notes"][0] and "quiet" not in config(c, "walk-9")["losses"]


def test_what_an_older_run_does_not_know_stays_as_it_was(mine):
    """A missing option, setting, loss term and reward term, a setting whose standard was another one then, and one that is gone today."""
    old, method, task = config(mine, "joints 1"), read_json(mine.folder / "joints 1/method.json"), read_json(mine.folder / "joints 1/task.json")
    del old["options"], old["method"]["settings"]["clip"], old["method"]["settings"]["spread_memory"], old["losses"]["beyond the range"], old["rewards"]["far"], old["task"]["settings"]["kind"]
    old["method"]["settings"]["magic"] = 1
    next(s for s in method["settings"] if s["name"] == "clip")["standard"] = 0.35  # what it learned with
    method["settings"] = [s for s in method["settings"] if s["name"] != "spread_memory"]
    method["losses"] = [t for t in method["losses"] if t["name"] != "beyond the range"]
    task["rewards"] = [t for t in task["rewards"] if t["name"] != "far"]
    (mine.folder / "joints 1/config.json").write_text(json.dumps(old))
    edit(mine, "joints 1", "method", **method)
    edit(mine, "joints 1", "task", **task)
    made = mine.new_run(like="joints 1", name="n")
    new = config(mine, "n")
    assert new["options"] == {"test_every": 0, "stop_when_level": False}
    assert new["method"]["settings"]["clip"] == 0.35 and new["method"]["settings"]["spread_memory"] == 0
    assert new["losses"]["beyond the range"]["on"] is False and new["rewards"]["far"] == 0 and new["task"]["settings"]["kind"] == "a"
    said = " ".join(made["notes"])
    assert all(n in said for n in ("magic", "spread_memory", "far")) and "clip" not in said


def test_shared_sides_were_not_there_before():
    from polar.begin import _carry
    from polar.methods import method
    from polar.task import describe, load_task

    items = method("PPO").describe(describe(load_task("svenja")))["settings"]
    symmetric = [s for s in items if s["name"] == "symmetric"]
    assert symmetric and symmetric[0]["standard"] is True
    assert _carry("setting", {}, symmetric, "old", []) == {"symmetric": False} and _carry("setting", {"symmetric": True}, symmetric, "old", []) == {"symmetric": True}


def test_like_uses_the_task_file_of_the_present_state(c, tmp_path):
    file = tmp_path / "follow.py"
    file.write_text(TASK)
    c.new_run(str(file), name="a", settings=SMALL)
    assert "notes" not in c.new_run(like="a", name="same") and config(c, "same")["task"]["file"] == str(file.resolve())
    file.write_text(TASK.replace("1 - self.miss", "5 - self.miss"))
    made = c.new_run(like="a", name="b")
    assert "was changed" in made["notes"][0] and (c.folder / "b" / "task.py").read_text() == TASK
    assert config(c, "b")["task"]["file"] == str((c.folder / "b" / "task.py").resolve())  # its own, not that of the other run
    file.unlink()
    c.new_run(like="b", name="c")  # like one that has only its copy
    assert config(c, "c")["task"]["file"] == str((c.folder / "c" / "task.py").resolve())
    c.start("c")
    wait_for(lambda: status(c, "c")["update"] >= 1)
    c.stop("c")
    assert not list((c.folder / "c").glob("task until*"))


def test_like_says_what_does_not_go(there):
    for given, says in ((dict(like="nobody"), "no run"), (dict(), "needs a task"), (dict(like="table", method="PPO"), "learns with Q-table"), (dict(like="table", exploration=1.0), "did not begin with a policy"), (dict(task="pole", exploration=1.0), "setting of the method")):
        with pytest.raises(Problem, match=says):
            there.new_run(name="x", **given)
    assert not (there.folder / "x").exists()


# ---- From a policy


def test_a_run_from_a_policy_is_as_good_from_the_first_update_on(mine):
    """Also with other rewards, which the critic of the policy does not know."""
    before = mine.test_policy("joints 1", "best", episodes=5)["mean"]
    assert before["length"] == 200
    source = Policy.load(mine.folder / "joints 1/policies/best.npz")
    for name, more in (("same", {}), ("rewards", {"rewards": {"close": 0.2, "far": -4}})):
        made = mine.new_run(like="joints 1", name=name, from_run="joints 1", until=16_000, options={"test_every": 1}, start=True, **more)
        assert made["from"]["update"] == source.version and made["from"]["policy"] == "best"
        assert config(mine, name)["method"]["settings"]["pretrain_steps"] == 0
        wait_for(lambda: status(mine, name)["state"] == "finished", 120)
        first = Policy.load(mine.folder / name / "policies/00000000.npz")
        assert all(np.allclose(a, b, atol=1e-6) for x, y in zip(first.layers(), source.layers()) for a, b in zip(x, y))
        assert first.spread == pytest.approx(source.spread) and first.mean_seen == pytest.approx(source.mean_seen, abs=1e-6)
        tests = lines(mine, name, "tests")
        assert tests[0]["update"] == 0 and len(tests) >= 5  # one is left out if the next update is quicker
        assert all(t["values"]["episode length"] == 200 and t["values"]["measure: miss"] < before["measures"]["miss"] + 0.05 for t in tests)
        assert max(m["values"]["KL"] for m in lines(mine, name, "metrics")) > 0, "in the end it does learn"
        assert not any(e.get("teacher") for e in lines(mine, name, "episodes"))
    assert any("begins with" in x["what"] for x in lines(mine, "same", "changes"))


def test_the_policy_of_a_table(mine):
    last = Policy.load(mine.folder / "table/policies/last.npz")
    mine.new_run("pole", method="Q-table", name="t", from_run="table", from_policy="last", until=2_000, start=True)
    wait_for(lambda: status(mine, "t")["state"] == "finished", 60)
    first = Policy.load(mine.folder / "t/policies/00000000.npz")
    assert first.table() == pytest.approx(last.table(), abs=0.02)
    mine.new_run("pole", method="Q-table", name="hot", from_run="table", exploration=1.5)
    assert config(mine, "hot")["method"]["settings"]["temperature_start"] == 1.5


def test_what_a_policy_brings_along(mine):
    task = config(mine, "joints 1")["task"]["file"]
    made = mine.new_run(task, name="n", from_run="joints 1", from_policy="10", exploration=0.02)
    new = config(mine, "n")
    assert new["task"]["settings"]["speed"] == 2.0 and new["from"]["exploration"] == 0.02 and new["from"]["steps"] == 20_000 and made["from"]["update"] == 10
    assert new["method"]["settings"]["spread_lowest"] < 0.02  # else the first update would raise it
    shutil.rmtree(mine.folder / "joints 1")  # the new run has its own copy
    mine.new_run(like="n", name="m", settings={"clip": 0.1})
    assert config(mine, "m")["from"] == new["from"]
    mine.new_run(like="n", name="empty", from_run="")
    assert "from" not in config(mine, "empty") and not (mine.folder / "empty/start.npz").exists()
    mine.start("m")
    wait_for(lambda: status(mine, "m")["update"] >= 1)
    mine.stop("m")
    assert Policy.load(mine.folder / "m/policies/00000000.npz").spread == pytest.approx(0.02)
    assert "update 10 of joints 1" in " ".join(mine.log("m")["messages"])


def test_a_policy_that_does_not_fit_is_refused(mine, tmp_path):
    task = config(mine, "joints 1")["task"]["file"]
    fewer = tmp_path / "fewer.py"
    fewer.write_text(JOINTS.replace("def number_7", "def something_else"))
    for given, says in (
        (dict(task=task, settings={"policy_layers": "32"}), 'hidden layers 64 64, but "policy_layers" is 32'),
        (dict(task=task, settings={"activation": "relu"}), "use tanh"),
        (dict(task=task, settings={"normalise": False}), '"normalise" has to be on'),
        (dict(task=str(fewer)), "8 inputs and this task has 8: only the policy has number 7; only the task has something else"),
        (dict(task="pole"), "inputs"),
        (dict(task=task, method="SAC"), "learned with PPO"),
        (dict(task=task, from_policy="12345"), 'no policy "12345"'),
        (dict(task=task, settings={"pretrain_steps": 1000}), "either with a policy or by copying"),
        (dict(task=task, exploration=-1), "at least"),
    ):
        with pytest.raises(Problem) as e:
            mine.new_run(name="x", from_run="joints 1", **given)
        assert says in str(e.value), str(e.value)
    assert not (mine.folder / "x").exists()
    mine.new_run(task, name="x", from_run="joints 1")
    with pytest.raises(Problem, match="hidden layers"):
        mine.change("x", settings={"policy_layers": "32"})


# ---- One after the other


@pytest.fixture
def slow(c, tmp_path):
    """a works slowly, b and d are prepared."""
    file = tmp_path / "follow.py"
    file.write_text(TASK)
    for name in ("a", "b", "d"):
        c.new_run(str(file), name=name, settings={"steps_per_update": 500, "pretrain_steps": 0}, simulators=1, until=2_000)
    (tmp_path / "slow").touch()
    c.change("a", until=100_000_000)
    c.start("a")
    return c


def order(c):
    return [(q["run"], q["after"]) for q in c.queue()["queue"]]


def test_a_run_begins_when_the_one_before_has_finished(slow, tmp_path):
    c = slow
    assert c.start_after("b", "a", by="claude", why="next")["after"] == "a"
    assert c.new_run(like="b", name="e", after="a", start=True)["state"] == "stopped"
    assert order(c) == [("b", "a"), ("e", "b")]
    assert lines(c, "a", "changes")[-1]["what"] == {"next": [None, "b"]} and lines(c, "a", "changes")[-1]["by"] == "claude"
    for given, says in ((("a", "b"), "working already"), (("b", "e"), "already begins after"), (("b", "b"), "itself"), (("d", ""), "does not wait")):
        with pytest.raises(Problem, match=says):
            c.start_after(*given)
    c.start_after("d", "a")
    assert order(c) == [("b", "a"), ("e", "b"), ("d", "e")]
    c.start_after("b", "")  # in the middle: the others move up
    assert order(c) == [("e", "a"), ("d", "e")]
    c.start_after("b", "e")
    assert order(c) == [("e", "a"), ("d", "e"), ("b", "d")]
    most = 0
    (tmp_path / "slow").unlink()
    c.change("a", until=c.status("a")["steps"] + 2_000)

    def done():
        nonlocal most
        states = {n: status(c, n)["state"] for n in "abde"}
        most = max(most, sum(s in ("starting", "running") for s in states.values()))
        return all(s == "finished" for s in states.values())

    wait_for(done, 90)
    assert most == 1 and order(c) == [] and not any(config(c, n).get("next") for n in "abde")
    began = [c.log(n)["messages"][0][:19] for n in "aedb"]
    assert began == sorted(began)
    with pytest.raises(Problem, match="has finished already"):
        c.new_run(like="b", name="late", after="a")
    assert not (c.folder / "late").exists()


def test_after_a_stop_or_a_problem_the_next_one_waits(slow, tmp_path):
    c = slow
    c.start_after("b", "a")
    assert "b waits until this run has gone on and finished" in c.stop("a")["message"]
    assert status(c, "b")["state"] == "stopped" and order(c) == [("b", "a")]
    c.start("a")
    (tmp_path / "crash").touch()
    s = wait_for(lambda: (s := status(c, "a"))["state"] == "problem" and s, 40)
    assert "the leg fell off" in s["message"] and "b waits" in s["message"] and status(c, "b")["steps"] == 0
    (tmp_path / "crash").unlink()
    c.start("a")
    os.kill(status(c, "a")["pid"], signal.SIGKILL)
    wait_for(lambda: c.status("a")["state"] == "stopped")
    assert order(c) == [("b", "a")] and c.queue()["queue"][0]["state"] == "stopped"
    c.start_after("b")  # taken back while the first one rests
    assert order(c) == []


def test_one_that_is_done_already_is_passed_over(slow, tmp_path):
    c = slow
    c.start_after("b", "a")
    c.start_after("d", "a")
    (tmp_path / "slow").unlink()
    c.start("b")  # by hand, before its turn
    wait_for(lambda: status(c, "d")["state"] == "finished", 60)  # b has finished, and d followed b
    c.change("a", until=c.status("a")["steps"] + 1_000)
    wait_for(lambda: status(c, "a")["state"] == "finished", 60)
    wait_for(lambda: "next" not in config(c, "a"))
    assert "has done all its steps" in " ".join(c.log("a")["messages"])


def test_an_older_runner_is_asked_in_vain(c, monkeypatch):
    c.new_run("pole", name="a")
    c.new_run("pole", name="b")
    edit(c, "a", "status", state="running")
    monkeypatch.setattr("polar.begin.true_status", lambda p: read_json(p / "status.json"))

    def send(folder, do, given=None, seconds=0):
        raise Problem(f'"{do}" is not known here')

    monkeypatch.setattr(c, "_send", send)
    with pytest.raises(Problem, match="older POLAR"):
        c.start_after("b", "a")


# ---- In the terminal


def test_in_the_terminal(mine, monkeypatch, capsys):
    from polar import commands
    from polar.__main__ import main

    monkeypatch.setattr(commands, "runs_folder", lambda: mine.folder)
    assert main(["new", "--like", "joints 1", "--from", "joints 1", "--policy", "last", "--exploration", "0.02", "--name", "one"]) == 0
    assert config(mine, "one")["from"]["policy"] == "last"
    assert main(["new", "--like", "one", "--after", "one"]) == 0 and "one-2" in capsys.readouterr().out
    main(["queue"])
    assert "one-2 begins when one has finished" in capsys.readouterr().out
    main(["after", "one-2"])
    assert "No run waits" in capsys.readouterr().out
    assert main(["new"]) == 1
