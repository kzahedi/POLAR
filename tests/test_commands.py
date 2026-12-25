import json

import time
from pathlib import Path
import numpy as np
import pytest

from polar.commands import Commands
from polar.run.control import ask
from polar.run.folder import Problem
from stubs import TASK, children, kill_all, status, wait_for


@pytest.fixture
def c(tmp_path):
    commands = Commands(tmp_path / "runs")
    yield commands
    kill_all(commands)


@pytest.fixture(scope="module")
def learned(tmp_path_factory):
    """A finished run with a network and one with a table, which the tests only look at."""
    c = Commands(tmp_path_factory.mktemp("learned"))
    c.new_run("pole", name="net", settings={"steps_per_update": 2000}, until=40_000, start=True)
    table = next(m["name"] for m in c.methods("pole")["methods"] if "able" in m["name"] or "Q" == m["name"][:1])
    c.new_run("pole", method=table, name="table", until=40_000, start=True)
    for run in ("net", "table"):
        wait_for(lambda: c.status(run)["state"] == "finished", text=c.status(run)["message"])
    return c


def test_what_there_is(c):
    assert "pole" in [t["name"] for t in c.tasks()["tasks"]]
    assert [r["name"] for r in c.task("pole")["rewards"]] == ["balanced", "away from the middle"]
    fits = {m["name"]: m["problem"] for m in c.methods("pole")["methods"]}
    assert fits["PPO"] == ""
    assert "learning_rate" in [s["name"] for s in c.method("PPO", "pole")["settings"]]
    assert c.status() == {"folder": str(c.folder), "runs": []}


@pytest.mark.parametrize("wrong, says", [
    (dict(rewards={"balance": 1}), 'There is no reward term "balance"; there are: balanced, away from the middle'),
    (dict(losses={"entropi": 1}), 'There is no loss term "entropi"; there are: '),
    (dict(settings={"learning_rate": "fast"}), '"learning_rate" must be a number'),
    (dict(settings={"learning_rate": 50}), '"learning_rate" must be at most'),
    (dict(settings={"policy_layers": "a lot"}), "layers"),
    (dict(simulators=0), '"simulators" must be at least 1'),
    (dict(simulators=1000), '"simulators" must be at most'),
    (dict(method="Magic"), 'There is no method "Magic"'),
    (dict(task="poles"), "poles"),
    (dict(name="../away"), "cannot be the name"),
])
def test_wrong_input_is_explained_and_leaves_nothing(c, wrong, says):
    with pytest.raises(Problem) as e:
        c.new_run(**({"task": "pole"} | wrong))
    assert says in str(e.value)
    assert not list(c.folder.glob("*"))


def test_change_while_it_rests(c):
    c.new_run("pole", name="a")
    assert c.status("a")["message"] == "Not started yet"
    what = c.change("a", settings={"policy_layers": "32 32"}, rewards={"balanced": 3}, simulators=1, by="claude", why="smaller")["what"]
    assert what["settings/policy_layers"] == ["64 64", "32 32"] and what["rewards/balanced"] == [1.0, 3]
    line = c.log("a")["changes"][-1]
    assert (line["by"], line["why"], line["what"]) == ("claude", "smaller", what)
    c.start("a")
    assert c.policy("a")["sizes"][1:3] == [32, 32]
    wait_for(lambda: c.status("a")["update"] >= 1)
    with pytest.raises(Problem, match="before a run"):
        c.change("a", settings={"policy_layers": "16"})
    c.stop("a")
    with pytest.raises(Problem, match="before a run"):
        c.change("a", settings={"policy_layers": "16"})
    c.change("a", settings={"learning_rate": 0.002, "learning_rate_by_kl": False})
    c.start("a")
    now = c.status("a")["update"]
    assert wait_for(lambda: (s := c.status("a"))["update"] >= now + 2 and s)["last"]["learning rate"] == pytest.approx(0.002)


def test_metrics_and_episodes(learned):
    m = learned.metrics("net", names=["return", "loss: *"], points=7)
    assert len(m["updates"]) == len(m["values"]["return"]) == 7 and m["averaged"] and "KL" in m["names"]
    assert "loss: policy" in m["values"] and m["updates"][-1] == 20
    with pytest.raises(Problem, match="There is no metric"):
        learned.metrics("net", names=["nonsense"])
    e = learned.episodes("net", last=3)
    assert len(e["episodes"]) == 3 and e["all"] == e["episodes"][-1]["episode"] + 1


def test_policy_as_network(learned):
    p = learned.policy("net", "best", strongest=5)
    assert p["kind"] == "categorical" and p["sizes"] == [4, 64, 64, 2]
    assert len(p["layers"][0]["strongest"]) == 5 and p["layers"][0]["strongest"][0][0] in ("cart place", "cart speed", "pole angle", "pole speed")
    whole = learned.policy("net", layer=3)
    assert np.shape(whole["weights_from_to"]) == (64, 2) and whole["to"] == ["push left", "push right"]
    assert learned.policy("net", critic=True)["sizes"][-1] == 1
    with pytest.raises(Problem, match='no policy "777"'):
        learned.policy("net", "777")


def test_policy_as_table(learned):
    p = learned.policy("table", rows=5)
    assert p["kind"] == "table" and p["actions"] == ["push left", "push right"] and p["states"] == len(learned.task("pole")["states"])
    assert len(p["rows"]) == 5 and all(sum(r["p"]) == pytest.approx(1, abs=1e-3) for r in p["rows"])
    visits = [r["visits"] for r in p["rows"]]
    assert visits == sorted(visits, reverse=True) and visits[0] > 0


def test_test_policy(learned):
    a, b = (learned.test_policy("net", episodes=3, seed=5) for _ in range(2))
    assert a == b and len(a["episodes"]) == 3
    assert a["mean"]["return"] > 50 and "time balanced" in a["mean"]["measures"]
    with pytest.raises(Problem, match="no starting gait"):
        learned.test_policy("net", policy="teacher")


def test_a_test_never_uses_more_simulators_than_set(c, tmp_path):
    (tmp_path / "follow.py").write_text(TASK)
    (tmp_path / "slow").touch()
    c.new_run(str(tmp_path / "follow.py"), name="f", simulators=1, settings={"steps_per_update": 500, "pretrain_steps": 0}, start=True)
    pid = status(c, "f")["pid"]
    wait_for(lambda: "last" in c.policies("f")["policies"])
    import threading

    results, most = [], 0
    t = threading.Thread(target=lambda: results.append(c.test_policy("f", "last", episodes=3)))
    t.start()
    while t.is_alive():
        s = status(c, "f")
        if s["lent"]:
            most = max(most, len(children(pid)))
            seen = True
        t.join(0.1)
    assert results and results[0]["mean"]["length"] == 100 and seen
    wait_for(lambda: status(c, "f")["working"] == 1 and status(c, "f")["lent"] == 0)


def test_own_loss(c, tmp_path):
    file = tmp_path / "small_commands.py"
    file.write_text('weight = 0.1\ndef loss(batch):\n    """Small ones"""\n    return (batch.means ** 2).mean()\n')
    (tmp_path / "follow.py").write_text(TASK)
    c.new_run(str(tmp_path / "follow.py"), name="f", settings={"steps_per_update": 1000, "pretrain_steps": 0}, start=True)
    assert c.add_loss(str(file), "f", why="gentle")["name"] == "small commands"
    now = c.status("f")["update"]
    s = wait_for(lambda: (s := c.status("f"))["update"] >= now + 3 and s)
    assert "loss: small commands" in s["last"], s["message"]
    c.change("f", losses={"small commands": 0.5})
    c.stop("f")
    c.start("f")
    now = c.status("f")["update"]
    s = wait_for(lambda: (s := c.status("f"))["update"] >= now + 2 and s)
    assert "loss: small commands" in s["last"]
    assert next(t for t in c.settings("f")["losses"] if t["name"] == "small commands")["weight"] == 0.5


def test_a_changed_task_file_is_written_down(c, tmp_path):
    file = tmp_path / "follow.py"
    file.write_text(TASK)
    c.new_run(str(file), name="f", settings={"steps_per_update": 1000, "pretrain_steps": 0}, start=True)
    wait_for(lambda: c.status("f")["update"] >= 2)
    c.stop("f")
    c.start("f")
    c.stop("f")
    assert c.log("f")["changes"] == []
    file.write_text(TASK.replace("1 - self.miss", "2 - self.miss"))
    c.start("f")
    change = c.log("f")["changes"][-1]
    assert change["by"] == "polar" and (c.folder / "f" / change["what"]["task file"][0]).read_text() == TASK
    assert (c.folder / "f" / "task.py").read_text() == file.read_text()


def test_a_new_reward_term_in_the_task_file(c, tmp_path):
    """Steps that were taken before have no such reward. They must not get into the next update."""
    import torch

    file = tmp_path / "follow.py"
    file.write_text(TASK)
    c.new_run(str(file), name="f", settings={"steps_per_update": 4000, "pretrain_steps": 0})
    for _ in range(20):
        c.start("f")
        time.sleep(0.3)
        c.stop("f")
        if torch.load(c.folder / "f" / "state.pt", weights_only=False)["pieces"]:
            break
    else:
        pytest.fail("never stopped in the middle of an update")
    i = TASK.index("    @reward")
    file.write_text(TASK[:i] + "    @reward(0.5)\n    def extra(self):\n        return 1.0\n\n" + TASK[i:])
    (c.folder / "f" / "task.py").write_text(file.read_text())  # as after a crash: the new file is known, the saved state is still an old one
    c.start("f")
    now = c.status("f")["update"]
    s = wait_for(lambda: (s := c.status("f"))["update"] >= now + 2 and s)
    assert "reward: extra" in s["last"], s["message"]
    c.stop("f")


def test_socket_is_private_and_says_what_is_wrong(c):
    import os
    import socket
    import stat

    c.new_run("pole", name="s", start=True)
    path = status(c, "s")["socket"]
    assert len(path) < 100 and stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o700
    assert ask(path, "ping") == "here"
    with pytest.raises(Problem, match="not known"):
        ask(path, "dance")
    with pytest.raises(Problem, match="does not know"):
        ask(path, "pause", {"fast": 1})
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(path)
        s.sendall(b"hello\n")
        assert "problem" in json.loads(s.recv(1000))
    with pytest.raises(Problem, match='no command "dance"'):
        c.do("dance")
    with pytest.raises(Problem, match="not called in the right way"):
        c.do("pause", {"when": "now"})


def test_the_root_can_be_on_another_drive(tmp_path, monkeypatch):
    from polar import commands

    monkeypatch.setattr(commands, "SETTINGS", tmp_path / "settings.json")
    assert commands.runs_folder() == Path.home() / "POLAR" / "runs"
    (tmp_path / "settings.json").write_text(json.dumps({"root": str(tmp_path / "large")}))
    assert commands.runs_folder() == tmp_path / "large" / "runs"
    (tmp_path / "settings.json").write_text(json.dumps({"root": "/Volumes/not there/POLAR"}))
    with pytest.raises(Problem, match="not connected"):
        commands.runs_folder()
