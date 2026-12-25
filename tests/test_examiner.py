"""Tests without exploration while a run learns, the end when it has levelled off, and several random starts."""

import json
import subprocess
import sys

import numpy as np
import pytest

from polar import progress
from polar.commands import Commands
from polar.rundata import RunData
from polar.run.folder import Problem, append, read_json
from polar.run.runner import Best
from stubs import TASK, children, is_there, kill_all, status, wait_for

SMALL = {"steps_per_update": 2000}


@pytest.fixture
def c(tmp_path):
    commands = Commands(tmp_path / "runs")
    yield commands
    kill_all(commands)


@pytest.fixture
def follow(tmp_path):
    file = tmp_path / "follow.py"
    file.write_text(TASK)
    return str(file)


def results(c, run):
    return RunData(c.folder / run).tests


def test_level_only_when_it_has_stopped_growing():
    x = np.arange(1, 1001)
    assert progress.level(x, x * 1.0) is None
    flat = progress.level(x, np.minimum(x, 300) * 1.0)
    assert flat and flat["before"] == flat["now"] == 300
    assert progress.level(x, np.minimum(x, 300) * 1.0, since=700) is None, "too early after a change"
    assert progress.level(x[:300], np.ones(300)) is None, "too early after the start"
    assert progress.level(x, np.where(x < 800, 100.0, 50.0)), "worse is no progress either"
    assert progress.level(x, x * 1.0 - 5000) is None, "growing below zero is progress too"
    assert progress.level([], []) is None


def test_only_changes_of_the_learning_count():
    changes = [{"update": 5, "what": {"rewards/close": [1, 2]}}, {"update": 9, "what": {"simulators": [1, 2], "until": [1, 2], "options/test_every": [0, 5]}}, {"update": 12, "what": {"deleted/recordings": 3}}]
    assert progress.last_change(changes) == 5


def test_best_is_chosen_by_tests_as_soon_as_there_are_any():
    best, one = Best(), np.ones(1)
    assert best.add(1, "p", np.full((25, 1), 9.0), one) == "p"
    assert best.add_test(5, np.array([4.0]), 5, one), "the first test counts, although training looked better"
    assert best.add(6, "q", np.full((25, 1), 99.0), one) is None
    assert not best.add_test(10, np.array([3.0]), 5, one)
    assert best.add_test(15, np.array([5.0]), 5, one)
    assert best.to_json(one) == {"update": 15, "return": 5.0, "episodes": 5, "tested": True}


def test_a_run_tests_itself_and_at_its_end(c, follow):
    c.new_run(follow, name="f", settings=SMALL, simulators=2, until=24_000, options={"test_every": 5}, start=True)
    wait_for(lambda: status(c, "f")["state"] == "finished", 60)
    found = results(c, "f")
    assert found[-1]["update"] == status(c, "f")["update"] == 12, "the last policy is tested too"
    assert len({t["update"] for t in found}) == len(found)
    one = found[0]
    assert one["episodes"] == 5 and sum(one["ends"].values()) == 5 and one["values"]["episode length"] == 100
    assert one["values"]["return"] == pytest.approx(one["values"]["reward: close"]) and "measure: average miss" in one["values"]
    best = status(c, "f")["best"]
    assert best["tested"] and best["return"] == pytest.approx(max(t["values"]["return"] for t in found))
    said = c.tests("f")
    assert said["every"] == 5 and said["all"] == len(found)


def test_the_learning_never_sees_the_steps_of_tests(c, follow):
    c.new_run(follow, name="f", settings=SMALL, simulators=2, until=20_000, options={"test_every": 2}, start=True)
    wait_for(lambda: status(c, "f")["state"] == "finished", 60)
    data = RunData(c.folder / "f")
    assert [m["steps"] for m in data.metrics if m["update"]] == [2000 * u for u in range(1, 11)]
    assert [e["episode"] for e in data.episodes] == list(range(status(c, "f")["episodes"])) and len(data.tests) >= 2


def test_a_person_goes_first_and_no_simulator_is_too_many(c, follow, tmp_path):
    (tmp_path / "slow").touch()
    c.new_run(follow, name="f", settings=SMALL | {"pretrain_steps": 2000}, simulators=1, options={"test_every": 1}, start=True)
    pid = status(c, "f")["pid"]
    wait_for(lambda: (c.folder / "f" / "policies" / "last.npz").exists() and status(c, "f")["update"] >= 1, 60)
    assert len(c.test_policy("f", "last", episodes=1)["episodes"]) == 1
    assert len(children(pid)) <= 1
    c.stop("f")
    wait_for(lambda: not is_there(pid))


def test_tests_after_the_saved_state_are_set_aside(c, follow):
    c.new_run(follow, name="f", settings=SMALL, until=12_000, options={"test_every": 2}, start=True)
    wait_for(lambda: status(c, "f")["state"] == "finished", 60)
    append(c.folder / "f" / "tests.jsonl", [{"update": 999, "steps": 1, "ends": {}, "values": {"return": 1.0}}])
    c.change("f", until=16_000)
    c.start("f")
    wait_for(lambda: status(c, "f")["state"] == "finished" and status(c, "f")["update"] == 8, 60)
    updates = [t["update"] for t in results(c, "f")]
    assert 999 not in updates and updates == sorted(updates) and updates[-1] == 8


def test_a_flat_run_is_seen_as_levelled_off(c, follow):
    c.new_run(follow, name="f", settings=SMALL, simulators=2, options={"stop_when_level": True})
    rows = [{"update": u, "steps": u * 2000, "time": 0, "values": {"return": 1.0}} for u in range(1, 1001)]
    append(c.folder / "f" / "metrics.jsonl", rows)
    found = progress.of_run(RunData(c.folder / "f"))
    assert found and found["now"] == 1.0
    assert c.tests("f")["levelled_off"]


def test_a_run_ends_when_it_has_levelled_off_and_can_go_on(c, follow):
    c.new_run(follow, name="f", settings=SMALL | {"pretrain_steps": 2000}, simulators=2, until=10_000_000, options={"stop_when_level": True})
    short = "import sys; from polar import progress; progress.WIDTH = 20; from polar.run.runner import Runner; sys.exit(Runner(sys.argv[1]).run())"  # looks at 20 updates instead of 400
    for _ in range(2):
        before = status(c, "f").get("update", 0) if (c.folder / "f" / "status.json").exists() else 0
        subprocess.run([sys.executable, "-c", short, str(c.folder / "f")], timeout=60, check=False)
        now = status(c, "f")
        assert now["state"] == "finished" and "levelled off" in now["message"]
        assert before + 20 <= now["update"] < before + 200, "started again, it gets a new chance"


def test_options_are_checked_and_old_runs_stay_as_they_were(c, follow):
    c.new_run(follow, name="f")
    assert "iterations" not in read_json(c.folder / "f" / "config.json")["options"], "only with YARS"
    with pytest.raises(Problem, match="iterations"):
        c.change("f", options={"iterations": 100})
    with pytest.raises(Problem):
        c.change("f", options={"test_every": -1})
    assert c.change("f", options={"test_every": 7}, why="x")["what"] == {"options/test_every": [0, 7]}
    config = read_json(c.folder / "f" / "config.json")
    del config["options"]
    (c.folder / "f" / "config.json").write_text(json.dumps(config))
    values = {o["name"]: o["value"] for o in c.settings("f")["options"]}
    assert values == {"test_every": 0, "stop_when_level": False}


def test_several_random_starts_one_after_the_other(c, follow):
    c.new_run(follow, name="many", settings=SMALL, simulators=1, until=8_000, seed=3, random_starts=3, options={"test_every": 2}, start=True)
    names = [f"many seed {k}" for k in (3, 4, 5)]
    assert sorted(p.name for p in c.runs()) == names
    working = 0
    def done():
        nonlocal working
        states = [read_json(c.folder / n / "status.json").get("state") for n in names]
        working = max(working, sum(s in ("starting", "running") for s in states))
        return all(s == "finished" for s in states)
    wait_for(done, 80)
    assert working == 1
    found = c.random_starts(names[1])
    assert [r["seed"] for r in found["runs"]] == [3, 4, 5] and found["compared"] == 3
    last = found["tests"][-1]["values"]["return"]
    assert last["lowest"] < last["mean"] < last["highest"]
    c.new_run(follow, name="alone")
    with pytest.raises(Problem, match="single run"):
        c.random_starts("alone")
