import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from polar.commands import Commands
from polar.run.folder import Problem, cut, read_json, thin_out
from polar.run.runner import Best
from stubs import TASK, children, is_there, kill_all, status, wait_for


@pytest.fixture
def c(tmp_path):
    commands = Commands(tmp_path / "runs")
    yield commands
    kill_all(commands)


@pytest.fixture
def follow(tmp_path):
    file = tmp_path / "follow.py"
    file.write_text(TASK)
    return file


def lines(c, run, name):
    return [json.loads(line) for line in (c.folder / run / f"{name}.jsonl").read_text().splitlines()]


def check_files(c, run, steps_per_update=2000):
    """Nothing is missing and nothing is there twice."""
    metrics, episodes = lines(c, run, "metrics"), lines(c, run, "episodes")
    learned = [m for m in metrics if m["update"] > 0]
    assert [m["update"] for m in learned] == list(range(1, len(learned) + 1))
    assert [m["steps"] for m in learned] == [m["update"] * steps_per_update for m in learned]
    assert [e["episode"] for e in episodes] == list(range(len(episodes)))
    s = read_json(c.folder / run / "status.json")
    assert (s["update"], s["episodes"]) == (len(learned), len(episodes))
    return metrics, episodes


def test_pole_from_start_to_end_with_changing_simulators(c):
    c.new_run("pole", name="pole", settings={"steps_per_update": 2000}, until=100_000_000, start=True)
    pid = status(c, "pole")["pid"]
    wait_for(lambda: status(c, "pole")["update"] >= 3)
    for n in (4, 1, 2):
        assert c.change("pole", simulators=n, by="claude", why="test")["what"]["simulators"][1] == n
        wait_for(lambda: status(c, "pole")["working"] == n and len(children(pid)) == n, text=f"{n} simulators")
        now = status(c, "pole")["update"]
        wait_for(lambda: status(c, "pole")["update"] >= now + 3)
    wait_for(lambda: status(c, "pole")["update"] >= 40, 50)
    assert c.stop("pole")["state"] == "stopped"
    wait_for(lambda: not is_there(pid))
    metrics, _ = check_files(c, "pole")
    assert {m["values"]["simulators"] for m in metrics} >= {1, 2, 4}
    assert np.mean([m["values"]["return"] for m in metrics[-5:]]) > 5 * metrics[0]["values"]["return"]  # it learns
    before = status(c, "pole")
    c.start("pole")
    wait_for(lambda: status(c, "pole")["update"] >= before["update"] + 3)
    c.stop("pole")
    metrics, _ = check_files(c, "pole")
    after = next(m for m in metrics if m["update"] == before["update"] + 1)
    assert after["values"]["return"] > 0.5 * metrics[before["update"] - 1]["values"]["return"]  # it goes on, not from the beginning
    assert [line["by"] for line in lines(c, "pole", "changes")] == ["claude"] * 3


def test_after_a_hard_kill_nothing_is_left_and_it_goes_on(c):
    c.new_run("pole", name="kill", settings={"steps_per_update": 2000}, simulators=3, until=100_000_000, start=True)
    pid = status(c, "kill")["pid"]
    wait_for(lambda: status(c, "kill")["update"] >= 5)
    actors = children(pid)
    assert len(actors) == 3
    os.kill(pid, signal.SIGKILL)
    wait_for(lambda: not any(map(is_there, actors)), 10, "the simulators notice that the learner is gone")
    assert c.status("kill")["state"] == "stopped" and "unexpectedly" in c.status("kill")["message"]
    done = len(lines(c, "kill", "metrics"))
    c.start("kill")
    wait_for(lambda: status(c, "kill")["update"] >= done + 3)
    c.stop("kill")
    check_files(c, "kill")


def test_nothing_is_lost_without_being_asked(c):
    """What came after the last saved state is put aside, and all recordings, policies and earlier best policies stay."""
    c.new_run("pole", name="keep", settings={"steps_per_update": 2000}, simulators=1, until=100_000_000, start=True)
    wait_for(lambda: status(c, "keep")["update"] >= 12)
    c.stop("keep")
    run = c.folder / "keep"
    s, metrics, whole = read_json(run / "status.json"), (run / "metrics.jsonl").read_text(), (run / "policies" / "last.npz").read_bytes()
    best = s["best"]["update"]
    assert (run / "policies" / f"{best:08d}.npz").exists()
    later = json.dumps({"update": s["update"] + 1, "steps": 0, "values": {}}) + "\n"
    with open(run / "metrics.jsonl", "a") as f:  # as if it had been killed before it could save its state
        f.write(later)
    (run / "policies" / f"{s['update'] + 1:08d}.npz").write_bytes(whole)
    (run / "recordings" / f"{s['episodes'] + 5:08d}.npz").write_bytes(b"later")
    (run / "recordings" / ".0-1.part").write_bytes(b"part")
    c.start("keep")
    wait_for(lambda: status(c, "keep")["update"] >= s["update"] + 3)
    c.stop("keep")
    check_files(c, "keep")
    (aside,) = (run / "set aside").iterdir()
    assert (aside / "metrics.jsonl").read_text() == later and (run / "metrics.jsonl").read_text().startswith(metrics)
    assert (aside / "policies" / f"{s['update'] + 1:08d}.npz").read_bytes() == whole
    assert sorted(p.name for p in (aside / "recordings").iterdir()) == [".0-1.part", f"{s['episodes'] + 5:08d}.npz"]


def test_only_delete_deletes(c):
    c.new_run("pole", name="tidy")
    run = c.folder / "tidy"
    for folder, names in (("recordings", range(120)), ("policies", range(0, 6000, 10)), ("set aside/2026-01-01 10.00.00/policies", range(3))):
        (run / folder).mkdir(parents=True, exist_ok=True)
        for n in names:
            (run / folder / f"{n:08d}.npz").write_bytes(b"1234")
    for name in ("last", "best"):
        (run / "policies" / f"{name}.npz").write_bytes(b"1234")
    with pytest.raises(Problem, match="cannot be deleted"):
        c.delete("config.json", "tidy")
    with pytest.raises(Problem, match="as a whole"):
        c.delete("set aside", "tidy", keep=1)
    with pytest.raises(Problem):
        c.delete("recordings", "tidy", keep=-1)
    assert c.do("delete", {"what": "recordings", "run": "tidy", "keep": 30, "by": "claude", "why": "room"})["left"] == 30
    left = sorted(int(p.stem) for p in (run / "recordings").iterdir())
    assert left[0] == 0 and left[-10:] == list(range(110, 120))
    assert c.delete("policies", "tidy")["deleted"] == 600
    assert sorted(p.name for p in (run / "policies").iterdir()) == ["best.npz", "last.npz"]
    assert c.delete("set aside", "tidy")["deleted"] == 3 and not (run / "set aside").exists()
    said = lines(c, "tidy", "changes")
    assert said[0]["what"] == {"deleted/recordings": [120, 30]} and said[0]["by"] == "claude" and said[0]["why"] == "room" and len(said) == 3


def test_a_crashed_simulator_is_replaced_and_its_piece_done_again(c):
    c.new_run("pole", name="crash", settings={"steps_per_update": 2000}, until=100_000_000, start=True)
    pid = status(c, "crash")["pid"]
    for _ in range(3):
        now = status(c, "crash")["update"]
        os.kill(wait_for(lambda: children(pid))[0], signal.SIGKILL)
        wait_for(lambda: status(c, "crash")["update"] >= now + 5 and status(c, "crash")["working"] == 2)
    c.stop("crash")
    check_files(c, "crash")
    assert sum("replaced" in m for m in c.log("crash")["messages"]) == 3


def test_a_task_that_always_crashes_ends_with_its_reason(c, follow):
    c.new_run(str(follow), name="bad", settings={"steps_per_update": 2000}, until=100_000_000, start=True)
    (follow.parent / "crash").touch()
    s = wait_for(lambda: (s := status(c, "bad"))["state"] == "problem" and s, 40)
    assert "the leg fell off" in s["message"] and s["pid"] == 0
    (follow.parent / "crash").unlink()
    assert c.start("bad")["state"] in ("running", "copying")


def test_copies_the_teacher_first_then_learns(c, follow, monkeypatch):
    monkeypatch.setenv("POLAR_TEST_NO_TORCH", "1")  # simulators have to stay small
    (follow.parent / "slow").touch()
    c.new_run(str(follow), name="copy", settings={"steps_per_update": 2000, "pretrain_steps": 5000}, until=100_000_000, start=True)
    assert status(c, "copy")["state"] == "copying"
    wait_for(lambda: status(c, "copy")["message"].startswith("The teacher"))
    c.stop("copy")  # in the middle, what was collected is kept
    c.start("copy")
    (follow.parent / "slow").unlink()
    wait_for(lambda: status(c, "copy")["update"] >= 3)
    c.stop("copy")
    metrics, episodes = check_files(c, "copy")
    assert metrics[0]["update"] == metrics[0]["steps"] == 0
    assert len([e for e in episodes if e.get("teacher")]) >= 45  # of 100 steps each
    assert c.test_policy("copy", policy="0", episodes=2)["mean"]["measures"]["average miss"] < 0.1  # chance would give more than 0.8


def test_a_new_policy_is_sent_also_if_its_version_is_the_same():
    from polar.run import crew
    sent = []
    team = SimpleNamespace(_send=lambda member, work: sent.append(work.policy), solver_iterations=0)
    member = crew.Simulator(0, None, None, 0, 0)
    before, copied = SimpleNamespace(version=0), SimpleNamespace(version=0)
    for policy in (before, before, copied, copied):
        crew.Crew.give(team, member, SimpleNamespace(policy=None), policy)
    assert sent == [before, None, copied, None]


def test_pause_change_lend_and_give_back(c):
    c.new_run("pole", name="p", settings={"steps_per_update": 2000}, until=100_000_000, start=True)
    pid = status(c, "p")["pid"]
    wait_for(lambda: status(c, "p")["update"] >= 2)
    assert c.pause("p")["state"] == "paused"
    wait_for(lambda: status(c, "p")["steps"] and status(c, "p")["state"] == "paused")
    time.sleep(1.2)  # the pieces that were under way
    steps = status(c, "p")["steps"]
    time.sleep(1.2)
    assert status(c, "p")["steps"] == steps
    c.change("p", rewards={"balanced": 2.0}, losses={"entropy": 0.02}, settings={"learning_rate": 0.001, "learning_rate_by_kl": False}, why="more")
    assert c.continue_("p")["state"] == "running"
    now = status(c, "p")["update"]
    m = wait_for(lambda: (m := lines(c, "p", "metrics"))[-1]["update"] >= now + 3 and m)[-1]["values"]
    assert m["reward: balanced"] == pytest.approx(2 * m["episode length"])
    assert m["learning rate"] == pytest.approx(0.001)
    assert lines(c, "p", "changes")[0]["what"]["losses/entropy/weight"][1] == 0.02
    loans = [c.lend("p")["loan"], c.lend("p")["loan"]]
    assert children(pid) == [] and status(c, "p")["lent"] == 2
    with pytest.raises(Problem, match="lent already"):
        c.lend("p")
    for loan in loans:
        c.give_back("p", loan)
    wait_for(lambda: len(children(pid)) == 2)
    helper = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    c.lend("p", helper.pid)
    helper.communicate(b"\n")  # a borrower that ends without giving back
    wait_for(lambda: status(c, "p")["lent"] == 0 and len(children(pid)) == 2)


def test_a_run_goes_on_without_a_reward_that_is_newer(c):
    """The curve once counted it as 0 while the method learned with its standard weight."""
    from polar.run.runner import Runner

    c.new_run("pole", name="old")
    folder = c.folder / "old"
    config = read_json(folder / "config.json")
    gone = next(n for n, w in config["rewards"].items() if w)
    del config["rewards"][gone]
    (folder / "config.json").write_text(json.dumps(config))
    runner = Runner(folder)
    runner._prepare()
    assert runner.method.reward_weights[gone] == 0 == runner.weights[runner.names.index(gone)]
    assert next(r["weight"] for r in c.settings("old")["rewards"] if r["name"] == gone) == 0


def test_ends_at_its_steps_and_goes_on_with_more(c):
    c.new_run("pole", name="end", settings={"steps_per_update": 2000}, until=10_000, start=True)
    assert wait_for(lambda: (s := c.status("end"))["state"] == "finished" and s)["steps"] == 10_000
    with pytest.raises(Problem, match="larger number"):
        c.start("end")
    c.change("end", until=14_000)
    c.start("end")
    wait_for(lambda: (s := c.status("end"))["state"] == "finished" and s["steps"] == 14_000)
    check_files(c, "end")


def test_the_same_seed_learns_the_same(c):
    for name in ("a", "b"):
        c.new_run("pole", name=name, settings={"steps_per_update": 2000}, simulators=1, until=12_000, start=True)
    for name in ("a", "b"):
        wait_for(lambda: c.status(name)["state"] == "finished")
    values = lambda run: [(m["values"]["return"], m["values"]["KL"]) for m in lines(c, run, "metrics")]
    assert values("a") == values("b")


def test_recordings_are_whole_episodes(c):
    c.new_run("pole", name="rec", settings={"steps_per_update": 2000}, until=20_000, start=True)
    wait_for(lambda: c.status("rec")["state"] == "finished")
    e = next(e for e in lines(c, "rec", "episodes") if "recording" in e)
    r = np.load(c.folder / "rec" / "recordings" / e["recording"])
    assert set(r) == {"observations", "actions", "means", "spreads", "rewards", "values", "states", "signals", "signal_names", "ended", "version"}
    assert all(len(r[n]) == e["length"] for n in ("observations", "actions", "means", "rewards", "values", "states", "signals"))
    assert r["rewards"].sum(axis=0) == pytest.approx(list(e["rewards"].values()), rel=1e-4)
    assert str(r["ended"]) == e["ended"] and np.isfinite(r["values"]).all()
    assert not list((c.folder / "rec" / "recordings").glob("*.part"))


def test_only_one_runner_for_a_run(c):
    c.new_run("pole", name="one", until=100_000_000, start=True)
    second = subprocess.run([sys.executable, "-m", "polar", "run", str(c.folder / "one")], capture_output=True, text=True, timeout=30)
    assert second.returncode == 1 and "already working" in second.stderr
    assert c.status("one")["state"] == "running"


def test_best_does_not_fall_for_a_lucky_episode():
    b, w = Best(), np.array([1.0])
    assert b.add(0, "p0", np.full((20, 1), 10.0), w) == "p0"
    b.add(1, "lucky", np.array([[100.0]]), w)
    assert b.terms[0] == pytest.approx(300 / 21)  # counted together with its neighbours
    assert b.add(2, "p2", np.full((25, 1), 50.0), w) == "p2" and b.version == 2
    assert b.add(3, "p3", np.full((30, 1), 40.0), w) is None


def test_cut_and_thin_out(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"update": 1}\n{"update": 2}\n{"update": 3}\n{"upd')
    cut(f, lambda line: line["update"] <= 2)
    assert f.read_text() == '{"update": 1}\n{"update": 2}\n'
    for i in range(1, 41):
        (tmp_path / f"{i:03d}.npz").touch()
        left = thin_out(list(tmp_path.glob("*.npz")), 12, 4)
    numbers = [int(p.stem) for p in left]
    assert len(numbers) == 12 and numbers[0] == 1 and numbers[-4:] == [37, 38, 39, 40]
    assert max(np.diff(numbers)) <= 9


def test_the_newest_policy_is_there_before_a_numbered_one(tmp_path, monkeypatch):
    """Else a person who sees that a run has a policy, and asks for the newest, is told that there is none."""
    from types import SimpleNamespace

    from polar.run import runner

    written = []
    monkeypatch.setattr(runner, "replace", lambda file, save: written.append(file.name))
    runner.Runner._keep_policies(SimpleNamespace(folder=tmp_path, update=0, policy=SimpleNamespace(save=None), _policy_saved=0, _last_written=0), now=True)
    assert written == ["last.npz", "00000000.npz"]
