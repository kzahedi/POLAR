"""How often the solver of YARS goes over all joints and contacts within one physics step: from the robot file and the run to a YARS that works."""

import json
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import fake_yars
from polar.api import TaskInfo
from polar.commands import Commands
from polar.run import changes, crew
from polar.run.actor import Work
from polar.run.folder import Problem, read_json, write_json
from polar.task import describe, load_task, make_env
from polar.yars import Yars, YarsError, read_rates, read_robot
from stubs import children, kill_all, status, wait_for

YARS = {"uses_yars": True, "solver_iterations": 125}


# ---- The robot file --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("says, number", [({"solver": {"iterations": 250}}, 250), ({"solver_iterations": 60}, 60), ({}, 10), ({"solver": {}}, 10), ({"solver": None}, 10)])
def test_both_forms_and_none_are_understood(tmp_path, says, number):
    _, robot, task = fake_yars.make(tmp_path, {"frequency": 200} | says)
    rates = read_rates(robot)
    assert (rates.decisions, rates.physics, rates.solver_iterations) == (50, 200, number)
    info = describe(load_task(task))
    assert (info.steps_per_second, info.physics_per_second, info.solver_iterations, info.robot_solver_iterations) == (50, 200, 125, number)
    assert {"physics_per_second": 200, "solver_iterations": 125, "robot_solver_iterations": number}.items() <= json.loads(json.dumps(info.to_json())).items()


@pytest.mark.parametrize("wrong", [0, -1, 12.5, "many", True, 10001, None])
@pytest.mark.parametrize("form", ["explicit", "short"])
def test_a_wrong_number_in_the_robot_file_is_named(tmp_path, wrong, form):
    _, robot, task = fake_yars.make(tmp_path, {"frequency": 200} | ({"solver": {"iterations": wrong}} if form == "explicit" else {"solver_iterations": wrong}))
    with pytest.raises(YarsError, match=r"toy\.json.* " + str(wrong).replace(".", r"\.") + " solver iterations.*1 to 10000"):
        read_robot(robot)
    with pytest.raises(YarsError, match="1 to 10000"):
        describe(load_task(task))


def test_two_forms_in_one_file_are_named(tmp_path):
    """YARS does not take them, even if they say the same."""
    program, robot, task = fake_yars.make(tmp_path, {"frequency": 200, "solver_iterations": 250, "solver": {"iterations": 250}})
    with pytest.raises(YarsError, match=r"toy\.json.*twice.*solver_iterations"):
        describe(load_task(task))
    with pytest.raises(YarsError, match="twice"):
        Yars(robot, program=program, solver_iterations=125)


@pytest.mark.parametrize("physics, decisions, says", [(200, 60, "200.*60.*multiple.*180 or 240"), (20, 50, "20.*50.*multiple"), (100, 12.5, r"100.*12\.5.*whole")])
def test_physics_steps_that_do_not_fit_the_decisions_are_named_when_the_task_is_loaded(tmp_path, physics, decisions, says):
    """YARS ends at once then, and says only that one frequency must be a multiple of the other."""
    _, robot, task = fake_yars.make(tmp_path, {"frequency": physics})
    whole = json.loads(robot.read_text())
    whole["yars"]["robots"][0]["controller"]["frequency"] = decisions
    robot.write_text(json.dumps(whole))
    with pytest.raises(YarsError, match=says):
        describe(load_task(task))


def test_without_physics_steps_there_is_no_simulator_to_start(tmp_path):
    """YARS crashes or complains about something else. The robot can still be looked at."""
    for k, simulator in enumerate(({}, {"solver": {"iterations": 9}})):
        (tmp_path / str(k)).mkdir()
        program, robot, task = fake_yars.make(tmp_path / str(k), simulator)
        assert describe(load_task(task)).physics_per_second == 0
        with pytest.raises(YarsError, match=r"toy\.json.*physics steps.*frequency"):
            Yars(robot, program=program)
        assert not fake_yars.log(program)


def test_the_other_words_of_the_file_stay_where_they_were(tmp_path):
    program, robot, _ = fake_yars.make(tmp_path)
    whole = json.loads(robot.read_text())
    whole["yars"] = {"version": "1", "simulator": {"solver": {"iterations": 9}, "frequency": 200, "control_reset": 5}, "robots": whole["yars"]["robots"]}
    robot.write_text(json.dumps(whole))
    with Yars(robot, program=program, solver_iterations=125) as y:
        copy = json.loads((y._folder / "toy.json").read_text())
    whole["yars"]["simulator"]["solver"]["iterations"] = 125
    assert json.dumps(copy) == json.dumps(whole), "also in the same order, in which YARS reads them"


def test_a_frequency_that_is_missing_is_that_of_yars(tmp_path):
    _, robot, _ = fake_yars.make(tmp_path)
    whole = json.loads(robot.read_text())
    del whole["yars"]["robots"][0]["controller"]["frequency"]
    robot.write_text(json.dumps(whole))
    assert read_robot(robot)[2] == 10


# ---- One YARS --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("says", [{"solver": {"iterations": 250}}, {"solver_iterations": 250}, {}])
def test_the_copy_for_yars_has_only_the_explicit_form(tmp_path, says):
    program, robot, _ = fake_yars.make(tmp_path, {"frequency": 200} | says)
    before = robot.read_text()
    with Yars(robot, program=program, solver_iterations=125) as y:
        assert json.loads((y._folder / "toy.json").read_text())["yars"]["simulator"] == {"frequency": 200, "solver": {"iterations": 125}}
        assert y.solver_iterations == 125
    assert robot.read_text() == before


def test_the_number_of_a_working_yars_changes(tmp_path):
    program, robot, _ = fake_yars.make(tmp_path)
    with Yars(robot, program=program, solver_iterations=125) as y:
        process, still = y._process, np.zeros(1)
        assert y.takes_solver_iterations and y.reset()[0] == 125
        y.set_solver_iterations(60)
        assert y.solver_iterations == 60 and y.sense()[0] == 125, "used from the next physics step on"
        assert y.step(still)[0] == 60
        y.reset()
        assert y.step(still)[0] == 60, "it stays after a reset"
        y.set_solver_iterations(0)
        assert y.solver_iterations == 250 and y.step(still)[0] == 250, "0 is what the robot file says"
        assert y._process is process
    assert fake_yars.log(program) == ["starts with 125", "is told 60", "is told 250"]


def test_an_older_yars_is_never_told(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_YARS", "old")
    program, robot, _ = fake_yars.make(tmp_path)
    with Yars(robot, program=program) as y:
        assert not y.takes_solver_iterations and y.solver_iterations == 250
        with pytest.raises(YarsError, match="older YARS"):
            y.set_solver_iterations(60)
        assert y.alive and y.step(np.zeros(1))[0] == 250
    assert fake_yars.log(program) == ["starts with 250"]


def test_a_yars_that_ends_on_a_wrong_number_is_quoted(tmp_path):
    program, robot, _ = fake_yars.make(tmp_path)
    with Yars(robot, program=program) as y:
        with pytest.raises(YarsError, match="solver iterations 10001 but must be"):
            y.set_solver_iterations(10001)
        assert not y.alive
    with pytest.raises(YarsError, match=r"ended with 255.*\s.*ERROR: .*toy\.json: solver\.iterations is -3 but must be"):
        Yars(robot, program=program, solver_iterations=-3)


def test_a_yars_that_uses_another_number_than_the_file_says_is_not_trusted(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_YARS", "misread")
    program, robot, _ = fake_yars.make(tmp_path)
    with pytest.raises(YarsError, match="250.*YARS.*10"):
        Yars(robot, program=program)


# ---- The task --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("own, number", [("iterations = 60", 60), ("solver_iterations = 60", 60), ("iterations = 60.0", 60), ("pass", 125), ("solver_iterations = 0", 0)])
def test_a_task_file_may_still_say_iterations(tmp_path, own, number):
    """Also if it is built on a task that uses the new name: the last word counts."""
    _, _, task = fake_yars.make(tmp_path)
    task.write_text(fake_yars.TASK + f"\nclass Own(Toy):\n    {own}\n")
    assert describe(load_task(task)).solver_iterations == number


@pytest.mark.parametrize("wrong", ["-1", "12.5", "'many'", "10001", "True"])
def test_a_task_with_a_wrong_number_is_named(tmp_path, wrong):
    _, _, task = fake_yars.make(tmp_path)
    task.write_text(fake_yars.TASK + f"\nclass Own(Toy):\n    iterations = {wrong}\n")
    with pytest.raises(ValueError, match=f"Toy.*{wrong}.*1 to 10000"):
        describe(load_task(task))


def test_a_task_without_a_robot_has_no_rates():
    info = describe(load_task("pole"))
    assert (info.physics_per_second, info.solver_iterations, info.robot_solver_iterations) == (0, 0, 0)


# ---- The option of a run ---------------------------------------------------------------------------------------------


def config(**more) -> dict:
    return {"task": {"file": "toy", "settings": {}}, "method": {"name": "PPO", "settings": {}}, "losses": {}, "rewards": {}, "simulators": 1, "until": 1} | more


METHOD = {"settings": []}
TOLD = YARS | {"settings": [], "rewards": []}


def test_the_option_has_its_right_name():
    first = changes.options(YARS)[0]
    assert (first["name"], first["standard"], first["low"], first["high"]) == ("solver_iterations", 125, 0, 10000)
    assert "within one physics step" in first["text"]
    assert changes.options({"uses_yars": True, "iterations": 60})[0]["standard"] == 60, "the task.json of an older run"
    assert "solver_iterations" not in [o["name"] for o in changes.options({"uses_yars": False})]


@pytest.mark.parametrize("options, number", [({"options": {"iterations": 125}}, 125), ({"options": {"test_every": 5}}, 0), ({}, 0), ({"options": {"solver_iterations": 60}}, 60), ({"options": {"iterations": 125, "solver_iterations": 60}}, 60)])
def test_an_older_run_keeps_its_number(options, number):
    assert changes.option(config(**options), "solver_iterations") == number


def test_a_person_may_still_say_iterations_and_hears_the_new_name():
    old = config(options={"iterations": 125, "test_every": 5})
    for name in ("iterations", "solver_iterations"):
        new, what = changes.apply(old, TOLD, METHOD, {"options": {name: 60}}, begun=True)
        assert what == {"options/solver_iterations": [125, 60]}
        assert new["options"] == {"solver_iterations": 60, "test_every": 5}, "never both names in one run"
    assert old["options"] == {"iterations": 125, "test_every": 5}
    assert changes.apply(old, TOLD, METHOD, {"options": {"iterations": 125}}, begun=True)[1] == {}
    assert changes.apply(old, TOLD, METHOD, {"options": {"test_every": 7}}, begun=True)[1] == {"options/test_every": [5, 7]}, "the old name is no change"
    assert changes.apply(old, TOLD, METHOD, {"options": {"iterations": 60, "solver_iterations": 60}}, begun=True)[1] == {"options/solver_iterations": [125, 60]}
    with pytest.raises(Problem, match="solver_iterations.*iterations"):
        changes.apply(old, TOLD, METHOD, {"options": {"iterations": 60, "solver_iterations": 70}}, begun=True)


@pytest.mark.parametrize("wrong", [-1, 10001, 12.5, "many", True])
def test_a_wrong_number_for_a_run_is_explained(wrong):
    with pytest.raises(Problem, match="solver_iterations"):
        changes.apply(config(), TOLD, METHOD, {"options": {"iterations": wrong}}, begun=True)


# ---- The simulators of a run -----------------------------------------------------------------------------------------


def test_a_description_that_an_older_program_sent_is_still_good(tmp_path):
    """A run that works goes on with its own code, but each simulator that it starts reads the files of today."""
    _, _, task = fake_yars.make(tmp_path)
    info, work = describe(load_task(task)), Work(1, 2, (3,))
    for o, new in ((info, ("solver_iterations", "physics_per_second", "robot_solver_iterations")), (work, ("solver_iterations",))):
        for name in new:
            del o.__dict__[name]
    info.__dict__["iterations"] = 125
    info, work = pickle.loads(pickle.dumps((info, work)))
    assert info.name == "Toy" and info.to_json()["physics_per_second"] == 0 and work.solver_iterations is None


def team(number: int) -> tuple[crew.Crew, list]:
    """A crew that starts nothing."""
    c, sent = crew.Crew("toy", {}, None, None, print, number), []
    c._send = lambda member, what: sent.append(what)
    c._hear = lambda member: []
    return c, sent


def member(number: int, takes: bool, solver: int, ready: bool = True) -> crew.Simulator:
    return crew.Simulator(number, None, None, 0, solver, ready=ready, takes_solver_iterations=takes)


def test_the_number_comes_with_the_next_piece_and_only_if_it_is_new():
    c, sent = team(125)
    m = member(0, True, 125)
    c.members, c.wanted = [m], 1
    for number, expected in ((125, None), (60, 60), (60, None), (125, 125)):
        c.new_solver_iterations(number)
        c.look_after()
        assert not m.closing
        c.give(m, Work(0, 250, (1, 0)), None)
        m.work = None
        assert sent.pop().solver_iterations == expected
    c.new_solver_iterations(60)
    again = Work(0, 250, (1, 0), solver_iterations=125)  # a piece of one that crashed, done again
    c.give(m, again, None)
    assert again.solver_iterations == 60


def test_only_an_older_yars_is_started_again():
    c, sent = team(125)
    old, new, starting, working = c.members = [member(0, False, 125), member(1, True, 125), member(2, False, 125, ready=False), member(3, False, 125)]
    starting.since = working.since = time.monotonic()
    working.work, c.wanted = Work(0, 250, (1, 0)), 4
    c.new_solver_iterations(60)
    c.look_after()
    assert [m.closing for m in c.members] == [True, False, False, False] and sent == [None], "the third has not said yet what it can, the last one finishes its piece"
    starting.ready, working.work = True, None
    c.look_after()
    assert starting.closing and working.closing and not new.closing


# ---- Whole runs ------------------------------------------------------------------------------------------------------


@pytest.fixture
def toy(tmp_path, monkeypatch):
    program, _, task = fake_yars.make(tmp_path)
    monkeypatch.setenv("POLAR_YARS", str(program))
    commands = Commands(tmp_path / "runs")
    yield SimpleNamespace(c=commands, task=str(task), log=lambda: fake_yars.log(program))
    kill_all(commands)


def begin(toy, name="r", **more) -> None:
    toy.c.new_run(toy.task, name=name, settings={"steps_per_update": 2000}, until=100_000_000, **more)


def of_one_number(toy, name="r") -> bool:
    """Whether all steps of an episode had the same number, in each episode."""
    lines = [json.loads(line)["measures"] for line in (toy.c.folder / name / "episodes.jsonl").read_text().splitlines()]
    return all(m["fewest"] == m["most"] for m in lines)


def updates(toy, more: int, name="r") -> None:
    now = status(toy.c, name)["update"]
    wait_for(lambda: status(toy.c, name)["update"] >= now + more)


def numbers(toy, since: int = 0, name="r") -> set:
    """The numbers of the physics steps in all episodes that ended after this update."""
    lines = [json.loads(line) for line in (toy.c.folder / name / "episodes.jsonl").read_text().splitlines()]
    return {e["measures"][k] for e in lines if e["update"] > since for k in ("fewest", "most")}


def test_a_change_reaches_a_working_yars(toy):
    begin(toy, simulators=2, options={"test_every": 0})
    folder = toy.c.folder / "r"
    assert read_json(folder / "config.json")["options"]["solver_iterations"] == 125 and "iterations" not in read_json(folder / "config.json")["options"]
    toy.c.start("r")
    updates(toy, 3)
    pids = children(status(toy.c, "r")["pid"])
    assert toy.c.change("r", options={"iterations": 60}, why="quicker")["what"] == {"options/solver_iterations": [125, 60]}
    changed = status(toy.c, "r")["update"]
    updates(toy, 4)
    assert numbers(toy) == {125, 60} and numbers(toy, changed + 2) == {60}
    assert of_one_number(toy), "an episode is not calculated in two ways"
    assert children(status(toy.c, "r")["pid"]) == pids and toy.log() == ["starts with 125"] * 2 + ["is told 60"] * 2, "nobody was started again"

    toy.c.change("r", simulators=3)  # one that comes later
    wait_for(lambda: status(toy.c, "r")["working"] == 3)
    assert toy.log()[4:] == ["starts with 60"]
    loan = toy.c.lend("r")  # one that was borrowed, while the number changed
    toy.c.change("r", options={"solver_iterations": 0})
    toy.c.give_back("r", loan["loan"])
    wait_for(lambda: status(toy.c, "r")["working"] == 3)
    updates(toy, 3)
    assert toy.log()[5:].count("starts with 250") == 1 and toy.log()[5:].count("is told 250") == 2
    toy.c.stop("r")
    toy.c.start("r")
    wait_for(lambda: status(toy.c, "r")["working"] == 3)
    assert toy.log()[8:] == ["starts with 250"] * 3
    said = [json.loads(line)["what"] for line in (folder / "changes.jsonl").read_text().splitlines()]
    assert [w["options/solver_iterations"] for w in said if "options/solver_iterations" in w] == [[125, 60], [60, 0]]


def test_with_an_older_yars_the_simulators_are_started_again(toy, monkeypatch):
    monkeypatch.setenv("FAKE_YARS", "old")
    begin(toy, simulators=2, options={"test_every": 0}, start=True)
    updates(toy, 3)
    toy.c.change("r", options={"solver_iterations": 60})
    changed = status(toy.c, "r")["update"]
    wait_for(lambda: toy.log().count("starts with 60") == 2)
    updates(toy, 5)
    assert numbers(toy) == {125, 60} and numbers(toy, changed + 3) == {60}
    assert of_one_number(toy)
    assert toy.log() == ["starts with 125"] * 2 + ["starts with 60"] * 2 and status(toy.c, "r")["message"] == ""


@pytest.mark.parametrize("options, number", [({"iterations": 125, "test_every": 0, "stop_when_level": False}, 125), (None, 250)])
def test_an_older_run_goes_on_with_the_same_number(toy, options, number):
    begin(toy)
    folder = toy.c.folder / "r"
    config = read_json(folder / "config.json")
    del config["options"]
    write_json(folder / "config.json", config | ({"options": options} if options else {}))
    about = read_json(folder / "task.json")
    for name in ("physics_per_second", "solver_iterations", "robot_solver_iterations"):
        del about[name]
    write_json(folder / "task.json", about | {"iterations": 125})
    past = '{"time": 1, "steps": 0, "update": 0, "by": "person", "what": {"options/iterations": [250, 125]}}\n'
    (folder / "changes.jsonl").write_text(past)
    before = {o["name"]: o["value"] for o in toy.c.settings("r")["options"]}
    assert before["solver_iterations"] == (options or {}).get("iterations", 0)
    toy.c.start("r")
    updates(toy, 3)
    toy.c.stop("r")
    toy.c.start("r")
    updates(toy, 3)
    assert numbers(toy) == {number} and set(toy.log()) == {f"starts with {number}"}
    assert read_json(folder / "config.json").get("options") == options, "nothing is written that nobody asked for"
    assert (folder / "changes.jsonl").read_text().startswith(past)
    assert toy.c.change("r", options={"iterations": 60})["what"] == {"options/solver_iterations": [before["solver_iterations"], 60]}
    toy.c.stop("r")
    assert read_json(folder / "config.json")["options"] == {n: v for n, v in (options or {}).items() if n != "iterations"} | {"solver_iterations": 60}
    toy.c.new_run(like="r", name="like")
    assert read_json(toy.c.folder / "like" / "config.json")["options"]["solver_iterations"] == 60


def test_the_new_name_in_a_task_file_does_not_make_it_another_task(toy):
    """A run forgets its best policy if its task has changed. A word that means the same is no change."""
    file, folder = Path(toy.task), toy.c.folder / "r"
    old = fake_yars.TASK.replace('seconds, solver_iterations = "Toy", "toy.json", 0.4, 125', 'seconds = "Toy", "toy.json", 0.4\n    iterations = 125')
    file.write_text(old)
    begin(toy, simulators=1, options={"test_every": 0}, start=True)
    wait_for(lambda: (status(toy.c, "r").get("best") or {}).get("update") is not None)
    toy.c.stop("r")
    best = status(toy.c, "r")["best"]
    file.write_text(old.replace("    iterations = 125", "    solver_iterations = 125"))
    toy.c.new_run(like="r", name="like")
    assert "notes" not in toy.c.new_run(like="r", name="like 2") and read_json(toy.c.folder / "like" / "config.json")["task"]["file"] == toy.task
    toy.c.start("r")
    updates(toy, 1)
    toy.c.stop("r")
    after = status(toy.c, "r")["best"]
    assert after["return"] >= best["return"] and after["update"] == best["update"], "every return is the same, so only the first can be the best"
    assert not (folder / "changes.jsonl").exists() and "solver_iterations" in (folder / "task.py").read_text()
    file.write_text(file.read_text().replace("solver_iterations = 125", "solver_iterations = 60"))
    toy.c.start("r")
    updates(toy, 1)
    assert "task file" in (folder / "changes.jsonl").read_text()


def test_a_run_like_an_older_one_has_its_number(toy):
    begin(toy)
    file = toy.c.folder / "r" / "config.json"
    write_json(file, read_json(file) | {"options": {"iterations": 80}})
    toy.c.new_run(like="r", name="like")
    options = read_json(toy.c.folder / "like" / "config.json")["options"]
    assert options["solver_iterations"] == 80 and "iterations" not in options


def test_a_test_uses_the_number_of_the_robot_file(toy):
    from polar.run.trial import trial

    begin(toy, simulators=1, options={"test_every": 2}, start=True)
    toy.c.change("r", options={"solver_iterations": 60})
    tests = toy.c.folder / "r" / "tests.jsonl"
    wait_for(lambda: tests.exists() and tests.read_text().count("\n") >= 2)
    toy.c.stop("r")
    assert all(json.loads(line)["values"]["measure: fewest"] == 250 for line in tests.read_text().splitlines())
    found = trial(toy.c.folder / "r", "last.npz", 1, 1)
    assert found["episodes"][0]["measures"] == {"fewest": 250, "most": 250}


def test_a_run_whose_yars_ends_on_its_number_says_why(toy, monkeypatch):
    """POLAR checks numbers itself, but a YARS may allow less."""
    monkeypatch.setenv("FAKE_YARS", "strict")
    begin(toy, simulators=2, options={"test_every": 0}, start=True)
    updates(toy, 1)
    toy.c.change("r", options={"solver_iterations": 60})
    s = wait_for(lambda: (s := status(toy.c, "r"))["state"] == "problem" and s, 40)
    assert "solver.iterations is 60 but must be a whole number from 100" in s["message"]
    toy.c.change("r", options={"solver_iterations": 125})
    assert toy.c.start("r")["state"] == "running"


def test_a_task_without_yars_has_nothing_to_tell():
    env = make_env(load_task("pole"))
    assert env.takes_solver_iterations
    env.set_solver_iterations(60)
