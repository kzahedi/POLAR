"""Decisions, physics steps and solver iterations: said in the same way everywhere, and never taken for one another. With invented runs, also with those of an older POLAR."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from polar import __main__, check, fake, mcp, rates
from polar.commands import Commands
from polar.policy import Policy
from polar.run import changes
from polar.rundata import RunData
from polar.window import words
from polar.window.compare_panel import settings_of
from polar.window.method_panel import MethodPanel
from polar.window.new_run import NewRun
from test_check import runs, walker  # noqa: F401  a run with a robot, but without YARS
from test_window import app, wait  # noqa: F401  the fixture of the application

NEW = {"uses_yars": True, "steps_per_second": 50.0, "physics_per_second": 200.0, "solver_iterations": 125, "robot_solver_iterations": 250}
OLD = {"uses_yars": True, "steps_per_second": 50.0, "iterations": 125}


def said(*given) -> list[tuple[str, str, str]]:
    return [(l.one, l.has, l.note) for l in rates.lines(*given)]


@pytest.fixture
def option(monkeypatch):
    """The option by its new name, also as long as polar.run.changes still has the old one."""
    if any(o["name"] == "solver_iterations" for o in changes.options(NEW)):
        return
    before = changes.options
    monkeypatch.setattr(changes, "options", lambda task: [o | {"name": "solver_iterations", "high": 10_000, "standard": task.get("solver_iterations", task.get("iterations", 0)), "text": rates.SOLVER} if o["name"] == "iterations" else o for o in before(task)])
    monkeypatch.setattr(changes, "option", lambda config, name: rates.chosen(config) if name == "solver_iterations" else config.get("options", {}).get(name, 0))


def a_run(folder: Path, task: dict, options: dict) -> RunData:
    fake.make(folder)
    known = json.loads((folder / "task.json").read_text())
    (folder / "task.json").write_text(json.dumps({k: v for k, v in known.items() if k not in NEW} | task))
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps(config | {"options": options}))
    return RunData(folder)


# ---- In words


def test_each_line_says_how_many_of_the_next_smaller_thing_it_has():
    assert said(NEW, 125, 8000) == [
        ("One update", "8,000 policy decisions", "160 simulated seconds, then the network changes"),
        ("One simulated second", "50 policy decisions", ""),
        ("One policy decision", "4 physics steps", "200 per simulated second"),
        ("One physics step", "125 solver iterations", "the simulated time stands still during them"),
    ]
    assert [l[0] for l in said(NEW, 125)] == ["One simulated second", "One policy decision", "One physics step"], "nobody said how large an update is"


def test_an_older_run_says_what_it_knows():
    assert said(OLD, 125) == [("One simulated second", "50 policy decisions", ""), ("One physics step", "125 solver iterations", "the simulated time stands still during them")]
    assert said({}, 0) == [("One physics step", "as many solver iterations as the robot file says", "the simulated time stands still during them")]
    assert "older" in rates.source(OLD) and "250" not in rates.source(OLD)
    assert "does not say" in rates.source(NEW | {"physics_per_second": 0})
    assert "robot file" in rates.source(NEW) and "250 solver iterations" in rates.source(NEW)


def test_0_means_the_number_of_the_robot_file():
    assert said(NEW, 0)[-1] == ("One physics step", "250 solver iterations", "as the robot file says; the simulated time stands still during them")
    assert said(NEW, None)[-1][1] == "– solver iterations", "what is typed is no number"
    assert said(NEW, 1)[-1][1] == "1 solver iteration"


@pytest.mark.parametrize("physics, decisions, wrong", [(200, 50, False), (50, 50, False), (200, 60, True), (50, 100, True), (0, 50, False)])
def test_physics_steps_that_cannot_be_shared_out_are_marked(physics, decisions, wrong):
    lines = rates.lines(NEW | {"physics_per_second": physics, "steps_per_second": decisions}, 125)
    assert any(l.wrong for l in lines) == wrong


def test_the_number_of_a_run_by_its_new_and_its_old_name():
    assert rates.chosen({"options": {"solver_iterations": 60, "iterations": 125}}) == 60
    assert rates.chosen({"options": {"iterations": 125}}) == 125
    assert rates.chosen({}) == 0


@pytest.mark.parametrize("name", ["solver_iterations", "iterations"])
def test_a_change_has_the_same_label_in_old_and_new_runs(name):
    assert words.change_text({f"options/{name}": [125, 60]}) == "Solver iterations 125 → 60"
    assert words.change_text({"settings/iterations": [1, 2]}) == "Iterations 1 → 2", "a setting of somebody else"


# ---- In the window


def test_the_window_follows_the_number_that_is_typed(app, tmp_path, option):
    panel = MethodPanel()
    panel.show_run(a_run(tmp_path / "a", NEW, {"solver_iterations": 125}))
    texts = lambda: " ".join(panel.rates.texts())
    assert "125 solver iterations" in texts() and "4 physics steps" in texts() and "8,000 policy decisions" in texts()
    field = panel.options.rows["solver_iterations"].field
    for typed, shown in (("60", "60 solver iterations"), ("0", "250 solver iterations"), ("many", "– solver iterations")):
        field.setText(typed)
        field.edited.emit()
        assert shown in texts()
    panel._discard()
    assert "125 solver iterations" in texts()


def test_the_window_shows_an_older_run(app, tmp_path, option):
    panel = MethodPanel()
    panel.show_run(a_run(tmp_path / "a", OLD, {"iterations": 125}))
    texts = " ".join(panel.rates.texts())
    assert "125 solver iterations" in texts and "50 policy decisions" in texts and "older" in texts
    assert panel.options.rows["solver_iterations"].read() == (125, "")


def test_without_yars_there_are_no_solver_iterations(app, tmp_path):
    panel = MethodPanel()
    panel.show_run(a_run(tmp_path / "a", {"uses_yars": False, "steps_per_second": 50}, {}))
    assert not panel.rates.texts()


def test_compare_has_one_label_for_both_forms(app, tmp_path, option):
    old, new = a_run(tmp_path / "a", OLD, {"iterations": 125}), a_run(tmp_path / "b", NEW, {"solver_iterations": 125})
    assert settings_of(old)["Solver iterations"] == settings_of(new)["Solver iterations"] == "125"
    none = settings_of(a_run(tmp_path / "c", NEW, {"solver_iterations": 0}))["Solver iterations"]
    assert none == "as the robot file"


@pytest.mark.parametrize("more", [{k: NEW[k] for k in ("physics_per_second", "robot_solver_iterations")}, {}])
def test_the_dialog_for_a_new_run_shows_them(app, runs, option, more, monkeypatch):
    from polar.window.actions import Actions

    task = runs.task
    monkeypatch.setattr(runs, "task", lambda *a, **k: {n: v for n, v in task(*a, **k).items() if n not in ("physics_per_second", "robot_solver_iterations")} | {"steps_per_second": 50.0} | more, raising=False)
    file = json.loads((runs.folder / "walks-1" / "config.json").read_text())["task"]["file"]
    dialog = NewRun(Actions(runs), [])
    wait(app, lambda: dialog.tasks.count())
    dialog.tasks.setCurrentItem(dialog.tasks.put(file, "Walks", ""))
    wait(app, lambda: dialog.found and "50 policy decisions" in " ".join(dialog.rates.texts()))
    row = dialog.forms["options"].rows["solver_iterations"]
    row.field.setText("60")
    row.field.edited.emit()
    texts = " ".join(dialog.rates.texts())
    assert "60 solver iterations" in texts and ("4 physics steps" in texts) == bool(more)
    dialog.reject()


# ---- The check, Claude, the terminal, an export


def test_the_check_says_that_yars_will_not_start():
    def kinds(simulator, controller) -> dict:
        robot = walker() | {"controller": controller}
        return {f.kind: f for f in check.look(check.Body(robot, Path()), robot, {"ground": {}}, Path(), simulator=simulator)}

    f = kinds({"frequency": 200}, {"frequency": 60})["uneven frequencies"]
    assert f.serious and "200" in f.means and "60" in f.means and "180 or 240" in f.do
    assert "10 decisions" in kinds({"frequency": 125}, {"module": "TCPIP"})["uneven frequencies"].means, "what YARS takes if the file does not say it"
    assert "100" in kinds({"frequency": 50}, {"frequency": 100})["uneven frequencies"].do
    for simulator, controller in (({"frequency": 200}, {"frequency": 50}), ({}, {"frequency": 50}), ({"frequency": 200}, {}), (None, {"frequency": 60}), ({"frequency": 200}, {"frequency": 0}), ({"frequency": 200}, {"module": "TCPIP"}), ({"frequency": "often"}, {"frequency": 60})):
        assert not kinds(simulator, controller)


def test_a_corrected_robot_file_is_looked_at_again(tmp_path):
    file = tmp_path / "walker.json"
    for simulator, many in (({"simulator": {"frequency": 200}}, 1), ({"simulator_frequency": 200}, 1), ({"simulator": {"frequency": 180}}, 0)):
        file.write_text(json.dumps({"yars": simulator | {"environment": {"ground": {}}, "robots": [walker() | {"controller": {"frequency": 60}}]}}))
        assert len(check.of_robot(file)["findings"]) == many


def test_claude_and_the_terminal_get_the_same_words(capsys):
    assert rates.WORDS in mcp.HELP
    tools = json.dumps(mcp.TOOLS)
    assert "solver_iterations" in tools and '{\\"iterations' not in tools
    with pytest.raises(SystemExit):
        __main__.main(["--help"])
    assert " ".join(rates.WORDS.split()) in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("task, options, physics", [(NEW, {"solver_iterations": 125}, 200), (OLD, {"iterations": 125}, None)])
def test_an_export_says_how_the_robot_was_simulated(tmp_path, task, options, physics):
    run = a_run(tmp_path / "runs" / "a", task, options)
    g, names = np.random.default_rng(1), (fake.OBSERVATIONS, fake.ACTIONS)
    Policy("gaussian", *names, version=3, layers=[(g.normal(0, 1, (len(names[0]), len(names[1]))), np.zeros(len(names[1])))], spread=np.full(len(names[1]), 0.1), mean_seen=np.zeros(len(names[0])), spread_seen=np.ones(len(names[0]))).save(run.folder / "policies" / "last.npz")
    folder = Path(Commands(tmp_path / "runs").export_policy("a", "last", str(tmp_path / "out"))["folder"])
    about, readme = json.loads((folder / "policy.json").read_text()), (folder / "README.md").read_text()
    assert about["steps_per_second"] == 50 and about["solver_iterations"] == 125 and about.get("physics_per_second") == physics
    assert "50 policy decisions" in readme and "125 solver iterations" in readme and ("4 physics steps" in readme) == bool(physics)
