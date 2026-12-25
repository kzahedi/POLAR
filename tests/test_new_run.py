"""The dialog for a new run, with the real commands: what a person sets there is what the run gets. And the queue below the list."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QPushButton
from polar.commands import Commands
from polar.run.folder import Lock, Problem, read_json, write_json
from polar.window.app import Window
from polar.window.new_run import NEW, SAME, NewRun
from stubs import kill_all, status, wait_for
from test_begin import JOINTS
from test_window import app, wait  # noqa: F401  the fixture of the application


@pytest.fixture
def c(tmp_path):
    (tmp_path / "joints.py").write_text(JOINTS)
    commands = Commands(tmp_path / "runs")
    commands.new_run(str(tmp_path / "joints.py"), name="one", settings={"steps_per_update": 2000, "pretrain_steps": 2000}, rewards={"far": -0.2}, until=4_000, seed=4, options={"test_every": 1}, start=True)
    wait_for(lambda: status(commands, "one")["state"] == "finished", 60)
    yield commands
    kill_all(commands)


@pytest.fixture
def window(app, c):
    w = Window(c.folder, c)
    w.show()
    wait(app, lambda: w.run is not None)
    yield w
    w.leaving = True
    w.close()


def turn(dialog, title):
    next(b for b in dialog.choice.group.buttons() if b.text() == title).click()


def pick(box, key):
    box.setCurrentIndex(box.findData(key))
    assert box.currentData() == key
    box.activated.emit(box.currentIndex())


def put(field, value):
    field.setText(str(value))
    field.edited.emit()


def settle(app, dialog):
    """Until the answer to the last change is there."""
    number = dialog.number
    dialog.later.isActive() and wait(app, lambda: dialog.number > number)
    asked = dialog.number
    seen = []
    dialog.actions.do(dialog, "queue", lambda _: seen.append(1))
    wait(app, lambda: seen and dialog.number == asked and not dialog.later.isActive() and dialog.found and dialog.start.isEnabled())


def test_what_is_changed_in_a_run_like_another_one_arrives(app, window, c):
    window.new_run_like(c.folder / "one")
    d = window.findChild(NewRun)
    wait(app, lambda: d.start.isEnabled())
    assert "Nothing is different from one" in d.different.text() and d.name.text() == "one-2" and d.seed.read()[0] == 4
    assert [b.text() for b in d.choice.group.buttons()] == ["Settings", "Reward and loss", "Beginning"]
    turn(d, "Reward and loss")
    assert d.pages.currentWidget() is d.reward_page
    put(d.forms["task_settings"].rows["speed"].field, 3)
    kind = d.forms["task_settings"].rows["kind"].field
    kind.setCurrentIndex(1)
    kind.activated.emit(1)
    put(d.forms["settings"].rows["epochs"].field, 7)
    put(d.forms["options"].rows["test_every"].field, 9)
    put(d.forms["rewards"].rows["far"].field, -0.5)
    d.losses["entropy"].on.click()
    before = d.number
    wait(app, lambda: d.number > before)  # it has asked what this makes
    settle(app, d)
    for part in ("speed 1 → <b>3</b>", "kind a → <b>b</b>", "epochs 10 → <b>7</b>", "test every 1 → <b>9</b>", "far −0.2 → <b>−0.5</b>", "loss entropy"):
        assert part in d.different.text(), part
    d._make(False)
    wait(app, lambda: (c.folder / "one-2/config.json").exists())
    old, new = (read_json(c.folder / n / "config.json") for n in ("one", "one-2"))
    assert new["task"]["settings"] == {"speed": 3.0, "kind": "b"} and new["method"]["settings"] == old["method"]["settings"] | {"epochs": 7}
    assert new["options"]["test_every"] == 9 and new["rewards"] == old["rewards"] | {"far": -0.5} and new["losses"]["entropy"]["on"] != old["losses"]["entropy"]["on"]
    assert new["like"] == "one" and new["seed"] == 4 and new["until"] == 4_000


def test_a_policy_to_begin_with_is_chosen_and_explained(app, window, c):
    window.new_run_like(c.folder / "one")
    d = window.findChild(NewRun)
    wait(app, lambda: d.start.isEnabled() and d.source.findData("one") > 0)
    turn(d, "Beginning")
    pick(d.source, "one")
    wait(app, lambda: "Taken over from" in d.brings.text())
    assert "how it scales its inputs" in d.brings.text() and "critic comes along" in d.brings.text() and "Nothing is copied from the starting gait" in d.brings.text()
    assert d.policy.itemData(0) == "best"
    put(d.exploration, 0.05)
    assert "another policy to begin with" in d.different.text() and "exploration at first <b>0.05</b>" in d.different.text()
    settle(app, d)
    d._make(False)
    wait(app, lambda: (c.folder / "one-2/config.json").exists())
    new = read_json(c.folder / "one-2/config.json")
    assert new["from"]["run"] == "one" and new["from"]["exploration"] == 0.05 and new["method"]["settings"]["pretrain_steps"] == 0

    d = NewRun(window.actions, [], window, "one-2")  # like one that began with a policy: with the same one, unless it is taken away
    wait(app, lambda: d.start.isEnabled())
    assert d.source.currentData() == SAME and "from_run" not in d._base()
    pick(d.source, NEW)
    assert d._base()["from_run"] == ""
    settle(app, d)
    assert "drawn at random" in d.brings.text()
    d.reject()


def test_what_does_not_fit_is_said_before_anything_is_made(app, window, c):
    window.new_run_like(c.folder / "one")
    d = window.findChild(NewRun)
    wait(app, lambda: d.start.isEnabled() and d.source.findData("one") > 0)
    pick(d.source, "one")
    wait(app, lambda: d.found.get("from"))
    layers = d.forms["settings"].rows["policy_layers"].field
    layers.setText("16 16")
    layers.textEdited.emit("16 16")
    wait(app, lambda: "cannot begin with the policy" in d.problem.text())
    assert not d.start.isEnabled()
    layers.setText("64 64")
    layers.textEdited.emit("64 64")
    wait(app, lambda: d.start.isEnabled())
    d.reject()


def test_the_queue_is_seen_and_taken_back(app, window, c):
    for name in ("b", "e"):
        c.new_run("pole", name=name, until=1_000)
    window.waiting.clock.start(0)
    assert not window.waiting.isVisible()
    c.start_after("b", "e")
    line = lambda: " ".join(x.text() for x in window.waiting.findChildren(type(window.none)))
    wait(app, lambda: window.waiting.isVisible() and "<b>b</b> begins after e" in line())
    assert "b waits until it has gone on and finished" in line()
    c.new_run("pole", name="f", until=1_000, after="b")
    wait(app, lambda: "<b>f</b> begins after b" in line())
    assert "f waits until" not in line()  # b only waits for its turn
    c.start_after("f", "")
    wait(app, lambda: "<b>f</b>" not in line())
    next(b for b in window.waiting.findChildren(QPushButton) if b.text() == "Take back").click()
    wait(app, lambda: not c.queue()["queue"])
    wait(app, lambda: "begins after" not in line())
    window.new_run()
    d = window.findChild(NewRun)
    wait(app, lambda: d.start.isEnabled() and d.when.findData("e") > 0)
    pick(d.when, "e")
    assert d.start.text() == "Add to the queue" and "If e is stopped or has a problem" in d.waits.text()
    name = d.name.text()
    d._make(True)
    wait(app, lambda: c.queue()["queue"])
    assert [(q["run"], q["after"]) for q in c.queue()["queue"]] == [(name, "e")] and status(c, name)["steps"] == 0


def test_no_run_is_left_over_when_it_cannot_wait(c, monkeypatch):
    c.new_run("pole", name="old")
    lock = Lock(c.folder / "old")
    assert lock.take()  # somebody works on it who does not know the command
    write_json(c.folder / "old/status.json", read_json(c.folder / "old/status.json") | {"state": "running"})

    def send(folder, do, given=None, seconds=0):
        raise Problem(f'"{do}" is not known here')

    monkeypatch.setattr(c, "_send", send)
    try:
        with pytest.raises(Problem, match="older POLAR"):
            c.new_run("pole", name="new", after="old")
    finally:
        lock.free()
    assert not (c.folder / "new").exists()
