"""The tab Video, with invented runs and without anything being filmed."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QLineEdit

from polar import fake
from polar.commands import Commands
from polar.rundata import RunData
from polar.window import theme
from polar.window.actions import Actions
from polar.window.video_panel import VideoPanel


class Fake(Commands):
    """Real answers about runs, invented ones about videos."""

    def __init__(self, folder: Path):
        super().__init__(folder)
        self.called: list[tuple[str, dict]] = []
        self.state = {"state": "nothing"}
        self.there: list[dict] = []

    def do(self, name, given=None):
        self.called.append((name, given))
        if name == "make_video":
            self.state = status("filming", preview=given.get("preview", False))
        if name == "cancel_video":
            self.state = self.state | {"state": "cancelled"}
        return {"videos": {"videos": self.there}, "suggest_parts": None}.get(name) or (super().do(name, given) if name == "suggest_parts" else self.state)


def status(state: str, **more) -> dict:
    parts = [{"run": "walk", "policy": "0", "state": "filmed", "share": 0.8}, {"run": "walk", "policy": "20", "state": "filming", "share": 0.4}]
    return {"state": state, "file": "/nowhere/walk 0-20.mp4", "preview": False, "share": 0.6, "seconds_left": 30, "message": "", "pid": 1, "parts": parts} | more


@pytest.fixture(scope="session")
def app():
    a = QApplication.instance() or QApplication([])
    theme.apply(a)
    return a


def spin(app, until, seconds: float = 20) -> None:
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "It did not happen"
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def panel(app, tmp_path):
    for name in ("walk", "other"):
        folder, g = tmp_path / "runs" / name, np.random.default_rng(1)
        fake.make(folder)
        for u in range(1, 61):
            fake.update(folder, u, g)
        for u in range(0, 61, 10):
            (folder / "policies" / f"{u:08}.npz").touch()
    commands = Fake(tmp_path / "runs")
    actions = Actions(commands)
    p = VideoPanel(actions, tmp_path / "runs")
    p.commands, p.said = commands, []
    actions.said.connect(lambda text, problem: p.said.append((text, problem)))
    p.resize(1100, 800)
    p.show()
    p.show_run(RunData(tmp_path / "runs" / "walk"))
    spin(app, lambda: len(p.curve[0]) and p.of.count() == 2)
    yield p
    p.close()
    p.deleteLater()


def policies(p: VideoPanel) -> list[tuple[str, str]]:
    return [(x["run"].name, x["policy"]) for x in p.parts]


def click(p: VideoPanel, update: float) -> None:
    p.plot.canvas.pointed.emit(update)
    p.plot.canvas.clicked.emit()


def test_a_click_adds_the_nearest_saved_policy_where_it_belongs(app, panel):
    assert not panel.make.isEnabled() and panel.none.isVisible()
    for x in (38, 11, 11.5):
        click(panel, x)
    assert policies(panel) == [("walk", "10"), ("walk", "40")] and "already" in panel.said[-1][0]
    assert panel.make.isEnabled() and len(panel.plot.numbers) == 2
    panel.of.setCurrentText("other")
    spin(app, lambda: panel.source.name == "other" and len(panel.curve[0]))
    assert not panel.plot.numbers  # those are parts of the other curve
    click(panel, 21)
    assert policies(panel)[-1] == ("other", "20") and len(panel.plot.numbers) == 1
    panel.move(2, -1)
    panel.remove(0)
    assert policies(panel) == [("other", "20"), ("walk", "40")]
    panel._undo()
    assert policies(panel) == [("walk", "10"), ("other", "20"), ("walk", "40")]


def test_the_suggestion_can_be_taken_back(app, panel):
    click(panel, 40)
    panel.rows.findChildren(QLineEdit)[0].textEdited.emit("Her walk")
    panel.suggest.click()
    spin(app, lambda: len(panel.parts) > 1)
    assert policies(panel)[0] == ("walk", "0") and all(p["explained"] for p in panel.parts)
    panel.undo.click()
    assert policies(panel) == [("walk", "40")] and panel.parts[0]["caption"] == "Her walk"
    # Another run has parts of its own, and these are still here afterwards
    mine = panel.run
    panel.show_run(RunData(panel.folder / "other"))
    assert panel.parts == []
    panel.show_run(mine)
    assert policies(panel) == [("walk", "40")]


def test_what_was_chosen_goes_to_the_command(app, panel):
    click(panel, 0)
    click(panel, 60)
    caption, explained = panel.rows.findChildren(QLineEdit)[:2]
    caption.textEdited.emit("At first")
    explained.textEdited.emit("Nothing works = yet.")
    panel.kind.group.buttons()[1].click()
    assert not panel.turns.isVisible(), "no view goes round the robot"
    panel.views[0].setCurrentText("From low down")
    assert panel.turns.isVisible() and panel.turns.currentText() == "0.5"
    panel.turns.setCurrentText("0.25")
    panel.slow.setText("2")
    panel.slow.edited.emit()
    assert "48 s" in panel.summary.text() and not panel.views[1].isVisible()
    panel.seconds.setText("1")
    panel.seconds.edited.emit()
    assert not panel.make.isEnabled() and "at least 3" in panel.summary.text()
    panel.seconds.setText("5")
    panel.seconds.edited.emit()
    panel.name.setText("first")
    panel.make.click()
    spin(app, lambda: panel.working.isVisible())
    given = next(g for n, g in panel.commands.called if n == "make_video")
    assert given["views"] == ["low"] and (given["seconds"], given["slow"], given["turns"], given["fps"], given["out"]) == (5, 2, 0.25, 25, "first")
    assert [(Path(p["run"]).name, p["policy"], p["caption"], p["explained"]) for p in given["parts"]] == [("walk", "0", "At first", "Nothing works = yet."), ("walk", "60", "", "")]


def test_progress_cancel_and_the_end(app, panel):
    click(panel, 0)
    panel.make.click()
    spin(app, lambda: panel.working.isVisible())
    assert not panel.ready.isVisible() and not panel.looks[0].isEnabled()
    assert [b.value() for b, _ in panel.bars] == [800, 400] and "30 s left" in panel.left.text() and "walk 0-20" in panel.what.text()
    panel.cancel.click()
    spin(app, lambda: panel.ready.isVisible())
    assert "cancelled" in panel.said[-1][0] and panel.looks[0].isEnabled()
    # Claude begins one, and it ends with a fault, then one that works
    for end, text, problem in ((status("problem", message="ffmpeg could not write the video"), "ffmpeg could not", True), (status("finished"), "is finished", False)):
        panel.commands.state = status("drawing")
        panel._ask()
        spin(app, lambda: panel.working.isVisible())
        panel.commands.state = end
        spin(app, lambda: panel.ready.isVisible())
        assert text in panel.said[-1][0] and panel.said[-1][1] is problem


def test_a_preview_is_shown(app, panel, tmp_path):
    from PySide6.QtGui import QImage

    image = QImage(1920, 1080, QImage.Format.Format_RGB32)
    image.fill(0xFF00FF)
    image.save(str(tmp_path / "preview.png"))
    click(panel, 0)
    click(panel, 30)
    panel.looks[1].click()
    spin(app, lambda: panel.working.isVisible())
    given = next(g for n, g in panel.commands.called if n == "make_video")
    assert given["preview"] and [p["policy"] for p in given["parts"]] == ["30"]
    panel.commands.state = status("finished", preview=True, file=str(tmp_path / "preview.png"))
    spin(app, lambda: panel.preview_file)
    assert not panel.picture.pixmap().isNull() and panel.previewed.text() == "Part 2"


def test_finished_videos_are_listed_and_a_task_without_yars_has_one_view(app, panel):
    panel.commands.there = [{"name": "old walk", "file": "/nowhere/old walk.mp4", "time": time.time(), "seconds": 47.8, "megabytes": 67.1}]
    folder = panel.folder / "pole"
    shutil.copytree(panel.folder / "other", folder)
    task = json.loads((folder / "task.json").read_text()) | {"uses_yars": False}
    (folder / "task.json").write_text(json.dumps(task))
    panel.show_run(RunData(folder))
    assert panel.choices.isVisible() and panel.ready.isVisible() and not panel.kind.isVisible() and not panel.views[0].isVisible() and panel._views() == ["front"]
    panel.show_run(RunData(panel.folder / "other"))
    assert panel.kind.isVisible() and panel.views[0].isVisible() and len(panel._views()) == 3
    spin(app, lambda: panel.shown)
    said = [w.text() for w in panel.finished.findChildren(type(panel.cannot))]
    assert {"old walk", "48 s", "67 MB"} <= set(said)
    panel._open("/nowhere/old walk.mp4")
    assert "could not be opened" in panel.said[-1][0]
    panel.show_run(None)
    assert "Choose a run" in panel.cannot.text()


def test_runs_that_go_on_from_each_other_share_one_curve(panel, app, tmp_path):
    runs = tmp_path / "runs"
    for name, start in (("lesson-1", None), ("lesson-2", {"run": "lesson-1", "update": 40, "steps": 1})):
        shutil.copytree(runs / "walk", runs / name)
        config = json.loads((runs / name / "config.json").read_text())
        (runs / name / "config.json").write_text(json.dumps(config | {"name": name, "from": start}))
    panel.show_run(RunData(runs / "lesson-2"))
    spin(app, lambda: panel.of.findText("lesson, all runs") >= 0)
    panel.of.setCurrentText("lesson, all runs")
    spin(app, lambda: len(panel.curve[0]) and panel.curve[0][-1] == 100)  # 40 of the first one, 60 of the second
    assert panel.curve[2] == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    for update in (70, 0, 40):
        panel.add(update)
    assert [(p["run"].name, p["policy"]) for p in panel.parts] == [("lesson-1", "0"), ("lesson-1", "40"), ("lesson-2", "30")]
    assert [panel._shown_at(p) for p in panel.parts] == [0, 40, 70]
    panel._suggest()
    spin(app, lambda: any(p["caption"] == "Lesson 2 of 2" for p in panel.parts))
    assert [p["run"].name for p in panel.parts] == ["lesson-1", "lesson-1", "lesson-2"]
    assert panel.words.placeholderText() == "lesson learns to walk"
    fake.update(runs / "lesson-2", 61, np.random.default_rng(2))
    panel.run = panel.known[runs / "lesson-1"]  # the last one learns while another one is chosen
    panel.drawn = -1e9
    panel._refresh_story()
    spin(app, lambda: panel.curve[0][-1] == 101)
