"""Testing in the tab Policy, and what the tab Compare says about where its numbers come from."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import pkgutil
import re
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QObject

import polar.window
from polar import fake, tester
from polar.commands import Commands
from polar.rundata import RunData
from polar.window import theme
from polar.window.actions import Actions
from polar.window.compare_panel import ComparePanel, how_now, together
from polar.window.policy_panel import PolicyPanel
from test_panels import app, pole_run, walking_run  # noqa: F401 - app is a fixture

VIRTUAL = {"metric", "event", "eventFilter", "sizeHint", "minimumSizeHint", "heightForWidth", "hasHeightForWidth", "devType", "paintEngine", "initPainter", "redirected", "sharedPainter", "nativeEvent", "inputMethodQuery",
           "focusNextPrevChild", "setVisible", "connectNotify", "disconnectNotify", "viewportSizeHint", "scrollContentsBy", "viewportEvent", "paint", "data", "rowCount", "columnCount", "index", "parent", "flags"}


def wait(app, until, seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while not until():
        app.processEvents()
        assert time.monotonic() < end, "It took too long"
        time.sleep(0.005)
    app.processEvents()


def test_no_field_hides_a_function_that_qt_calls():
    """Qt calls its virtual functions by name. If a field has the name, it finds that instead and complains."""
    bad = []
    for m in pkgutil.iter_modules(polar.window.__path__):
        module = importlib.import_module(f"polar.window.{m.name}")
        for c in ast.walk(ast.parse(inspect.getsource(module))):
            kind = getattr(module, c.name, None) if isinstance(c, ast.ClassDef) else None
            if inspect.isclass(kind) and issubclass(kind, QObject):
                base = next(b for b in kind.__mro__ if not b.__module__.startswith("polar"))
                bad += [f"{m.name}.{c.name}.{n.attr}" for n in ast.walk(c) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self"
                        and hasattr(base, n.attr) and (n.attr in VIRTUAL or n.attr.endswith("Event"))]
    assert not bad


class Told:
    """What the window says to the person."""

    def __init__(self, actions):
        self.said = []
        actions.said.connect(lambda message, problem: self.said.append((message, problem)))


@pytest.fixture
def panel(app, tmp_path):
    """The tab with the pole, whose policy is tested for real."""
    c = Commands(tmp_path / "runs")
    c.new_run("pole", name="real", settings={"policy_layers": "8", "critic_layers": "8"})
    from polar.policy import Policy

    info = json.loads((tmp_path / "runs" / "real" / "task.json").read_text())
    names = [[x["name"] for x in info[k]] for k in ("observations", "actions")]
    Policy("categorical" if info["discrete"] else "gaussian", *names, version=3, layers=[(np.ones((len(names[0]), len(names[1]))), np.zeros(len(names[1])))]).save(tmp_path / "runs" / "real" / "policies" / "last.npz")
    actions = Actions(c)
    p = PolicyPanel(actions)
    p.told = Told(actions)
    p.resize(1100, 700)
    p.show()
    p.show_run(RunData(tmp_path / "runs" / "real"))
    p.what.group.buttons()[1].setChecked(True)
    yield p
    p.close()


def cells(table) -> dict[str, list[str]]:
    return {name: [re.sub("<[^>]*>", "", table.cells[i, j].text()) for j in range(len(table.shape[0]))] for i, (name, _) in enumerate(table.shape[1], 1)}


def test_test_now(app, panel):
    t = panel.tests
    assert panel.pages.currentWidget() is t and t.go.isEnabled() and not t.which.isVisible() and t.none.isVisible() and not t.harder.isVisible()
    t.episodes.set(3)
    t._go()
    assert t.stop.isVisible() and not t.go.isVisible() and t.progress.text()
    wait(app, lambda: t.go.isVisible())
    assert len(t.kept) == 1 and "Newest, update 3, 3 episodes" in t.which.currentText()
    seen, kept = cells(t.table), t.kept[0]["rows"][0]
    assert [h for h, _ in t.table.shape[0]] == ["Mean", "Lowest", "Highest"] and seen["How they ended"][0]
    lengths = [e["length"] for e in kept["episodes"]]
    assert float(seen["Episode length"][1].replace(",", "")) == pytest.approx(min(lengths), rel=0.01)
    assert not panel.told.said
    again = PolicyPanel(panel.actions)
    again.show_run(panel.run)
    again.what.group.buttons()[1].setChecked(True)
    assert again.tests.which.count() == 1, "seen again later"


def test_cancel_in_the_window(app, panel):
    t = panel.tests
    t.episodes.set(100)
    t._go()
    wait(app, lambda: (g := tester.going(panel.run.folder)) and g["done"] >= 1)
    t._look()
    assert re.search(r"Episode \d+ of 100", t.progress.text()) and t.stop.isEnabled()
    t._cancel()
    assert not t.stop.isEnabled() and t.progress.text() == "Cancelling…"
    wait(app, lambda: t.go.isVisible())
    assert t.go.isEnabled() and not t.kept and panel.told.said == [("The test was cancelled", False)]


def test_wrong_input_cannot_be_sent(app, panel, tmp_path):
    t = panel.tests
    t.episodes.set(0)
    t._check()
    assert not t.go.isEnabled() and "Episodes" in t.wrong.text()
    panel.show_run(RunData(walking_run(tmp_path / "walk", 1)))
    assert t.harder.isVisible() and not t.none.isVisible()
    t.over.setCurrentIndex(1)
    assert t.go.isEnabled() and not t.fields["friction"].isEnabled()
    given, wrong = t._wanted()
    assert given == {"episodes": 2, "conditions": {"slope": 0.0}, "condition": "friction", "values": [0.5, 0.75, 1.0, 1.5, 2.0]} and not wrong
    for typed, says in (("1, x", "numbers"), ("1", "2 to 12"), ("", "at least two"), ("1, 99", "from 0.05 to 10")):
        t.values.setText(typed)
        t._check()
        assert says in t.wrong.text() and not t.go.isEnabled()


def test_a_series_is_shown_with_goals(app, tmp_path):
    folder = walking_run(tmp_path / "walk", 1)
    mean = lambda slip: {"return": 100.0, "length": 900, "ends": {"fell": 1, "time is up": 1}, "rewards": {}, "measures": {"Slipping": slip, "Speed": None}}
    line = {"time": time.time(), "by": "claude", "policy": "00000120", "update": 120, "episodes": 2, "seed": 1, "conditions": {"slope": -5.0}, "series": "friction", "rows": [{"value": v, "mean": mean(s), "episodes": []} for v, s in ((0.5, 0.3), (1.0, 0.1))], "cancelled": True}
    (folder / tester.FILE).write_text(json.dumps(line) + "\n")
    p = PolicyPanel(Actions(None))
    p.show_run(RunData(folder))
    t = p.tests
    assert t.which.currentText().endswith("Update 120, series over friction, slope −5°, 2 episodes each, cancelled")
    seen = cells(t.table)
    assert [h for h, _ in t.table.shape[0]] == ["0.5", "1"] and seen["Slipping"] == ["0.300", "✓ 0.100"] and seen["Speed"] == ["–", "–"]
    p.show_run(RunData(pole_run(tmp_path / "pole")))
    assert not t.kept and "No tests yet" in t.note.text()


def test_export_in_the_window(app, panel, tmp_path):
    panel._export()
    wait(app, lambda: panel.told.said)
    assert "Update 3 is in the folder" in panel.told.said[0][0] and (tmp_path / "exports" / "real update 3" / "policy.py").exists()


# ---- Compare


def run_of(folder, shift: float = 0.0, tests: int = 0, **config) -> RunData:
    g = np.random.default_rng(1)
    fake.make(folder)
    for u in range(1, 61):
        fake.update(folder, u, g)
    about = json.loads((folder / "config.json").read_text()) | config
    (folder / "config.json").write_text(json.dumps(about))
    rows = [{"update": 10 * k, "steps": 80_000 * k, "time": time.time(), "ends": {}, "episodes": 5, "values": {"return": 1000.0 * k + shift, "episode length": 1000, "measure: Slipping": 0.1 + shift / 1000}} for k in range(1, tests + 1)]
    if rows:
        (folder / "tests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return RunData(folder)


def test_what_the_numbers_are(app, tmp_path):
    tested, not_tested = run_of(tmp_path / "a", tests=3), run_of(tmp_path / "b")
    values, says = how_now(tested)
    assert values["return"] == 3000 and says == "test, update 30"
    values, says = how_now(not_tested)
    assert says == "training" and values["return"] == pytest.approx(np.mean([e["return"] for e in not_tested.episodes[-50:]]))
    p = ComparePanel(None, tmp_path)
    p.show_run(tested)
    wait(app, lambda: len(p._shown()) == 2)
    seen = cells(p.now)
    column = [h for h, _ in p.now.shape[0]].index("a")
    assert seen["Measured in"][column] == "test, update 30" and seen["Measured in"][1 - column] == "training" and seen["Return"][column] == "3,000"
    assert "Not all are measured in the same way" in p.now_head.text() and "b: no tests" in p.now_head.text()
    p.touched = True
    del p.colours[not_tested.folder]
    p.refresh()
    assert "Not all" not in p.now_head.text() and "automatic test" in p.now_head.text()


def test_random_starts_as_one_line(app, tmp_path):
    runs = [run_of(tmp_path / f"many seed {k}", 100.0 * k, tests=2 + k, group="many", seed=k) for k in (1, 2, 3)]
    x, mean, low, high = together(runs, "test: return", "update", 1)
    assert list(x) == [10, 20, 30] and list(low) == [1100, 2100, 3100] and list(high) == [1300, 2300, 3300] and list(mean) == [1200, 2200, 3200], "only as far as all have come"
    p = ComparePanel(None, tmp_path)
    p.resize(1000, 700)
    p.show()
    p.show_run(runs[0])
    wait(app, lambda: len(p._shown()) == 1 and len(p._shown()[0].runs) == 3)
    assert p.joined.isVisible() and p.now.shape[0] == (("many, 3 starts", theme.SERIES[0]),)
    seen = cells(p.now)
    assert seen["Return"] == ["4,200 (3,100 to 5,300)"] and seen["Slipping"] == ["0.300 (0.200 to 0.400)"]
    p.which_metric.setCurrentIndex(p.which_metric.findData("test: return"))
    assert p.plot.picture.series[0].band is not None and p.plot.bands[0][2].isVisible()
    p.joined.setChecked(False)
    assert len(p.plot.picture.series) == 3 and not any(b[2].isVisible() for b in p.plot.bands.values()) and len({c for _, c in p.now.shape[0]}) == 3
    assert not p.grab().isNull()


def test_the_choices_do_not_cover_each_other_in_a_small_window(app, tmp_path):
    from PySide6.QtWidgets import QWidget

    frame = QWidget()  # as in the window, which gives the page its size
    p = ComparePanel(None, tmp_path)
    p.setParent(frame)
    p.show_run(run_of(tmp_path / "a"))
    frame.resize(1160, 600)
    frame.show()
    for width in (1160, 660, 1160):
        p.setGeometry(0, 0, width, 600)
        for _ in range(5):
            app.processEvents()
        places = [w.geometry() for w in (p.which_metric, p.axis, p.smooth)]
        assert not any(a.intersects(b) for i, a in enumerate(places) for b in places[:i])
        assert all(g.right() <= width for g in places) and (places[2].top() > places[1].bottom()) == (width == 660)
    frame.close()
