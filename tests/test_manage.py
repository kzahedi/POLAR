"""Whole runs are archived, renamed and deleted. The Trash is always a folder of the test, never the real one."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from polar import __main__, fake, manage, mcp
from polar.commands import Commands
from polar.live import Loan
from polar.run.folder import IN_USE, Lock, Problem, read_json, write_json
from stubs import kill_all, wait_for


@pytest.fixture(autouse=True)
def trash(tmp_path, monkeypatch) -> Path:
    place = tmp_path / "trash"
    place.mkdir()

    def to_trash(folder: Path) -> str:
        os.rename(folder, place / folder.name)
        return str(place / folder.name)

    monkeypatch.setattr(manage, "to_trash", to_trash)
    return place


@pytest.fixture
def c(tmp_path):
    commands = Commands(tmp_path / "runs")
    yield commands
    kill_all(commands)


def make(folder: Path, updates: int = 5, state: str = "finished", **config) -> Path:
    g = np.random.default_rng(1)
    fake.make(folder)
    for u in range(1, updates + 1):
        fake.update(folder, u, g)
    write_json(folder / "status.json", read_json(folder / "status.json") | {"state": state})
    write_json(folder / "config.json", read_json(folder / "config.json") | {"created": f"2026-01-01T00:00:00.{time.monotonic_ns()}"} | config)
    return folder


def contents(folder: Path) -> dict[str, bytes]:
    """Every file, without the locks."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix != ".lock"}


def names(c: Commands) -> tuple[set[str], set[str]]:
    return {p.name for p in c.runs()}, {p.name for p in manage.archived(c.folder)}


def chain(c: Commands) -> dict[str, str | None]:
    return {p.name: read_json(p / "config.json").get("next") for p in c.runs()}


@pytest.fixture
def three(c) -> Commands:
    """Three random starts, the first one has not begun."""
    c.new_run("pole", name="p", random_starts=3)
    assert chain(c) == {"p seed 1": "p seed 2", "p seed 2": "p seed 3", "p seed 3": None}
    return c


# The queue


def test_who_waits_for_a_run_follows_it(c):
    for n in ("one", "two", "three"):
        c.new_run("pole", name=n, until=1000)
    c.start_after("two", "one")
    c.start_after("three", "two")
    c.rename("two", "deux")
    assert chain(c) == {"one": "deux", "deux": "three", "three": None}
    c.archive("deux")
    assert chain(c) == {"one": "three", "three": None}, "the gap is closed"
    c.bring_back("deux")
    assert chain(c) == {"one": "three", "three": None, "deux": None}, "it does not push itself into the queue again"
    c.delete_run("three")
    assert chain(c) == {"one": None, "deux": None}


def test_random_starts_in_a_queue(three):
    three.new_run("pole", name="first", until=1000)
    three.new_run("pole", name="last", until=1000)
    three.start_after("p seed 1", "first")
    three.start_after("last", "p seed 3")
    whole = {"first": "p seed 1", "p seed 1": "p seed 2", "p seed 2": "p seed 3", "p seed 3": "last", "last": None}
    assert chain(three) == whole
    for name, then in (("p seed 1", {"first": "p seed 2"}), ("p seed 2", {"p seed 1": "p seed 3"}), ("p seed 3", {"p seed 2": "last"})):
        three.archive(name)
        assert chain(three) == {k: v for k, v in (whole | then).items() if k != name}
        three.bring_back(name)
        assert chain(three) == whole, "at its place again, and nothing is lost before or behind them"


def test_a_working_run_that_starts_it_stands_in_the_way(c):
    for n in ("one", "two"):
        c.new_run("pole", name=n, until=1000)
    c.start_after("two", "one")
    lock = Lock(c.folder / "one")
    assert lock.take()
    try:
        with pytest.raises(Problem, match='Take "two" out of the queue'):
            c.archive("two")
    finally:
        lock.free()
    assert chain(c) == {"one": "two", "two": None}


def test_its_own_task_file_moves_along(c):
    c.new_run("pole", name="one")
    own = c.folder / "one" / "task.py"
    config = read_json(c.folder / "one" / "config.json")
    write_json(c.folder / "one" / "config.json", config | {"task": config["task"] | {"file": str(own.resolve())}})
    c.rename("one", "two")
    file = lambda folder: Path(read_json(folder / "config.json")["task"]["file"])
    assert file(c.folder / "two") == (c.folder / "two" / "task.py").resolve()
    c.archive("two")
    assert file(manage.archive_folder(c.folder) / "two").is_file()
    c.bring_back("two")
    assert file(c.folder / "two").is_file() and c.check("two") is not None


# Archive


def test_archive_keeps_everything_and_brings_it_back(c):
    a, before = make(c.folder / "a"), None
    make(c.folder / "b")
    before = contents(a)
    found = c.archive("a")
    assert names(c) == ({"b"}, {"a"}) and [r["run"] for r in c.status()["runs"]] == ["b"]
    assert contents(Path(found["folder"])) == before and Path(found["folder"]).parent.parent == c.folder.parent
    assert [r["run"] for r in c.archived()["runs"]] == ["a"] and c.archived()["runs"][0]["update"] == 5
    c.bring_back("a")
    assert names(c) == ({"a", "b"}, set()) and contents(a) == before


def test_a_name_in_the_archive_stays_taken(c):
    c.new_run("pole")
    c.archive("pole-1")
    assert c.new_run("pole")["run"] == "pole-2"
    with pytest.raises(Problem, match="in the archive"):
        c.new_run("pole", name="Pole-1")
    with pytest.raises(Problem, match="in the archive"):
        c.rename("pole-2", "pole-1")
    make(c.folder / "pole-1")  # a person put it there by hand
    with pytest.raises(Problem, match="already a run"):
        c.bring_back("pole-1")
    with pytest.raises(Problem, match="two runs"):
        c.delete_run("pole-1")
    with pytest.raises(Problem, match="already"):
        c.archive("pole-1")
    assert names(c) == ({"pole-1", "pole-2"}, {"pole-1"})


# Who uses a run


@pytest.mark.parametrize("name, says", [("runner.lock", "is working"), ("trial.lock", "is being tested"), (IN_USE, "shown live or filmed")])
def test_a_run_in_use_stays_where_it_is(c, trash, name, says):
    a = make(c.folder / "a")
    before, lock = contents(a), Lock(a, name)
    assert lock.take()
    for do in (lambda: c.archive("a"), lambda: c.rename("a", "b"), lambda: c.delete_run("a")):
        with pytest.raises(Problem, match=says):
            do()
    assert says in manage.hindrance(c.folder, a)
    assert names(c) == ({"a"}, set()) and contents(a) == before and not list(trash.iterdir())
    c.mark("a", note="this works", star=True)
    lock.free()
    assert manage.hindrance(c.folder, a) == ""
    c.rename("a", "b")


def test_whoever_shows_or_films_a_run_holds_it(c):
    a = make(c.folder / "a")
    write_json(a / "task.json", read_json(a / "task.json") | {"uses_yars": False})
    one, two = Loan(a), Loan(a)  # both at once are possible
    one.take()
    one.give_back()
    assert "shown live or filmed" in manage.hindrance(c.folder, a)
    two.give_back()
    assert manage.hindrance(c.folder, a) == ""


def test_the_player_of_live_holds_the_run(c):
    c.new_run("pole", name="p", until=4000, settings={"steps_per_update": 2000}, start=True)
    wait_for(lambda: c.status("p")["state"] == "finished")
    player = subprocess.Popen([sys.executable, "-m", "polar.live", str(c.folder / "p"), "--policy", "best"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        while json.loads(player.stdout.readline())["kind"] != "ready":
            pass
        with pytest.raises(Problem, match="shown live"):
            c.archive("p")
    finally:
        player.communicate('{"do": "end"}\n', timeout=20)
    c.archive("p")


def test_a_working_run_has_to_be_stopped_first(c, trash):
    c.new_run("pole", name="p", until=100_000_000, start=True)
    for do in (lambda: c.archive("p"), lambda: c.rename("p", "q"), lambda: c.delete_run("p")):
        with pytest.raises(Problem, match="Stop it first"):
            do()
    c.mark("p", note="looks good", star=True)
    c.change("p", simulators=1)
    assert c.status("p")["note"] == "looks good" and c.status("p")["star"] is True
    c.stop("p")
    c.rename("p", "q")
    steps = c.status("q")["steps"]
    c.start("q")  # it goes on under its new name
    wait_for(lambda: c.status("q")["steps"] > steps)
    c.stop("q")


# Rename


def test_rename(c):
    a = make(c.folder / "a")
    before = contents(a)
    c.rename("a", "A walk (1)", by="claude")
    after = contents(c.folder / "A walk (1)")
    line = c.log("A walk (1)")["changes"][-1]
    assert line["what"] == {"name": ["a", "A walk (1)"]} and line["by"] == "claude"
    assert {k: v for k, v in after.items() if k != "changes.jsonl"} == {k: v for k, v in before.items() if k != "changes.jsonl"}
    c.rename("A walk (1)", "a walk (1)")  # only capitals
    assert names(c)[0] == {"a walk (1)"}


@pytest.mark.parametrize("to, says", [("../b", "cannot be the name"), ("", "cannot be the name"), (" b", "cannot be the name"), ("b", "already a run"), ("a", "this name already")])
def test_wrong_names(c, to, says):
    a = make(c.folder / "a")
    make(c.folder / "b")
    before = contents(a)
    with pytest.raises(Problem, match=says):
        c.rename("a", to)
    assert names(c)[0] == {"a", "b"} and contents(a) == before


def test_the_exact_name_is_needed(c, trash):
    make(c.folder / "Walk")
    for name in ("", "walk", "Wal", "../runs/Walk", str(c.folder / "Walk")):
        for do in (c.archive, c.delete_run, c.about_run, lambda n: c.rename(n, "x"), lambda n: c.mark(n, star=True)):
            with pytest.raises(Problem, match="exact name"):
                do(name)
    assert names(c) == ({"Walk"}, set()) and not list(trash.iterdir())


# Several random starts


def test_random_starts_find_each_other_after_a_rename(three):
    three.rename("p seed 2", "second")
    assert chain(three) == {"p seed 1": "second", "second": "p seed 3", "p seed 3": None}
    assert [r["run"] for r in three.random_starts("second")["runs"]] == ["p seed 1", "second", "p seed 3"]
    three.rename("p seed 1", "first")
    three.rename("p seed 3", "third")
    assert chain(three) == {"first": "second", "second": "third", "third": None}
    with pytest.raises(Problem, match="already random starts"):
        three.new_run("pole", name="p", random_starts=2)


@pytest.mark.parametrize("order", [("p seed 1", "p seed 2"), ("p seed 2", "p seed 1"), ("p seed 3", "p seed 2")])
def test_random_starts_close_the_gap_and_open_it_again(three, order):
    before = {p.name: contents(p) for p in three.runs()}
    three.archive(order[0])
    left = [n for n in ("p seed 1", "p seed 2", "p seed 3") if n != order[0]]
    assert chain(three) == {left[0]: left[1], left[1]: None}
    three.archive(order[1])
    assert list(chain(three).values()) == [None]
    for name in order:
        three.bring_back(name)
    assert {p.name: contents(p) for p in three.runs()} == before


def test_delete_closes_the_gap(three):
    three.delete_run("p seed 2")
    assert chain(three) == {"p seed 1": "p seed 3", "p seed 3": None}


def test_who_starts_the_run_must_not_be_working(three, trash):
    first = Lock(three.folder / "p seed 1")
    assert first.take()
    for do in (lambda: three.archive("p seed 2"), lambda: three.rename("p seed 2", "x"), lambda: three.delete_run("p seed 2")):
        with pytest.raises(Problem, match='"p seed 1" is working and starts "p seed 2"'):
            do()
    assert "p seed 1" in manage.hindrance(three.folder, three.folder / "p seed 2")
    assert chain(three) == {"p seed 1": "p seed 2", "p seed 2": "p seed 3", "p seed 3": None} and not list(trash.iterdir())
    assert manage.hindrance(three.folder, three.folder / "p seed 3") == ""
    three.archive("p seed 3")  # nobody who works names it
    assert "message" not in three.bring_back("p seed 3")
    first.free()
    three.archive("p seed 2")
    assert first.take()
    config = (three.folder / "p seed 1" / "config.json").read_bytes()
    assert "Start it yourself" in three.bring_back("p seed 2")["message"]
    assert (three.folder / "p seed 1" / "config.json").read_bytes() == config  # never written while it works
    first.free()


def test_the_next_one_starts_under_its_new_name(c):
    c.new_run("pole", name="p", random_starts=2, until=4000, settings={"steps_per_update": 2000})
    c.rename("p seed 2", "second")
    c.start("p seed 1")
    wait_for(lambda: c.status("second")["state"] == "finished", 60)


# Delete


def test_delete_goes_to_the_trash(c, trash):
    a = make(c.folder / "a")
    before = contents(a)
    found = c.delete_run("a")
    assert contents(trash / "a") == before and names(c) == (set(), set())
    assert found["run"] == "a" and found["update"] == 5 and found["megabytes"] > 0 and found["trash"] == str(trash / "a")
    make(c.folder / "b")
    c.archive("b")
    c.delete_run("b")
    assert (trash / "b" / "config.json").exists() and names(c) == (set(), set())


def test_without_a_trash_nothing_is_deleted(three, monkeypatch):
    before = {p.name: contents(p) for p in three.runs()}

    def none(folder):
        raise Problem("could not be put into the Trash, so nothing was deleted")

    monkeypatch.setattr(manage, "to_trash", none)
    with pytest.raises(Problem, match="nothing was deleted"):
        three.delete_run("p seed 2")
    assert {p.name: contents(p) for p in three.runs()} == before


@pytest.mark.parametrize("answer, worked", [((True, "/somewhere/a"), True), (False, False), ((False, ""), False)])
def test_what_the_system_says_about_the_trash(tmp_path, monkeypatch, answer, worked):
    from PySide6 import QtCore

    monkeypatch.undo()  # the real to_trash, but with a QFile that is not
    gone = tmp_path / "a"
    if not worked:
        gone.mkdir()

    class File:
        moveToTrash = staticmethod(lambda path: answer)

    monkeypatch.setattr(QtCore, "QFile", File)
    if worked:
        assert manage.to_trash(gone) == "/somewhere/a"
    else:
        with pytest.raises(Problem, match="nothing was deleted"):
            manage.to_trash(gone)


# Halfway


@pytest.mark.parametrize("fails", ["rename", "first write", "second write", "line"])
@pytest.mark.parametrize("what", ["archive", "rename", "bring back"])
def test_a_step_that_fails_leaves_everything_as_it_was(three, monkeypatch, fails, what):
    if what == "bring back":
        three.archive("p seed 2")
    before = {str(p): contents(p) for p in three.runs() + manage.archived(three.folder)}
    count = {"write": 0}
    real_rename, real_write = os.rename, manage.write_json

    def rename(a, b):
        monkeypatch.setattr(manage.os, "rename", real_rename)
        raise OSError(28, "No space left on device")

    def write(path, value):
        count["write"] += 1
        if count["write"] == {"first write": 1, "second write": 2}[fails]:
            raise OSError(28, "No space left on device")
        real_write(path, value)

    def line(*_):
        raise OSError(28, "No space left on device")

    if fails == "rename":
        monkeypatch.setattr(manage.os, "rename", rename)
    elif fails == "line":
        monkeypatch.setattr(manage, "append", line)
    else:
        monkeypatch.setattr(manage, "write_json", write)
    do = {"archive": lambda: three.archive("p seed 2"), "rename": lambda: three.rename("p seed 2", "x"), "bring back": lambda: three.bring_back("p seed 2")}[what]
    happens = fails in ("rename", "first write") or fails == "line" and what == "rename"
    if not happens:
        do()  # it has fewer steps than that
        return
    with pytest.raises(Problem, match="stays as it was: No space left"):
        do()
    assert {str(p): contents(p) for p in three.runs() + manage.archived(three.folder)} == before
    monkeypatch.undo()
    assert all(manage.hindrance(three.folder, p) == "" for p in three.runs())  # nothing stays locked


def test_it_says_so_if_not_everything_could_be_put_back(three, monkeypatch):
    real = os.rename
    moved = []

    def once(a, b):
        if moved:
            raise OSError(5, "Input/output error")
        moved.append(real(a, b))

    monkeypatch.setattr(manage.os, "rename", once)
    monkeypatch.setattr(manage, "write_json", lambda *_: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    with pytest.raises(Problem, match="not everything could be put back. Nothing was deleted"):
        three.archive("p seed 2")
    assert names(three) == ({"p seed 1", "p seed 3"}, {"p seed 2"})


# Note, star, space


def test_note_and_star(c):
    make(c.folder / "a", state="stopped")
    config = (c.folder / "a" / "config.json").read_bytes()
    assert c.mark("a", note="  the first good one ") == {"run": "a", "note": "the first good one", "star": False}
    assert c.mark("a", star=True)["note"] == "the first good one"
    assert c.status()["runs"][0]["star"] is True and c.mark("a")["star"] is True
    c.archive("a")
    assert c.archived()["runs"][0]["note"] == "the first good one"
    c.mark("a", note="", star=False)
    c.bring_back("a")
    assert "note" not in c.status("a") and "star" not in c.status("a")
    assert (c.folder / "a" / "config.json").read_bytes() == config
    with pytest.raises(Problem, match="too long"):
        c.mark("a", note="x" * 5000)


def test_space_says_what_delete_can_free(c):
    a = make(c.folder / "a")
    for i in range(10):
        (a / "recordings" / f"{i:08d}.npz").write_bytes(b"x" * 100_000)
        (a / "policies" / f"{i:08d}.npz").write_bytes(b"x" * 10_000)
    (a / "policies" / "best.npz").write_bytes(b"x" * 10_000)
    (a / "set aside" / "then" / "recordings").mkdir(parents=True)
    (a / "set aside" / "then" / "recordings" / "00000001.npz").write_bytes(b"x" * 50_000)
    known = c.about_run("a")
    space = known["space"]
    assert space["recordings"] == {"files": 10, "megabytes": 1.0} and space["policies"] == {"files": 10, "megabytes": 0.1} and space["set aside"] == {"files": 1, "megabytes": 0.05}
    assert space["all"]["megabytes"] == pytest.approx(sum(space[n]["megabytes"] for n in ("recordings", "policies", "set aside", "rest")), abs=0.01)
    returns = [m["values"]["return"] for m in map(json.loads, (a / "metrics.jsonl").read_text().splitlines())]
    assert known["best"] == pytest.approx(max(returns), rel=1e-4) and known["update"] == 5
    assert c.delete("recordings", "a", keep=4)["megabytes"] == pytest.approx(0.6)
    assert c.about_run("a")["space"]["recordings"]["files"] == 4


# Terminal and MCP


def test_terminal(c, trash, monkeypatch, capsys):
    monkeypatch.setattr("polar.commands.runs_folder", lambda: c.folder)
    make(c.folder / "a")
    said = lambda *words: (__main__.main(list(words)), capsys.readouterr())
    assert said("mark", "a", "--note", "good", "--star")[0] == 0 and manage.marks(c.folder / "a") == {"note": "good", "star": True}
    assert '"star": true' in said("mark", "a")[1].out
    assert said("rename", "a", "b")[0] == 0 and said("archive", "b")[0] == 0 and '"b"' in said("archived")[1].out
    assert said("bring-back", "b")[0] == 0 and '"recordings"' in said("space", "b")[1].out
    asked = []
    for answer, code in (("no", 1), ("", 1), ("yes", 0)):
        monkeypatch.setattr("builtins.input", lambda text, a=answer: asked.append(text) or a)
        result, out = said("delete-run", "b")
        assert result == code and "best return" in out.out and "size" in out.out and "updates" in out.out
        assert (c.folder / "b").exists() == bool(code)
    assert len(asked) == 3 and (trash / "b").exists()
    assert said("delete-run", "b")[0] == 1 and len(asked) == 3
    with pytest.raises(SystemExit):
        said("delete-run")


def test_mcp(c, trash, monkeypatch, tmp_path):
    monkeypatch.setattr("polar.commands.runs_folder", lambda: c.folder)
    monkeypatch.setattr(mcp, "WINDOW", tmp_path / "no window")
    make(c.folder / "a")
    for tool in ("delete_run", "archive_run", "rename_run", "bring_back_run"):
        with pytest.raises(Problem, match='needs "run"'):
            mcp.call(tool, {"to": "x"} if tool == "rename_run" else {})
    assert mcp.TOOLS["delete_run"]["annotations"]["destructiveHint"]
    mcp.call("rename_run", {"run": "a", "to": "b"})
    assert c.log("b")["changes"][-1]["by"] == "claude"
    mcp.call("mark_run", {"run": "b", "star": True})
    mcp.call("archive_run", {"run": "b"})
    assert mcp.call("archived_runs", {})["runs"][0]["star"] is True
    mcp.call("bring_back_run", {"run": "b"})
    assert mcp.call("run_size", {"run": "b"})["update"] == 5
    with pytest.raises(Problem, match="no run"):
        mcp.call("delete_run", {"run": "newest"})
    mcp.call("delete_run", {"run": "b"})
    assert (trash / "b").exists() and not c.runs()


# The window


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    from polar.window import theme

    a = QApplication.instance() or QApplication([])
    theme.apply(a)
    return a


def wait(app, until, seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "it took too long"
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def window(app, c):
    from polar.window.app import Window

    for name in ("one", "two", "three"):
        make(c.folder / name)
    w = Window(c.folder, c)
    w.resize(1200, 800)
    w.show()
    wait(app, lambda: w.run is not None and len(w.model.rows) == 3)
    yield w
    w.leaving = True
    w.close()


def shown(w) -> list[str]:
    return [r[0].name for r in w.model.rows]


def menu_of(app, w, name: str, archived: bool = False) -> dict:
    """Opens the menu and gives its entries by name."""
    from PySide6.QtCore import QPoint

    w.menu.open((manage.archive_folder(w.folder) if archived else w.folder) / name, QPoint(50, 50), archived)
    wait(app, lambda: w.menu.menu is not None and w.menu.menu.isVisible())
    return {a.text(): a for a in w.menu.menu.actions() if a.text()}


def choose(app, w, entry) -> None:
    entry.trigger()
    w.menu.menu.close()
    wait(app, lambda: w.menu.menu is None)


def test_menu_archives_and_brings_back(app, window, c):
    w = window
    assert shown(w) == ["three", "two", "one"] and w.run.name == "three" and w.archive.isHidden()
    entries = menu_of(app, w, "three")
    assert list(entries) == ["New run like this…", "Begin after…", "Star", "Note…", "Rename…", "Free up space…", entries and next(n for n in entries if n.startswith("Show")), "Archive", "Move to Trash…"]
    assert all(e.isEnabled() for e in entries.values())
    choose(app, w, entries["Archive"])
    wait(app, lambda: w.run and w.run.name == "two" and shown(w) == ["two", "one"])  # its neighbour
    assert w.archive.isVisible() and "(1)" in w.archive.fold.text() and not w.archive.list.isVisible()
    w.archive.fold.click()
    wait(app, lambda: w.archive.list.isVisible() and w.archive.model.rows[0][2] > 0)
    entries = menu_of(app, w, "three", archived=True)
    assert "Archive" not in entries and "Rename…" not in entries
    choose(app, w, entries["Bring back"])
    wait(app, lambda: shown(w) == ["three", "two", "one"])
    assert w.run.name == "two" and w.archive.isHidden()


def test_menu_says_why_something_does_not_work(app, window, c):
    lock = Lock(c.folder / "two")
    assert lock.take()
    entries = menu_of(app, window, "two")
    for name in ("Archive", "Rename…", "Move to Trash…"):
        assert not entries[name].isEnabled() and "Stop it first" in entries[name].toolTip()
    assert window.menu.menu.toolTipsVisible() and entries["Star"].isEnabled() and entries["Note…"].isEnabled()
    window.menu.menu.close()
    lock.free()


def test_the_menu_opens_with_the_keyboard_and_the_button(app, window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    asked = []
    window.menu.open = lambda folder, where, archived=False: asked.append((folder.name, archived))
    window.list.setFocus()
    QTest.keyClick(window.list, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(window.list, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
    window.more.click()
    assert asked == [("three", False)] * 3
    at = window.list.visualRect(window.model.index(1)).center()
    QTest.mouseClick(window.list.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at)
    app.processEvents()
    assert window.wanted_run.name == "three"  # the right button chooses no other run


def test_star_and_note_are_seen_in_the_list(app, window, c):
    choose(app, window, menu_of(app, window, "one")["Star"])
    wait(app, lambda: shown(window) == ["one", "three", "two"])
    assert window.run.name == "three" and window.model.rows[window.list.currentIndex().row()][0].name == "three"
    choose(app, window, menu_of(app, window, "two")["Note…"])
    dialog = window.menu.dialog
    dialog.edit.setText("walks backwards")
    dialog.yes.click()
    wait(app, lambda: window.model.rows[2][5] == "walks backwards" and window.menu.dialog is None)
    assert "walks backwards" in window.model.data(window.model.index(2), 3)
    wait(app, lambda: window.list.visualRect(window.model.index(2)).height() == 66)


def test_the_chosen_run_keeps_its_place_under_a_new_name(app, window, c):
    window.choose(c.folder / "one")
    wait(app, lambda: window.run.name == "one")
    choose(app, window, menu_of(app, window, "one")["Rename…"])
    dialog = window.menu.dialog
    dialog.edit.setText("two")
    dialog.yes.click()
    wait(app, lambda: dialog.problem.isVisible())
    assert "already a run" in dialog.problem.text() and dialog.isVisible()
    dialog.edit.setText("uno")
    dialog.yes.click()
    wait(app, lambda: window.run.name == "uno")
    assert shown(window) == ["three", "two", "uno"]


def test_the_trash_asks_first(app, window, c, trash):
    choose(app, window, menu_of(app, window, "two")["Move to Trash…"])
    dialog = window.menu.dialog
    wait(app, lambda: dialog.yes.isEnabled())
    assert "two" in dialog.windowTitle() and "MB" in dialog.values["Size"].text() and dialog.values["Updates"].text().startswith("5 (") and dialog.values["Best return"].text()[0].isdigit()
    assert dialog.cancel.isDefault()
    dialog.reject()
    wait(app, lambda: window.menu.dialog is None)
    assert shown(window) == ["three", "two", "one"] and not list(trash.iterdir())
    choose(app, window, menu_of(app, window, "two")["Move to Trash…"])
    wait(app, lambda: window.menu.dialog.yes.isEnabled())
    window.menu.dialog.yes.click()
    wait(app, lambda: shown(window) == ["three", "one"])
    assert (trash / "two").exists() and window.run.name == "three"


def test_nobody_can_agree_before_the_dialog_says_what_is_lost(app, window, c):
    from polar.window.run_menu import Delete

    class Slow:
        def do(self, owner, name, then, failed, **given):
            self.asked, self.then, self.failed = (name, given), then, failed

    slow = Slow()
    dialog = Delete(window, slow, c.folder / "two")
    assert slow.asked == ("about_run", {"run": "two"}) and not dialog.yes.isEnabled()
    slow.failed("The drive is asleep")
    assert not dialog.yes.isEnabled() and "asleep" in dialog.problem.text()
    slow.then(c.about_run("two"))
    assert dialog.yes.isEnabled()


def test_free_up_space(app, window, c):
    for i in range(10):
        (c.folder / "two" / "recordings" / f"{i:08d}.npz").write_bytes(b"x" * 100_000)
    choose(app, window, menu_of(app, window, "two")["Free up space…"])
    dialog = window.menu.dialog
    wait(app, lambda: dialog.ticks["recordings"].isEnabled())
    assert "10 files" in dialog.sizes["recordings"].text() and not dialog.yes.isEnabled() and not dialog.ticks["policies"].isEnabled()
    dialog.ticks["recordings"].setChecked(True)
    assert not dialog.yes.isEnabled()  # 100 may stay
    dialog.keep["recordings"].setValue(3)
    assert "7 files" in dialog.sum.text() and "0.7 MB" in dialog.sum.text()
    dialog.yes.click()
    wait(app, lambda: window.menu.dialog is None)
    assert len(list((c.folder / "two" / "recordings").iterdir())) == 3


def test_all_panels_survive_when_every_run_goes(app, window, c):
    from polar.window.app import TABS

    for name in TABS:
        window.show_place("", name)
        app.processEvents()
        assert window.places[name].fault.isHidden(), name
    window.show_place("", "Compare")
    compare = window.places["Compare"].panel
    wait(app, lambda: len(compare._shown()) == 2)
    c.archive("two")  # not over the window, and it is only compared
    wait(app, lambda: [r.name for s in compare._shown() for r in s.runs] == ["three"])
    for name in ("three", "one"):
        c.archive(name)
        wait(app, lambda: name not in shown(window) and (window.run is None or window.run.name != name))
        app.processEvents()
        assert all(p.fault.isHidden() for p in window.places.values()), [(n, p.fault.text()) for n, p in window.places.items()]
    assert window.pages.currentWidget() is window.welcome and window.controls.isHidden() and window.archive.isVisible()
    window.tick()
    c.bring_back("one")
    wait(app, lambda: window.run is not None and window.run.name == "one")
    assert window.pages.currentWidget() is not window.welcome and all(p.fault.isHidden() for p in window.places.values())


def test_a_group_can_be_folded_and_opens_for_a_run_that_is_chosen(app, window, c):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    make(c.folder / "walk-1")
    make(c.folder / "walk-2")
    window.read_soon()
    wait(app, lambda: "walk" in shown(window))
    at = shown(window).index("walk")
    assert sorted(shown(window)[at + 1 : at + 3]) == ["walk-1", "walk-2"]
    chosen = window.wanted_run

    def click() -> None:
        head = window.list.visualRect(window.model.index(shown(window).index("walk")))
        QTest.mouseClick(window.list.viewport(), Qt.MouseButton.LeftButton, pos=head.center())

    click()
    assert "walk" in shown(window) and "walk-1" not in shown(window)
    assert window.wanted_run == chosen and window.model.rows[window.list.currentIndex().row()][0] == chosen
    QTest.mouseClick(window.list.viewport(), Qt.MouseButton.RightButton, pos=window.list.visualRect(window.model.index(shown(window).index("walk"))).center())
    window.choose(c.folder / "walk-1")
    assert "walk-1" in shown(window) and window.model.rows[window.list.currentIndex().row()][0].name == "walk-1"
