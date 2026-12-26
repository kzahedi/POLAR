"""Runs that belong together by their names."""

import json
from pathlib import Path

import pytest

from polar import groups
from polar.commands import Commands
from polar.run.folder import Problem


def make(folder: Path, name: str, start: tuple[str, int] | None = None, saved=(0, 50, 100), created="") -> Path:
    run = folder / name
    (run / "policies").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"created": created or name, "from": start and {"run": start[0], "update": start[1], "steps": 1}}))
    for n in saved:
        (run / "policies" / f"{n:08}.npz").touch()
    return run


def test_only_the_number_at_the_end_may_differ():
    names = ["walk-10", "walk-2", "walk-1", "walk", "walk-fast-1", "pole-3", "walk-2b"]
    assert {g: [p.name for p in m] for g, m in groups.groups([Path(n) for n in names]).items()} == {"walk": ["walk-1", "walk-2", "walk-10"]}


def test_updates_count_from_the_first_run(tmp_path):
    a, b, c = make(tmp_path, "walk-1"), make(tmp_path, "walk-2", ("walk-1", 90)), make(tmp_path, "walk-3", ("walk-2", 100))
    found = groups.story([c, a, b], "walk")
    assert [(l.run.name, l.before, l.end) for l in found] == [("walk-1", 0, 90), ("walk-2", 90, 100), ("walk-3", 190, None)]
    assert [(r.name, n) for r, n in (groups.place(found, u) for u in (0, 90, 91, 190, 500))] == [("walk-1", 0), ("walk-1", 90), ("walk-2", 1), ("walk-2", 100), ("walk-3", 310)]
    assert groups.policy(found, "145") == (b, "50") and groups.policy(found, "best") == (c, "best")


def test_runs_that_only_have_similar_names_are_no_story(tmp_path):
    make(tmp_path, "walk-1"), make(tmp_path, "walk-2"), make(tmp_path, "walk-3", ("walk-1", 50))
    c = Commands(tmp_path)
    with pytest.raises(Problem, match="did not go on from each other"):
        c.story("walk")
    assert c.story("walk-1") == [] and c.story("run") == []


def test_a_run_with_the_name_of_a_group_is_that_run(tmp_path):
    make(tmp_path, "walk"), make(tmp_path, "walk-1"), make(tmp_path, "walk-2", ("walk-1", 50))
    assert Commands(tmp_path).story("walk") == []


def test_a_part_of_a_video_can_name_the_whole_story(tmp_path):
    from polar.video import read_part

    make(tmp_path, "walk-1"), make(tmp_path, "walk-2", ("walk-1", 100))
    part = lambda run, words: (lambda w: (w.run.name, w.policy, w.caption))(read_part(Commands(tmp_path), run, words))
    assert part("walk", "150=There") == ("walk-2", "50", "There")
    assert part("walk-1", "walk:50") == ("walk-1", "50", "") and part("walk", "walk-2:0") == ("walk-2", "0", "")


def test_a_group_stands_where_its_first_run_is():
    rows = [(Path(n), n) for n in ("b-2", "a", "b-1", "c-1")]
    found = groups.arrange(rows, {"b"})
    assert [(g, [r[1] for r in m], shown) for g, m, shown in found] == [("b", ["b-2", "b-1"], False), ("", ["a"], True), ("", ["c-1"], True)]
