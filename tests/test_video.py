"""The video export, without YARS: the pictures come from elsewhere."""

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from polar.run.folder import Problem
from polar.video import HEIGHT, LEGS, WIDTH, Drawing, Part, make, write


@pytest.fixture(scope="session", autouse=True)
def app():
    """The drawing would make a smaller one, which is not enough for the tests of the window that come later."""
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def part(tmp_path):
    from PySide6.QtGui import QColor, QImage

    rng, pictures = np.random.default_rng(1), []
    for k in range(6):
        image = QImage(120, 75, QImage.Format.Format_RGB32)
        image.fill(QColor("#a09070"))
        image.save(str(tmp_path / f"frame_{k:08d}.png"))
        pictures.append(tmp_path / f"frame_{k:08d}.png")
    ground = np.zeros((12, len(LEGS)), bool)
    ground[:, 0] = True
    return Part("walk", 20, pictures, [rng.normal(size=(12, n)) for n in (9, 5, 4)], [rng.normal(size=(9, 5)), rng.normal(size=(5, 4))], ["a", "b", "c", "d"], ground, np.arange(6) * 2, 0.02,
                {"Slipping": 0.08, "Step length": 2.5}, "", np.arange(1, 41), np.linspace(-5, 90, 40), 0.9, False)


def test_a_picture_shows_the_robot_and_which_feet_stand(part):
    from PySide6.QtGui import QColor

    from polar.window import theme

    drawing = Drawing("Walk")
    drawing.begin(part)
    image = drawing.frame(5)
    assert (image.width(), image.height()) == (WIDTH, HEIGHT)
    assert image.pixelColor(600, 400) == QColor("#a09070")
    assert image.pixelColor(1846, 556 + 11) == QColor(theme.SERIES[0])  # front left stands now
    assert image.pixelColor(1846, 556 + 22 + 11) == QColor(theme.SURFACE)  # middle left does not
    assert drawing.frame(5, fade=1.0).pixelColor(600, 400) == QColor(theme.BACKGROUND)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_file_has_all_pictures(part, tmp_path):
    out = write([part, part], tmp_path / "walk.mp4", "Walk", 25, tell=lambda text: None)
    said = __import__("subprocess").run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert said.strip() == f"{WIDTH},{HEIGHT},12"


def test_an_old_video_is_not_written_over(tmp_path, monkeypatch):
    from polar.commands import Commands

    monkeypatch.setattr("polar.video.Commands", lambda: Commands(tmp_path / "runs"))
    Commands(tmp_path / "runs").new_run("pole", name="p")
    (tmp_path / "old.mp4").write_bytes(b"old")
    with pytest.raises(Problem, match="already there"):
        make("p", ["0"], str(tmp_path / "old.mp4"))
    assert (tmp_path / "old.mp4").read_bytes() == b"old"
    with pytest.raises(Problem, match="no view"):
        make("p", ["0"], str(tmp_path / "new.mp4"), views=["behind"])
    with pytest.raises(Problem, match="or three"):
        make("p", ["0"], str(tmp_path / "new.mp4"), views=["front", "side"])
    with pytest.raises(Problem, match="slow"):
        make("p", ["0"], str(tmp_path / "new.mp4"), slow=0)
    with pytest.raises(Problem, match="Only robots in YARS"):
        make("p", ["0"], str(tmp_path / "new.mp4"))


def test_a_changed_weight_does_not_bend_the_curve():
    from types import SimpleNamespace

    from polar.video import curve

    episodes = [{"update": 0, "teacher": True, "rewards": {"forward": 9.0, "rhythm": 9.0}}] + [{"update": u, "rewards": {"forward": 10.0 * u, "rhythm": 4.0}, "return": -1.0} for u in (1, 1, 2, 3)]
    updates, returns = curve(SimpleNamespace(episodes=episodes, config={"rewards": {"forward": 1.0, "rhythm": 0.5}}))
    assert updates.tolist() == [1, 2, 3] and returns.tolist() == [12.0, 22.0, 32.0]


def test_two_small_pictures_are_below_the_large_one(part, tmp_path):
    from dataclasses import replace

    from PySide6.QtGui import QColor, QImage

    small = []
    for view, colour in (("side", "#3060a0"), ("top", "#a03060")):
        image = QImage(60, 30, QImage.Format.Format_RGB32)
        image.fill(QColor(colour))
        image.save(str(tmp_path / f"{view}.png"))
        small.append(replace(part, view=view, pictures=[tmp_path / f"{view}.png"] * 6))
    part.small = tuple(small)
    drawing = Drawing("Walk")
    drawing.begin(part)
    image = drawing.frame(3)
    assert [image.pixelColor(x, y).name() for x, y in ((600, 400), (300, 880), (900, 880))] == ["#a09070", "#3060a0", "#a03060"]


def test_an_explanation_is_in_the_large_picture(part):
    from polar.video import ALONE, LEFT, TOP

    drawing = Drawing("Walk")
    drawing.begin(part)
    before = drawing.frame(2)
    part.explained = "Her feet still slide"
    after = drawing.frame(2)
    y = TOP + ALONE[1] - 60
    assert after.pixelColor(LEFT + 5, y).lightness() < before.pixelColor(LEFT + 5, y).lightness()
    assert after.pixelColor(LEFT + 5, y - 20) == before.pixelColor(LEFT + 5, y - 20)


def test_each_picture_is_shown_at_its_own_time():
    from polar.video import in_time

    # 100 steps of the policy with 4 of the physics each, and a picture for every eighth: one for every second step
    made = [3 + k // 2 for k in range(101)]  # three before the start
    which, step, missing = in_time(made, 4, 8)
    assert which[:3].tolist() == [3, 4, 5] and step[:3].tolist() == [1, 3, 5] and len(which) == 50 and missing < 0.03
    # Some are missing: those after them are still at their own time
    lost = [3 + k // 2 - max(0, min(k // 2 - 20, 6)) for k in range(101)]
    late, same_step, missing = in_time(lost, 4, 8)
    assert (step == same_step).all() and missing > 0.1
    assert (late[:20] == which[:20]).all() and (late[27:49] == which[27:49] - 6).all()
    # A simulator that saves every step of the physics
    all_of_them, step, missing = in_time([4 * k for k in range(101)], 4, 8)
    assert all_of_them[:3].tolist() == [7, 15, 23] and step[:3].tolist() == [1, 3, 5] and missing < 0.03
    with pytest.raises(Problem, match="no pictures"):
        in_time([0] * 50, 4, 8)


def test_the_terminal_command_films_each_part_from_all_views(part, tmp_path, monkeypatch):
    from dataclasses import replace

    from polar import video
    from polar.commands import Commands

    commands, filmed, drawn = Commands(tmp_path / "runs"), [], []
    for name in ("a", "b"):
        commands.new_run("pole", name=name)
        (tmp_path / "runs" / name / "task.json").write_text('{"uses_yars": true}')
        (tmp_path / "runs" / name / "policies" / "00000020.npz").touch()
    monkeypatch.setattr(video, "Commands", lambda: commands)
    monkeypatch.setattr(video, "find_yars", lambda: Path("yars"))
    monkeypatch.setattr(video.shutil, "which", lambda name: name)

    def film(run, which, seconds, fps, folder, view, turns, **more):
        filmed.append((run.name, view))
        assert turns == 0.25
        return replace(part, run=run.name, view=view, pictures=part.pictures[len(filmed) % 2 :], step_of=part.step_of[len(filmed) % 2 :])

    monkeypatch.setattr(video, "film", film)
    monkeypatch.setattr(video, "write", lambda parts, out, title, *more: drawn.append((parts, title)) or out)
    said = []
    assert make("a", ["20==It walks", "b:20=Another"], turns=0.25, tell=said.append) == tmp_path / "videos" / "a 20-b 20.mp4"
    assert filmed == [(run, view) for run in ("a", "b") for view in ("front", "side", "top")]
    (first, second), title = drawn[0]
    assert (first.caption, first.explained, second.caption, title) == ("", "It walks", "Another", "a learns to walk")
    assert {len(p.pictures) for p in (first, *first.small)} == {5} and len(said) == 2


def test_a_run_stays_where_it_is_until_its_video_is_finished(tmp_path):
    from polar import fake, manage
    from polar.video import Wanted, kept

    runs = tmp_path / "runs"
    runs.mkdir()
    fake.make(runs / "a")
    with kept([Wanted(runs / "a", "0"), Wanted(runs / "a", "1")]):
        assert "filmed" in manage.hindrance(runs, runs / "a")
        with pytest.raises(Problem):
            manage.archive(runs, runs / "a")
    manage.archive(runs, runs / "a")


@pytest.mark.parametrize("measures, shown", [
    ({"Slipping": 0.3, "Step length": 0.0}, False),  # fell over on the spot
    ({"Slipping": 0.3, "Step length": 0.7}, True),
    ({"Slipping": 0.3}, True),  # a task without steps
])
def test_sliding_is_a_number_only_for_who_walked(part, monkeypatch, measures, shown):
    drawing, written = Drawing("Walk"), []
    part.measures = measures
    old = Drawing._text
    monkeypatch.setattr(Drawing, "_text", lambda self, p, x, y, text, *a, **k: (written.append(text), old(self, p, x, y, text, *a, **k))[1])
    drawing.begin(part)
    drawing.frame(3)
    assert ("30 cm per metre" in written) is shown


def test_a_caption_that_repeats_the_words_above_it_is_left_out(part, monkeypatch):
    from dataclasses import replace

    written, old = [], Drawing._text
    monkeypatch.setattr(Drawing, "_text", lambda self, p, x, y, text, *a, **k: (written.append(text), old(self, p, x, y, text, *a, **k))[1])
    for caption in ("Before learning", "On the first day"):
        drawing = Drawing("Walk")
        drawing.begin(replace(part, version=0, story=(), caption=caption))
        drawing.frame(3)
    assert written.count("Before learning") == 2 and "On the first day" in written


def test_the_low_view_goes_round_as_often_as_wanted_however_long_the_film_is():
    from polar import video

    assert [video.camera("low", seconds)[2] * seconds for seconds in (4, 12, 20)] == [pytest.approx(180)] * 3
    assert [video.camera("low", 12, turns)[2] * 12 for turns in (0, 0.1, 0.25, 1, 2)] == [pytest.approx(d) for d in (0, 36, 90, 360, 720)]
    assert video.camera("side", 12) == video.VIEWS["side"] and video.camera("front", 12) is None


def test_runs_that_go_on_from_each_other_are_one_story(part, tmp_path, monkeypatch):
    from dataclasses import replace as with_other

    from polar import video

    def run(name, start=None):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({"from": start}))

    run("one")
    run("two", {"run": "one", "update": 200, "steps": 1600})
    run("three", {"run": "two", "update": 500, "steps": 4000})
    learned = np.arange(0, 601, 100), np.arange(7.0)
    monkeypatch.setattr(video, "RunData", lambda folder: folder)
    monkeypatch.setattr(video, "curve", lambda data: learned)
    earlier, steps = video.lessons(tmp_path / "three")
    assert [(s.run, s.end, s.updates[-1]) for s in earlier] == [("one", 200, 200), ("two", 500, 500)] and steps == 5600

    def walk(name, version):
        return with_other(part, run=name, version=version, updates=learned[0], returns=learned[1], story=(*video.lessons(tmp_path / name)[0], video.Stretch(name, 600, *learned)))

    parts = [walk("one", 0), walk("two", 100), walk("three", 300), walk("one", 400)]
    video.join(parts)
    assert [p.before + p.version for p in parts] == [0, 300, 1000, 400]
    assert [len(p.story) for p in parts] == [3, 3, 3, 1]  # nobody went on from update 400 of the first run


def test_of_a_run_that_is_gone_the_updates_still_count(tmp_path):
    from polar import video

    (tmp_path / "two").mkdir()
    (tmp_path / "two" / "config.json").write_text(json.dumps({"from": {"run": "gone", "update": 70, "steps": 10}}))
    earlier, steps = video.lessons(tmp_path / "two")
    assert [(s.run, s.end, len(s.updates)) for s in earlier] == [("gone", 70, 0)] and steps == 10
