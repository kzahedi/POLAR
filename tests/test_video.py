"""The video export, without YARS: the pictures come from elsewhere."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from polar.run.folder import Problem
from polar.video import HEIGHT, LEGS, WIDTH, Drawing, Part, make, write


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


def test_a_simulator_that_saves_every_picture_is_noticed():
    from polar.video import spaced

    numbers = lambda n: [Path(f"{k}.png") for k in range(n)]
    assert spaced(numbers(110), 8, 800) == numbers(110)  # 800 steps and some before the start, every eighth
    left = spaced(numbers(880), 8, 800)
    assert len(left) == 110 and left[-1].stem == "879" and left[-2].stem == "871"
