"""The video export, without YARS: the pictures come from elsewhere."""

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from polar.run.folder import Problem
from polar.video import HEIGHT, WIDTH, Drawing, Part, Rows, make, write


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
    ground = np.zeros((12, 6), bool)
    ground[:, 0] = True
    rows = Rows("On the ground", ("front left", "middle left", "hind left", "front right", "middle right", "hind right"), ground, ("three", "others") * 3)
    return Part("walk", 20, pictures, [rng.normal(size=(12, n)) for n in (9, 5, 4)], [rng.normal(size=(9, 5)), rng.normal(size=(5, 4))], ["a", "b", "c", "d"], rows, np.arange(6) * 2, 0.02,
                [("8 cm per metre", "standing feet slide")], "", np.arange(1, 41), np.linspace(-5, 90, 40), 0.9, False)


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
    with pytest.raises(Problem, match='has no policy "0"'):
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
    assert (first.caption, first.explained, second.caption, title) == ("", "It walks", "Another", "a learns to balance the pole")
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


def svenja():
    from polar.task import load_task

    return load_task("svenja")()


@pytest.mark.parametrize("name", ["svenja", "humanoid", "humanoid_path"])
def test_each_robot_gets_all_cameras(tmp_path, monkeypatch, name):
    from polar import task, video
    from polar.commands import Commands

    Commands(tmp_path / "runs").new_run(name, name="r")
    file, given = tmp_path / "policy.npz", []
    file.touch()
    monkeypatch.setattr(video, "_file", lambda run, which: file)
    monkeypatch.setattr(video.Policy, "load", lambda file: None)

    class Enough(Exception):
        pass

    def env(task, settings, **yars):
        given.append(yars["camera"])
        raise Enough

    monkeypatch.setattr(task, "make_env", env)
    for view in video.VIEWS:
        with pytest.raises(Enough):
            video.film(tmp_path / "runs" / "r", "0", 12, 25, tmp_path / view, view=view)
    front, side, top, low = given
    assert front is None and len(side) == len(top) == 2 and len(low) == 3


@pytest.mark.parametrize("measures, seconds, shown", [
    ({"Slipping": 0.3, "Step length": 0.0}, 4, []),  # fell over on the spot
    ({"Slipping": 0.3, "Step length": 0.7}, 4, ["30 cm per metre"]),  # too short for whole steps
    ({"Slipping": 0.3, "Step length": 0.7}, 12, ["30 cm per metre", "0.7 m"]),
    ({"Slipping": float("nan"), "Step length": 0.7}, 12, ["0.7 m"]),
])
def test_a_task_says_which_measures_are_large_and_when(measures, seconds, shown):
    from polar.video import figures_of

    assert [value for value, _ in figures_of(svenja(), {}, measures, seconds)] == shown


def test_without_a_word_of_the_task_the_measures_with_a_goal_come_first():
    from polar.task import Task
    from polar.video import figures_of

    about = {"measures": [{"name": n, "unit": u, "goal": g} for n, u, g in (("Time", "s", [None, None]), ("Grip", "N", [1, None]), ("Lost", "", [None, 0.1]), ("Height", "m", [1, None]))]}
    assert figures_of(Task(), about, {"Time": 3.0, "Grip": 12.345, "Lost": float("nan"), "Height": 0.5}, 5) == [("12.3 N", "Grip"), ("0.5 m", "Height")]


def test_each_robot_shows_its_own_feet_and_one_without_feet_what_it_does():
    from polar.task import Video, load_task
    from polar.video import rows_of

    def rows(name, actions, about=None, change=lambda task: None):
        task = load_task(name)()
        change(task)
        names = [v.name.removeprefix("sensor ") for v in task._sensor_values]
        signals = np.zeros((3, len(names)))
        signals[:, [i for i, n in enumerate(names) if n in ("contact left foot", "contact binary rear left tarsus")]] = 1
        return rows_of(task, about or {"actions": []}, names, signals, actions)

    ant = rows("svenja", np.zeros((3, 24)))
    assert ant.names == ("front left", "middle left", "hind left", "front right", "middle right", "hind right") and ant.values[0].tolist() == [False, False, True, False, False, False]
    assert [ant.groups.index(g) for g in ant.groups] == [0, 1, 0, 1, 0, 1]
    for name in ("humanoid", "humanoid_path"):
        person = rows(name, np.zeros((3, 21)))
        assert (person.heading, person.names, person.groups) == ("On the ground", ("left foot", "right foot"), ()) and person.values.tolist() == [[True, False]] * 3
    unnamed = rows("humanoid", np.zeros((3, 21)), change=lambda task: setattr(task, "video", Video()))
    assert (unnamed.heading, unnamed.names) == ("Contacts", ("left foot", "right foot"))
    choices = rows("pole", np.array([0, 1, 1]), {"actions": [{"name": "push left"}, {"name": "push right"}]})
    assert choices.names == ("push left", "push right") and choices.values.tolist() == [[True, False], [False, True], [False, True]] and not choices.course
    many = rows("pole", np.arange(12.0)[None] * np.array([[-1], [0], [1]]) / 12, {"actions": [{"name": f"motor {i}"} for i in range(12)]})
    assert many.names == tuple(f"motor {i}" for i in range(4, 12)) and many.course  # those that move most


def test_the_drawing_can_show_every_kind_of_rows_and_a_table(part, tmp_path):
    from dataclasses import replace

    from polar.window import theme

    rng = np.random.default_rng(1)
    for rows in (Rows("What it does", ("a rather long name of a motor, longer than there is room", "b"), rng.uniform(-1, 1, (12, 2)), course=True), Rows("What it does", (), np.zeros((12, 0)))):
        drawing = Drawing("Balance")
        drawing.begin(replace(part, rows=rows))
        drawing.frame(5)
    p = np.full((6, 2), 0.5)
    p[1] = 0, 1
    drawing.begin(replace(part, layers=[], weights=[], outputs=["left", "right"], table=p, states=np.ones(12, int)))
    image = drawing.frame(5)
    across = int(np.ceil(np.sqrt(6 * 560 / 300)))
    assert image.pixelColor(int(1292 + 1.5 * 560 / across), 116 + 50).name() == theme.SERIES[1]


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

    ant = svenja()
    assert [video.camera(ant, "low", seconds)[2] * seconds for seconds in (4, 12, 20)] == [pytest.approx(180)] * 3
    assert [video.camera(ant, "low", 12, turns)[2] * 12 for turns in (0, 0.1, 0.25, 1, 2)] == [pytest.approx(d) for d in (0, 36, 90, 360, 720)]
    assert video.camera(ant, "side", 12) == ant.video.views["side"] and video.camera(ant, "front", 12) is None


def test_the_cameras_go_by_the_size_of_the_robot_and_where_it_walks():
    from polar.task import Video, load_task
    from polar.video import camera

    for name, far in (("humanoid", 3.35), ("humanoid_path", 5.52)):  # as far as the front camera; both walk along x
        task = load_task(name)()
        (x, y, z), look = camera(task, "side", 12)
        assert y < 0 and abs(x) < 0.1 * far and np.hypot(y, z - look[2]) == pytest.approx(0.91 * far, rel=0.02)
        assert look == (0, 0, 0.95 if name == "humanoid" else 0.4)
        assert camera(task, "top", 12)[0][2] > 3.9
    ant = svenja()  # her own places are nearly what would be worked out
    ant_side = camera(ant, "side", 12)[0]
    ant.video = Video()
    assert camera(ant, "side", 12)[0][:2] == pytest.approx(ant_side[:2], abs=0.2)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("control, kind, does", [("any force", "gaussian", "command"), ("left or right", "categorical", "choice"), ("left or right", "table", "choice")])
def test_a_task_without_yars_is_drawn(tmp_path, monkeypatch, control, kind, does):
    from polar import video
    from polar.commands import Commands
    from polar.policy import Policy
    from polar.run.folder import read_json

    commands = Commands(tmp_path / "runs")
    commands.new_run("pole", name="p", **{"task_settings": {"control": control}})
    about = read_json(tmp_path / "runs" / "p" / "task.json")
    seen, does_ = [o["name"] for o in about["observations"]], [a["name"] for a in about["actions"]]
    rng = np.random.default_rng(1)
    inside = {"q_values": rng.normal(size=(len(about["states"]), 2)), "state_names": about["states"]} if kind == "table" else {"layers": [(rng.normal(size=(4, 8)), np.zeros(8)), (rng.normal(size=(8, len(does_))), np.zeros(len(does_)))]}
    Policy(kind, seen, does_, version=3, **inside).save(tmp_path / "runs" / "p" / "policies" / "00000003.npz")
    monkeypatch.setattr(video, "Commands", lambda: commands)
    monkeypatch.setattr(video, "find_yars", lambda: pytest.fail("not needed"))
    parts, old = [], video.write
    monkeypatch.setattr(video, "write", lambda found, *more: parts.extend(found) or old(found, *more))
    out = make("p", ["3"], str(tmp_path / "p.mp4"), seconds=3, slow=2, tell=lambda text: None)
    assert out.stat().st_size > 1000
    (part,) = parts
    assert part.small == () and part.does == does and part.slow == 2 and (part.table is not None) == (kind == "table")
    steps = len(part.rows.values)
    assert len(part.pictures) == round(steps / 50 * 25 * 2) and part.step_of[-1] <= steps - 1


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


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_task_of_the_readme_can_be_filmed_without_a_word_about_videos(tmp_path, monkeypatch):
    from polar import video
    from polar.commands import Commands
    from polar.policy import Policy

    readme = (Path(__file__).parent.parent / "README.md").read_text()
    code = next(b.partition("```")[0] for b in readme.split("```python\n")[1:] if "class Cart(Task)" in b)
    (tmp_path / "cart.py").write_text(code)
    commands = Commands(tmp_path / "runs")
    commands.new_run(str(tmp_path / "cart.py"), name="c")
    Policy("gaussian", ["place", "speed"], ["force"], layers=[(np.array([[-1.0], [-1.0]]), np.zeros(1))]).save(tmp_path / "runs" / "c" / "policies" / "00000000.npz")
    monkeypatch.setattr(video, "Commands", lambda: commands)
    parts, old = [], video.write
    monkeypatch.setattr(video, "write", lambda found, out, title, *more: parts.extend((*found, title)) or old(found, out, title, *more))
    make("c", ["0"], str(tmp_path / "c.mp4"), seconds=3, tell=lambda text: None)
    part, title = parts
    assert title == "c learns" and part.rows.names == ("force",) and part.figures[0][1] == "distance"
