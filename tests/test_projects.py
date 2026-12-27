"""A project of its own beside POLAR: its folder, and the tasks that its package brings."""

import subprocess
import sys

import pytest

from polar import home
from polar.task import load_task, tasks


@pytest.fixture
def package(tmp_path, monkeypatch):
    """An installed package with a task, one that does not exist and one with the name of a task of POLAR."""
    (tmp_path / "their_walk").mkdir()
    (tmp_path / "their_walk" / "__init__.py").touch()
    (tmp_path / "their_walk" / "part.py").write_text("LENGTH = 0.8\n")
    (tmp_path / "their_walk" / "task.py").write_text("from polar.tasks.pole import *\nfrom polar.tasks import pole\nfrom their_walk.part import LENGTH\n\n\nclass Theirs(next(c for c in vars(pole).values() if isinstance(c, type) and c.__module__ == pole.__name__)):\n    \"\"\"Their pole.\"\"\"\n\n    name = \"their pole\"\n    length = LENGTH\n")
    info = tmp_path / "their_walk-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: their-walk\nVersion: 1\n")
    (info / "entry_points.txt").write_text("[polar.tasks]\ntheirs = their_walk.task\ngone = not_there.task\npole = their_walk.task\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def test_an_installed_package_brings_its_tasks(package):
    found = {name: path for name, path, _ in tasks()}
    assert found["theirs"] == str(package / "their_walk" / "task.py") and "gone" not in found
    assert load_task("theirs").length == 0.8 and load_task("theirs").file() == (package / "their_walk" / "task.py").resolve()
    assert load_task("pole").__module__ == "polar.tasks.pole", "a task of POLAR cannot be replaced by accident"


def test_the_usual_folder(monkeypatch):
    monkeypatch.delenv("POLAR_HOME", raising=False)
    assert home.home() == home.Path.home() / ".polar" and home.root() == "~/POLAR" and home.socket() == home.home() / "window.sock"


def test_a_project_has_a_folder_of_its_own(tmp_path):
    say = "from polar import commands, mcp; print(commands.SETTINGS, commands.runs_folder(), mcp.WINDOW, sep='\\n')"
    for folder in (tmp_path, tmp_path / ("long" * 30)):
        settings, runs, window = subprocess.run([sys.executable, "-c", say], env={"POLAR_HOME": str(folder)}, capture_output=True, text=True, check=True).stdout.split("\n")[:3]
        assert settings == str(folder / "settings.json") and runs == str(folder / "runs")
        assert len(window) <= home.LONGEST and window.endswith("/window.sock"), "macOS allows no longer path"
