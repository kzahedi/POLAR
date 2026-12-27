"""Making a video beside the window: which parts, what is checked first, how far it is, and how it ends. Without YARS."""

from __future__ import annotations

import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from stubs import is_there, wait_for

from polar import fake, video_job
from polar.commands import Commands
from polar.run.folder import Problem
from polar.rundata import RunData
from polar.story import suggest


def learned(folder: Path, returns, falls, policies, best: int | None = None, reason: str = "fell") -> Path:
    """A run with this return and this share of falls at each update."""
    fake.make(folder)
    with open(folder / "episodes.jsonl", "w") as f:
        for u, (value, share) in enumerate(zip(returns, falls), 1):
            for k in range(10):
                f.write(json.dumps({"episode": u * 10 + k, "update": u, "length": 100, "return": 0.0, "ended": reason if k < round(share * 10) else "", "rewards": {"forward": float(value)}, "measures": {}}) + "\n")
    for u in policies:
        (folder / "policies" / f"{u:08}.npz").touch()
    (folder / "status.json").write_text(json.dumps({"state": "stopped", "update": len(returns), "steps": 1000, "best": {"update": best} if best else None, "time": time.time()}))
    return folder


def stages(folder: Path) -> list[tuple[str, str]]:
    return [(p["stage"], p["policy"]) for p in suggest(RunData(folder))]


# Which parts


def test_the_story_of_a_robot_that_learns_not_to_fall(tmp_path):
    u = np.arange(1, 401)
    noise = np.random.default_rng(1).normal(0, 4, 400)
    folder = learned(tmp_path / "walk", 300 * (1 - np.exp(-u / 80)) + noise, np.where(u < 100, 1.0, 0.0), range(0, 401, 5), best=390)
    found = dict(stages(folder))
    assert list(found) == ["before learning", "first progress", "first time to the end", "in the middle", "best"]
    numbers = [int(n) for n in found.values()]
    assert numbers == sorted(numbers) and numbers[0] == 0 and numbers[-1] == 390
    assert 10 <= numbers[1] <= 30 and 95 <= numbers[2] <= 115 and 115 < numbers[3] < 250
    assert "falls" in suggest(RunData(folder))[2]["explained"]


def test_a_task_that_never_ends_early_has_no_first_time(tmp_path):
    folder = learned(tmp_path / "arm", np.linspace(-50, 0, 200), np.zeros(200), range(0, 201, 10), best=200)
    assert [s for s, _ in stages(folder)] == ["before learning", "first progress", "in the middle", "best"]
    other = learned(tmp_path / "cart", np.linspace(0, 50, 200), np.where(np.arange(200) < 60, 1.0, 0.0), range(0, 201, 10), best=200, reason="left the track")
    assert "last to the end" in next(p for p in suggest(RunData(other)) if p["stage"] == "first time to the end")["explained"]


def test_a_run_that_learns_nothing_gets_no_invented_steps(tmp_path):
    flat = learned(tmp_path / "flat", np.full(100, 7.0), np.ones(100), range(0, 101, 10))
    assert {s for s, _ in stages(flat)} <= {"before learning", "best"}
    lucky = np.full(100, 0.0)
    lucky[30] = 500.0  # one lucky update is no progress
    assert "first time to the end" not in dict(stages(learned(tmp_path / "lucky", lucky, np.where(np.arange(100) == 30, 0.0, 1.0), range(0, 101, 10), best=100)))


def test_the_beginning_of_a_run(tmp_path):
    folder = learned(tmp_path / "new", [], [], [])
    with pytest.raises(Problem, match="no saved policy"):
        suggest(RunData(folder))
    (folder / "policies" / "00000000.npz").touch()
    assert stages(folder) == [("before learning", "0")]
    assert "copies" in suggest(RunData(folder))[0]["explained"]
    config = json.loads((folder / "config.json").read_text())
    config["method"]["settings"]["pretrain_steps"] = 0
    (folder / "config.json").write_text(json.dumps(config))
    assert "not learned" in suggest(RunData(folder))[0]["explained"]


# The work, with a film that needs no YARS


PROGRAM = """
import sys, time
from pathlib import Path
import numpy as np
from polar import video, video_job

HERE = Path(sys.argv[1])

def film(run, which, seconds, fps, folder, view="front", told=None, tell=None, **more):
    folder.mkdir(parents=True)
    (HERE / "open").touch()  # stands for a YARS
    try:
        if (HERE / "broken").exists():
            raise video.Problem("YARS stopped")
        for k in range(10):
            told((k + 1) / 10)
            while (HERE / "wait").exists() and k == 4:
                time.sleep(0.01)
    finally:
        (HERE / "open").unlink()
    picture = folder / "frame_1.png"
    from PySide6.QtGui import QImage
    image = QImage(12, 8, QImage.Format.Format_RGB32)
    image.fill(0)
    image.save(str(picture))
    n, rng = int((HERE / "pictures").read_text()), np.random.default_rng(1)
    return video.Part(run.name, 1, [picture] * n, [rng.normal(size=(9, k)) for k in (4, 3)], [rng.normal(size=(4, 3))], ["a", "b", "c"], video.Rows("On the ground", ("left", "right"), np.zeros((9, 2), bool)), np.zeros(n, int), 0.02, [], "",
                      np.arange(1, 4), np.arange(3.0), 0.1, False, view=view)

video.film = film
if (HERE / "no drawing").exists():
    video.write = lambda parts, out, title, fps, tell, told: [told(k, share) for k in range(len(parts)) for share in (0.5, 1.0)] and out.write_bytes(b"film")
sys.exit(video_job.main())
"""


@pytest.fixture
def made(tmp_path, monkeypatch):
    learned(tmp_path / "runs" / "walk", np.linspace(0, 100, 50), np.zeros(50), (0, 10, 20, 50), best=50)
    learned(tmp_path / "runs" / "other", np.linspace(0, 100, 50), np.zeros(50), (0, 10), best=10)
    here = tmp_path / "here"
    here.mkdir()
    (here / "no drawing").touch()
    (here / "pictures").write_text("5")
    (here / "program.py").write_text(textwrap.dedent(PROGRAM))
    monkeypatch.setattr(video_job, "PROGRAM", [sys.executable, str(here / "program.py"), str(here)])
    monkeypatch.setattr("polar.video.find_yars", lambda: Path("/bin/ls"))
    which = shutil.which
    monkeypatch.setattr("polar.video.shutil.which", lambda name: which(name) or "/bin/ls")
    c = Commands(tmp_path / "runs")
    c.here, c.out = here, tmp_path / "videos"
    yield c
    (here / "wait").unlink(missing_ok=True)
    try:
        c.cancel_video()
    except Problem:
        pass


def over(c: Commands) -> dict:
    return wait_for(lambda: (p := c.video_progress())["state"] not in video_job.BUSY and p, 60, "the end of the work")


def left_over(c: Commands) -> list[str]:
    return [p.name for p in c.out.iterdir() if p.name != ".work"]


def test_a_video_is_made_and_tells_how_far_it_is(made):
    (made.here / "wait").touch()
    begun = made.do("make_video", {"run": "walk", "parts": ["0", {"policy": "10", "run": "other", "caption": "Another = one", "explained": "It walks."}], "seconds": 3})
    assert begun["state"] in video_job.BUSY and [(p["run"], p["policy"]) for p in begun["parts"]] == [("walk", "0"), ("other", "10")]
    now = wait_for(lambda: (p := made.video_progress())["share"] > 0 and p)
    assert now["state"] == "filming" and 0 < now["parts"][0]["share"] < 0.8 and now["parts"][1]["state"] == "waiting"
    with pytest.raises(Problem, match="made already"):
        made.make_video("walk", ["0"], seconds=3)
    (made.here / "wait").unlink()
    end = over(made)
    assert end["state"] == "finished" and end["share"] == 1 and all(p["share"] == 1 for p in end["parts"])
    assert Path(end["file"]) == (made.out / "walk 0-other 10.mp4").resolve() and Path(end["file"]).read_bytes() == b"film"
    assert left_over(made) == ["walk 0-other 10.mp4"]
    again = made.make_video("walk", ["0", "other:10"], seconds=3)
    assert Path(again["file"]).name == "walk 0-other 10 2.mp4"  # an old one is not written over
    assert over(made)["state"] == "finished"
    assert {v["name"] for v in made.videos()["videos"]} == {"walk 0-other 10", "walk 0-other 10 2"}


def test_without_parts_it_picks_them_itself(made):
    begun = made.make_video("walk", seconds=3, out="all")
    assert [p["policy"] for p in begun["parts"]] == [p["policy"] for p in made.suggest_parts("walk")["parts"]] and len(begun["parts"]) > 2
    assert over(made)["state"] == "finished" and left_over(made) == ["all.mp4"]


def test_cancel_closes_the_robot_and_leaves_nothing(made):
    with pytest.raises(Problem, match="No video"):
        made.cancel_video()
    assert made.video_progress()["state"] == "nothing"
    (made.here / "wait").touch()
    begun = made.make_video("walk", ["0"], seconds=3)
    wait_for((made.here / "open").exists)
    assert made.cancel_video()["state"] == "cancelled"
    assert not (made.here / "open").exists() and left_over(made) == []
    wait_for(lambda: not is_there(begun["pid"]))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_cancel_while_drawing_leaves_no_half_file(made):
    (made.here / "no drawing").unlink()
    (made.here / "pictures").write_text("100000")
    made.make_video("walk", ["0"], seconds=3, views="front", out="long")
    wait_for(lambda: (p := made.video_progress())["state"] == "drawing" or p["state"] == "problem" and pytest.fail(p["message"]), 60)
    wait_for(lambda: any(".long." in n for n in left_over(made)))
    assert made.cancel_video()["state"] == "cancelled" and left_over(made) == []


def test_a_fault_is_told(made):
    (made.here / "broken").touch()
    made.make_video("walk", ["0"], seconds=3)
    end = over(made)
    assert end["state"] == "problem" and "YARS stopped" in end["message"] and left_over(made) == []


def test_a_killed_process_is_noticed_and_tidied_up(made):
    (made.here / "wait").touch()
    begun = made.make_video("walk", ["0"], seconds=3)
    wait_for((made.here / "open").exists)
    os.kill(begun["pid"], signal.SIGKILL)
    assert "broke off" in over(made)["message"]
    wait_for(lambda: not is_there(begun["pid"]))
    (made.here / "open").unlink()
    (made.here / "wait").unlink()
    assert any(n.startswith(".pictures-") for n in left_over(made))
    mine = made.out / f".pictures-{os.getpid()}-x"  # of a program that works, such as `polar video`
    mine.mkdir()
    made.make_video("walk", ["0"], seconds=3, out="next")
    assert over(made)["state"] == "finished" and sorted(left_over(made)) == [mine.name, "next.mp4"]


def test_the_work_ends_with_the_program_that_began_it(made, tmp_path):
    (made.here / "wait").touch()
    window = tmp_path / "window.py"
    window.write_text(f"""
import time
from pathlib import Path
import polar.video
from polar import video_job
from polar.commands import Commands
polar.video.find_yars = lambda: Path("/bin/ls")
polar.video.shutil.which = lambda name: "/bin/ls"
video_job.PROGRAM = {video_job.PROGRAM!r}
Commands({str(made.folder)!r}).make_video("walk", ["0"], seconds=3)
time.sleep(600)
""")
    program = subprocess.Popen([sys.executable, str(window)])
    try:
        wait_for((made.here / "open").exists, 60)
        pid = made.video_progress()["pid"]
    finally:
        program.kill()  # as hard as it gets
        program.wait()
    wait_for(lambda: not is_there(pid))
    assert not (made.here / "open").exists() and left_over(made) == [] and made.video_progress()["state"] == "cancelled"


def test_what_would_go_wrong_is_said_at_once(made, monkeypatch):
    for text, given in (("no view", {"views": ["front", "side", "behind"]}), ("or three", {"views": ["front", "side"]}), ("at least 3", {"seconds": 1}), ("slow", {"slow": 20}), ("turns", {"turns": -1}), ("turns", {"turns": 11}), ("must be a number", {"turns": "often"}), ("whole number", {"fps": 12.5}), ("Pictures per second", {"fps": 0}),
                        ("no policy", {"parts": ["7"]}), ("no run", {"parts": ["nobody:7"]}), ("at least one part", {"parts": []}), ("looks like this", {"parts": [{"update": 3}]}), ("name alone", {"out": "a/b"}), ("must not begin", {"out": ".b"})):
        with pytest.raises(Problem, match=text):
            made.make_video(**{"run": "walk", "parts": ["0"], "seconds": 3} | given)
    made.out.mkdir(exist_ok=True)
    (made.out / "old.mp4").write_bytes(b"old")
    with pytest.raises(Problem, match="already there"):
        made.make_video("walk", ["0"], out="old")
    with monkeypatch.context() as m:
        m.setattr("polar.video.shutil.which", lambda name: None)
        with pytest.raises(Problem, match="ffmpeg"):
            made.make_video("walk", ["0"])
    from polar.yars import YarsError

    def nowhere():
        raise YarsError("YARS was not found.")

    monkeypatch.setattr("polar.video.find_yars", nowhere)
    with pytest.raises(Problem, match="YARS was not found"):
        made.make_video("walk", ["0"])
    task = made.folder / "walk" / "task.json"
    task.write_text(task.read_text().replace('"uses_yars": true', '"uses_yars": false'))
    assert left_over(made) == ["old.mp4"]
    made.make_video("walk", ["0"], seconds=3)  # such a task is drawn and needs no YARS
    assert over(made)["state"] == "finished"


def test_the_length_of_a_video_is_read_from_its_head(tmp_path):
    box = lambda kind, inside: struct.pack(">I4s", len(inside) + 8, kind) + inside
    old = struct.pack(">IIIII", 0, 0, 0, 1000, 61_500) + bytes(80)
    new = struct.pack(">IQQIQ", 1 << 24, 0, 0, 600, 1200) + bytes(80)
    for head, seconds in ((old, 61.5), (new, 2.0)):
        (tmp_path / "v.mp4").write_bytes(box(b"ftyp", b"isom" * 4) + box(b"mdat", bytes(999)) + box(b"moov", box(b"mvhd", head)))
        assert video_job.duration(tmp_path / "v.mp4") == seconds
    (tmp_path / "v.mp4").write_bytes(b"no video at all")
    assert video_job.duration(tmp_path / "v.mp4") is None
