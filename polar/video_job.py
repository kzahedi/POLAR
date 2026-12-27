"""Makes a video beside the window, in a process of its own: python -m polar.video_job.

Only one video is made at a time. What it does stands in the folder ".work" next to the videos, so that the window, the
terminal and MCP all see the same. The process ends as soon as the program that began it is gone, and whether it ends
that way, by "cancel" or because of a fault: its YARS is closed, its simulator given back, and no unfinished file is left.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from polar.commands import Commands, videos_folder
from polar.run.folder import Lock, Problem, read_json, write_json

PROGRAM = [sys.executable, "-m", "polar.video_job"]
BUSY = ("starting", "filming", "drawing")
FILMING = 0.8  # of the work on a part; the rest is drawing
OFTEN = 0.25  # seconds between two reports
LEFT_OVER = re.compile(r"\.pictures-(\d+)-.*|\..+\.(\d+)\.mp4")


# ---- What the commands call ------------------------------------------------------------------------------------------


def work_folder(commands: Commands) -> Path:
    return videos_folder(commands.folder) / ".work"


def begin(commands: Commands, run: str, parts: list | None, seconds: float, fps: int, views: list[str] | str | None, slow: float, turns: float, title: str, out: str, preview: bool) -> dict:
    """Checks everything, starts the process and comes back as soon as it works."""
    from polar.run.changes import number
    from polar.video import check, usual_title

    name, work = run if commands.story(run) else commands.path(run).name, work_folder(commands)
    seconds, slow, fps = number("seconds", seconds, 3, 600), number("slow", slow), number("fps", fps, whole=True)
    turns = number("turns", turns)
    views = [views] if isinstance(views, str) else list(views or ("front", "side", "top"))
    if parts is None:
        parts = commands.suggest_parts(run)["parts"]
    wanted = [_wanted(commands, run, p) for p in parts[: 1 if preview else None]]
    if _busy(work):
        raise Problem("A video is being made already. Wait until it is done, or cancel it")
    target = work / "preview.png" if preview else _target(videos_folder(commands.folder), out, name, [(w.run.name, w.policy) for w in wanted])
    if preview:
        target.unlink(missing_ok=True)
    check(wanted, seconds, fps, views, slow, turns, target)
    work.mkdir(parents=True, exist_ok=True)
    _start({"work": str(work), "run": name, "title": title or usual_title(name, read_json(wanted[0].run / "config.json")["task"]["file"]), "file": str(target), "preview": bool(preview), "seconds": seconds, "fps": fps, "views": views, "slow": slow, "turns": turns,
            "parts": [{"folder": str(w.run.resolve()), "policy": w.policy, "caption": w.caption, "explained": w.explained} for w in wanted]})
    return progress(commands)


def _wanted(commands: Commands, run: str, part: Any):
    from polar.video import Wanted, find, read_part

    if isinstance(part, (str, int)):
        return read_part(commands, run, str(part))
    if not isinstance(part, dict) or part.get("policy") in (None, "") or set(part) - {"policy", "run", "caption", "explained", "stage"}:
        raise Problem('A part looks like this: {"policy": "20", "run": "", "caption": "", "explained": ""}. Only "policy" is needed')
    return Wanted(*find(commands, part.get("run") or run, str(part["policy"])), str(part.get("caption") or ""), str(part.get("explained") or ""))


def usual_name(run: str, parts: list[tuple[str, str]]) -> str:
    """A name that says what is in it, without ".mp4". parts: run and policy of each."""
    return f"{run} {'-'.join(p if r == run else f'{r} {p}' for r, p in parts)}"[:120]


def _target(videos: Path, out: str, run: str, parts: list[tuple[str, str]]) -> Path:
    """A name alone goes into the folder of the videos. Without one it gets a name that is still free."""
    if out:
        path = Path(out).expanduser()
        path = path if path.suffix.lower() == ".mp4" else path.with_name(path.name + ".mp4")
        if path.name.startswith("."):
            raise Problem("The name of a video must not begin with a point")
        if not path.is_absolute() and len(path.parts) > 1:
            raise Problem("Give a name alone, which goes into the folder of the videos, or a full path")
        return (videos / path).resolve()
    name = usual_name(run, parts)
    return next(p for i in range(1, 10_000) if not (p := videos / (f"{name}.mp4" if i == 1 else f"{name} {i}.mp4")).exists())


def _start(given: dict) -> None:
    more = {"QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM": "1"}  # it draws, but has no window and no place in the Dock
    with open(Path(given["work"]) / "said.log", "wb") as log:
        process = subprocess.Popen(PROGRAM, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True, env=os.environ | more)
    # This thread keeps the pipe open and takes notice of the end. If this program ends, the pipe closes, and the other side stops.
    threading.Thread(target=process.wait, daemon=True).start()
    try:
        process.stdin.write(json.dumps(given) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
    except OSError:
        line = ""
    if not line:
        raise Problem(f"The work on the video did not begin. {_last_words(Path(given['work']))}")
    if "problem" in (answer := json.loads(line)):
        raise Problem(answer["problem"])


def _busy(work: Path) -> bool:
    if not (work / "lock").exists():
        return False
    lock = Lock(work, "lock")
    if lock.take():
        lock.free()
        return False
    return True


def _last_words(work: Path) -> str:
    try:
        return " ".join((work / "said.log").read_text(errors="replace").split("\n")[-3:]).strip()
    except OSError:
        return ""


def progress(commands: Commands) -> dict:
    work = work_folder(commands)
    status = read_json(work / "status.json")
    if status.get("state") in BUSY and not _busy(work):
        status = read_json(work / "status.json")  # it may have ended properly just now
        if status.get("state") in BUSY:
            status |= {"state": "problem", "message": f"The work on the video broke off. {_last_words(work)}".strip()}
    if not status:
        return {"state": "nothing", "message": "No video has been made yet"}
    if status["state"] in BUSY and status["share"] > 0.05:
        status["seconds_left"] = round((time.time() - status["began"]) * (1 - status["share"]) / status["share"])
    return status


def cancel(commands: Commands) -> dict:
    work = work_folder(commands)
    if not _busy(work):
        raise Problem("No video is being made now")
    pid = read_json(work / "status.json").get("pid")
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    until = time.monotonic() + 20
    while _busy(work):
        if time.monotonic() > until:
            raise Problem("The work on the video has not ended yet. Look again in a moment")
        time.sleep(0.05)
    return progress(commands)


def finished(commands: Commands) -> dict:
    folder = videos_folder(commands.folder)
    found = []
    for path in folder.glob("*.mp4"):
        try:
            about = path.stat()
            if not path.name.startswith("."):
                found.append({"name": path.stem, "file": str(path), "time": about.st_mtime, "seconds": duration(path), "megabytes": round(about.st_size / 1e6, 1)})
        except OSError:
            continue  # taken away just now
    return {"folder": str(folder), "videos": sorted(found, key=lambda v: -v["time"])}


def duration(path: Path) -> float | None:
    """How long an MP4 runs, from its head."""
    with open(path, "rb") as f:
        end = path.stat().st_size
        while f.tell() + 8 <= end:
            begin = f.tell()
            size, kind = struct.unpack(">I4s", f.read(8))
            if size == 1:
                size = struct.unpack(">Q", f.read(8).ljust(8, b"\0"))[0]
            if kind == b"mvhd":
                head = f.read(32)
                if len(head) < 32:
                    return None
                scale, length = struct.unpack(">IQ", head[20:32]) if head[0] == 1 else struct.unpack(">II", head[12:20])
                return round(length / scale, 1) if scale else None
            if kind != b"moov":  # the head of the film is inside of this one
                if size < 8:
                    return None
                f.seek(begin + size)
    return None


# ---- The process -----------------------------------------------------------------------------------------------------


class Report:
    """Writes down how far the work is."""

    def __init__(self, given: dict):
        self.path, self.next = Path(given["work"]) / "status.json", 0.0
        names = [Path(p["folder"]).name for p in given["parts"]]
        self.now = {k: given[k] for k in ("run", "title", "file", "preview")} | {"state": "starting", "message": "", "share": 0.0, "pid": os.getpid(), "began": time.time(), "time": time.time(), "notes": [],
                                                                                "parts": [{"run": n, "policy": p["policy"], "state": "waiting", "share": 0.0} for n, p in zip(names, given["parts"])]}
        self.write()

    def write(self) -> None:
        self.now["time"] = time.time()
        write_json(self.path, self.now)
        self.next = time.monotonic() + OFTEN

    def told(self, part: int, what: str, share: float) -> None:
        one, parts = self.now["parts"][part], self.now["parts"]
        new = one["state"] != what
        one["state"] = "finished" if what == "drawing" and share >= 1 else what
        one["share"] = round({"filming": FILMING * share, "filmed": FILMING, "drawing": FILMING + (1 - FILMING) * share}[what], 3)
        self.now["state"] = "drawing" if what == "drawing" else "filming"
        self.now["share"] = round(sum(p["share"] for p in parts) / len(parts), 3)
        if new or time.monotonic() > self.next:
            self.write()

    def tell(self, text: str) -> None:
        self.now["notes"] = [*self.now["notes"], text][-20:]

    def end(self, state: str, message: str = "") -> None:
        if state == "finished":
            self.now["share"] = 1.0
            for p in self.now["parts"]:
                p |= {"state": "finished", "share": 1.0}
        self.now |= {"state": state, "message": message}
        self.write()


def tidy(folder: Path) -> None:
    """Removes what a process that was killed has left behind. Those of others that still work stay."""
    for path in folder.glob(".*"):
        if (m := LEFT_OVER.fullmatch(path.name)) and not _lives(int(m[1] or m[2])):
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)


def _lives(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _watch() -> None:
    """Nothing more is ever said here. When the input ends, whoever began this is gone."""
    while os.read(0, 4096):
        pass
    os.kill(os.getpid(), signal.SIGTERM)


def leave(*_) -> None:
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)  # what follows has to be done to its end
    raise SystemExit(0)


def main() -> int:
    from polar import video

    given = json.loads(sys.stdin.readline())
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # whatever else prints must not get between
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, leave)
    threading.Thread(target=_watch, daemon=True).start()

    def answer(what: dict) -> None:
        answers.write(json.dumps(what) + "\n")
        answers.flush()

    lock, target = Lock(Path(given["work"]), "lock"), Path(given["file"])
    if not lock.take():
        answer({"problem": "A video is being made already. Wait until it is done, or cancel it"})
        return 1
    report = Report(given)
    parts = [video.Wanted(Path(p["folder"]), p["policy"], p["caption"], p["explained"]) for p in given["parts"]]
    try:
        answer({"begun": True})
        target.parent.mkdir(parents=True, exist_ok=True)
        tidy(target.parent)
        if given["preview"]:
            video.still(parts[0], target, given["title"], given["seconds"], given["views"], given["slow"], given["turns"], report.told)
        else:
            video.produce(parts, target, given["title"], given["seconds"], given["fps"], given["views"], given["slow"], given["turns"], report.tell, report.told)
        report.end("finished")
    except SystemExit:
        report.end("finished" if target.exists() else "cancelled")
    except Exception as e:  # noqa: BLE001 - whatever went wrong is told to the person
        import traceback

        traceback.print_exc()
        report.end("problem", str(e) or type(e).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
