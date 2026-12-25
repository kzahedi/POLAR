"""Writes the folder of a run. Every file is whole at any moment, also if the program is killed while it writes."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

WORKING = ("starting", "copying", "running", "paused")  # states in which a runner should be there

IN_USE = "in use.lock"  # held together by all who show or film a run, see Loan in polar/live.py

NOT_STARTED = {"state": "stopped", "update": 0, "steps": 0, "episodes": 0, "simulators": 0, "working": 0, "lent": 0, "steps_per_second": 0.0, "pid": 0, "socket": "", "message": "Not started yet", "best": None, "time": 0.0}


class Problem(Exception):
    """Something a person should read, in plain words."""


def plain(value: Any) -> Any:
    """The same with ordinary Python numbers and lists. Numbers that are not finite become None, since JSON has none."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(path: Path, value: dict) -> None:
    replace(path, lambda new: new.write_text(json.dumps(plain(value), indent=1, ensure_ascii=False)))


def replace(path: Path, write: Callable[[Path], object]) -> None:
    """Writes to a new file first and then puts it in the place of the old one."""
    new = path.with_name(f".{path.stem}.{os.getpid()}{path.suffix}")  # the ending stays, some writers look at it
    try:
        write(new)
        os.replace(new, path)
    finally:
        new.unlink(missing_ok=True)


def tidy(folder: Path) -> None:
    """Removes files that were not finished because the program was killed."""
    for path in folder.glob(".*.*"):
        if len(parts := path.name.split(".")) == 4 and parts[2].isdigit():
            path.unlink(missing_ok=True)


def append(path: Path, lines: list[dict]) -> None:
    if lines:
        with open(path, "ab") as f:
            f.write(b"".join(json.dumps(plain(line), ensure_ascii=False).encode() + b"\n" for line in lines))


def last_line(path: Path) -> dict:
    lines = path.read_bytes().splitlines() if path.exists() else []
    return json.loads(lines[-1]) if lines else {}


def cut(path: Path, keep: Callable[[dict], bool], aside: Aside | None = None) -> None:
    """Cuts the file off at the first line that is broken or not to be kept. The rest is put aside."""
    if not path.exists():
        return
    good = 0
    with open(path, "rb") as f:
        for line in f:
            try:
                if not line.endswith(b"\n") or not keep(json.loads(line)):
                    break
            except json.JSONDecodeError:
                break
            good += len(line)
    if good < path.stat().st_size:
        if aside:
            with open(path, "rb") as f, open(aside.place(path.name), "wb") as rest:
                f.seek(good)
                shutil.copyfileobj(f, rest)
                rest.flush()
                os.fsync(rest.fileno())
        os.truncate(path, good)


class Aside:
    """Where a run puts what it does not go on with, such as steps after the last saved state. POLAR itself never deletes any of it."""

    NAME = "set aside"

    def __init__(self, folder: Path):
        self.folder = folder / self.NAME
        self.now: Path | None = None  # only made if there is something to put aside

    def place(self, *parts: str) -> Path:
        if self.now is None:
            name = time.strftime("%Y-%m-%d %H.%M.%S")
            self.now = next(p for i in range(1, 10_000) if not (p := self.folder / (name if i == 1 else f"{name} {i}")).exists())
        path = self.now.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def put(self, path: Path) -> None:
        path.rename(self.place(path.parent.name, path.name))


def thin_out(files: list[Path], most: int, newest: int) -> list[Path]:
    """Only if a person or Claude asks for it, see Commands.delete. Deletes files until at most `most` are left. The newest stay; of the older ones those go that leave the smallest gaps, so the whole history stays covered."""
    files = sorted(files, key=lambda p: int(p.stem))
    while len(files) > most:
        old = range(1, max(2, len(files) - newest))
        i = min(old, key=lambda i: int(files[i + 1].stem) - int(files[i - 1].stem))
        files.pop(i).unlink(missing_ok=True)
    return files


class Lock:
    """Makes sure that a folder has only one runner. The system lets go of it when the process ends, however that happens."""

    def __init__(self, folder: Path, name: str = "runner.lock"):
        self.path, self.file = folder / name, None

    def take(self, seconds: float = 0.0, shared: bool = False) -> bool:
        """Shared: with others who take it in the same way."""
        file, until = open(self.path, "a"), time.monotonic() + seconds
        while True:
            try:
                fcntl.flock(file, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
                self.file = file
                return True
            except BlockingIOError:
                if time.monotonic() >= until:
                    file.close()
                    return False
                time.sleep(0.05)

    def free(self) -> None:
        if self.file:
            self.file.close()
            self.file = None


def is_working(folder: Path) -> bool:
    """Whether a runner works on this folder now."""
    if not (folder / "runner.lock").exists():
        return False
    lock = Lock(folder)
    try:
        if lock.take():
            lock.free()
            return False
    except FileNotFoundError:  # the run was moved away just now
        return False
    return True


def true_status(folder: Path) -> dict:
    """status.json, corrected if the runner was killed and could not write its end."""
    status = read_json(folder / "status.json")
    if not status:
        return dict(NOT_STARTED)
    if status.get("state") in WORKING and not is_working(folder):
        again = read_json(folder / "status.json")  # it may have ended properly just now
        if again.get("state") in WORKING:
            return again | {"state": "stopped", "working": 0, "lent": 0, "pid": 0, "socket": "", "message": "It ended unexpectedly. Start goes on from the last saved state."}
        return again
    return status
