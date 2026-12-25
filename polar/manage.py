"""Whole runs: archive, bring back, rename, delete, a note and a star. Without Qt, except for the Trash.

A run is moved in one step or not at all, never copied. If something goes wrong halfway, what was done before is undone.
None of this works on a run that somebody uses, which its locks tell.
"""

from __future__ import annotations

import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from polar import rundata
from polar.run.folder import IN_USE, Aside, Lock, Problem, append, is_working, read_json, true_status, write_json

MARKS = "marks.json"  # note and star. Not in config.json, which a working run writes itself
BUSY = {"runner.lock": "is working. Stop it first", "trial.lock": "is being tested. Wait until the test is done", IN_USE: "is shown live or filmed at the moment. Wait until that is over, or stop it"}
LONGEST_NOTE = 2000


# Where runs are


def archive_folder(runs: Path) -> Path:
    """Next to the runs, so that nobody takes it for a run, and on the same drive, so that moving is one step."""
    runs = Path(runs).resolve()
    return runs.with_name(f"{runs.name} archive")


def archived(runs: Path) -> list[Path]:
    return rundata.runs(archive_folder(runs))


def find(runs: Path, name: str, archive: bool | None = None) -> Path:
    """The run with exactly this name. There is no default, and capitals count also where the drive does not mind.
    `archive`: only there, or only not there."""
    if not name:
        raise Problem("Give the exact name of the run")
    found = [p for p in ([] if archive else rundata.runs(runs)) + ([] if archive is False else archived(runs)) if p.name == name]
    if not found:
        raise Problem(f'There is no run "{name}"' + {True: " in the archive", False: " in the list", None: ""}[archive] + ". The exact name is needed")
    if len(found) > 1:
        raise Problem(f'There are two runs "{name}", one of them in the archive. Rename the other one first')
    return found[0]


def taken(runs: Path) -> dict[str, str]:
    """Names that a new run cannot have, in small letters, and why. Those in the archive count, so that every run can come back;
    names of random starts too, or a new run would be taken for one of them."""
    out = {}
    for folders, where in ((archived(runs), " in the archive"), (rundata.runs(runs), "")):
        for p in folders:
            if group := read_json(p / "config.json").get("group"):
                out.setdefault(group.lower(), f'There are already random starts with the name "{group}"')
        out |= {p.name.lower(): f'There is already a run "{p.name}"{where}' for p in folders}
    return out


def check_name(name: str) -> None:
    if not re.fullmatch(r"[\w][\w .+()-]{0,79}", name) or name != name.strip():
        raise Problem(f'"{name}" cannot be the name of a run. Letters, numbers, spaces and - _ . + ( ) are possible')


# What is known about one


def marks(folder: Path) -> dict:
    """{"note", "star"}, only what there is."""
    return {k: v for k, v in read_json(folder / MARKS).items() if k in ("note", "star") and v}


def mark(folder: Path, note: str | None = None, star: bool | None = None) -> dict:
    """Also while the run works. An empty note takes it away. With neither it only says what there is."""
    new = marks(folder)
    if note is not None:
        new["note"] = str(note).strip()
        if len(new["note"]) > LONGEST_NOTE:
            raise Problem(f"The note is too long. {LONGEST_NOTE} characters are possible")
    if star is not None:
        new["star"] = bool(star)
    if new != marks(folder):
        write_json(folder / MARKS, new)
    return {"run": folder.name, "note": new.get("note", ""), "star": new.get("star", False)}


def space(folder: Path) -> dict:
    """What takes the room: files and megabytes of everything that `delete` can delete, of the rest, and of all together."""
    parts = {n: {"files": 0, "megabytes": 0.0} for n in ("recordings", "policies", Aside.NAME, "rest", "all")}
    for at, _, names in os.walk(folder):
        top = Path(at).relative_to(folder).parts[:1]
        for name in names:
            try:
                size = os.lstat(os.path.join(at, name)).st_size / 1e6
            except OSError:
                continue  # a working run has just replaced it
            part = top[0] if top and (top[0] == Aside.NAME or top[0] in ("recordings", "policies") and re.fullmatch(r"\d+\.npz", name)) else "rest"
            for p in (part, "all"):
                parts[p]["files"] += 1
                parts[p]["megabytes"] += size
    return {n: p | {"megabytes": round(p["megabytes"], 3)} for n, p in parts.items()}


def about(folder: Path) -> dict:
    """What a person should know before deleting a run. `best`: the best return, by the tests of the run if it makes any."""
    status, config = true_status(folder), read_json(folder / "config.json")
    best = (status.get("best") or {}).get("return")
    if best is None:
        best = max((v for m in rundata.Lines(folder / "metrics.jsonl").new() if (v := m["values"].get("return")) is not None), default=None)
    parts = space(folder)
    return {"run": folder.name, "folder": str(folder), "state": status["state"], "update": status["update"], "steps": status["steps"], "best": best, "created": config.get("created", ""), "megabytes": parts["all"]["megabytes"], "space": parts} | {"note": "", "star": False} | marks(folder)


# Who uses it


def hindrance(runs: Path, folder: Path) -> str:
    """Why this run cannot be moved, renamed or deleted now, or nothing."""
    for name, says in BUSY.items():
        if (folder / name).exists():
            lock = Lock(folder, name)
            if not lock.take():
                return f'"{folder.name}" {says}'
            lock.free()
    if folder.parent.resolve() == archive_folder(runs):
        return ""
    return next((_waits(p, folder) for p, c in _others(runs, folder).items() if c.get("next") == folder.name and is_working(p)), "")


def _waits(first: Path, folder: Path) -> str:
    return f'"{first.name}" is working and starts "{folder.name}" when it is finished. Take "{folder.name}" out of the queue or stop "{first.name}" first'


@contextmanager
def _alone(folder: Path, names: tuple[str, ...] = tuple(BUSY), says: str = "") -> Iterator[None]:
    """Nobody else can begin to use the run meanwhile. The locks move along with their folder."""
    locks = []
    try:
        for name in names:
            lock = Lock(folder, name)
            if not lock.take(0.3):
                raise Problem(says or f'"{folder.name}" {BUSY[name]}')
            locks.append(lock)
        yield
    finally:
        for lock in locks:
            lock.free()


# The queue and several random starts: a run names in "next" the one that begins when it is finished


def _others(runs: Path, without: Path) -> dict[Path, dict]:
    """The other runs in the list, with their configs."""
    return {p: read_json(p / "config.json") for p in rundata.runs(runs) if p != without}


def _new_links(others: dict[Path, dict], source: Path, target: Path | None, config: dict, listed: bool, comes: bool) -> list[tuple[Path, str]]:
    """Whose follower has to change, and to which one. Who waited for a run that goes away waits for the one before it.
    A run that comes back finds its place again among its random starts, by the seeds, but does not go back into a queue."""
    if listed:
        follower = target.name if comes else config.get("next", "")
        return [(p, follower) for p, c in others.items() if c.get("next") == source.name]
    if not comes:
        return []
    group = config.get("group")
    members = {p: c for p, c in others.items() if group and c.get("group") == group} | {target: config}
    order, names = sorted(members, key=lambda p: (members[p].get("seed", 0), p.name)), {p.name for p in members}
    behind = next((n for p, c in members.items() if p != target and (n := c.get("next")) and n not in names), "")  # what waits for all of them
    links = list(zip(order, [p.name for p in order[1:]] + [behind]))
    if order[0] == target and len(order) > 1:  # who came before all of them starts the new first one
        links += [(p, target.name) for p, c in others.items() if p not in members and c.get("next") == order[1].name]
    return [(p, name) for p, name in links if (members.get(p) or others[p]).get("next", "") != name]


def _moved(value: Any, source: Path, target: Path) -> Any:
    """The same settings with the files that the run has in its own folder at their new place. `source` without links, as such files are written."""
    if isinstance(value, dict):
        return {k: _moved(v, source, target) for k, v in value.items()}
    if isinstance(value, list):
        return [_moved(v, source, target) for v in value]
    if isinstance(value, str):
        if value.startswith(f"{source}{os.sep}"):
            return str(target.resolve() / value[len(str(source)) + 1:])
    return value


def _carry(runs: Path, source: Path, target: Path | None, by: str = "") -> dict:
    """Moves a run, or puts it into the Trash if there is no target, and closes the gap among those that begin one after the other.
    All of it or nothing. Whoever works is asked before anything is touched."""
    others, config = _others(runs, source), read_json(source / "config.json")
    comes, listed = target is not None and target.parent == Path(runs), source.parent.resolve() != archive_folder(runs)
    new = _new_links(others, source, target, config, listed, comes)
    skipped = {p: name for p, name in new if p != target and others[p].get("next") != source.name and is_working(p)}  # only who would start this very run stands in the way
    new = [(p, name) for p, name in new if p not in skipped]
    held, undo = [], []

    def write(path: Path, before: dict, after: dict) -> None:
        write_json(path, after)
        undo.append(lambda: write_json(path, before))

    with _alone(source):
        source_is = source.resolve()  # while it is still there
        try:
            for p, _ in new:
                if p != target:
                    one = _alone(p, ("runner.lock",), _waits(p, source))
                    one.__enter__()
                    held.append(one)
            if target is not None:
                target.parent.mkdir(exist_ok=True)
                if target.exists() and not target.samefile(source):
                    raise Problem(f'There is already "{target.name}" in {target.parent}')
                os.rename(source, target)
                undo.append(lambda: os.rename(target, source))
                here = _moved(config, source_is, target)
                if here != config:
                    write(target / "config.json", config, here)
                    config = here
            for p, name in new:
                before = config if p == target else others[p]
                write(p / "config.json", before, {k: v for k, v in before.items() if k != "next"} | ({"next": name} if name else {}))
            if target is None:
                where = to_trash(source)
            elif by:
                status = true_status(target)
                append(target / "changes.jsonl", [{"time": time.time(), "steps": status["steps"], "update": status["update"], "by": by, "what": {"name": [source.name, target.name]}}])
        except BaseException as e:
            _undo(undo, e)
            if isinstance(e, OSError):
                raise Problem(f'"{source.name}" stays as it was: {e.strerror or e}') from e
            raise
        finally:
            for one in held:
                one.__exit__(None, None, None)
    if target is None:
        return {"trash": where}
    first = next((p.name for p, name in skipped.items() if name == target.name), "")
    return {"folder": str(target)} | ({"message": f'"{first}" is working and will not start "{target.name}" when it is finished. Start it yourself'} if first else {})


def _undo(steps: list[Callable[[], Any]], why: BaseException) -> None:
    failed = []
    for step in reversed(steps):
        try:
            step()
        except OSError as e:
            failed.append(str(e))
    if failed:
        raise Problem(f"It did not work ({why}), and not everything could be put back. Nothing was deleted. {'; '.join(failed)}") from why


# What a person can do with it


def archive(runs: Path, folder: Path) -> dict:
    """Out of the list, with everything it has."""
    return {"run": folder.name, "archived": True} | _carry(runs, folder, archive_folder(runs) / folder.name)


def bring_back(runs: Path, folder: Path) -> dict:
    if (Path(runs) / folder.name).exists():
        raise Problem(f'There is already a run "{folder.name}" in the list. Rename that one first')
    return {"run": folder.name, "archived": False} | _carry(runs, folder, Path(runs) / folder.name)


def rename(runs: Path, folder: Path, to: str, by: str = "person") -> dict:
    check_name(to)
    if to == folder.name:
        raise Problem("It has this name already")
    other = next((p for p in rundata.runs(runs) + archived(runs) if p.name.lower() == to.lower() and p != folder), None)
    if other or (Path(runs) / to).exists() and to.lower() != folder.name.lower():
        raise Problem(f'There is already a run "{other.name if other else to}"' + (" in the archive" if other and other.parent != Path(runs) else ""))
    return {"run": to, "before": folder.name} | _carry(runs, folder, Path(runs) / to, by)


def delete(runs: Path, folder: Path) -> dict:
    """The whole run goes to the Trash. If there is none, nothing is deleted. Asking the person is up to whoever calls this."""
    known = {k: v for k, v in about(folder).items() if k in ("run", "megabytes", "update", "steps", "best")}
    return known | _carry(runs, folder, None)


def to_trash(folder: Path) -> str:
    """Where it is now, if the system says so."""
    from PySide6.QtCore import QFile  # only here: runs can be managed without Qt

    done = QFile.moveToTrash(str(folder))  # (True, where) or False
    worked, where = done if isinstance(done, tuple) else (done, "")
    if not worked or folder.exists():
        raise Problem(f'"{folder.name}" could not be put into the Trash, so nothing was deleted')
    return where
