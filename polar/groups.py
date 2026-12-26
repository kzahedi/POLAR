"""Runs whose names differ only in the number at the end belong together: svenja-final-1, svenja-final-2 and so on are the group "svenja-final".

If each of them began with the policy of the one before, they are one long learning in several lessons. Then an update can be
counted from the very first run on. The names alone do not say so, therefore this is read from the runs. No Qt in here."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

from polar.run.folder import Problem, read_json

NAME = re.compile(r"(.+)-(\d+)")


class Lesson(NamedTuple):
    run: Path
    before: int  # updates in the lessons before
    end: int | None  # so many of its own updates count; of the last one all


def split(name: str) -> tuple[str, int] | None:
    """The group and the number in a name."""
    found = NAME.fullmatch(name)
    return (found[1], int(found[2])) if found else None


def groups(runs: list[Path]) -> dict[str, list[Path]]:
    """Every group with at least two runs, by their numbers."""
    found: dict[str, list[Path]] = {}
    for run in runs:
        if parts := split(run.name):
            found.setdefault(parts[0], []).append(run)
    return {name: sorted(members, key=lambda p: split(p.name)[1]) for name, members in found.items() if len(members) > 1}


def lessons(members: list[Path]) -> list[Lesson]:
    """The runs of a group as one long learning. Empty if one of them did not go on from the one before."""
    found, before = [Lesson(members[0], 0, None)], 0
    for last, run in zip(members, members[1:]):
        start = read_json(run / "config.json").get("from") or {}
        if start.get("run") != last.name:
            return []
        end = int(start.get("update") or 0)
        found[-1] = Lesson(last, before, end)
        before += end
        found.append(Lesson(run, before, None))
    return found


def story(runs: list[Path], name: str) -> list[Lesson]:
    """The lessons of the group with this name. Empty if there is no such group."""
    members = groups(runs).get(name)
    if not members:
        return []
    if not (found := lessons(members)):
        raise Problem(f'The {len(members)} runs of "{name}" did not go on from each other, so they are not one story. Take the parts from the single runs, for example "{members[0].name}:0"')
    return found


def place(found: list[Lesson], update: int) -> tuple[Path, int]:
    """In which run an update was, counted from the very first one, and its number there."""
    one = next((l for l in found if l.end is not None and update <= l.before + l.end), found[-1])
    return one.run, update - one.before


def saved(run: Path) -> list[int]:
    return sorted(int(p.stem) for p in (run / "policies").glob("*.npz") if p.stem.isdigit())


def policy(found: list[Lesson], which: str) -> tuple[Path, str]:
    """The run and its own name for a policy of the whole story. Of a number the nearest that is saved."""
    if not which.isdigit():
        return found[-1].run, which
    run, update = place(found, int(which))
    return run, str(min(saved(run), key=lambda s: abs(s - update), default=update))


def arrange(rows: list[tuple], folded: set[str]) -> list[tuple[str, list[tuple], bool]]:
    """Rows of a list, whose first value is the folder: (group or "", its rows, whether they are shown). A group stands where its first run is."""
    known, done, out = groups([r[0] for r in rows]), set(), []
    for row in rows:
        name = (split(row[0].name) or ("",))[0]
        if name not in known:
            out.append(("", [row], True))
        elif name not in done:
            done.add(name)
            members = set(known[name])
            out.append((name, [r for r in rows if r[0] in members], name not in folded))
    return out
