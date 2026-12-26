"""The command `polar`."""

from __future__ import annotations

import argparse
import json
import sys

from polar import rates


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="polar", description="Trains and analyses policies for robots with reinforcement learning. Without a command it opens the window.", epilog=rates.WORDS)
    commands = parser.add_subparsers(dest="command", metavar="command", title="commands")
    new = commands.add_parser("new", help="make a new run", description="Makes a new run. Everything else can be set later, in the window or over MCP.")
    new.add_argument("task", nargs="?", default="", help='a built-in task such as "pole" or "svenja", or a task file. Not needed with --like')
    new.add_argument("--method", default="", help="how it learns (PPO)")
    new.add_argument("--name", default="", help="name of the run (the task with a number)")
    new.add_argument("--simulators", type=int, help="how many work at the same time (2)")
    new.add_argument("--until", type=int, help="end after so many steps")
    new.add_argument("--seed", type=int, help="start of the random numbers (1)")
    new.add_argument("--random-starts", type=int, default=1, help="so many runs that differ only in their random numbers, one after the other (1)")
    new.add_argument("--like", default="", metavar="RUN", help="take over everything from this run that is not given here")
    new.add_argument("--from", dest="from_run", metavar="RUN", help="begin with a policy that this run has learned")
    new.add_argument("--policy", dest="from_policy", default="", help='which one: "best", "last" or the number of an update (best)')
    new.add_argument("--exploration", type=float, help="how much it explores at first (as much as that policy did)")
    new.add_argument("--after", default="", metavar="RUN", help="it begins by itself when this run has finished")
    new.add_argument("--start", action="store_true", help="start it at once, in the background")
    after = commands.add_parser("after", help="let a run begin when another one has finished", description="Puts a run into the queue: it begins by itself when another run has finished. After a stop or a problem of that run it goes on waiting.")
    after.add_argument("run", help="the run that shall wait")
    after.add_argument("after", nargs="?", default="", help="the run it waits for. Without it, the run leaves the queue")
    commands.add_parser("queue", help="show which runs wait for another one", description="Shows which runs begin when another one has finished.")
    status = commands.add_parser("status", help="show all runs, or one", description="Shows how the runs are doing.")
    status.add_argument("run", nargs="?", default="", help="name of a run")
    for name, text in (("start", "start a run, or go on with it, in the background"), ("pause", "pause a run"), ("continue", "go on after a pause"), ("stop", "save a run and end its simulators")):
        commands.add_parser(name, help=text, description=text.capitalize() + ".").add_argument("run", nargs="?", default="", help="name of a run (the one that is working, or else the newest)")
    check = commands.add_parser("check", help="say what is suspicious about a robot", description="Looks at the robot of a run or a task, for example whether its parts can pass through each other or joints are too weak.")
    check.add_argument("run", nargs="?", default="", help="name of a run (the one that is working, or else the newest)")
    check.add_argument("--task", default="", help='instead of a run: a task such as "svenja", a task file, or a robot file of YARS')
    delete = commands.add_parser("delete", help="delete recordings or policies of a run", description="Deletes data of a run for good. POLAR never does that by itself.")
    delete.add_argument("run", help="name of the run")
    delete.add_argument("what", choices=("recordings", "policies", "set aside"), help='"set aside" is what was learned after the last saved state before a crash')
    delete.add_argument("--keep", type=int, default=0, help="so many recordings or policies stay (0)")
    for name, text in (("archive", "take a run out of the list and keep everything"), ("bring-back", "bring a run back from the archive"), ("space", "show how large a run is and what takes the room"), ("delete-run", "put a whole run into the Trash, after a question")):
        commands.add_parser(name, help=text, description=text.capitalize() + ".").add_argument("run", help="exact name of the run")
    commands.add_parser("archived", help="show the runs in the archive", description="Shows the runs in the archive.")
    rename = commands.add_parser("rename", help="give a run another name", description="Gives a run another name. Not while it works.")
    rename.add_argument("run", help="exact name of the run")
    rename.add_argument("to", help="the new name")
    mark = commands.add_parser("mark", help="give a run a note or a star", description="Gives a run a note or a star, also while it works. Without either it shows both.")
    mark.add_argument("run", help="exact name of the run")
    mark.add_argument("--note", help='what you want to remember about it; "" takes the note away')
    mark.add_argument("--star", action=argparse.BooleanOptionalAction, help="starred runs come first in the window")
    video = commands.add_parser("video", help="film how a robot learned", description="Films saved policies of a run in YARS, with its steps, its network and the learning curve. Needs ffmpeg.")
    video.add_argument("run", help='name of the run, or of several that go on from each other: "svenja-final" for svenja-final-1, svenja-final-2 and so on. Updates are then counted from the first one')
    video.add_argument("policies", nargs="*", help='numbers of updates, "best" or "newest"; from another run, with a caption and a sentence in the picture: "svenja-3:0=Her first steps=Her feet still slide". For several runs none are needed: then it shows the beginning and what each run has brought')
    video.add_argument("--out", default="", help="the file (in the folder videos of POLAR)")
    video.add_argument("--seconds", type=float, default=12.0, help="for each policy (12)")
    video.add_argument("--fps", type=int, default=25, help="pictures per second (25)")
    video.add_argument("--views", nargs="+", default=["front", "side", "top"], choices=("front", "side", "top", "low"), help="one view, or three: a large one and two small ones (front side top)")
    video.add_argument("--slow", type=float, default=1.0, help="slow motion: 4 is four times slower (1)")
    video.add_argument("--turns", type=float, default=0.5, help="how often the view \"low\" goes round the robot in each part, for example 0.1, 0.25, 1 or 2; 0: it stands still (0.5)")
    video.add_argument("--title", default="", help="the words at the top")
    test = commands.add_parser("test", help="test a policy, also with less friction or uphill", description="Lets a saved policy act without random tries and shows its measures. The result is kept with the run. Ctrl+C ends it.")
    test.add_argument("run", help="name of the run")
    test.add_argument("policy", nargs="?", default="best", help='"best", "last", the number of an update, or "teacher" (best)')
    test.add_argument("--episodes", type=int, help="how many, for each value of a series (5, in a series 2)")
    test.add_argument("--friction", type=float, help="grip of the ground compared with the robot file (1)")
    test.add_argument("--slope", type=float, help="degrees uphill, below 0 downhill (0)")
    test.add_argument("--series", choices=("friction", "slope"), help="several values of this, one after the other")
    test.add_argument("--values", type=float, nargs="+", help="the values of the series")
    export = commands.add_parser("export", help="use a policy without POLAR", description="Makes a folder with the numbers of a policy, all names and ranges, and an example that needs only numpy.")
    export.add_argument("run", help="name of the run")
    export.add_argument("policy", nargs="?", default="best", help='"best", "last" or the number of an update (best)')
    export.add_argument("--to", default="", help="a new folder (one in the folder exports of POLAR)")
    run = commands.add_parser("run", help="work on a run here, until it is stopped with Ctrl+C", description="Works on a run in this terminal. Ctrl+C saves it and ends it.")
    run.add_argument("folder", help="the folder of the run")
    commands.add_parser("mcp", help="let Claude use POLAR (Model Context Protocol)", description="Speaks the Model Context Protocol on standard input and output. Meant to be started by Claude.")
    given = vars(parser.parse_args(arguments))
    command = given.pop("command")

    if command is None:
        from polar.window.app import main as window

        return window() or 0
    if command == "mcp":
        from polar.mcp import main as mcp

        return mcp()

    from polar.run.folder import Problem

    try:
        if command == "run":
            from polar.run.runner import Runner

            return Runner(given["folder"]).run()
        if command == "video":
            from polar.video import make

            print(make(**given))
            return 0
        from polar.commands import Commands

        if command == "delete-run" and not _sure(Commands().about_run(given["run"])):
            print("Nothing was deleted.")
            return 1
        if command == "test":
            _show_test(_test(Commands(), given))
            return 0
        found = Commands().do({"new": "new_run", "after": "start_after", "export": "export_policy", "space": "about_run", "bring-back": "bring_back", "delete-run": "delete_run"}.get(command, command), given)
        if command == "status" and not given["run"]:
            _show_all(found)
        elif command in ("new", "start"):
            print(f'{found["run"]}: {found["state"]}. {found["message"]}\n{found["folder"]}')
            print(*found.get("notes", []), sep="\n", end="\n" if found.get("notes") else "")
            if command == "new":
                _warn(found["run"])
        elif command == "check":
            from polar.check import as_text

            print(as_text(found))
        elif command in ("after", "queue"):
            print("\n".join(f'{q["run"]} begins when {q["after"]} has finished ({q["state"]} now)' for q in found["queue"]) or "No run waits for another one")
        else:
            print(json.dumps(found, indent=1, ensure_ascii=False))
    except Problem as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def _sure(run: dict) -> bool:
    """Asks before a whole run goes to the Trash."""
    best = "none yet" if run["best"] is None else f'{run["best"]:g}'
    print(f'{run["run"]}\n  size         {run["megabytes"]:,.1f} MB\n  updates      {run["update"]:,}\n  best return  {best}')
    try:
        return input("Put this run into the Trash, with everything it has learned? Type yes: ").strip().lower() == "yes"
    except EOFError:
        return False


def _warn(run: str) -> None:
    """What is suspicious about the robot of a new run. The run is made in any case."""
    from polar.check import as_text
    from polar.commands import Commands
    from polar.run.folder import Problem

    try:
        found = Commands().check(run)
    except Problem as e:
        print(f"\n{e}")
        return
    if found["findings"]:
        print("\n" + as_text(found))


def _test(commands, given: dict) -> list[tuple[str, dict]]:
    """The heads and values of the columns."""
    what = {"run": given["run"], "policy": given["policy"], "conditions": {n: given[n] for n in ("friction", "slope") if given[n] is not None}} | ({"episodes": given["episodes"]} if given["episodes"] else {})
    if given["series"]:
        return [(f'{r["value"]:g}', r) for r in commands.test_series(given["series"], given["values"], **what)["table"]]
    return [("mean", commands.test_policy(**what)["mean"])]


def _show_test(columns: list[tuple[str, dict]]) -> None:
    show = lambda name, values: print(f"{name:26}" + "".join(f"{v:>12}" for v in values))
    number = lambda v: "none" if v is None else f"{v:.4g}"
    show("", [head for head, _ in columns])
    show("return", [number(c["return"]) for _, c in columns])
    show("length", [number(c["length"]) for _, c in columns])
    for name in columns[0][1]["measures"]:
        show(name, [number(c["measures"][name]) for _, c in columns])
    for head, c in columns:
        print(f"ended, {head}: " + ", ".join(f"{n} x {reason}" for reason, n in c["ends"].items()))


def _show_all(found: dict) -> None:
    if not found["runs"]:
        print(f'No runs yet in {found["folder"]}. Make one: polar new pole --start')
    seen, rows = set(), []
    for r in found["runs"]:  # those of a group together, where the first of them is
        if r.get("group") not in seen:
            rows += [r] if not r.get("group") else [x for x in found["runs"] if x.get("group") == r["group"]]
            seen |= {r["group"]} if r.get("group") else set()
    for r in rows:
        if r.get("group") in seen:
            seen.remove(r["group"])
            print(r["group"])
        print(f'{("  " if r.get("group") else "") + r["run"]:24} {r["state"]:9} {r["steps"]:>11,} of {r["until"] or 0:,} steps  {r["steps_per_second"] or 0:6.0f} per second  {r["simulators"]} simulators  {r["message"]}')


if __name__ == "__main__":
    sys.exit(main())
