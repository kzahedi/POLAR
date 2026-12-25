"""The command `polar`."""

from __future__ import annotations

import argparse
import json
import sys


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="polar", description="Trains and analyses policies for robots with reinforcement learning. Without a command it opens the window.")
    commands = parser.add_subparsers(dest="command", metavar="command", title="commands")
    new = commands.add_parser("new", help="make a new run", description="Makes a new run. Everything else can be set later, in the window or over MCP.")
    new.add_argument("task", help='a built-in task such as "pole" or "svenja", or a task file')
    new.add_argument("--method", default="PPO", help="how it learns (PPO)")
    new.add_argument("--name", default="", help="name of the run (the task with a number)")
    new.add_argument("--simulators", type=int, default=2, help="how many work at the same time (2)")
    new.add_argument("--until", type=int, help="end after so many steps")
    new.add_argument("--seed", type=int, default=1, help="start of the random numbers (1)")
    new.add_argument("--random-starts", type=int, default=1, help="so many runs that differ only in their random numbers, one after the other (1)")
    new.add_argument("--start", action="store_true", help="start it at once, in the background")
    status = commands.add_parser("status", help="show all runs, or one", description="Shows how the runs are doing.")
    status.add_argument("run", nargs="?", default="", help="name of a run")
    for name, text in (("start", "start a run, or go on with it, in the background"), ("pause", "pause a run"), ("continue", "go on after a pause"), ("stop", "save a run and end its simulators")):
        commands.add_parser(name, help=text, description=text.capitalize() + ".").add_argument("run", nargs="?", default="", help="name of a run (the one that is working, or else the newest)")
    delete = commands.add_parser("delete", help="delete recordings or policies of a run", description="Deletes data of a run for good. POLAR never does that by itself.")
    delete.add_argument("run", help="name of the run")
    delete.add_argument("what", choices=("recordings", "policies", "set aside"), help='"set aside" is what was learned after the last saved state before a crash')
    delete.add_argument("--keep", type=int, default=0, help="so many recordings or policies stay (0)")
    video = commands.add_parser("video", help="film how a robot learned", description="Films saved policies of a run in YARS, with its steps, its network and the learning curve. Needs ffmpeg.")
    video.add_argument("run", help="name of the run")
    video.add_argument("policies", nargs="+", help='numbers of updates, "best" or "newest"; from another run, with a caption and a sentence in the picture: "svenja-3:0=Her first steps=Her feet still slide"')
    video.add_argument("--out", default="", help="the file (in the folder videos of POLAR)")
    video.add_argument("--seconds", type=float, default=12.0, help="for each policy (12)")
    video.add_argument("--fps", type=int, default=25, help="pictures per second (25)")
    video.add_argument("--views", nargs="+", default=["front", "side", "top"], choices=("front", "side", "top", "low"), help="one view, or three: a large one and two small ones (front side top)")
    video.add_argument("--slow", type=float, default=1.0, help="slow motion: 4 is four times slower (1)")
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

        if command == "test":
            _show_test(_test(Commands(), given))
            return 0
        found = Commands().do({"new": "new_run", "export": "export_policy"}.get(command, command), given)
        if command == "status" and not given["run"]:
            _show_all(found)
        elif command in ("new", "start"):
            print(f'{found["run"]}: {found["state"]}. {found["message"]}\n{found["folder"]}')
        else:
            print(json.dumps(found, indent=1, ensure_ascii=False))
    except Problem as e:
        print(e, file=sys.stderr)
        return 1
    return 0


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
    for r in found["runs"]:
        print(f'{r["run"]:24} {r["state"]:9} {r["steps"]:>11,} of {r["until"] or 0:,} steps  {r["steps_per_second"] or 0:6.0f} per second  {r["simulators"]} simulators  {r["message"]}')


if __name__ == "__main__":
    sys.exit(main())
