"""`polar mcp`: lets Claude work with POLAR over the Model Context Protocol, on standard input and output.

If the window is open, everything goes through it, so the person sees what happens. Without it the commands work directly on the runs.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TextIO

from polar import __version__, rates
from polar.commands import Commands
from polar.run.control import ask
from polar.run.folder import Problem

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
WINDOW = Path.home() / ".polar" / "window.sock"
ONLY_WINDOW = ("show", "picture")
WITH_NAME = ("change", "add_loss", "delete", "rename", "new_run", "start_after", "test_policy", "test_series")  # these write down who did it
PATIENCE = 900.0  # seconds; a test of a policy may take minutes

HELP = f"""POLAR trains and analyses policies for robots with reinforcement learning. A run is one training, in a folder of its own; it works in the background, also when nobody watches.
Usual order: status; tasks and methods to see what there is; new_run; start; then metrics now and then. To improve a run use settings and change_settings, always with a "why", because the person sees it in the curves. Judge by the measures and by tests or test_policy, not only by the return: a policy can exploit the reward.
Learning takes minutes to days. Start or change something, tell the person, and look again later instead of asking all the time.
Use check before a new run learns: it says what is suspicious about the robot, such as parts that pass through each other.
{rates.WORDS}"""

TEXT, WHOLE, NUMBER, SWITCH = ({"type": t} for t in ("string", "integer", "number", "boolean"))
RUN = TEXT | {"description": "Name of the run. Empty: the one that is working, or else the newest."}
EXACT = TEXT | {"description": "The exact name of the run, as in status. There is no default."}
CONDITIONS = {"type": "object", "description": 'Other conditions than usual, only for robots in YARS: {"friction": 0.5, "slope": 5}. friction: grip of the ground compared with the robot file, 0.05 to 10. slope: degrees uphill, below 0 downhill, at most 30.'}
WHY = TEXT | {"description": "The reason, in one sentence. The person reads it next to the curves."}


def _object(text: str) -> dict:
    return {"type": "object", "description": text}


OPTIONS = _object(f'Options of every run: {{"solver_iterations": 125, "test_every": 50, "stop_when_level": true}}. solver_iterations: {rates.SOLVER[0].lower()}{rates.SOLVER[1:]}. settings explains them')


def _tool(command: str, text: str, properties: dict | None = None, required: tuple = (), reads: bool = True, destroys: bool = False) -> dict:
    schema = {"type": "object", "properties": properties or {}, "additionalProperties": False}
    return {"command": command, "description": text, "inputSchema": schema | ({"required": list(required)} if required else {}), "annotations": {"readOnlyHint": reads, "destructiveHint": destroys, "openWorldHint": False}}


TOOLS = {
    "status": _tool("status", "All runs with their state, steps and speed. With a run: more about it, with the last value of every metric. Call this first.", {"run": TEXT | {"description": "Name of a run. Empty: a list of all."}}),
    "tasks": _tool("tasks", "The built-in tasks. With a task: what the agent observes, does and gets, which measures there are, and what ends an episode.", {"task": TEXT | {"description": "Name of a built-in task, or the path of a task file in Python."}}),
    "methods": _tool("methods", "The learning methods. With a task: whether they fit it. With a method and a task: its settings with limits, loss terms and metrics, all explained.", {"task": TEXT, "method": TEXT}),
    "new_run": _tool("new_run", "Makes a new run. Whatever is not given gets its standard value, see tasks and methods. It only begins to learn with start.", {
        "task": TEXT | {"description": "Name of a built-in task, or the path of a task file. Not needed with \"like\"."},
        "like": TEXT | {"description": "A run whose settings, loss, rewards, task, simulators, steps and options are taken over. Then give only what shall be different. \"notes\" in the answer says what could not be taken over as it was."},
        "from_run": TEXT | {"description": "Begin with a policy that this run has learned, instead of a new one. With \"like\" and without this, the run begins as the other one did; an empty text means a new policy."},
        "from_policy": TEXT | {"description": '"best" if not given, "last", or the number of an update'},
        "exploration": NUMBER | {"description": "How much it explores at first, if not as much as that policy did: the spread of the commands, or the temperature of a table."},
        "after": TEXT | {"description": "The run begins by itself when this run has finished, see start_after."},
        "method": TEXT | {"description": "PPO if not given."},
        "name": TEXT | {"description": "A name for the run. Empty: the task with a number."},
        "settings": _object('Settings of the method, such as {"learning_rate": 0.0003}'),
        "losses": _object('Loss terms, such as {"entropy": 0.01} or {"entropy": {"weight": 0.01, "on": true}}'),
        "rewards": _object('Weights of the reward terms, such as {"forward": 1.0}'),
        "task_settings": _object("Settings of the task itself"),
        "simulators": WHOLE | {"description": "How many simulators work at the same time. They only change the speed. 2 if not given."},
        "seed": WHOLE,
        "until": WHOLE | {"description": "The run ends after this many steps."},
        "options": OPTIONS,
        "random_starts": WHOLE | {"description": "So many runs that differ only in their random numbers, one after the other. One run alone cannot show what was luck. 1 if not given."},
        "start": SWITCH | {"description": "Start it at once."},
    }, reads=False),
    "start_after": _tool("start_after", "Puts a run into the queue: it begins by itself when another run has finished, also if that one is working now. So they never use more simulators than one of them. After a stop or a problem of the first run it goes on waiting. Without \"after\" the run leaves the queue.", {
        "run": TEXT | {"description": "The run that shall wait."}, "after": TEXT | {"description": "The run it waits for. If others wait for that one already, it comes after them."}, "why": WHY}, ("run",), reads=False),
    "queue": _tool("queue", "Which runs wait for another one to finish, in the order in which they will begin."),
    "start": _tool("start", "Starts a run, or goes on with a stopped one from where it was.", {"run": RUN}, reads=False),
    "pause": _tool("pause", "Pauses a run. Its simulators stay open.", {"run": RUN}, reads=False),
    "continue": _tool("continue", "Goes on after a pause.", {"run": RUN}, reads=False),
    "stop": _tool("stop", "Saves a run and ends its simulators. Nothing is lost; start goes on with it.", {"run": RUN}, reads=False),
    "settings": _tool("settings", "Everything that can be set in a run: settings of the method, loss terms, reward weights, simulators, with present values, limits and explanations.", {"run": RUN}),
    "change_settings": _tool("change", "Changes a run, also while it learns: from the next update on. Give only what changes. The answer shows old and new values.", {
        "run": RUN,
        "settings": _object('Settings of the method, such as {"learning_rate": 0.0001}'),
        "losses": _object('Loss terms, such as {"entropy": 0.01} or {"teacher": {"on": false}}'),
        "rewards": _object('Weights of the reward terms, such as {"sliding feet": -1.0}'),
        "task": _object("Settings of the task itself"),
        "simulators": WHOLE | {"description": "Ask the person before using more than they chose: each needs a processor core."},
        "until": WHOLE | {"description": "The run ends after this many steps."},
        "options": OPTIONS,
        "why": WHY,
    }, ("why",), reads=False),
    "add_loss": _tool("add_loss", "Adds a loss term of your own from a Python file with `def loss(batch): ...` that returns a number, or loads a changed file again.", {"file": TEXT | {"description": "Full path of the file"}, "run": RUN, "weight": NUMBER, "why": WHY}, ("file", "why"), reads=False),
    "metrics": _tool("metrics", 'Curves of a run by name; "names" in the answer lists all there are. Neighbouring updates are averaged to keep it short.', {
        "run": RUN,
        "names": {"type": "array", "items": TEXT, "description": 'Such as ["return", "KL", "measure: *"]. Empty: return, length, reward terms and measures.'},
        "points": WHOLE | {"description": "At most so many points for each curve, 30 if not given."},
        "since": WHOLE | {"description": "Only from this update on."},
    }),
    "episodes": _tool("episodes", "The last episodes one by one: length, return, why it ended, reward terms without weights, measures.", {"run": RUN, "last": WHOLE | {"description": "How many, 20 if not given."}}),
    "policies": _tool("policies", 'The saved policies of a run: "last", "best", and the numbers of the updates.', {"run": RUN}),
    "policy": _tool("policy", "What a policy looks like. A neural network: its layers with the strongest connections by name, or all weights of one layer. A table: the probabilities p(a|s) with labels, and how often each state was visited.", {
        "run": RUN,
        "policy": TEXT | {"description": '"last", "best" or the number of an update'},
        "layer": WHOLE | {"description": "All weights of this layer, counted from 1. Can be long."},
        "critic": SWITCH | {"description": "The network of the critic instead of the policy."},
        "strongest": WHOLE | {"description": "How many connections for each layer, 30 if not given."},
        "rows": WHOLE | {"description": "How many states of a table, 100 if not given."},
    }),
    "test_policy": _tool("test_policy", 'Lets a saved policy control the robot for some episodes without exploration and gives its returns and measures. Takes one simulator of a working run for that time. The same seed gives the same starts, so policies can be compared. "teacher" tests the starting gait. The result is kept, see policy_tests.', {
        "run": RUN, "policy": TEXT | {"description": '"best" if not given, "last", the number of an update, or "teacher"'}, "episodes": WHOLE | {"description": "5 if not given, at most 100."}, "seed": WHOLE, "conditions": CONDITIONS}, reads=False),
    "test_series": _tool("test_series", "The same policy at several values of one condition, always from the same starts, as a table: how much does it depend on the grip of the ground? Only for robots in YARS. Takes one simulator of a working run for that time.", {
        "condition": TEXT | {"enum": ["friction", "slope"]}, "values": {"type": "array", "items": NUMBER, "description": "2 to 12 values. Empty: 0.5, 0.75, 1, 1.5, 2 for friction, -10, -5, 0, 5, 10 for slope."},
        "run": RUN, "policy": TEXT | {"description": 'As for test_policy, "best" if not given'}, "episodes": WHOLE | {"description": "For each value, 2 if not given."}, "seed": WHOLE, "conditions": CONDITIONS}, ("condition",), reads=False),
    "policy_tests": _tool("policy_tests", "The kept results of test_policy and test_series, also those that the person asked for in the window, the oldest first, and how far a test is that is going on.", {"run": RUN, "last": WHOLE | {"description": "How many, 10 if not given."}}),
    "cancel_test": _tool("cancel_test", "Ends a test_policy or test_series that is going on. Of a series the values that are done are kept.", {"run": RUN}, reads=False),
    "export_policy": _tool("export_policy", "Makes a folder with everything that is needed to use a policy without POLAR: weights, names, ranges and scaling of the inputs, the commands and what happens to them before the motors, and an example in Python that needs only numpy. Overwrites nothing.", {
        "run": RUN, "policy": TEXT | {"description": '"best" if not given, "last" or the number of an update'}, "to": TEXT | {"description": "Full path of a new folder. Empty: one in the folder exports beside the runs."}}, reads=False),
    "tests": _tool("tests", "The tests without exploration that a run makes by itself every so many updates, always from the same starts, and whether the run has levelled off. The best way to see how good it is.", {
        "run": RUN, "names": {"type": "array", "items": TEXT, "description": 'Such as ["return", "measure: Slipping*", "reward: *"]. Empty: return, length and measures.'}, "last": WHOLE | {"description": "How many, 40 if not given."}}),
    "random_starts": _tool("random_starts", "Compares runs that were made together with several random starts: mean, lowest and highest of their tests.", {
        "run": RUN | {"description": "Any one of them."}, "names": {"type": "array", "items": TEXT, "description": "As for tests."}}),
    "log": _tool("log", "What was changed when, by whom and why, and the messages of the run.", {"run": RUN, "last": WHOLE}),
    "check": _tool("check", "What is suspicious about a robot, in plain words with what to do: parts that pass through each other, joints that are too weak, feet without friction and more. For a run also whether parts went into each other in its last recordings. Use it before a new run learns, and if a movement looks impossible.", {
        "run": RUN, "task": TEXT | {"description": "Instead of a run: a built-in task, a task file, or a robot file of YARS (.json)."}, "task_settings": _object("Settings of the task, if they differ from the standard")}),
    "delete": _tool("delete", "Deletes data of a run for good. POLAR never deletes anything by itself. Only use it if the person asked for exactly this.", {
        "what": TEXT | {"enum": ["recordings", "policies", "set aside"], "description": "recordings: recorded episodes. policies: the numbered ones; last and best stay. set aside: what was learned after the last saved state before a crash."},
        "run": RUN, "keep": WHOLE | {"description": "So many recordings or policies stay: the newest and some of the whole time before. 0 if not given."}, "why": WHY}, ("what", "run", "why"), reads=False, destroys=True),
    "run_size": _tool("about_run", "How large a run is and what takes the room, its updates and its best result. Also for a run in the archive.", {"run": EXACT}, ("run",)),
    "mark_run": _tool("mark", "Gives a run a note or a star, also while it works. Starred runs come first in the window.", {"run": EXACT, "note": TEXT | {"description": "Takes the place of the old note. An empty one takes it away."}, "star": SWITCH}, ("run",), reads=False),
    "rename_run": _tool("rename", "Gives a run another name. Not while it works, is tested, filmed or shown live.", {"run": EXACT, "to": TEXT | {"description": "The new name"}}, ("run", "to"), reads=False),
    "archive_run": _tool("archive", "Takes a run out of the list. Everything is kept, and bring_back_run brings it back. Not while it is used.", {"run": EXACT}, ("run",), reads=False),
    "archived_runs": _tool("archived", "The runs in the archive."),
    "bring_back_run": _tool("bring_back", "Brings a run back from the archive.", {"run": EXACT}, ("run",), reads=False),
    "delete_run": _tool("delete_run", "Puts a whole run with everything it has learned and recorded into the Trash, from the list or the archive. Only use it if the person asked to delete exactly this run. If in doubt, tell them its size and best result from run_size and ask, or use archive_run.", {"run": EXACT}, ("run",), reads=False, destroys=True),
    "suggest_parts": _tool("suggest_parts", "Picks policies of a run that tell how the robot learned, for make_video (for runs that go on from each other, such as svenja-final-1 and svenja-final-2, give their common name svenja-final): before learning, the first progress, the first time to the end, a middle stage, the best.", {"run": RUN}),
    "make_video": _tool("make_video", "Begins a video of how a robot learned: it films saved policies in YARS (a task without YARS is drawn, then there is only one view) and draws the network, which feet stand or what the policy does, and the learning curve next to them. Comes back at once; ask video_progress how far it is. The run can also be the common name of runs that go on from each other (svenja-final for svenja-final-1, svenja-final-2 and so on); updates are then counted from the first one. It takes some minutes, borrows a simulator of a working run, and ends if the window, or without a window this connection, is closed. Only one at a time.", {
        "run": RUN,
        "parts": {"type": "array", "items": {"type": "object", "properties": {"policy": TEXT | {"description": 'The number of an update, "best" or "newest"'}, "run": TEXT | {"description": "Another run, if it is not a policy of this one"}, "caption": TEXT | {"description": "Instead of the time of practice"}, "explained": TEXT | {"description": "One short sentence in the picture"}}, "required": ["policy"]}, "description": "In the order of the video. Empty: those of suggest_parts."},
        "seconds": NUMBER | {"description": "For each part, 12 if not given, at least 3."},
        "views": {"type": "array", "items": TEXT | {"enum": ["front", "side", "top", "low"]}, "description": "One view, or three: a large one and two small ones. front, side and top if not given."},
        "slow": NUMBER | {"description": "Slow motion: 4 is four times slower."},
        "turns": NUMBER | {"description": "How often the view low goes round the robot in each part, for example 0.1, 0.25, 1 or 2. 0: it stands still. 0.5 if not given."},
        "fps": WHOLE | {"description": "Pictures per second, 25 if not given."},
        "title": TEXT, "out": TEXT | {"description": "Name of the file in the folder of the videos, or a full path. An old video is never written over."},
        "preview": SWITCH | {"description": "Only one picture of the first part, in about a quarter of a minute."}}, reads=False),
    "video_progress": _tool("video_progress", "How far the video is that is being made, with each of its parts, or how the last one ended and where its file is."),
    "cancel_video": _tool("cancel_video", "Ends the work on a video. Nothing half finished is left.", reads=False),
    "videos": _tool("videos", "The finished videos, with date, length and size."),
    "show": _tool("show", "Shows the person something in the window: a run and one of its tabs. Needs the open window.", {"run": RUN, "tab": TEXT | {"description": "Task, Method, Learn, Episodes, Policy, Live, Compare or Video"}}, reads=False),
    "picture": _tool("picture", "A picture of the window as it is now, or of one tab. Needs the open window.", {"run": RUN, "tab": TEXT | {"description": "Empty: what the person sees now."}}),
}


def call(tool: str, given: dict) -> Any:
    """Does what the tool says, through the window if it is open."""
    if tool not in TOOLS:
        raise Problem(f'There is no tool "{tool}"; there are: {", ".join(TOOLS)}')
    properties = TOOLS[tool]["inputSchema"]["properties"]
    if unknown := set(given) - set(properties):
        raise Problem(f'"{tool}" does not know "{sorted(unknown)[0]}"; it knows: {", ".join(properties) or "nothing"}')
    if missing := [n for n in TOOLS[tool]["inputSchema"].get("required", []) if given.get(n) in (None, "")]:
        raise Problem(f'"{tool}" needs "{missing[0]}"')
    command, given = TOOLS[tool]["command"], {k: v for k, v in given.items() if v is not None}
    if command == "tasks" and given.get("task"):
        command = "task"
    if command == "methods" and given.get("method"):
        if not given.get("task"):
            raise Problem('What a method can do depends on the task. Give "task" too')
        command = "method"
    if command in WITH_NAME:
        given["by"] = "claude"
    if window_is_open():
        return ask(WINDOW, command, given, PATIENCE)
    if command in ONLY_WINDOW:
        raise Problem("The window of POLAR is not open. Ask the person to open it with: polar")
    return Commands().do(command, given)


def window_is_open() -> bool:
    """Whether somebody listens there. A file alone may be left over from a crash."""
    if not WINDOW.exists() or WINDOW.stat().st_uid != os.getuid():
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(2)
        try:
            s.connect(str(WINDOW))
        except OSError:
            return False
    return True


def content(tool: str, result: Any) -> list[dict]:
    if tool == "picture":
        data = result.get("picture", "") if isinstance(result, dict) else result
        if not data:
            raise Problem("The window gave back no picture")
        return [{"type": "image", "data": data.removeprefix("data:image/png;base64,"), "mimeType": "image/png"}]
    return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]


class Server:
    """One line of JSON for each message, as the protocol wants it."""

    def __init__(self, source: TextIO, target: TextIO):
        self.source, self.target, self.lock = source, target, threading.Lock()
        self.cancelled: set = set()

    def serve(self) -> None:
        with ThreadPoolExecutor(8) as workers:  # so that a long test does not block the rest
            for line in self.source:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    self._send(_error(None, -32700, "This is not JSON"))
                    continue
                workers.submit(self._handle, message)

    def _send(self, answer: Any) -> None:
        with self.lock:
            self.target.write(json.dumps(answer, ensure_ascii=False) + "\n")
            self.target.flush()

    def _handle(self, message: Any) -> None:
        try:
            if isinstance(message, list):  # several at once, as in version 2025-03-26
                answers = [a for m in message if (a := self.answer(m)) is not None]
                answer = answers or (None if message else _error(None, -32600, "Empty"))
            else:
                answer = self.answer(message)
            if answer is not None:
                self._send(answer)
        except BrokenPipeError:
            pass  # nobody listens any more

    def answer(self, message: Any) -> dict | None:
        """The answer to one message, or None if none is expected."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method", ""), str):
            return _error(message.get("id") if isinstance(message, dict) else None, -32600, "This is not a JSON-RPC 2.0 request")
        method, given, number = message.get("method"), message.get("params") or {}, message.get("id")
        if "id" not in message or method is None:
            if method == "notifications/cancelled":
                self.cancelled.add(given.get("requestId"))
            return None
        if method == "initialize":
            wanted = given.get("protocolVersion")
            result = {"protocolVersion": wanted if wanted in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}}, "serverInfo": {"name": "polar", "version": __version__}, "instructions": HELP}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": name} | {k: v for k, v in tool.items() if k != "command"} for name, tool in TOOLS.items()]}
        elif method == "tools/call":
            if given.get("name") not in TOOLS:
                return _error(number, -32602, f'There is no tool "{given.get("name")}"')
            result = self._tool(given["name"], given.get("arguments") or {})
        else:
            return _error(number, -32601, f'"{method}" is not known here')
        if number in self.cancelled:
            self.cancelled.discard(number)
            return None
        return {"jsonrpc": "2.0", "id": number, "result": result}

    def _tool(self, name: str, given: dict) -> dict:
        try:
            return {"content": content(name, call(name, given)), "isError": False}
        except Problem as e:
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}
        except Exception as e:
            traceback.print_exc()
            return {"content": [{"type": "text", "text": f"Something went wrong inside POLAR: {type(e).__name__}: {e}"}], "isError": True}


def _error(number: Any, code: int, text: str) -> dict:
    return {"jsonrpc": "2.0", "id": number, "error": {"code": code, "message": text}}


def main() -> int:
    target = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever a task prints must not get between the messages
    Server(open(0, encoding="utf-8", closefd=False), target).serve()
    return 0
