"""A small stand-in for YARS that knows about the solver, and a robot and a task for it.

It says "solver iterations 250" at its start and understands SET and GET SOLVER ITERATIONS. With FAKE_YARS=old it is
like a YARS before that: it says nothing and ends if it gets such a command. Its robot has one sensor, which reports
how many solver iterations the last physics step had. All that happens to it is written into the file "log" beside it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROGRAM = '''#!{python}
import json, os, socket, struct, sys, time
old = os.environ.get("FAKE_YARS") == "old"
def log(*words):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "log"), "a") as f: print(os.getpid(), *words, file=f)
def die(text):
    print(text, file=sys.stderr, flush=True); os._exit(255)
file = sys.argv[sys.argv.index("--xml") + 1]
def allowed(n, begin="ERROR: " + file + ": solver.iterations is "):
    least = 100 if os.environ.get("FAKE_YARS") == "strict" else 1
    if type(n) is not int or not least <= n <= 10000: die(begin + str(n) + " but must be a whole number from " + str(least) + " to 10000")
    return n
yars = json.load(open(file))["yars"]
simulator, controller = yars["simulator"], yars["robots"][0]["controller"]
if simulator["frequency"] % controller["frequency"]: die("Simulator frequency must be a multiple of the behaviour frequency.")
if "solver_iterations" in simulator and "solver" in simulator: die("ERROR: " + file + ": solver is given more than once in simulator")
number = allowed(simulator.get("solver", {{}}).get("iterations", simulator.get("solver_iterations", 10)))
if os.environ.get("FAKE_YARS") == "misread": number = 10
log("starts with", number)
if not old: print("solver iterations", number, flush=True)
text = lambda s: b"s" + struct.pack("<i", len(s)) + s.encode()
used = number
while True:
    door = socket.create_server(("127.0.0.1", 0))
    print("  --> port", door.getsockname()[1], "opened", flush=True)
    s, _ = door.accept()
    f, again = s.makefile("rb"), False
    while not again:
        while True:
            head = f.read(5)
            if len(head) < 5: time.sleep(0.01); continue
            word = f.read(struct.unpack("<i", head[1:])[0]).decode()
            if word == "RESET": again = True
            elif word == "SENSORS": s.sendall(b"D" + struct.pack("<id", 1, used))
            elif word == "SET SOLVER ITERATIONS" and not old:
                kind, number = struct.unpack("<ci", f.read(5))
                if kind != b"i": time.sleep(60)  # like YARS: it waits for ever
                log("is told", allowed(number, "TCPIP controller::update: solver iterations "))
            elif word == "GET SOLVER ITERATIONS" and not old: s.sendall(b"i" + struct.pack("<i", number))
            elif word == "CONFIGURATION":
                for line in ["BEGIN SENSOR", "NAME solver", "EXTERNAL DOMAIN 0 10000", "END SENSOR", "BEGIN ACTUATOR", "NAME knee", "EXTERNAL DOMAIN -1 1", "END ACTUATOR", "END CONFIGURATION"]:
                    s.sendall(text(line))
            elif word == "ACTUATORS":
                f.read(8 * struct.unpack("<i", f.read(5)[1:])[0])
                used = number
                break
            else: die('TCPIP controller::update: unknown command "' + word + '"')
    s.close(); door.close()
'''

ROBOT = {"yars": {"simulator": {"frequency": 200, "solver": {"iterations": 250}}, "robots": [{
    "name": "toy", "body": {},
    "sensors": [{"#tag": "number", "name": "solver", "domain": {"min": 0, "max": 10000}}],
    "actuators": [{"#tag": "hinge", "name": "knee", "mode": "active", "deflection": {"min": -30, "max": 60}, "mapping": {"min": -1, "max": 1}}],
    "controller": {"frequency": 50, "module": "TCPIP"},
}]}}

TASK = '''
from polar.task import Task, measure, observation, reward

class Toy(Task):
    name, robot, seconds, solver_iterations = "Toy", "toy.json", 0.4, 125

    def begin(self):
        self.seen = []

    def after_step(self):
        self.seen.append(float(self.sensors[0]))

    @observation(-1, 1)
    def one(self):
        return 1.0

    @reward(1.0)
    def alive(self):
        return 1.0

    @measure(0, 10000)
    def fewest(self):
        return min(self.seen)

    @measure(0, 10000)
    def most(self):
        return max(self.seen)
'''


def make(folder: Path, simulator: dict | None = None) -> tuple[Path, Path, Path]:
    """The program, the robot file and the task file."""
    program, robot, task = folder / "bin" / "yars", folder / "toy.json", folder / "toy.py"
    program.parent.mkdir()
    program.write_text(PROGRAM.format(python=sys.executable))
    program.chmod(0o755)
    robot.write_text(json.dumps(ROBOT if simulator is None else {"yars": ROBOT["yars"] | {"simulator": simulator}}))
    task.write_text(TASK)
    return program, robot, task


def log(program: Path) -> list[str]:
    """What happened to all of them, such as "starts with 125", in order."""
    file = program.parent / "log"
    return [line.partition(" ")[2] for line in file.read_text().splitlines()] if file.exists() else []
