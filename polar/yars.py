"""Starts one YARS, the robot simulator, and talks to it.

YARS listens on a port. A text is sent as "s", its length and its letters; a list of numbers as "D", its length and
the numbers. After each new start of the robot YARS closes the connection and opens a new port, whose number it prints.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polar.body import inside, number
from polar.home import home as settings_folder

PORT = re.compile(r"--> port (\d+) opened")
SOLVER = re.compile(r"solver iterations (\d+)")  # an older YARS does not say this
GUIDES = "takes targets and paths"  # an older YARS cannot show where a robot shall go
MOST_SOLVER_ITERATIONS = 10_000
AXES = "xyz"


class YarsError(RuntimeError):
    """YARS cannot be found, does not answer, or has stopped."""


@dataclass(frozen=True)
class Value:
    """One number that the robot reports or takes. YARS sends and expects low..high; that means real_low..real_high, for joints in degrees, for the torque of a motor in percent of its maximum."""

    name: str
    low: float
    high: float
    real_low: float
    real_high: float
    unit: str = "degrees"


@dataclass(frozen=True)
class Rates:
    """How the time of a robot is divided: decisions of the policy per second, physics steps per second, and how often the solver goes over all joints and contacts within one physics step."""

    decisions: float
    physics: int  # 0: the file does not say it
    solver_iterations: int


def find_yars() -> Path:
    """The program: from POLAR_YARS, else "yars" in ~/.polar/settings.json, else yars on the PATH."""
    place = os.environ.get("POLAR_YARS", "")
    if not place:
        try:
            place = json.loads((settings_folder() / "settings.json").read_text()).get("yars", "")
        except (OSError, ValueError, AttributeError):
            place = ""
    place = place or shutil.which("yars") or ""
    if not place:
        raise YarsError('YARS was not found. Put the path of the program into the environment variable POLAR_YARS, or into ~/.polar/settings.json as {"yars": "path"}.')
    path = Path(place).expanduser().absolute()
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise YarsError(f"There is no program at {path}. Check POLAR_YARS or ~/.polar/settings.json.")
    return path


# ---- The robot file, read without YARS -------------------------------------------------------------------------------


def _parts(part: dict, places: dict, angles: str) -> list[tuple[str, float, float, float, float]]:
    """The values of a sensor or a motor with several axes, in the order in which YARS reports them."""
    found = []
    for axis in AXES:
        a = places.get(axis)
        if isinstance(a, dict) and a.get("mode", "active") == "active":
            inside = a.get("deflection", {})
            found.append(_range(inside.get("domain"), inside.get("mapping")) if angles == "sensor" else _motor(a))
    return found


def _motor(a: dict) -> tuple[float, float, float, float]:
    """A motor of the type "force" gets a torque: its largest command always pushes with all its strength in the direction that the command counts as up."""
    low, high, *angles = _range(a.get("deflection"), a.get("mapping"))
    return (low, high, -100, 100) if a.get("type") == "force" else (low, high, *angles)


def _range(real: dict | None, mapped: dict | None) -> tuple[float, float, float, float]:
    """A mapping of "max" to -1 and "min" to 1 turns the sign; it is kept by exchanging the real ends."""
    one = {"min": 0, "max": 1}
    real, mapped = real or mapped or one, mapped or real or one
    low, high, a, b = mapped["min"], mapped["max"], real["min"], real["max"]
    return (low, high, a, b) if low <= high else (high, low, b, a)


def _named(name: str, ranges: list[tuple[float, float, float, float]], unit: str = "degrees") -> list[Value]:
    return [Value(name if len(ranges) == 1 else f"{name} {i}", *map(float, r), unit) for i, r in enumerate(ranges, 1)]


def _nothing(robot: dict) -> None:
    pass


def _open(path: Path, build: Callable[[dict], None]) -> tuple[dict, dict]:
    """The whole file and the robot in it."""
    try:
        whole = json.loads(Path(path).read_text())
        robot = whole["yars"]["robots"][0]
        robot = robot.get("robot", robot)
        build(robot)
        return whole, robot
    except FileNotFoundError:
        raise YarsError(f"The robot file {path} does not exist.") from None
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise YarsError(f"The robot file {path} cannot be read: {type(e).__name__} {e}") from None


def read_rates(path: Path, build: Callable[[dict], None] = _nothing) -> Rates:
    """From the file of a robot, without YARS."""
    return _rates(path, *_open(path, build))


def _rates(path: Path, whole: dict, robot: dict) -> Rates:
    """With the standards of YARS for what is missing. What would end YARS is explained here."""
    simulator = inside(whole["yars"], "simulator")
    decisions = number(inside(robot, "controller").get("frequency")) or 10.0
    physics = number(simulator["frequency"]) or 100.0 if "frequency" in simulator else 0.0
    if physics and (physics % decisions or decisions % 1):
        fits = [n * decisions for n in (physics // decisions, physics // decisions + 1) if n]
        why = "Both must be whole numbers" if physics % 1 or decisions % 1 else f"The physics steps must be a multiple of the decisions, for example {' or '.join(f'{n:g}' for n in fits)}"
        raise YarsError(f'The robot file {path} wants {physics:g} physics steps per second ("frequency" of the simulator) and {decisions:g} decisions per second ("frequency" of the controller). {why}.')
    if "solver" in simulator and "solver_iterations" in simulator:
        raise YarsError(f'The robot file {path} says twice how often the solver goes over all joints and contacts. Keep one: "solver": {{"iterations": 250}} or its short form "solver_iterations": 250.')
    given = inside(simulator, "solver").get("iterations", 10)
    solver = number(given)
    if isinstance(given, bool) or solver is None or solver % 1 or not 1 <= solver <= MOST_SOLVER_ITERATIONS:
        raise YarsError(f'The robot file {path} says that its simulator has {given} solver iterations ("iterations" of "solver"). It must be a whole number from 1 to {MOST_SOLVER_ITERATIONS}.')
    return Rates(decisions, int(physics), int(solver))


def _with(d: dict, element: str, value: dict) -> dict:
    """The same with this element in its explicit form, at its old place. Its shorthands go, so that nothing is said twice."""
    out = {}
    for k, v in d.items():
        if k == element or k.startswith(f"{element}_"):
            out[element] = value
        else:
            out[k] = v
    return out | {element: value}


def _set_solver(whole: dict, iterations: int) -> None:
    simulator = inside(whole["yars"], "simulator")
    whole["yars"] = _with(whole["yars"], "simulator", _with(simulator, "solver", inside(simulator, "solver") | {"iterations": iterations}))


def read_robot(path: Path, build: Callable[[dict], None] = _nothing) -> tuple[list[Value], list[Value], float]:
    """What the robot reports, what it can be told, and how often per second. From its file, without YARS. `build` may change the robot first."""
    whole, robot = _open(path, build)
    rates = _rates(path, whole, robot)
    sensors, motors = [], []
    for s in robot.get("sensors", []):
        if "coordinates" in s:
            n = sum(bool(s["coordinates"].get(a)) for a in AXES)
            limit = float("inf")  # places and speeds have no range
            sensors += _named(s["name"], [(-limit, limit, -limit, limit)] * n)
        elif any(isinstance(s.get(a), dict) for a in AXES):
            sensors += _named(s["name"], _parts(s, s, "sensor"))
        else:
            sensors += _named(s["name"], [_range(s.get("domain"), s.get("mapping"))])
    for m in robot.get("actuators", []):
        if m.get("#tag") == "fixed":
            continue
        axes = [a for a in (m, *m.get("rotational", {}).values(), *m.get("translational", {}).values()) if isinstance(a, dict)]
        ranges = _parts(m, m.get("translational", {}), "motor") + _parts(m, m.get("rotational", {}), "motor")
        if not ranges and m.get("mode", "active") == "active":
            ranges = [_motor(m)]
        motors += _named(m["name"], ranges, "percent" if any(a.get("type") == "force" for a in axes) else "degrees")
    return sensors, motors, rates.decisions


def read_contacts(path: Path, build: Callable[[dict], None] = _nothing) -> list[str]:
    """The names of all sensors that say whether a part touches something."""
    return [s["name"] for s in _open(path, build)[1].get("sensors", []) if s.get("#tag") == "binaryContact"]


def read_camera(path: Path) -> tuple | None:
    """Where the camera of the robot file stands and what it looks at."""
    camera = ((json.loads(Path(path).read_text())["yars"].get("screens") or {}).get("screen") or {}).get("camera") or {}
    if not camera.get("position") or not camera.get("lookAt"):
        return None
    return tuple(tuple(float(camera[k].get(a, 0)) for a in "xyz") for k in ("position", "lookAt"))


def _resolve(value, base: Path):
    """The same file with full paths for all shapes that are named relative to it."""
    if isinstance(value, dict):
        return {k: str((base / v).resolve()) if k == "filename" and isinstance(v, str) else _resolve(v, base) for k, v in value.items()}
    return [_resolve(v, base) for v in value] if isinstance(value, list) else value


# ---- The program -----------------------------------------------------------------------------------------------------


def _text(s: str) -> bytes:
    b = s.encode()
    return b"s" + struct.pack("<i", len(b)) + b


ACTUATORS, SENSORS, RESET, CONFIGURATION = map(_text, ("ACTUATORS", "SENSORS", "RESET", "CONFIGURATION"))
SET_SOLVER, GET_SOLVER = map(_text, ("SET SOLVER ITERATIONS", "GET SOLVER ITERATIONS"))
SET_TARGET, SET_PATH = map(_text, ("SET TARGET", "SET PATH"))
_running: weakref.WeakSet[Yars] = weakref.WeakSet()


@atexit.register
def _close_all() -> None:
    for y in list(_running):
        y.close()


class Yars:
    """One running YARS with one robot. Not for several threads."""

    def __init__(self, robot: str | Path, window: bool = False, geometry: str = "960x600+60+60", timeout: float = 20, program: str | Path | None = None, build: Callable[[dict], None] = _nothing, film: str | Path = "", film_every: int = 1, camera: tuple | None = None, solver_iterations: int = 0, alter: Callable[[dict], None] = _nothing):
        self.window, self.timeout = window, timeout
        self._process: subprocess.Popen | None = None
        self._guard: subprocess.Popen | None = None
        self._socket: socket.socket | None = None
        self._said: deque[str] = deque(maxlen=12)
        self._ports: queue.Queue[int | None] = queue.Queue()
        self._solver_said: list[int] = []
        self._guides: list[str] = []  # what it said about it
        path, robot = Path(program) if program else find_yars(), Path(robot).resolve()
        self.sensors, self.motors, self.steps_per_second = read_robot(robot, build)
        rates = read_rates(robot, build)
        if not rates.physics:  # YARS crashes, or says something else
            raise YarsError(f'The robot file {robot} does not say how many physics steps a second has. "simulator" needs a "frequency", for example 200.')
        self._robot_solver_iterations = rates.solver_iterations
        self.solver_iterations = solver_iterations or self._robot_solver_iterations  # how often the solver goes over all joints and contacts within one physics step; most of the time goes there
        self._folder = Path(tempfile.mkdtemp(prefix="polar-yars-"))
        try:
            file = self._folder / robot.name
            whole = json.loads(robot.read_text())
            first = whole["yars"]["robots"][0]
            build(first.get("robot", first))
            if solver_iterations:
                _set_solver(whole, solver_iterations)
            alter(whole)  # for a test under other conditions; sensors and motors must stay the same
            if camera:  # where it stands and what it looks at, both from the robot, and how many degrees a second it goes round it
                whole["yars"]["screens"]["screen"]["camera"] = {k: dict(zip("xyz", map(float, v))) for k, v in zip(("position", "lookAt"), camera)}
            if camera and len(camera) > 2:  # YARS multiplies its speed by a tenth of pi
                whole["yars"]["screens"].setdefault("cameras", {}).setdefault("orbit", {})["speed"] = camera[2] / (0.1 * math.pi)
            file.write_text(json.dumps(_resolve(whole, robot.parent)))
            home = path.parent.parent if path.parent.name == "bin" else path.parent
            command = [str(path), "--xml", str(file)]
            command += ["--geometry", geometry] if window else ["--nogui"]
            if film:  # YARS saves its pictures in this folder, one for each step of its physics, or for each n-th one
                command += ["--capture", "--framesDirectory", str(film), "--captureDirectory", str(film)]
            self._more = {"YARS_FRAME_STEP": str(film_every)} if film else {}
            self._start(command, self._stage(home, robot) if window else home)
            self._connect()
            self._check(self._configuration())
            if self._solver_said and self._solver_said[-1] != self.solver_iterations:
                raise YarsError(f"The robot file asks for {self.solver_iterations} solver iterations, but YARS says that it uses {self._solver_said[-1]}.")
            self._send = bytearray(ACTUATORS + b"D" + struct.pack("<i", len(self.motors)) + bytes(8 * len(self.motors)) + SENSORS)
            at = len(ACTUATORS) + 5  # the commands are written straight into the message
            self._commands = np.frombuffer(memoryview(self._send)[at : at + 8 * len(self.motors)], "<f8")
            self._answer = bytearray(5 + 8 * len(self.sensors))
        except BaseException:
            self.close()
            raise
        _running.add(self)

    # -- What it can do

    def sense(self) -> np.ndarray:
        """What the robot reports now. Nothing moves."""
        self._write(SENSORS)
        return self._numbers()

    def step(self, commands: np.ndarray) -> np.ndarray:
        """Gives one command to every motor, lets the time go on by one step and returns what the robot reports then."""
        self._commands[:] = commands
        self._write(self._send)
        return self._numbers()

    def reset(self) -> np.ndarray:
        """Puts the robot back to its start, which is exactly the same each time."""
        # YARS carries a little of the last movement over into the first step after a reset. One step at rest and a
        # second reset make all starts the same, to the last digit.
        self._restart()
        self.step(np.zeros(len(self.motors)))
        self._restart()
        return self.sense()

    @property
    def takes_solver_iterations(self) -> bool:
        """Whether the number can change while it works. An older YARS has to be started again for that."""
        return bool(self._solver_said)

    def set_solver_iterations(self, iterations: int) -> None:
        """From the next physics step on, also after a reset. 0: as the robot file says."""
        iterations = iterations or self._robot_solver_iterations
        if not self.takes_solver_iterations:
            raise YarsError("This is an older YARS. It cannot change its solver iterations while it works.")
        self._write(SET_SOLVER + b"i" + struct.pack("<i", iterations) + GET_SOLVER)  # the answer shows that it has taken the number
        answer = bytearray(5)
        self._read(memoryview(answer))
        if answer != b"i" + struct.pack("<i", iterations):
            raise self._problem("YARS did not take the solver iterations")
        self.solver_iterations = iterations

    def show_target(self, vx: float, vy: float, direction: float) -> None:
        """An arrow on the ground for the wanted velocity in m/s and a ring with a tip for the wanted direction of the front in degrees. Only in a window; the robot does not notice it."""
        self._show(SET_TARGET, (vx, vy, direction))

    def show_path(self, points: np.ndarray) -> None:
        """A line on the ground through these points, (n, 2) in m. Until the next reset."""
        self._show(SET_PATH, np.asarray(points, float).ravel())

    def _show(self, command: bytes, values) -> None:
        if self.window and self._guides:
            self._write(command + b"D" + struct.pack(f"<i{len(values)}d", len(values), *values))

    def _restart(self) -> None:
        self._write(RESET + ACTUATORS + b"D" + struct.pack("<i", len(self.motors)) + bytes(8 * len(self.motors)))
        self._socket.close()
        self._connect()

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def close(self) -> None:
        """Ends YARS. May be called several times."""
        if self._socket:
            self._socket.close()
            self._socket = None
        if self._process:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(1)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            self._process.stdout.close() if not self._reader.is_alive() else None
            self._process = None
        if self._guard:
            self._guard.kill()
            self._guard.wait()
            self._guard.stdin.close()
            self._guard = None
        shutil.rmtree(self._folder, ignore_errors=True)

    def __enter__(self) -> Yars:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_process", None):
            self.close()

    # -- Inside

    def _stage(self, home: Path, robot: Path) -> Path:
        """A folder like that of YARS, in which the window also finds the shapes and pictures of the robot."""
        stage = self._folder / "stage"
        (stage / "meshes").mkdir(parents=True)
        for f in home.iterdir():
            if f.name not in ("meshes", "ogre.log"):
                (stage / f.name).symlink_to(f)
        beside = {(robot.parent / p["filename"]).parent for p in _shapes(json.loads(robot.read_text()))}
        for folder in (*sorted(beside), home / "meshes"):  # those of the robot come first
            for f in folder.iterdir() if folder.is_dir() else ():
                if not (stage / "meshes" / f.name).is_symlink():
                    (stage / "meshes" / f.name).symlink_to(f.resolve())
        return stage

    def _start(self, command: list[str], folder: Path) -> None:
        self._process = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ | self._more)
        # Without Python, YARS would wait for commands for ever and keep a processor busy. This small helper ends it as
        # soon as Python is gone, for whatever reason, because then its input ends.
        self._guard = subprocess.Popen(["/bin/sh", "-c", f"read x; kill -9 {self._process.pid} 2>/dev/null"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self._reader = threading.Thread(target=_listen, args=(self._process.stdout, self._said, self._ports, self._solver_said, self._guides), daemon=True)
        self._reader.start()

    def _connect(self) -> None:
        try:
            port = self._ports.get(timeout=self.timeout if not self.window else 60)
        except queue.Empty:
            raise self._problem("YARS did not get ready in time") from None
        if port is None:
            raise self._problem("YARS stopped while it was starting")
        end = time.monotonic() + self.timeout
        while True:  # it says the number a moment before it listens
            try:
                self._socket = socket.create_connection(("127.0.0.1", port), timeout=self.timeout)
                break
            except OSError as e:
                if time.monotonic() > end or not self.alive:
                    raise self._problem(f"The connection to YARS failed ({e})") from None
                time.sleep(0.002)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _configuration(self) -> list[list[tuple[str, float, float]]]:
        """Names and ranges of all sensors, then of all motors, as YARS describes them."""
        self._write(CONFIGURATION)
        found: list[list[tuple[str, float, float]]] = [[], []]
        name, ranges = "", []
        while (line := self._line()) != "END CONFIGURATION":
            line = line[max(0, line.rfind("INTERNAL")) :]  # YARS repeats the line before in front of this one
            word, _, rest = line.partition(" ")
            if word == "BEGIN":
                name, ranges = "", []
            elif word == "NAME":
                name = name or rest  # later ones name single values
            elif word == "EXTERNAL":
                ranges.append(tuple(sorted(map(float, rest.split()[1:3]))))
            elif line in ("END SENSOR", "END ACTUATOR"):
                found[line == "END ACTUATOR"] += [(name if len(ranges) == 1 else f"{name} {i}", *r) for i, r in enumerate(ranges, 1)]
        return found

    def _check(self, reported: list[list[tuple[str, float, float]]]) -> None:
        """What was read from the file must be what YARS says; otherwise numbers would get wrong names."""
        for kind, mine, theirs in (("sensors", self.sensors, reported[0]), ("motors", self.motors, reported[1])):
            names = [v.name for v in mine]
            if names != [t[0] for t in theirs]:
                raise YarsError(f"POLAR reads other {kind} from the robot file than YARS. POLAR: {', '.join(names)}. YARS: {', '.join(t[0] for t in theirs)}.")
            for v, (name, low, high) in zip(mine, theirs):
                if np.isfinite(v.low) and max(abs(v.low - low), abs(v.high - high)) > 1e-3:
                    raise YarsError(f'POLAR reads the range {v.low:g} to {v.high:g} for "{name}" from the robot file, but YARS says {low:g} to {high:g}.')

    def _write(self, data: bytes) -> None:
        if self._socket is None:
            raise YarsError("This YARS is closed.")
        try:
            self._socket.sendall(data)
        except OSError:
            raise self._problem("YARS stopped") from None

    def _read(self, into: memoryview) -> None:
        got = 0
        while got < len(into):
            try:
                n = self._socket.recv_into(into[got:])
            except TimeoutError:
                if self.window and self.alive:
                    continue  # a person may have paused it in its window
                raise self._problem(f"YARS has not answered for {self.timeout:g} s") from None
            except OSError:
                n = 0
            if n == 0:
                raise self._problem("YARS stopped")
            got += n

    def _numbers(self) -> np.ndarray:
        self._read(memoryview(self._answer))
        if self._answer[0] != ord("D") or struct.unpack_from("<i", self._answer, 1)[0] != len(self.sensors):
            raise self._problem("YARS sent something unexpected")
        return np.frombuffer(self._answer, "<f8", offset=5).copy()

    def _line(self) -> str:
        head = bytearray(5)
        self._read(memoryview(head))
        size = struct.unpack_from("<i", head, 1)[0]
        if head[0] != ord("s") or not 0 <= size < 100_000:
            raise self._problem("YARS sent something unexpected")
        body = bytearray(size)
        self._read(memoryview(body))
        return body.decode(errors="replace")

    def _problem(self, what: str) -> YarsError:
        """The message, with the last lines YARS printed, if it has stopped."""
        if self._process:
            try:
                self._process.wait(0.5)
                self._reader.join(0.5)
            except subprocess.TimeoutExpired:
                pass
        code = self._process.poll() if self._process else None
        said = "\n".join(self._said).strip()
        end = f" (it ended with {code})" if code is not None else ""
        self.close()
        return YarsError(f"{what}{end}." + (f" It said last:\n{said}" if said else ""))


def _shapes(value) -> list[dict]:
    """All parts of a robot file that name a file."""
    if isinstance(value, dict):
        return ([value] if isinstance(value.get("filename"), str) else []) + [s for v in value.values() for s in _shapes(v)]
    return [s for v in value for s in _shapes(v)] if isinstance(value, list) else []


def _listen(output, said: deque, ports: queue.Queue, solver: list, guides: list) -> None:
    """Reads all that YARS prints, so that it never has to wait, and finds the numbers of the ports and of the solver iterations."""
    try:
        for line in output:
            line = line.decode(errors="replace").rstrip()
            if m := PORT.search(line):
                ports.put(int(m[1]))
            elif m := SOLVER.fullmatch(line.strip()):
                solver.append(int(m[1]))
            elif line == GUIDES:
                guides.append(line)
            elif line:
                said.append(line)
    except ValueError:
        pass  # closed meanwhile
    ports.put(None)
