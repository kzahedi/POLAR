"""`polar video`: a film of how a robot learned, with what goes on inside next to it.

Each part shows one policy. YARS films the robot, and the same steps are drawn next to it: which feet stand, how active
the network is, and where on the learning curve this policy is. All policies get the same start, so they can be compared.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from polar.commands import Commands
from polar.live import Loan, policy_file
from polar.policy import Policy
from polar.run.folder import Problem, read_json
from polar.rundata import RunData

WIDTH, HEIGHT = 1920, 1080
VIEW = (1200, 750)  # the picture of YARS
LEGS = ("front left", "centre left", "rear left", "front right", "centre right", "rear right")
FIRST = ("front left", "centre right", "rear left")  # these three stand together in a tripod gait
PAST = 8.0  # seconds that the steps go back
VIEWS = {"front": None, "side": ((7.0, 0.4, 1.9), (0.0, 0.0, 0.8)), "top": ((0.5, 0.0, 9.5), (0.0, 0.0, 0.0)), "low": ((4.0, 3.2, 0.7), (0.0, 0.0, 0.8))}  # front: as the robot file has it
STRONGEST = 260  # connections that are drawn for each layer


@dataclass
class Part:
    """One policy at work: a picture for each moment and what belongs to it."""

    run: str
    version: int
    pictures: list[Path]
    layers: list[np.ndarray]  # each (steps, neurons)
    weights: list[np.ndarray]
    outputs: list[str]
    ground: np.ndarray  # (steps, legs)
    step_of: np.ndarray  # for each picture the step it shows
    dt: float
    measures: dict[str, float]
    ended: str
    updates: np.ndarray
    returns: np.ndarray
    practice: float  # hours that the robot has walked up to here
    copied: bool
    caption: str = ""
    slow: float = 1.0  # so many times slower than it was


def film(run: Path, which: str, seconds: float, fps: int, folder: Path, seed: int = 100, view: str = "front", slow: float = 1.0, tell: Callable[[str], None] = print) -> Part:
    """Lets a policy walk, without exploration, and films it. Takes one simulator of a working run for that time."""
    from polar.task import load_task, make_env

    config, about = read_json(run / "config.json"), read_json(run / "task.json")
    if not about.get("uses_yars", True):
        raise Problem("Only robots in YARS can be filmed")
    file = policy_file(run, which)
    if not file.exists():
        raise Problem(f'"{run.name}" has no policy "{which}". The command policies shows all there are')
    policy, loan, env = Policy.load(file), Loan(run), None
    task = load_task(config["task"]["file"])
    rate, physics = round(about["steps_per_second"]), json.loads(Path(task(config["task"].get("settings")).robot_file()).read_text())["yars"]["simulator"]["frequency"]
    every = max(round(physics / fps / slow), 1)  # physics of YARS from one picture to the next
    folder.mkdir(parents=True, exist_ok=True)
    if new := {s.name: s.standard for s in task.settings if s.name not in config["task"].get("settings", {})}:
        tell(f"{run.name} is older than some settings of its task, these have their standard value: {new}")
    loan.take()
    try:
        env = make_env(task, config["task"].get("settings"), window=True, geometry=f"{VIEW[0]}x{VIEW[1]}+60+60", film=folder, film_every=every, camera=VIEWS[view])
        x = np.asarray(env.reset(seed), np.float32)
        names, layers, ground, ended = list(env.signals()), [], [], ""
        feet = [next((i for i, n in enumerate(names) if n.startswith("contact") and leg in n), -1) for leg in LEGS]
        rng = np.random.default_rng(seed)
        for _ in range(round(seconds * rate)):
            layers.append(policy.look(x)["layers"])
            s = env.step(np.clip(policy.act(x, env.state(), rng, False)[0], -1, 1))
            x = np.asarray(s.observation, np.float32)
            values = list(env.signals().values())
            ground.append([values[i] > 0.5 if i >= 0 else False for i in feet])
            if s.ended:
                ended = s.ended
                break
        measures = env.measures()
    finally:
        if env is not None:
            env.close()
        loan.give_back()
    pictures = sorted(folder.glob("frame_*.png"))
    per_step, n = physics // rate, len(ground)
    # The last picture belongs to the last step, and from there they go back evenly. The very last may be half written.
    step_of = n - 1 - (np.arange(len(pictures))[::-1] * every) // per_step
    use = (step_of >= 0) & (np.arange(len(pictures)) < len(pictures) - 1)
    data = RunData(run)
    before = [line for line in data.metrics if line["update"] <= max(policy.version, 0)]
    updates, returns = curve(data)
    steps = before[-1]["steps"] if before else 0
    return Part(run.name, policy.version, [p for p, u in zip(pictures, use) if u], [np.stack([a[k] for a in layers]) for k in range(len(layers[0]))],
                [np.asarray(layer[0]) for layer in policy.layers()], [a["name"] for a in about["actions"]], np.array(ground), step_of[use], 1 / rate, measures, ended,
                updates, returns, steps / rate / 3600, policy.version == 0 and about.get("has_teacher", False), slow=physics / fps / every)


def curve(data: RunData) -> tuple[np.ndarray, np.ndarray]:
    """The return for each update, all with the present weights. Otherwise a changed weight would look like something learned or lost."""
    found: dict[int, list[float]] = {}
    for e in data.episodes:
        if not e.get("teacher"):
            found.setdefault(e["update"], []).append(sum(data.config["rewards"].get(n, 0.0) * v for n, v in e["rewards"].items()))
    return np.array(sorted(found)), np.array([np.mean(found[u]) for u in sorted(found)])


class Drawing:
    """The picture around the robot."""

    def __init__(self, title: str):
        from PySide6.QtGui import QGuiApplication

        self.app = QGuiApplication.instance() or QGuiApplication(["polar"])
        self.title = title

    def begin(self, part: Part) -> None:
        """What stays the same during a part: places, connections and the scale of the activity."""
        from polar.window.view_network import placed

        self.part = part
        x0, y0, w, h = 1292, 176, 560, 440
        sizes = [part.weights[0].shape[0]] + [a.shape[1] for a in part.weights]
        orders = [np.arange(sizes[0]), *placed(part.weights, np.arange(sizes[0], dtype=float)), np.arange(sizes[-1])]
        self.places = []
        for k, (size, order) in enumerate(zip(sizes, orders)):
            y = np.empty(size)
            y[order] = y0 + (np.arange(size) + 0.5) * h / size
            self.places.append((x0 + w * k / (len(sizes) - 1), y))
        self.scale = [np.maximum(np.percentile(np.abs(a), 98), 1e-6) for a in part.layers]
        self.lines = []
        for k, weight in enumerate(part.weights):
            strong = np.argsort(np.abs(weight), axis=None)[::-1][:STRONGEST]
            i, j = np.unravel_index(strong, weight.shape)
            self.lines.append((i, j, np.abs(weight[i, j]) / np.abs(weight).max()))

    def frame(self, number: int, fade: float = 0.0):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor, QImage, QPainter

        from polar.window import theme

        part, step = self.part, int(self.part.step_of[number])
        image = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB32)
        image.fill(QColor(theme.BACKGROUND))
        p = QPainter(image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self._words(p, theme)
        p.drawImage(QRectF(40, 120, *VIEW), QImage(str(part.pictures[number])))
        if part.slow < 0.99 or part.slow > 1.01:
            self._text(p, 1222, 852, f"{part.slow:g} times slower", 24, "#101418", right=True, bold=True)
        self._steps(p, theme, step)
        self._network(p, theme, step)
        self._curve(p, theme)
        if fade > 0:
            p.fillRect(QRectF(0, 0, WIDTH, HEIGHT), theme.tint(theme.BACKGROUND, fade))
        p.end()
        return image

    def _text(self, p, x: float, y: float, text: str, size: int, colour: str, right: bool = False, bold: bool = False, middle: bool = False) -> float:
        """Writes on the line y and gives back the width."""
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QColor, QFont, QFontMetricsF

        font = QFont(self.app.font())
        font.setPixelSize(size)
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        font.setFeature(QFont.Tag("tnum"), 1)
        width = QFontMetricsF(font).horizontalAdvance(text)
        p.setFont(font)
        p.setPen(QColor(colour))
        p.drawText(QPointF(x - width if right else x - width / 2 if middle else x, y), text)
        return width

    def _words(self, p, theme) -> None:
        part = self.part
        self._text(p, 40, 76, self.title, 40, theme.TEXT, bold=True)
        now = "Before learning" if part.version == 0 else f"After {part.version:,} updates"
        if part.caption:
            more = part.caption
        elif part.copied:
            more = "So far it only copies the starting gait"
        elif part.practice < 1:
            more = f"{part.practice * 60:.0f} minutes of practice"
        else:
            more = f"{part.practice:.1f} hours of practice"
        self._text(p, 1240, 58, now, 30, theme.TEXT, right=True, bold=True)
        self._text(p, 1240, 92, more, 22, theme.MUTED, right=True)

    def _steps(self, p, theme, step: int) -> None:
        """Bars while a foot stands. Now is on the right."""
        from PySide6.QtCore import QLineF, QRectF, Qt
        from PySide6.QtGui import QColor, QPen

        part, left, right, top, row = self.part, 190, 1240, 922, 22
        self._text(p, 40, 908, "On the ground", 24, theme.TEXT, bold=True)
        x = 1240 - self._text(p, 1240, 906, "the other three", 18, theme.MUTED, right=True)
        p.fillRect(QRectF(x - 24, 892, 16, 14), QColor(theme.SERIES[1]))
        x -= 48
        x -= self._text(p, x, 906, "three legs that stand together", 18, theme.MUTED, right=True)
        p.fillRect(QRectF(x - 24, 892, 16, 14), QColor(theme.SERIES[0]))
        scale = (right - left) / PAST
        for k, leg in enumerate(LEGS):
            y = top + k * row
            self._text(p, 40, y + 16, leg.replace("centre", "middle").replace("rear", "hind"), 17, theme.MUTED)
            p.fillRect(QRectF(left, y + 2, right - left, row - 4), QColor(theme.SURFACE))
            on = np.concatenate([[0], part.ground[max(0, step + 1 - int(PAST / part.dt)): step + 1, k].astype(int), [0]])
            begin, n = max(0, step + 1 - int(PAST / part.dt)), len(on) - 2
            for a, b in zip(np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)):
                xa, xb = right - (n - a) * part.dt * scale, right - (n - b) * part.dt * scale
                p.fillRect(QRectF(xa, y + 2, xb - xa, row - 4), QColor(theme.SERIES[0 if leg in FIRST else 1]))
        p.setPen(QPen(QColor(theme.TEXT), 2))
        p.drawLine(QLineF(right, top - 4, right, top + 6 * row + 2))

    def _network(self, p, theme, step: int) -> None:
        """Brighter is more active. A connection is as bright as what goes through it."""
        from PySide6.QtCore import QLineF, QPointF, Qt
        from PySide6.QtGui import QColor, QPen

        part = self.part
        self._text(p, 1292, 76, "The neural network", 24, theme.TEXT, bold=True)
        self._text(p, 1292, 104, "brighter means more active", 18, theme.MUTED)
        accent, dark = np.array(QColor(theme.ACCENT).getRgb()[:3]), np.array(QColor(theme.LINE).getRgb()[:3])
        level = [np.clip(np.abs(a[step]) / s, 0, 1) for a, s in zip(part.layers, self.scale)]
        for k, (i, j, strength) in enumerate(self.lines):
            (xa, ya), (xb, yb) = self.places[k], self.places[k + 1]
            for a, b, s in zip(i, j, strength * level[k][i]):
                if s > 0.04:
                    p.setPen(QPen(theme.tint(theme.ACCENT, min(float(s) * 0.75, 0.75)), 0.8 + 1.4 * float(s)))
                    p.drawLine(QLineF(xa, ya[a], xb, yb[b]))
        p.setPen(Qt.PenStyle.NoPen)
        for (x, ys), values in zip(self.places, level):
            size = min(440 / len(ys) * 0.42, 6.5)
            for y, v in zip(ys, values):
                p.setBrush(QColor(*(int(c) for c in dark + (accent - dark) * float(v))))
                p.drawEllipse(QPointF(x, y), size, size)
        inner = " and ".join(str(len(ys)) for _, ys in self.places[1:-1])
        self._text(p, 1280, 648, f"{len(self.places[0][1])} senses", 18, theme.MUTED)
        self._text(p, 1572, 648, f"{inner} neurons", 18, theme.MUTED, middle=True)
        self._text(p, 1864, 648, f"{len(part.outputs)} joints", 18, theme.MUTED, right=True)

    def _curve(self, p, theme) -> None:
        from PySide6.QtCore import QLineF, QPointF, Qt
        from PySide6.QtGui import QColor, QPen, QPolygonF

        part, left, right, top, bottom = self.part, 1292, 1852, 728, 868
        self._text(p, left, 704, "Reward while learning", 24, theme.TEXT, bold=True)
        if len(part.updates) > 1:
            low, high = min(float(part.returns.min()), 0.0), float(part.returns.max())
            at = lambda u, r: QPointF(left + (right - left) * u / part.updates[-1], bottom - (bottom - top) * (r - low) / max(high - low, 1e-9))
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QLineF(left, bottom, right, bottom))
            for shown, colour, wide in ((part.updates >= 0, theme.LINE, 3), (part.updates <= max(part.version, part.updates[0]), theme.ACCENT, 4)):
                line = QPolygonF([at(u, r) for u, r in zip(part.updates[shown], part.returns[shown])])
                p.setPen(QPen(QColor(colour), wide, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.drawPolyline(line)
            k = int(np.argmin(np.abs(part.updates - part.version)))
            p.setPen(QPen(QColor(theme.BACKGROUND), 3))
            p.setBrush(QColor(theme.TEXT))
            p.drawEllipse(at(part.updates[k], part.returns[k]), 9, 9)
            self._text(p, left, 894, "start", 17, theme.MUTED)
            self._text(p, right, 894, f"{int(part.updates[-1]):,} updates", 17, theme.MUTED, right=True)
        for x, name, text in ((1292, "Slipping", "standing feet slide"), (1600, "Step length", "length of a step")):
            if name in part.measures and (len(part.ground) * part.dt >= 10 or name == "Slipping"):  # a short clip has too few whole steps
                v = part.measures[name]
                self._text(p, x, 982, f"{v * 100:.0f} cm per metre" if name == "Slipping" else f"{v:.1f} m", 34, theme.TEXT, bold=True)
                self._text(p, x, 1014, text, 18, theme.MUTED)


def write(parts: list[Part], out: Path, title: str, fps: int, tell: Callable[[str], None] = print) -> Path:
    """Draws every picture and gives them to ffmpeg."""
    if not (program := shutil.which("ffmpeg")):
        raise Problem("ffmpeg is needed to write a video, and it was not found")
    drawing, new = Drawing(title), out.with_name(f".{out.stem}.{os.getpid()}{out.suffix}")
    command = [program, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(new)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for part in parts:
            drawing.begin(part)
            n, soft = len(part.pictures), max(round(fps * 0.4), 1)
            for i in range(n):
                fade = max(1 - i / soft, 1 - (n - 1 - i) / soft, 0.0)
                image = drawing.frame(i, fade)  # needs a name, or its memory is gone before it is written
                process.stdin.write(bytes(image.constBits()))
            tell(f"Drawn: {part.run}, update {part.version}, {n / fps:.1f} s")
        process.stdin.close()
        if process.wait():
            raise Problem("ffmpeg could not write the video")
        os.replace(new, out)
    finally:
        if process.poll() is None:
            process.kill()
        new.unlink(missing_ok=True)
    return out


def make(run: str, policies: list[str], out: str = "", seconds: float = 12.0, fps: int = 25, title: str = "", view: str = "front", slow: float = 1.0, tell: Callable[[str], None] = print) -> Path:
    """The whole video. A policy can also come from another run and have words of its own: "svenja-3:0=Her first steps"."""
    if view not in VIEWS:
        raise Problem(f'There is no view "{view}"; there are: {", ".join(VIEWS)}')
    if not 0.25 <= slow <= 8:
        raise Problem('"slow" must be from 0.25 to 8')
    commands, parts = Commands(), []
    folder = commands.path(run)
    target = Path(out).expanduser().resolve() if out else folder / "videos" / f"{folder.name} {'-'.join(p.partition('=')[0].replace(':', ' ') for p in policies)}.mp4"
    if target.exists():
        raise Problem(f"{target} is already there. Give another name; POLAR does not write over it")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="polar-video-") as space:
        for k, which in enumerate(policies):
            which, _, caption = which.partition("=")
            other, _, number = which.rpartition(":")
            parts.append(film(commands.path(other) if other else folder, number, seconds, fps, Path(space) / str(k), view=view, slow=slow, tell=tell))
            parts[-1].caption = caption
            tell(f"Filmed: {parts[-1].run}, update {parts[-1].version}, {len(parts[-1].pictures)} pictures" + (f", ended: {parts[-1].ended}" if parts[-1].ended else ""))
        return write(parts, target, title or f"{folder.name} learns to walk", fps, tell)
