"""The robot at work: what the policy does now, what it reacts to, and what happens if something is changed."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QScrollArea, QSlider, QWidget

import polar
from polar.policy import Policy
from polar.rundata import RunData

from . import theme
from .policy_panel import chooser, fill
from .view_live import Memory, PoleView
from .view_model import contacts, saved
from .view_network import NetworkView
from .view_parts import Ranked, brief, leg_of
from .view_table import TableView
from .view_timeline import Timeline
from .view_tracks import tracks_of
from .widgets import Segments, button, clear, column, row, rule, text

SHOWN = 500  # steps in the timelines
WIDE = 1040  # pixels from which network and timelines fit side by side


def labelled(word: str, box: QWidget):
    label = text(word, "small")
    label.setFixedWidth(56)
    both = QWidget()
    both.setLayout(row(label, box, stretch_last=True))
    return both


class LivePanel(QWidget):
    title = "Live"

    def __init__(self):
        super().__init__()
        self.run: RunData | None = None
        self.process: QProcess | None = None
        self.memory: Memory | None = None
        self.policy: Policy | None = None
        self.now: dict = {}
        self.going = self.new = False
        self.off_observations: set[int] = set()
        self.off_neurons: set[tuple[int, int]] = set()
        self.off_legs: set[str] = set()
        self.hold: dict[int, float] = {}
        self._rest = b""

        self.which = chooser("Newest follows the learning: a new policy takes over with the next episode", 128)
        self.which.currentTextChanged.connect(self._choose_policy)
        self.start = button("Show the robot", "main", self._start_or_stop)
        self.pause = button("Pause", clicked=self._pause)
        self.step = button("Step", clicked=lambda: self._single(), tip="One step of the robot")
        self.again = button("New start", clicked=lambda: self.send("again"), tip="Puts the robot back to a start")
        self.speed = Segments([("1", "Real time"), ("0.5", "Half")], "1")
        self.speed.changed.connect(lambda s: self.send("speed", factor=float(s)))
        self.save = button("Save as CSV", "quiet", self._save, tip="All steps since the start, with the marks")
        self.shown = Segments([("both", "Both"), ("network", "Policy"), ("time", "Timelines")], "both")
        self.shown.changed.connect(self._want)
        self.wanted = "both"
        self.about = text("", "small", wrap=True)

        self.network, self.table, self.pole, self.time = NetworkView(), TableView(), PoleView(), Timeline()
        self.time.for_events = True
        self.time.hint = "Show the robot to see what it does and why"
        self.time.setMinimumHeight(200)
        self.network.set_share(0.03)
        self.network.selected.connect(self._chosen_in_network)
        self.inside = QWidget()
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.network)
        self.network_scroll = scroll
        self.inside.setLayout(column(scroll, self.table, gap=0))
        self.time_scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        self.time_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.time_scroll.setWidget(self.time)
        self.right = QWidget()
        self.right.setLayout(column(self.pole, self.time_scroll, gap=8))
        self.right.layout().setStretch(1, 1)
        self.time.row_clicked.connect(lambda track, k: track == "Commands" and self.joint.setCurrentIndex(k))

        self.empty = text("", "muted", wrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.body = QWidget()
        self.body.setLayout(row(self._side(), self.inside, self.right, gap=theme.GAP + 4))
        self.body.layout().setStretch(1, 1)
        self.body.layout().setStretch(2, 1)
        first = row(self.start, self.which, self.speed, self.pause, self.step, self.again, None, gap=8)
        second = row(self.about, self.shown, self.save, gap=8)
        second.setStretch(0, 1)
        self.setLayout(column(first, second, self.body, self.empty, gap=8, margins=(0, theme.GAP, 0, 0)))
        self.layout().setStretch(2, 1)
        self.layout().setStretch(3, 1)

        self.clock = QTimer(self, interval=40)
        self.clock.timeout.connect(self._draw)
        self._late = QTimer(self, singleShot=True, interval=6000)
        self._late.timeout.connect(self._end_it)
        QCoreApplication.instance().aboutToQuit.connect(self.close_player)
        self._buttons()
        self._arrange()

    def _side(self) -> QWidget:
        self.explore = Segments([("0", "Off"), ("1", "On"), ("2", "Stronger")], "0")
        self.explore.changed.connect(lambda s: self._experiment({"0": "exploration off", "1": "exploration on", "2": "exploration stronger"}[s]))
        self.push = button("Disturb", clicked=lambda: self.send("push"))
        self.push_text = text("", "small", wrap=True)
        self.what = chooser("A leg, an observation or a neuron. A click in the network chooses it too", 100)
        self.what.currentTextChanged.connect(lambda _: self._hold_range())
        self.turn_off = button("Switch off", clicked=self._switch_off)
        self.keep = button("Hold", clicked=self._hold, tip="The policy sees this value, whatever the robot reports")
        self.value = QSlider(Qt.Orientation.Horizontal, minimum=-100, maximum=100, value=0)
        self.value_text = text("", "small")
        self.value.valueChanged.connect(lambda _: self._hold_range())
        self.normal = button("Back to normal", "quiet", self._back_to_normal)
        self.list = column(gap=2)
        self.joint = chooser("The command that is drawn with its spread and explained here", 100)
        self.joint.currentIndexChanged.connect(lambda _: self._mark_new())
        self.signal = chooser("A signal of the robot for the timelines", 100)
        self.signal.currentIndexChanged.connect(lambda _: self._mark_new())
        self.joint_row, self.signal_row = labelled("Command", self.joint), labelled("Signal", self.signal)
        self.influence = Ranked()
        side = QWidget()
        side.setFixedWidth(236)
        self.tries = QWidget()
        self.change_box = QWidget()
        self.change_box.setLayout(column(self.what, row(self.value, self.value_text), row(self.turn_off, self.keep, None), gap=6))
        self.tries.setLayout(column(row(text("Exploration", "muted"), None, self.explore), row(self.push, None, self.normal), self.push_text, self.change_box, self.list, gap=8))
        self.now_text = text("", "small", wrap=True)
        side.setLayout(column(self.tries, rule(), self.joint_row, self.signal_row, self.now_text, self.influence, gap=8))
        side.layout().setStretch(5, 1)
        return side

    # The run

    def show_run(self, run: RunData | None) -> None:
        if run is not self.run:
            self.close_player(wait=False)
            self.run, self.policy, self.memory, self.now, self._policy_time = run, None, None, {}, 0
            self.time.show_tracks([], 0.02)
            self._forget()
        self.refresh()

    def refresh(self) -> None:
        fill(self.which, [c.name for c in saved(self.run)])
        if self.run is not None and self.policy is None and self.which.count():
            self._read_policy(self._file())
            self.push_text.setText(("The robot cannot be pushed here. " if self.run.task.get("uses_yars") else "This task has no push. ") + ("Instead the actions are left to chance for 0.3 s." if self.run.task.get("discrete") else "Instead all commands are off by a random amount for 0.3 s."))
        self._buttons()

    def _file(self) -> Path | None:
        return next((c.path for c in saved(self.run) if c.name == self.which.currentText()), None)

    def _read_policy(self, file: Path | None) -> None:
        """For the picture; the process reads its own."""
        try:
            self.policy = Policy.load(file) if file else None
        except (OSError, ValueError, KeyError):
            return
        p = self.policy
        if p is None:
            return
        table = p.kind == "table"
        self.table.setVisible(table)
        self.network_scroll.setVisible(not table)
        self.change_box.setVisible(not table)
        fill(self.joint, [brief(n) for n in p.action_names])
        self.joint_row.setVisible(not table)
        if table:
            self.table.show_table(p.table(), p.state_names, p.action_names, p.visits().sum(1), False)
        else:
            self.network.show_network([w for w, _ in p.layers()], p.observation_names, p.action_names, "actions" if p.kind == "categorical" else "commands")
            self.legs = list(dict.fromkeys(leg_of(n) for n in p.action_names if leg_of(n)))
            self.neurons = [(k + 1, i) for k, (w, _) in enumerate(p.layers()[:-1]) for i in range(w.shape[1])]
            fill(self.what, [f"leg {n}" for n in self.legs] + [brief(n) for n in p.observation_names] + [f"neuron {k}.{i + 1}" for k, i in self.neurons])
        self._hold_range()

    # The process

    @property
    def playing(self) -> bool:
        return self.process is not None

    def _start_or_stop(self) -> None:
        if self.playing:
            self.close_player(wait=False)
        elif self.run is not None:
            self._start_player()

    def _start_player(self, *more: str) -> None:
        self.memory, self.now, self._rest = Memory(self.run), {}, b""
        self._ending, self._problem, self.going = False, "", True
        self.process = process = QProcess(self)
        around = QProcessEnvironment.systemEnvironment()
        around.insert("PYTHONPATH", os.pathsep.join(filter(None, [str(Path(polar.__file__).parent.parent), around.value("PYTHONPATH")])))
        process.setProcessEnvironment(around)
        process.setStandardErrorFile(str(self.run.folder / "live.log"))
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._ended)
        process.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and self._ended())
        process.start(sys.executable, ["-m", "polar.live", str(self.run.folder), "--policy", self._which(), *more])
        self.send("speed", factor=float(self.speed.value))
        self._experiment()
        self.about.setText("Starting")
        self.clock.start()
        self._buttons()

    def _which(self) -> str:
        name = self.which.currentText()
        return name.lower() if name in ("Newest", "Best") else str(self._file() or "newest")

    def send(self, do: str, **given) -> None:
        if self.process is not None:
            self.process.write(json.dumps({"do": do, "with": given}).encode() + b"\n")

    def close_player(self, wait: bool = True) -> None:
        """Ends the player in good order, so that YARS closes and the run gets its simulator back."""
        if self.process is None:
            return
        self._ending = True
        self.send("end")
        self.process.closeWriteChannel()
        if wait:
            process = self.process
            if not process.waitForFinished(4000):
                process.terminate()
                process.waitForFinished(2000)
        else:
            self.about.setText("Closing")
            self._late.start()
            self._buttons()

    def _end_it(self) -> None:
        if self.process is not None:
            self.process.terminate()
            QTimer.singleShot(4000, self.process, self.process.kill)

    def _ended(self, *_) -> None:
        """Whatever happened. If the player crashed, the run notices it and takes the simulator back by itself."""
        if self.process is None:
            return
        self._read()
        self._late.stop()
        self.process.deleteLater()
        self.process, self.going = None, False
        self.clock.stop()
        self._draw()
        self.about.setText(self._problem or ("The robot is gone. The timelines stay until the next start." if self._ending else "The player ended unexpectedly. The reason is in live.log in the folder of the run."))
        self._buttons()

    def _read(self) -> None:
        lines = (self._rest + bytes(self.process.readAllStandardOutput())).split(b"\n")
        self._rest = lines.pop()
        for line in lines:
            try:
                self._take(json.loads(line))
            except ValueError:
                continue

    def _take(self, m: dict) -> None:
        kind = m["kind"]
        if kind == "steps":
            for s in m["steps"]:
                self.memory.add(s)
            self.now = m["now"] or self.now
            self.new = True
        elif kind == "signals":
            self.memory.signal_names = m["names"]
            self.feet_names = None
            fill(self.signal, [brief(n) for n in m["names"]])
        elif kind == "mark":
            self.memory.marks.append((m["step"], m["text"], m.get("quiet", False)))
        elif kind == "policy":
            self._read_policy(self.run.folder / "policies" / m["file"])
            self.playing_policy = f"Update {m['version']:,}"
        elif kind == "ready":
            self.push.setText("Push" if m["push"] else "Disturb")
            self.push_text.setVisible(not m["push"])
            self.about.setText("Uses one of the simulators of the run until you stop it" if m["borrowed"] else "")
        elif kind == "note":
            self.about.setText(m["text"])
        elif kind == "problem":
            self._problem = "It did not work: " + m["text"]

    # What a person does

    def _buttons(self) -> None:
        there = self.run is not None and self.which.count() > 0
        something = self.memory is not None and self.memory.n > 0
        self.start.setEnabled(there and not (self.playing and self._ending))
        self.start.setText("Stop" if self.playing else "Show the robot")
        look = "" if self.playing else "main"
        if self.start.property("look") != look:
            self.start.setProperty("look", look)
            self.start.style().unpolish(self.start)
            self.start.style().polish(self.start)
        for b in (self.pause, self.step, self.again, self.push):
            b.setEnabled(self.playing)
        self.pause.setText("Pause" if self.going or not self.playing else "Go on")
        self.save.setEnabled(something)
        self.body.setVisible(there)
        self.empty.setVisible(not there)
        self.empty.setText("Choose a run to see its robot" if self.run is None else "No policy is saved yet, so there is nothing to show.")
        self.pole.setVisible(self.run is not None and PoleView.fits(self.run))
        self.signal_row.setVisible(self.signal.count() > 0)
        self.normal.setEnabled(bool(self.off_observations or self.off_neurons or self.off_legs or self.hold or self.explore.value != "0"))

    def _choose_policy(self, name: str) -> None:
        if not name:
            return
        if self.playing:
            self.send("policy", which=self._which())
        else:
            self._read_policy(self._file())

    def _pause(self) -> None:
        self.going = not self.going
        self.send("go" if self.going else "pause")
        self._mark_new()
        self._buttons()

    def _single(self) -> None:
        self.going = False
        self.send("step", steps=1)
        self._buttons()

    def _choice(self) -> tuple[str, object]:
        """What is chosen in the list: ("leg", name), ("observation", number) or ("neuron", (layer, number))."""
        k = self.what.currentIndex()
        if self.policy is None or self.policy.kind == "table" or k < 0:
            return "", None
        if k < len(self.legs):
            return "leg", self.legs[k]
        k -= len(self.legs)
        o = len(self.policy.observation_names)
        return ("observation", k) if k < o else ("neuron", self.neurons[k - o])

    def _chosen_in_network(self, layer: int, i: int) -> None:
        if layer < 0 or self.policy is None:
            return
        if layer == len(self.policy.layers()):
            return self.joint.setCurrentIndex(i)
        before = sum(w.shape[1] for w, _ in self.policy.layers()[: layer - 1]) if layer else 0
        self.what.setCurrentIndex(len(self.legs) + (i if layer == 0 else len(self.policy.observation_names) + before + i))

    def _real(self, i: int, v: float) -> str:
        c = self.run.task["observations"][i]
        return f"{c['low'] + (v + 1) / 2 * (c['high'] - c['low']):.2f} {c.get('unit', '')}".strip().replace("-", "−")

    def _hold_range(self) -> None:
        kind, i = self._choice()
        for w in (self.keep, self.value, self.value_text):
            w.setVisible(kind == "observation")
        if kind == "observation":
            self.value_text.setText(self._real(i, self.value.value() / 100))
        self.turn_off.setToolTip({"leg": "Its commands stay as they are at this moment", "observation": "The policy gets the usual value instead", "neuron": "It stays silent"}.get(kind, ""))

    def _switch_off(self) -> None:
        kind, i = self._choice()
        if kind:
            {"leg": self.off_legs, "observation": self.off_observations, "neuron": self.off_neurons}[kind].add(i)
            self.hold.pop(i, None) if kind == "observation" else None
            self._experiment(f"{self.what.currentText()} off")

    def _hold(self) -> None:
        kind, i = self._choice()
        if kind == "observation":
            self.off_observations.discard(i)
            self.hold[i] = self.value.value() / 100
            self._experiment(f"{self.what.currentText()} held")

    def _forget(self) -> None:
        for s in (self.off_observations, self.off_neurons, self.off_legs, self.hold):
            s.clear()
        self.explore.blockSignals(True)
        self.explore.group.buttons()[0].setChecked(True)
        self.explore.blockSignals(False)
        self._experiment()

    def _back_to_normal(self) -> None:
        self._forget()
        self._experiment("back to normal")

    def _again_on(self, kind: str, i, name: str) -> None:
        if kind == "hold":
            self.hold.pop(i, None)
        else:
            {"leg": self.off_legs, "observation": self.off_observations, "neuron": self.off_neurons}[kind].discard(i)
        self._experiment(f"{name} on")

    def _experiment(self, words: str = "") -> None:
        """Tells the player everything that is changed, and lists it."""
        names = self.policy.observation_names if self.policy else []
        still = [i for i, n in enumerate(self.policy.action_names) if leg_of(n) in self.off_legs] if self.policy else []
        self.send("experiment", text=words, explore=int(self.explore.value), still=still, observations=sorted(self.off_observations), neurons=sorted(self.off_neurons), hold=self.hold)
        self.network.set_off({(0, i) for i in self.off_observations | set(self.hold)} | self.off_neurons | {(len(self.network.weights), i) for i in still})
        clear(self.list)
        items = [("leg", n, f"leg {n}", "stands still") for n in sorted(self.off_legs)] + [("observation", i, brief(names[i]), "off") for i in sorted(self.off_observations)]
        items += [("hold", i, brief(names[i]), f"at {self._real(i, v)}") for i, v in self.hold.items()] + [("neuron", n, f"neuron {n[0]}.{n[1] + 1}", "off") for n in sorted(self.off_neurons)]
        for kind, i, name, state in items[:6]:
            b = button("×", "quiet", lambda k=kind, i=i, n=name: self._again_on(k, i, n), tip="Back to normal")
            b.setFixedSize(24, 22)
            b.setStyleSheet("padding: 0; min-height: 20px;")
            self.list.addLayout(row(text(f"{name}  <span style='color:{theme.WARN}'>{state}</span>", "small"), None, b))
        if len(items) > 6:
            self.list.addWidget(text(f"and {len(items) - 6} more", "small"))
        self._buttons()

    def _save(self) -> None:
        name, _ = QFileDialog.getSaveFileName(self, "Save the steps", f"{self.run.name} live.csv", "CSV (*.csv)")
        if name:
            try:
                self.memory.save(name)
                self.about.setText(f"{self.memory.n:,} steps saved in {Path(name).name}")
            except OSError as e:
                self.about.setText(f"It could not be saved: {e.strerror or e}")

    # Drawing

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _want(self, what: str) -> None:
        self.wanted = what
        self._arrange()

    def _arrange(self) -> None:
        """Side by side if there is room, else one of the two."""
        wide = self.width() >= WIDE
        value = self.wanted if wide or self.wanted != "both" else "time"
        self.shown.blockSignals(True)
        for b, key in zip(self.shown.group.buttons(), ("both", "network", "time")):
            b.setVisible(wide or key != "both")
            if key == value:
                b.setChecked(True)
        self.shown.blockSignals(False)
        self.inside.setVisible(value != "time")
        self.right.setVisible(value != "network")
        self._mark_new()

    def _mark_new(self) -> None:
        self.new = True
        if not self.clock.isActive() and self.memory is not None:
            self._draw()

    def _draw(self) -> None:
        if not self.new or not self.isVisible() or self.memory is None:
            return
        self.new = False
        m = self.memory
        if m.n and self.right.isVisible():
            steps = m.last(SHOWN)
            feet = contacts(m.signal_names, steps.signals, steps.observation_names, steps.observations)
            tracks = tracks_of(steps, feet, max(self.joint.currentIndex(), 0), max(self.signal.currentIndex(), 0), observations=len(steps.observation_names) <= 8)
            start = (m.arrays["step"][max(m.n - SHOWN, 0)] - 1) * steps.dt
            self.time.live = self.going
            self.time.chosen_rows["Commands"] = max(self.joint.currentIndex(), 0)
            self.time.show_tracks(tracks, steps.dt, len(steps) - 1, m.events(SHOWN), start, room=SHOWN)
            if self.pole.isVisible():
                self.pole.show_step(self.run, steps.observations[-1], steps.actions[-1])
        now = self.now
        if not now:
            return
        if "layers" in now and self.policy is not None and self.policy.kind != "table":
            if self.inside.isVisible():
                last = np.array(now["layers"][-1])
                self.network.set_activity([np.tanh(np.array(now["layers"][0]) / 2), *map(np.array, now["layers"][1:-1]), np.array(now.get("probabilities", np.clip(last, -1, 1)))])
            k = min(max(self.joint.currentIndex(), 0), len(now["influence"]) - 1)
            names = [brief(n) for n in self.policy.observation_names]
            self.influence.show_values((f"Moves {brief(self.policy.action_names[k])} now", names, now["influence"][k]), ("Moves the expected return now", names, now["attention"]), own_scale=True)
            self.now_text.setText("")
        elif "probabilities" in now:
            chosen = int(np.argmax(now["probabilities"]))
            if m.n:
                chosen = int(np.ravel(m.arrays["action"][m.n - 1])[0])
            self.table.light(now["state"], chosen)
            self.influence.show_values((f"p(a|s) now", self.policy.action_names, now["probabilities"])) if self.policy else None
            labels = self.run.task.get("states", [])
            self.now_text.setText(f"State: {labels[now['state']]}" if 0 <= now["state"] < len(labels) else "")
        self.now_text.setVisible(bool(self.now_text.text()))
