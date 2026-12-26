"""Method: how the agent learns. Settings, terms of the loss, networks, and the log of all changes."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFileDialog, QWidget

from polar.rundata import RunData
from polar.run import changes
from polar.window import theme, words
from polar.window.actions import begun
from polar.window.columns import columns
from polar.window.forms import NumberEdit, SettingsForm, Sketch, arrow
from polar.window.rates_box import RatesBox
from polar.window.widgets import PendingBar, Scroll, Spark, button, clear, column, row, set_state, text
from polar.window.work import background

BY = {"person": "you", "claude": "Claude", "polar": "POLAR"}


class LossRow(QWidget):
    """One term of the loss: on or off, its weight, what it does, how it went."""

    edited, again = Signal(), Signal(str)

    def __init__(self, name: str, says: str, weight: float, on: bool, file: str = "", curve: bool = True):
        super().__init__()
        self.name, self.kept = name, (weight, on)
        self.on = QCheckBox(words.title(name))
        self.on.setChecked(on)
        self.on.clicked.connect(lambda *_: self.edited.emit())
        self.weight = NumberEdit(weight)
        self.weight.setFixedWidth(84)
        self.weight.setAccessibleName(f"Weight of {name}")
        self.weight.edited.connect(self.edited)
        self.value, self.spark = text("", "muted"), Spark(theme.SERIES[0], 74)
        self.value.setFixedWidth(62)
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head = row(self.on, None, *((self.spark, self.value) if curve else ()), self.weight, gap=8)
        parts = [head]
        if file:
            says = f"{says}  Your own, from {Path(file).name}".strip()
        if says:
            under = row(text(says, "small", wrap=True), gap=8)
            under.setContentsMargins(22, 0, 0, 0)
            under.setStretch(0, 1)
            if file and curve:
                under.addWidget(button("Load again", "quiet", lambda: self.again.emit(file), "Reads the file once more after you changed it"))
            parts.append(under)
        self.setLayout(column(*parts, gap=1))

    def wanted(self) -> tuple[float | None, bool]:
        return self.weight.read()[0], self.on.isChecked()

    def show_state(self, weight: float, on: bool) -> None:
        if (weight, on) == self.kept:
            return
        mine, self_kept = self.wanted() != self.kept, self.kept
        self.kept = weight, on
        if not mine or self.wanted() == self_kept:
            self.reset()

    def reset(self) -> None:
        self.weight.set(self.kept[0])
        self.on.setChecked(self.kept[1])

    def show_curve(self, y: np.ndarray) -> None:
        self.spark.set(y)
        self.value.setText(words.number(float(y[-1])) if len(y) else "")


def shapes(folder: Path) -> tuple[list[int], list[int]]:
    """The sizes of the layers of the policy and the critic from the newest file, or nothing."""
    from polar.policy import Policy

    files = [folder / "policies" / "last.npz", *sorted((folder / "policies").glob("*.npz"), reverse=True)]
    policy = Policy.load(next(f for f in files if f.exists()))
    sizes = lambda layers: [layers[0][0].shape[0], *(w.shape[1] for w, _ in layers)] if layers else []
    return sizes(policy.layers()), sizes(policy.critic_layers())


class MethodPanel(QWidget):
    title = "Method"

    def __init__(self, actions=None):
        super().__init__()
        self.actions, self.run, self.shape = actions, None, None
        self.form: SettingsForm | None = None
        self.losses: dict[str, LossRow] = {}
        self.page = Scroll(margins=(24, 16, 24, 24), gap=0)
        self.bar = PendingBar()
        self.bar.applied.connect(self._apply)
        self.bar.discarded.connect(self._discard)
        self.nothing = text("Choose a run on the left, or make a new one.", "muted")
        self.nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setLayout(column(self.nothing, self.page, self.bar, gap=0))
        self.layout().setStretch(1, 1)
        self.page.hide()

    def show_run(self, run: RunData | None) -> None:
        self.run, self.shape = run, None
        self.refresh()

    def refresh(self) -> None:
        there = bool(self.run and self.run.method)
        self.page.setVisible(there)
        self.nothing.setVisible(not there)
        if not there:
            self.bar.hide()
            return
        config, fixed = self.run.config, begun(self.run)
        shape = self.run.folder, self.run.method, fixed, tuple(config.get("losses", {}))
        if shape != self.shape:
            self.shape = shape
            self._build(fixed)
        self.form.show_values(config.get("method", {}).get("settings", {}))
        self.options.show_values(self._options())
        data = columns(self.run)
        for name, one in self.losses.items():
            term = config["losses"][name]
            one.show_state(term["weight"], term.get("on", True))
            one.show_curve(data.curve(f"loss: {name}")[1])
        if (len(self.run.changes), self.run.changes[-1:]) != self.logged:
            self._show_log()
        if self.waiting and (self.run.folder / "policies").exists():
            self._load_shapes()
        self._pending()

    # Building

    def _build(self, fixed: bool) -> None:
        method, config = self.run.method, self.run.config
        page = self.page.inner
        clear(page)
        left, right = QWidget(), QWidget()
        left.setLayout(column(gap=10))
        right.setLayout(column(gap=10))

        self.form = SettingsForm(method["settings"], config.get("method", {}).get("settings", {}), fixed)
        self.form.edited.connect(self._pending)
        for part in (text(method["name"], "heading"), text(method.get("text", ""), "muted", wrap=True)):
            left.layout().addWidget(part)
        left.layout().addSpacing(6)
        left.layout().addWidget(self.form)
        self.rates = RatesBox()
        self.options = SettingsForm(changes.options(self.run.task), self._options(), fixed, below={"solver_iterations": self.rates})
        self.options.edited.connect(self._pending)
        left.layout().addWidget(text("This run", "heading"))
        left.layout().addSpacing(6)
        left.layout().addWidget(self.options)
        left.layout().addStretch(1)

        lane = right.layout()
        lane.addWidget(text("Loss", "heading"))
        lane.addWidget(text("The sum of these terms, each with its weight, is made smaller in every update.", "muted", wrap=True))
        known = {t["name"]: t for t in method.get("losses", [])}
        self.losses = {}
        for name, term in config.get("losses", {}).items():
            one = LossRow(name, known.get(name, {}).get("text", ""), term["weight"], term.get("on", True), term.get("file", ""))
            one.edited.connect(self._pending)
            one.again.connect(self._add_file)
            self.losses[name] = one
            lane.addWidget(one)
        add = button("Add your own term…", "", self._add, "A Python file with one function: def loss(batch)")
        lane.addLayout(row(add, None))
        lane.addSpacing(12)
        self.nets_head = text("Networks", "heading")
        lane.addWidget(self.nets_head)
        self.nets = column(gap=6)
        lane.addLayout(self.nets)
        self.waiting = True
        self._sketch_from_settings()
        lane.addSpacing(12)
        lane.addWidget(text("Changes", "heading"))
        self.log = column(gap=8)
        lane.addLayout(self.log)
        lane.addStretch(1)
        self._show_log()

        both = row(left, right, gap=44)
        both.setStretch(0, 1)
        both.setStretch(1, 1)
        page.addLayout(both)
        page.addStretch(1)

    def _options(self) -> dict:
        return {o["name"]: changes.option(self.run.config, o["name"]) for o in changes.options(self.run.task)}

    def _show_nets(self, policy: list[int], critic: list[int]) -> None:
        clear(self.nets)
        for name, sizes, colour in (("Policy", policy, theme.SERIES[0]), ("Critic", critic, theme.SERIES[6])):
            if len(sizes) > 1:
                weights = sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))
                sketch = Sketch(name, colour)
                sketch.set(sizes)
                self.nets.addLayout(column(row(text(name), text(f"{weights:,} weights", "small"), None), sketch, gap=6))
        there = self.nets.count() > 0
        self.nets_head.setVisible(there)

    def _sketch_from_settings(self) -> None:
        """Before there is a policy: what the settings say."""
        task, values = self.run.task, self.run.config.get("method", {}).get("settings", {})
        found = {"policy": [], "critic": []}
        for s in self.run.method["settings"]:
            who = "critic" if "critic" in s["name"] or "value" in s["name"] else "policy"
            if s["kind"] == "text" and "network" in (s["name"] + s.get("group", "")).lower():
                if sizes := [int(n) for n in re.findall(r"\d+", str(values.get(s["name"], s["standard"])))]:
                    found[who] = sizes
        ins, outs = len(task.get("observations", [])), len(task.get("actions", []))
        self._show_nets([ins, *found["policy"], outs] if found["policy"] else [], [ins, *found["critic"], 1] if found["critic"] else [])

    def _load_shapes(self) -> None:
        folder, self.waiting = self.run.folder, False

        def then(sizes) -> None:
            if self.run and self.run.folder == folder:
                self._show_nets(*sizes)

        background(self, lambda: shapes(folder), then, lambda _: None)

    def _show_log(self) -> None:
        self.logged = len(self.run.changes), self.run.changes[-1:]
        clear(self.log)
        if not self.run.changes:
            self.log.addWidget(text("Nothing was changed since the start.", "muted"))
        for c in reversed(self.run.changes[-60:]):
            when = f"Update {c.get('update', 0):,}, {words.moment(c.get('time', 0))}, by {BY.get(c.get('by'), c.get('by', ''))}"
            lines = [text(words.change_text(c.get("what", {})), wrap=True)]
            if c.get("why"):
                lines.append(text(c["why"], "muted", wrap=True))
            self.log.addLayout(column(*lines, text(when, "small"), gap=1))

    # Changing

    def _loss_changes(self) -> tuple[dict, list[str], str]:
        given, parts, problem = {}, [], ""
        for name, one in self.losses.items():
            (weight, on), (old, was) = one.wanted(), one.kept
            wrong = one.weight.read()[1]
            set_state(one.weight, "wrong" if wrong else "changed" if weight != old else "")
            if wrong:
                problem = problem or f"The weight of {name} {wrong}."
                continue
            if weight != old:
                given.setdefault(name, {})["weight"] = weight
                parts.append(arrow(f"loss {name}", old, weight))
            if on != was:
                given.setdefault(name, {})["on"] = on
                parts.append(f"loss {words.plain(name)} <b>{'on' if on else 'off'}</b>")
        return given, parts, problem

    def _pending(self) -> None:
        _, parts, problem = self._loss_changes()
        parts = [arrow(n, *c) for n, c in (self.form.changes() | self.options.changes()).items()] + parts
        self.rates.follow(self.run.task, self.options, self.form)
        self.bar.show_changes(parts, self.form.problem() or self.options.problem() or problem)

    def _discard(self) -> None:
        self.form.reset()
        self.options.reset()
        for one in self.losses.values():
            one.reset()
        self._pending()

    def _apply(self, why: str) -> None:
        given = {"settings": {n: new for n, (_, new) in self.form.changes().items()}, "losses": self._loss_changes()[0], "options": {n: new for n, (_, new) in self.options.changes().items()}}
        self.actions.change(self, self.run, {k: v for k, v in given.items() if v}, why)

    def _add(self) -> None:
        file, _ = QFileDialog.getOpenFileName(self, "Your own loss term", "", "Python files (*.py)")
        if file:
            self._add_file(file)

    def _add_file(self, file: str) -> None:
        self.actions.add_loss(self, self.run, file)
