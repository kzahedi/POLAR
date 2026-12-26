"""Task: what the agent sees, does and gets, and how each part of the reward counts at this moment."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QHeaderView, QLineEdit, QTreeWidget, QTreeWidgetItem, QWidget

from polar.rundata import RunData
from polar.window import theme, words
from polar.window.actions import begun
from polar.window.columns import columns
from polar.window.forms import NumberEdit, SettingsForm, arrow
from polar.window.plots import range_text
from polar.window.robot_check import RobotCheck
from polar.window.widgets import PendingBar, Scroll, Segments, clear, column, row, set_state, text

LATELY = 50  # episodes


class ShareBar(QWidget):
    """What a term adds to or takes from the return, from a common zero line."""

    def __init__(self) -> None:
        super().__init__()
        self.value, self.low, self.high = float("nan"), 0.0, 1.0
        self.setMinimumWidth(120)
        self.setFixedHeight(22)

    def set(self, value: float, low: float, high: float) -> None:
        if (value, low, high) != (self.value, self.low, self.high):
            self.value, self.low, self.high = value, low, high
            self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        wide = (self.high - self.low) or 1.0
        place = lambda v: (v - self.low) / wide * (self.width() - 2) + 1
        zero = place(0.0)
        if math.isfinite(self.value):
            end = place(self.value)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.POSITIVE if self.value >= 0 else theme.NEGATIVE))
            p.drawRoundedRect(QRectF(min(zero, end), 6, max(abs(end - zero), 1.0), 10), 2, 2)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setPen(QPen(QColor(theme.MUTED), 1))
        p.drawLine(int(zero), 0, int(zero), self.height())
        p.end()


class GoalBar(QWidget):
    """The range of a measure with its goal, and where it is now."""

    def __init__(self, low: float, high: float, goal: tuple[float | None, float | None]):
        super().__init__()
        self.low, self.high, self.goal, self.now, self.reached = low, high, goal, float("nan"), False
        self.setMinimumWidth(90)
        self.setFixedHeight(22)

    def set(self, now: float, reached: bool) -> None:
        if now != self.now or reached != self.reached:
            self.now, self.reached = now, reached
            self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        wide = (self.high - self.low) or 1.0
        place = lambda v: 4 + min(1.0, max(0.0, (v - self.low) / wide)) * (self.width() - 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(QRectF(4, 9, self.width() - 8, 4), 2, 2)
        a, b = self.goal
        if a is not None or b is not None:
            left, right = place(a if a is not None else self.low), place(b if b is not None else self.high)
            p.setBrush(theme.tint(theme.GOOD, 0.55))
            p.drawRoundedRect(QRectF(left, 9, max(2.0, right - left), 4), 2, 2)
        if math.isfinite(self.now):
            p.setBrush(QColor(theme.TEXT))
            p.setPen(QPen(QColor(theme.BACKGROUND), 2))
            p.drawEllipse(QRectF(place(self.now) - 5, 6, 10, 10))
        p.end()


class ShareLine(QWidget):
    """A share of a hundred per cent."""

    def __init__(self, share: float):
        super().__init__()
        self.share = share
        self.setMinimumWidth(90)
        self.setFixedHeight(18)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(QRectF(0, 7, self.width(), 4), 2, 2)
        p.setBrush(QColor(theme.MUTED))
        if self.share > 0:
            p.drawRoundedRect(QRectF(0, 7, max(3.0, self.width() * self.share), 4), 2, 2)
        p.end()


def reached(value: float, goal: tuple[float | None, float | None]) -> bool | None:
    """None if there is no goal or no value."""
    low, high = goal
    if (low is None and high is None) or not math.isfinite(value):
        return None
    return (low is None or value >= low) and (high is None or value <= high)


def _grid(heads: list[tuple[str, bool]]) -> QGridLayout:
    """A table without lines: the headings, right-aligned over numbers."""
    grid = QGridLayout()
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(5)
    grid.setContentsMargins(0, 0, 0, 0)
    for i, (name, right) in enumerate(heads):
        grid.addWidget(text(name, "small"), 0, i, Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft)
    return grid


class TaskPanel(QWidget):
    title = "Task"

    def __init__(self, actions=None):
        super().__init__()
        self.actions, self.run, self.shape = actions, None, None
        self.weights: dict[str, NumberEdit] = {}
        self.kept: dict[str, float] = {}
        self.form: SettingsForm | None = None
        self.page = Scroll(margins=(24, 16, 24, 24), gap=8)
        self.side = QWidget()
        self.side.setFixedWidth(340)
        self.side.setLayout(column(margins=(20, 16, 14, 0), gap=8))
        self.bar = PendingBar()
        self.bar.applied.connect(self._apply)
        self.bar.discarded.connect(self._discard)
        self.nothing = text("Choose a run on the left, or make a new one.", "muted")
        self.nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.body = QWidget()
        self.body.setLayout(row(self.page, self.side, gap=0))
        self.setLayout(column(self.nothing, self.body, self.bar, gap=0))
        self.layout().setStretch(1, 1)
        self.body.hide()

    def show_run(self, run: RunData | None) -> None:
        self.run, self.shape = run, None
        self.refresh()

    def refresh(self) -> None:
        there = bool(self.run and self.run.task)
        self.body.setVisible(there)
        self.nothing.setVisible(not there)
        if not there:
            self.bar.hide()
            return
        fixed = begun(self.run)
        if (self.run.task, fixed) != self.shape:
            self.shape = self.run.task, fixed
            self._build(fixed)
        now = self._now()
        for name, edit in self.weights.items():
            if now[name] != self.kept[name]:
                mine = edit.read()[0] != self.kept[name]
                self.kept[name] = now[name]
                if not mine:
                    edit.set(now[name])
        if self.form:
            self.form.show_values(self.run.config.get("task", {}).get("settings", {}))
        self.robot.watch.follow(self.run)
        self._show_shares()
        self._show_measures()
        self._show_ends()
        self._pending()

    def _now(self) -> dict[str, float]:
        weights = self.run.config.get("rewards", {})
        return {t["name"]: weights.get(t["name"], t["weight"]) for t in self.run.task["rewards"]}

    # Building

    def _build(self, fixed: bool) -> None:
        task, page = self.run.task, self.page.inner
        clear(page)
        clear(self.side.layout())
        self.weights, self.shares, self.kept = {}, {}, self._now()

        self.robot = RobotCheck(self.actions)
        page.addWidget(self.robot)
        page.addWidget(text("Reward", "heading"))
        self.sum = text("", "muted", wrap=True)
        page.addWidget(self.sum)
        grid = _grid([("Term", False), ("Weight", True), ("Adds to the return", False), ("Per episode", True), ("Share", True)])
        for i, t in enumerate(task["rewards"], 1):
            name = t["name"]
            edit = NumberEdit(self.kept[name])
            edit.setFixedWidth(84)
            edit.setAccessibleName(f"Weight of {name}")
            edit.edited.connect(self._edited)
            bar, value, share = ShareBar(), text(), text("", "muted")
            self.weights[name], self.shares[name] = edit, (bar, value, share)
            grid.addWidget(text(words.title(name), tip=t.get("text", "")), i, 0)
            grid.addWidget(edit, i, 1)
            grid.addWidget(bar, i, 2)
            grid.addWidget(value, i, 3, Qt.AlignmentFlag.AlignRight)
            grid.addWidget(share, i, 4, Qt.AlignmentFlag.AlignRight)
        grid.setColumnStretch(2, 1)
        grid.setColumnMinimumWidth(3, 76)
        grid.setColumnMinimumWidth(4, 44)
        page.addLayout(grid)

        page.addSpacing(18)
        page.addWidget(text("Measures", "heading"))
        page.addWidget(text(f"Not rewarded: they show whether the reward leads to what is meant. Mean of the last {LATELY} episodes.", "muted", wrap=True))
        self.measures = []
        grid = _grid([("Measure", False), ("Now", True), ("", False), ("Goal", False), ("", False)])
        for i, m in enumerate(task["measures"], 1):
            goal = tuple(m.get("goal") or (None, None))
            bar, value, state = GoalBar(m["low"], m["high"], goal), text(), text("", "muted")
            state.setMinimumWidth(66)
            grid.addWidget(text(words.title(m["name"]), tip=m.get("text", "")), i, 0)
            grid.addWidget(value, i, 1, Qt.AlignmentFlag.AlignRight)
            grid.addWidget(bar, i, 2)
            grid.addWidget(text(range_text(*goal, m.get("unit", "")) or "none", "muted"), i, 3)
            grid.addWidget(state, i, 4)
            self.measures.append((m, goal, bar, value, state))
        grid.setColumnStretch(2, 1)
        grid.setColumnMinimumWidth(1, 70)
        page.addLayout(grid)
        if not task["measures"]:
            page.addWidget(text("This task has none.", "muted"))

        page.addSpacing(18)
        page.addWidget(text("End of an episode", "heading"))
        self.ends = column(gap=4)
        self.shown_ends = None
        page.addLayout(self.ends)

        self.form = None
        if task.get("settings"):
            page.addSpacing(18)
            page.addWidget(text("Settings of the task", "heading"))
            self.form = SettingsForm(task["settings"], self.run.config.get("task", {}).get("settings", {}), fixed)
            self.form.edited.connect(self._pending)
            page.addWidget(self.form)
        page.addStretch(1)
        self._build_side(task)

    def _build_side(self, task: dict) -> None:
        side, rate = self.side.layout(), task["steps_per_second"] or 1
        side.addWidget(text(task["name"], "heading", wrap=True))
        if task.get("text"):
            side.addWidget(text(task["text"], "muted", wrap=True))
        ahead = 1 / max(1e-6, 1 - task["discount"])
        facts = QGridLayout()
        facts.setHorizontalSpacing(16)
        facts.setVerticalSpacing(3)
        facts.setColumnStretch(1, 1)
        for i, (name, value) in enumerate((
            ("Episode", f"at most {words.span(task['max_steps'] / rate)}, {task['max_steps']:,} steps"),
            ("Decisions", f"{words.short(rate)} per second"),
            *([("Physics", f"{words.short(physics)} steps per second, {words.short(physics / rate)} per decision")] if (physics := task.get("physics_per_second")) else []),
            ("Discount", f"{task['discount']:g}, looks about {words.span(round(ahead / rate, 1)) if ahead / rate >= 1 else words.short(ahead / rate) + ' s'} ahead"),
            ("Simulator", "YARS" if task.get("uses_yars") else "built in"),
            ("Teacher", "yes, a gait to copy at first" if task.get("has_teacher") else "none"),
        )):
            facts.addWidget(text(name, "muted"), i, 0, Qt.AlignmentFlag.AlignTop)
            facts.addWidget(text(value, wrap=True), i, 1)
        side.addLayout(facts)
        side.addSpacing(10)
        what = "Possible actions" if task["discrete"] else "Actions"
        self.kind = Segments([("observations", f"Observations  {len(task['observations'])}"), ("actions", f"{what}  {len(task['actions'])}")], "observations")
        self.kind.changed.connect(lambda *_: self._list())
        side.addWidget(self.kind)
        self.find = QLineEdit()
        self.find.setPlaceholderText("Find")
        self.find.setClearButtonEnabled(True)
        self.find.textChanged.connect(lambda *_: self._list())
        side.addWidget(self.find)
        self.channels = QTreeWidget()
        self.channels.setRootIsDecorated(False)
        self.channels.setUniformRowHeights(True)
        self.channels.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        self.channels.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.channels.setHeaderLabels(["Name", "Range"])
        self.channels.headerItem().setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.channels.setStyleSheet("QTreeView::item { padding: 2px 0; }")
        self.channels.header().setStretchLastSection(False)
        self.channels.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.channels.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        side.addWidget(self.channels, 1)
        self._list()

    def _list(self) -> None:
        self.channels.clear()
        wanted = self.find.text().lower()
        plain = self.kind.value == "actions" and self.run.task["discrete"]
        self.channels.setColumnHidden(1, plain)
        for c in self.run.task[self.kind.value]:
            if wanted in c["name"].lower():
                span = "" if plain else range_text(c["low"], c["high"], c.get("unit", ""))
                item = QTreeWidgetItem([c["name"], span])
                item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                item.setForeground(1, QColor(theme.MUTED))
                item.setToolTip(0, c["name"])
                self.channels.addTopLevelItem(item)

    # Showing

    def _show_shares(self) -> None:
        data = columns(self.run)
        raw = {n: data.recent("reward: " + n, LATELY) for n in self.weights}
        wanted = {n: v if (v := e.read()[0]) is not None else self.kept[n] for n, e in self.weights.items()}
        adds = {n: wanted[n] * raw[n] for n in raw}
        known = [v for v in adds.values() if math.isfinite(v)]
        low, high = min([0.0, *known]), max([0.0, *known])
        all_ = sum(abs(v) for v in known)
        for name, (bar, value, share) in self.shares.items():
            v = adds[name]
            bar.set(v, low, high)
            value.setText(words.number(v))
            share.setText(f"{abs(v) / all_:.0%}" if all_ and math.isfinite(v) else "")
        if not known:
            self.sum.setText("How much each term counts is shown here as soon as there are episodes.")
            return
        n = min(LATELY, data.episodes.n)
        now = sum(self.kept[k] * raw[k] for k in raw if math.isfinite(raw[k]))
        said = f"The last {n} episodes gave a return of {words.number(now)}."
        if wanted != self.kept:
            said += f" With the new weights the same episodes would have given <b>{words.number(sum(known))}</b>."
        self.sum.setText(said)

    def _show_measures(self) -> None:
        data = columns(self.run)
        for m, goal, bar, value, state in self.measures:
            now = data.recent("measure: " + m["name"], LATELY)
            ok = reached(now, goal)
            bar.set(now, bool(ok))
            value.setText(words.with_unit(words.number(now), m.get("unit", "")) if math.isfinite(now) else "–")
            state.setText({True: f"<span style='color:{theme.GOOD}'>✓</span> reached", False: "not yet", None: ""}[ok])

    def _show_ends(self) -> None:
        shares = columns(self.run).ends_lately(200)
        reasons = [""] + [e for e in self.run.task["ends"]] + [e for e in shares if e and e not in self.run.task["ends"]]
        shown = [(r, round(shares.get(r, 0.0), 3)) for r in reasons] if shares else [(r, None) for r in reasons]
        if shown == self.shown_ends:
            return
        self.shown_ends = shown
        clear(self.ends)
        if shares:
            self.ends.addWidget(text(f"Of the last {min(200, columns(self.run).episodes.n)} episodes", "muted"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(3)
        grid.setColumnMinimumWidth(0, 130)
        grid.setColumnMinimumWidth(1, 44)
        grid.setColumnStretch(2, 1)
        for i, (reason, share) in enumerate(shown):
            grid.addWidget(text(words.title(reason) if reason else "Time was up"), i, 0)
            if share is not None:
                grid.addWidget(text(f"{share:.0%}"), i, 1, Qt.AlignmentFlag.AlignRight)
                grid.addWidget(ShareLine(share), i, 2)
        self.ends.addLayout(grid)

    # Changing

    def _edited(self) -> None:
        self._pending()
        self._show_shares()

    def _changes(self) -> dict[str, tuple[float, float]]:
        out = {}
        for name, edit in self.weights.items():
            value, wrong = edit.read()
            if not wrong and value != self.kept[name]:
                out[name] = self.kept[name], value
        return out

    def _pending(self) -> None:
        changes, problem = self._changes(), ""
        for name, edit in self.weights.items():
            wrong = edit.read()[1]
            set_state(edit, "wrong" if wrong else "changed" if name in changes else "")
            problem = problem or (f"The weight of {name} {wrong}." if wrong else "")
        more = self.form.changes() if self.form else {}
        parts = [arrow(n, *c) for n, c in (changes | more).items()]
        self.bar.show_changes(parts, problem or (self.form.problem() if self.form else ""))

    def _discard(self) -> None:
        for name, edit in self.weights.items():
            edit.set(self.kept[name])
        if self.form:
            self.form.reset()
        self._edited()

    def _apply(self, why: str) -> None:
        given = {"rewards": {n: new for n, (_, new) in self._changes().items()}, "task": {n: new for n, (_, new) in self.form.changes().items()} if self.form else {}}
        self.actions.change(self, self.run, {k: v for k, v in given.items() if v}, why)
