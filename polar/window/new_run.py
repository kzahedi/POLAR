"""New run: a task and a method that fits, or everything from another run, then what shall be different, and off it goes."""

from __future__ import annotations

import html
import re
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QComboBox, QDialog, QFileDialog, QLineEdit, QListWidget, QListWidgetItem, QStackedWidget, QStyle, QStyledItemDelegate, QWidget

from polar.begin import WAITS
from polar.window import theme, words
from polar.window.actions import Actions
from polar.window.forms import NumberEdit, SettingsForm, arrow
from polar.window.method_panel import LossRow
from polar.window.rates_box import RatesBox
from polar.window.robot_check import RobotCheck
from polar.window.widgets import Scroll, Segments, Stepper, app_font, button, clear, column, row, rule, set_state, text

TASK, TITLE, SAYS, WRONG = (Qt.ItemDataRole.UserRole + i for i in range(4))


class _Two(QStyledItemDelegate):
    """A name and what is to be said about it, on as many lines as it takes."""

    def _font(self) -> tuple:
        return app_font(theme.NORMAL, True), app_font(theme.SMALL)

    def _says(self, index) -> str:
        return index.data(WRONG) or index.data(SAYS) or ""

    def sizeHint(self, option, index) -> QSize:
        from PySide6.QtGui import QFontMetrics

        wide = self.parent().viewport().width() - 24
        height = QFontMetrics(self._font()[1]).boundingRect(0, 0, wide, 1000, Qt.TextFlag.TextWordWrap, self._says(index)).height() if self._says(index) else 0
        return QSize(100, 32 + height)

    def paint(self, p: QPainter, option, index) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(option.rect).adjusted(0, 1, 0, -1)
        chosen, over = option.state & QStyle.StateFlag.State_Selected, option.state & QStyle.StateFlag.State_MouseOver
        wrong = index.data(WRONG)
        if chosen or (over and not wrong):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SELECTED if chosen else theme.SURFACE))
            p.drawRoundedRect(box, 5, 5)
        strong, small = self._font()
        p.setFont(strong)
        p.setPen(QColor(theme.FAINT if wrong else theme.TEXT))
        p.drawText(box.adjusted(12, 6, -12, 0), Qt.AlignmentFlag.AlignTop, index.data(TITLE))
        p.setFont(small)
        p.setPen(QColor(theme.WARN if wrong else theme.MUTED))
        p.drawText(box.adjusted(12, 25, -12, 0), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self._says(index))
        p.restore()


class _List(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setItemDelegate(_Two(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setSpacing(0)
        self.setResizeMode(self.ResizeMode.Adjust)

    def put(self, key: str, title: str, says: str, wrong: str = "") -> QListWidgetItem:
        item = QListWidgetItem()
        for role, value in ((TASK, key), (TITLE, title), (SAYS, says), (WRONG, wrong)):
            item.setData(role, value)
        if wrong:
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.addItem(item)
        return item


PAGES = {"task": "Task and method", "settings": "Settings", "reward": "Reward and loss", "begin": "Beginning"}
NEW, SAME = "new", "same"  # policies to begin with that are not those of a run in the list: a new one, and that of the run it is like


class NewRun(QDialog):
    """A run from nothing, or like another one. Then only what is different from that one goes into the command."""

    made = Signal(str)  # the name

    def __init__(self, actions: Actions, taken: list[str], parent: QWidget | None = None, like: str = ""):
        super().__init__(parent)
        self.actions, self.taken, self.named, self.like = actions, {t.lower() for t in taken}, False, like
        self.setWindowTitle(f"New run like {like}" if like else "New run")
        self.resize(860, 660)
        self.asked = ""
        self.found: dict = {}  # what the run would be without the changes made here
        self.number = 0  # of the last question for it
        self.forms: dict[str, SettingsForm] = {}
        self.losses: dict[str, LossRow] = {}
        self.shape: tuple | None = None
        self.rates, self.info, self.informed = RatesBox(), {}, None  # what the task says about itself with these settings
        self.later = QTimer(self, singleShot=True, interval=350)
        self.later.timeout.connect(self._plan)

        self.tasks, self.methods = _List(), _List()
        self.tasks.currentItemChanged.connect(lambda *_: self._task_chosen())
        self.methods.currentItemChanged.connect(lambda *_: self._method_chosen())
        self.about = text("", "muted", wrap=True)
        self.about.setMinimumHeight(34)
        self.name = QLineEdit()
        self.name.setMinimumWidth(210)
        self.name.textEdited.connect(self._name_typed)
        self.until = NumberEdit(None, 0.001, 100_000)
        self.until.edited.connect(self._check)
        self.seed = NumberEdit(1, 0, None, whole=True)
        self.seed.setFixedWidth(64)
        self.seed.edited.connect(self._check)
        self.simulators = Stepper(2, 1, most_simulators())
        self.simulators.changed.connect(lambda _: self._check())
        self.starts = Stepper(1, 1, 10)
        self.starts.setToolTip("So many runs that differ only in their random numbers, one after the other. One run alone cannot show what was luck")
        self.different = text("", "small", wrap=True)
        self.problem = text("", "normal", wrap=True)
        self.prepare = button("Only prepare", "", lambda: self._make(False), "Makes the run without starting it, so that you can look at everything first")
        self.start = button("Start", "main", lambda: self._make(True))
        self.start.setDefault(True)
        cancel = button("Cancel", "quiet", self.reject)

        self.pages, names = QStackedWidget(), [n for n in PAGES if n != "task" or not like]
        for page in (self._lists(), *(self._scroll(n) for n in ("settings", "reward")), self._beginning()):
            self.pages.addWidget(page)
        self.choice = Segments([(n, PAGES[n]) for n in names], names[0])
        self.choice.changed.connect(self._turn)
        self._turn(names[0])
        field = lambda name, widget: column(text(name, "small"), widget, gap=4)
        values = row(field("Name", self.name), field("Simulators", self.simulators), field("Ends after, in million steps", self.until), field("Seed", self.seed), field("Random starts", self.starts), gap=22)
        values.setStretch(0, 1)
        values.setAlignment(Qt.AlignmentFlag.AlignBottom)
        self.robot = RobotCheck(actions, close=True)
        self.setLayout(column(row(self.choice, None), self.pages, self.about, self.robot, rule(), values, self.different, self.problem, row(cancel, None, self.prepare, self.start), gap=14, margins=(24, 20, 24, 18)))
        self.layout().setStretch(1, 1)
        self._check()
        if like:
            self.about.hide()
            self.prepare.setEnabled(False)
            self._plan()
        else:
            actions.do(self, "tasks", self._tasks_came, self._failed)
        actions.do(self, "status", self._runs_came, lambda _: None)

    # The pages

    def _lists(self) -> QWidget:
        other = button("Choose a file…", "quiet", self._file, "A task of your own: a Python file with a class that is a Task")
        left = column(row(text("Task", "heading"), None, other), self.tasks, gap=8)
        method = text("Method", "heading")
        method.setFixedHeight(other.sizeHint().height())
        lists = row(left, column(method, self.methods, gap=8), gap=28)
        lists.setStretch(0, 1)
        lists.setStretch(1, 1)
        page = QWidget()
        page.setLayout(lists)
        return page

    def _scroll(self, name: str) -> QWidget:
        page = Scroll(gap=10)
        setattr(self, f"{name}_page", page)
        return page

    def _beginning(self) -> QWidget:
        self.source, self.policy = QComboBox(), QComboBox()
        self.source.addItem("A new one", NEW)
        self.source.setMinimumWidth(240)
        self.policy.setMinimumWidth(150)
        self.source.activated.connect(lambda _: self._source_chosen())
        self.policy.activated.connect(lambda _: self._plan())
        self.exploration = NumberEdit(None, 0.001, 1000)
        self.exploration.setPlaceholderText("as it was")
        self.exploration.setToolTip("How much it explores at first. Empty: as much as this policy did")
        self.exploration.edited.connect(self._check)
        field = lambda name, widget: column(text(name, "small"), widget, gap=4)
        self.of_policy = QWidget()
        self.of_policy.setLayout(row(field("Which", self.policy), field("Exploration", self.exploration), gap=22))
        self.brings = text("", "muted", wrap=True)
        self.when, self.waits = QComboBox(), text("", "muted", wrap=True)
        self.when.addItem("At once", "")
        self.when.setMinimumWidth(240)
        self.when.activated.connect(lambda _: self._check())
        page = Scroll(gap=10)
        for part in (text("Policy to begin with", "heading"), row(field("From", self.source), self.of_policy, None, gap=22), self.brings):
            page.inner.addWidget(part) if isinstance(part, QWidget) else page.inner.addLayout(part)
        page.inner.addSpacing(18)
        for part in (text("When it begins", "heading"), row(self.when, None), self.waits):
            page.inner.addWidget(part) if isinstance(part, QWidget) else page.inner.addLayout(part)
        page.inner.addStretch(1)
        self.of_policy.hide()
        return page

    def _turn(self, name: str) -> None:
        self.pages.setCurrentIndex(list(PAGES).index(name))
        self.about.setVisible(name == "task")

    # What there is

    def _failed(self, message: str) -> None:
        self.problem.setText(f"<span style='color:{theme.BAD}'>{message}</span>")
        self._busy(False, message)

    def _tasks_came(self, found: dict) -> None:
        for t in found["tasks"]:
            self.tasks.put(t["name"], words.title(t["name"]), t.get("text", ""))
        if self.tasks.count():
            self.tasks.setCurrentRow(0)

    def _file(self) -> None:
        file, _ = QFileDialog.getOpenFileName(self, "A task of your own", "", "Python files (*.py)")
        if file:
            self.tasks.setCurrentItem(self.tasks.put(file, words.title(Path(file).stem), Path(file).name))

    def _task_chosen(self) -> None:
        item = self.tasks.currentItem()
        if not item:
            return
        self.asked = item.data(TASK)
        self.problem.setText("")
        self.about.setText("")
        self.methods.clear()
        self._forget()
        if not self.named:
            self.name.setText(self._free(Path(self.asked).stem))
        self._check()
        asked = self.asked
        mine = lambda f: lambda found: asked == self.asked and f(found)
        self.actions.do(self, "methods", mine(self._methods_came), mine(self._failed), task=asked)
        self.actions.do(self, "task", mine(self._task_came), lambda _: None, task=asked)

    def _method_chosen(self) -> None:
        self._forget()
        self._sources()
        self._check()
        self.later.start()

    def _forget(self) -> None:
        """What was set for another task or method means nothing for this one."""
        self.number += 1
        self.found, self.forms, self.losses, self.shape, self.info, self.informed = {}, {}, {}, None, {}, None
        self.robot.forget()
        for page in (self.settings_page, self.reward_page):
            clear(page.inner)

    def _task_came(self, info: dict) -> None:
        kind = "possible actions" if info["discrete"] else "commands"
        self.about.setText(f"{len(info['observations'])} observations, {len(info['actions'])} {kind}, {len(info['rewards'])} reward terms, episodes of at most {words.span(info['max_steps'] / info['steps_per_second'])}."
                           + (" The simulator is YARS." if info.get("uses_yars") else "") + (" The policy can first copy a starting gait." if info.get("has_teacher") else ""))
        if not self.until.isModified():
            self.until.set(10 if info.get("uses_yars") else 1)

    def _methods_came(self, found: dict) -> None:
        self.methods.clear()
        first = None
        for m in found["methods"]:
            item = self.methods.put(m["name"], m["name"], m.get("text", ""), m.get("problem", ""))
            if not m.get("problem") and first is None:
                first = item
        if first:
            self.methods.setCurrentItem(first)
        self._check()

    def _runs_came(self, found: dict) -> None:
        self.runs = found.get("runs") or []
        for r in self.runs:
            if r["state"] != "finished" and not (r.get("until") and r["steps"] >= r["until"]):
                self.when.addItem(f"When {r['run']} has finished" + ("" if r["state"] in words.ACTIVE else f" ({words.STATES.get(r['state'], r['state']).lower()} now)"), r["run"])
        self._sources()
        self._check()

    def _sources(self) -> None:
        """Runs whose policies this method can go on with."""
        method = self.found.get("method") or (self.methods.currentItem().data(TASK) if self.methods.currentItem() else "")
        chosen = self.source.currentData()
        items = [("A new one", NEW)]
        if self.like and self.inherited:
            items.insert(0, (f"As {self.like}: update {self.inherited['update']} of {self.inherited['run']}", SAME))
        items += [(r["run"], r["run"]) for r in self.runs if r["method"] == method and r["steps"]]
        if items == [(self.source.itemText(i), self.source.itemData(i)) for i in range(self.source.count())]:
            return
        self.source.clear()
        for title, key in items:
            self.source.addItem(title, key)
        self.source.setCurrentIndex(max(0, self.source.findData(chosen)))
        if self.source.currentData() != chosen:
            self._source_chosen()

    runs: list[dict] = []
    inherited: dict | None = None  # the policy that the run it is like began with

    def _source_chosen(self) -> None:
        run = self.source.currentData()
        self.policy.clear()
        self.exploration.set(None)
        if run in (NEW, SAME):
            self._plan()
            return

        def came(found: dict) -> None:
            if self.source.currentData() != run:
                return
            names = found.get("policies") or []
            best = (found.get("best") or {}).get("update")
            for n in [n for n in ("best", "last") if n in names] + list(reversed([n for n in names if n not in ("best", "last")])):
                self.policy.addItem({"best": "Best" + (f", update {best}" if best is not None else ""), "last": "Last"}.get(n, f"Update {n}"), n)
            self._plan()

        self.actions.do(self, "policies", came, self._failed, run=run)

    # What the run would be

    def _base(self) -> dict:
        """What the run is made of, before the changes made here."""
        given = {"like": self.like} if self.like else {"task": self.asked, "method": self.methods.currentItem().data(TASK) if self.methods.currentItem() else ""}
        run = self.source.currentData()
        if run not in (NEW, SAME) and self.policy.currentData():
            given |= {"from_run": run, "from_policy": self.policy.currentData()}
        elif run == NEW and self.like and self.inherited:
            given["from_run"] = ""
        return given

    def _plan(self) -> None:
        """Asks what the run would be, also after changes on which other values depend."""
        base = self._base()
        if not self.like and not (base["task"] and base["method"]):
            return
        self.number += 1
        number, changed = self.number, self._changes()
        mine = lambda f: lambda found: number == self.number and f(found)
        self.actions.do(self, "plan", mine(self._plan_came), mine(self._no_plan), **base, **{k: changed[k] for k in ("settings", "task_settings") if k in changed})

    def _no_plan(self, message: str) -> None:
        self.found = self.found | {"problem": message}
        self._check()

    def _plan_came(self, found: dict) -> None:
        if "settings" not in found:
            return
        first, self.found = not self.found, found
        kept = {part: {i["name"]: i["value"] for i in found[part]} for part in ("settings", "task_settings", "options")} | {"rewards": {r["name"]: r["weight"] for r in found["rewards"]}}
        shape = (found["task"], found["method"], *(tuple(i["name"] for i in found[part]) for part in ("settings", "task_settings", "options", "rewards", "losses")))
        if shape != self.shape:
            self.shape = shape
            self._build(found, kept)
        for part, form in self.forms.items():
            form.show_values(kept[part])
        for t in found["losses"]:
            self.losses[t["name"]].show_state(t["weight"], t.get("on", True))
        if self.like and first:
            self.simulators.set(found["simulators"])
            self.seed.set(found["seed"])
            self.until.set(found["until"] / 1e6)
            self.inherited = found.get("from")
            if not self.named:
                self.name.setText(found["name"])
            if self.inherited:
                self.source.insertItem(0, "", SAME)
                self.source.setCurrentIndex(0)
        self._sources()
        self._say_what_it_brings()
        settings = kept["task_settings"] | self._changes().get("task_settings", {})
        self.robot.watch.task(found["task"], settings)
        self._inform(found["task"], settings)
        self._check()

    def _inform(self, task: str, settings: dict) -> None:
        asked = task, str(settings)
        if asked == self.informed:
            return
        self.informed = asked

        def came(info: dict) -> None:
            if self.informed == asked:
                self.info = info
                self._follow()

        self.actions.do(self, "task", came, lambda _: None, task=task, settings=settings)

    def _follow(self) -> None:
        if {"options", "settings"} <= set(self.forms):
            self.rates.follow(self.info, self.forms["options"], self.forms["settings"])

    def _build(self, found: dict, kept: dict) -> None:
        """The forms. What was changed in the ones before is kept as far as it still exists."""
        changed, self.rates = self._changes(), RatesBox()
        for page in (self.settings_page, self.reward_page):
            clear(page.inner)

        def form(part: str, items: list[dict]) -> SettingsForm:
            made = self.forms[part] = SettingsForm(items, kept[part], below={"solver_iterations": self.rates} if part == "options" else None)
            for name, value in changed.get(part, {}).items():
                if name in made.rows:
                    made.rows[name]._put(value)
            made.edited.connect(self._edited)
            return made

        left, right = column(text(f"Learning with {found['method']}", "heading"), form("settings", found["settings"]), None, gap=10), column(gap=10)
        if found["task_settings"]:
            right.addWidget(text(f"Task: {found['task_name']}", "heading"))
            right.addWidget(form("task_settings", found["task_settings"]))
        else:
            self.forms.pop("task_settings", None)
        right.addWidget(text("This run", "heading"))
        right.addWidget(form("options", found["options"]))
        right.addStretch(1)
        self._side_by_side(self.settings_page, left, right)

        rewards = [{"name": r["name"], "kind": "number", "standard": r["weight"], "text": r["text"]} for r in found["rewards"]]
        left = column(text("Weights of the reward", "heading"), form("rewards", rewards), None, gap=10)
        right, self.losses = column(gap=10), {}
        if found["losses"]:
            right.addWidget(text("Loss", "heading"))
        for t in found["losses"]:
            one = self.losses[t["name"]] = LossRow(t["name"], t.get("text", ""), t["weight"], t.get("on", True), t.get("file", ""), curve=False)
            if new := changed.get("losses", {}).get(t["name"]):
                one.weight.set(new.get("weight", t["weight"]))
                one.on.setChecked(new.get("on", t.get("on", True)))
            one.edited.connect(self._edited)
            right.addWidget(one)
        right.addStretch(1)
        self._side_by_side(self.reward_page, left, right)

    @staticmethod
    def _side_by_side(page: Scroll, left, right) -> None:
        both = row(left, right, gap=36)
        both.setStretch(0, 1)
        both.setStretch(1, 1)
        page.inner.addLayout(both)
        page.inner.addStretch(1)

    def _say_what_it_brings(self) -> None:
        start = self.found.get("from")
        self.of_policy.setVisible(self.source.currentData() not in (NEW, SAME))
        if not start:
            self.brings.setText("Its weights are drawn at random" + (", and then it copies the starting gait." if self._copies() else "."))
            return
        name, kind = f"update {start['update']} of {start['run']}", start["kind"]
        self.exploration.setEnabled(kind != "categorical")
        if kind == "table":
            says = f"Taken over from {name}: the whole table, how often each state was visited, and how much it explores."
        else:
            spread = f" (spread {words.number(start['spread'])})" if start.get("spread") else ""
            says = f"Taken over from {name}: the network of the policy, how it scales its inputs, and how much it explores{spread}. Its critic comes along. "
            says += ("At first only the critics learn, for as many steps as the setting critics first says." if kind == "squashed" else "If the critic cannot foresee the returns of the new run, the policy rests for up to 5 updates until it can. So a critic that is wrong does not spoil it.")
            says += " Nothing is copied from the starting gait."
        if not self.like:
            says += f" The settings of the network and of the task are those of {start['run']} too, unless you change them."
        self.brings.setText(says)

    def _copies(self) -> bool:
        return any(s["name"] == "pretrain_steps" and s["value"] for s in self.found.get("settings", []))

    # What is different

    def _edited(self) -> None:
        self._check()
        self.later.start()

    def _changes(self) -> dict:
        """What the person has set here, as new_run takes it."""
        given = {part: {n: new for n, (_, new) in form.changes().items()} for part, form in self.forms.items()}
        given["losses"] = {}
        for name, one in self.losses.items():
            (weight, on), (old, was) = one.wanted(), one.kept
            if new := ({"weight": weight} if weight is not None and weight != old else {}) | ({"on": on} if on != was else {}):
                given["losses"][name] = new
        return {k: v for k, v in given.items() if v}

    def _show_difference(self) -> None:
        parts = [arrow(n, *pair) for form in self.forms.values() for n, pair in form.changes().items()]
        for name, one in self.losses.items():
            (weight, on), (old, was) = one.wanted(), one.kept
            if weight is not None and weight != old:
                parts.append(arrow(f"loss {name}", old, weight))
            if on != was:
                parts.append(f"loss {words.plain(name)} <b>{'on' if on else 'off'}</b>")
        if self.like and self.found:
            for name, field, old in (("ends after million steps", self.until.read()[0], self.found["until"] / 1e6), ("seed", self.seed.read()[0], self.found["seed"]), ("simulators", self.simulators.value, self.found["simulators"])):
                if field is not None and field != old:
                    parts.append(arrow(name, old, field))
            if self.source.currentData() != (SAME if self.inherited else NEW):
                parts.append("another policy to begin with")
        if self.source.currentData() not in (NEW, SAME) and self.exploration.text() and not self.exploration.read()[1]:
            parts.append(f"exploration at first <b>{words.exact(self.exploration.read()[0])}</b>")
        says = ""
        if self.like and self.found:
            says = f"Different from {self.like}: {', '.join(parts)}." if parts else f"Nothing is different from {self.like} yet, not even the random numbers."
        elif parts:
            says = f"Changed: {', '.join(parts)}."
        notes = " ".join(self.found.get("notes") or [])
        self.different.setToolTip(notes)
        notes = notes if len(notes) < 420 else notes[:400] + "…"
        self.different.setText("<br>".join(p for p in (says, f"<span style='color:{theme.WARN}'>{html.escape(notes)}</span>" if notes else "") if p))
        self.different.setVisible(bool(self.different.text()))

    # Making it

    def _free(self, stem: str) -> str:
        """The first name with a number that no run has."""
        begin = re.sub(r"[^\w-]+", "-", stem).strip("-") or "run"
        return next(n for i in range(1, 100_000) if (n := f"{begin}-{i}").lower() not in self.taken)

    def _name_typed(self) -> None:
        self.named = bool(self.name.text().strip())
        self._check()

    def _check(self) -> None:
        name, wrong = self.name.text().strip(), ""
        if name.lower() in self.taken:
            wrong = f"There is already a run {name}."
        elif name and not re.fullmatch(r"[\w][\w .+()-]{0,79}", name):
            wrong = "The name can have letters, numbers, spaces and - _ . + ( )."
        set_state(self.name, "wrong" if wrong else "")
        for field, what in ((self.until, "The number of steps"), (self.seed, "The seed"), (self.exploration, "The exploration")):
            bad = field.read()[1] if field.text() else ""  # empty means the standard
            set_state(field, "wrong" if bad else "")
            wrong = wrong or (f"{what} {bad}." if bad else "")
        for form in self.forms.values():
            wrong = wrong or form.problem()
        for loss, one in self.losses.items():
            bad = one.weight.read()[1]
            set_state(one.weight, "wrong" if bad else "changed" if one.wanted()[0] != one.kept[0] else "")
            wrong = wrong or (f"The weight of {loss} {bad}." if bad else "")
        wrong = wrong or self.found.get("problem", "")
        self.problem.setText(f"<span style='color:{theme.BAD}'>{html.escape(wrong)}</span>" if wrong else "")
        after = self.when.currentData()
        self.start.setText("Add to the queue" if after else "Start")
        self.waits.setText(WAITS.format(first=after) + " So the two never work at the same time." if after else "It works beside other runs that are going on, with simulators of its own.")
        self._show_difference()
        self._follow()
        chosen = self.found if self.like else self.asked and self.methods.currentItem() and self.methods.currentItem().isSelected()
        ready = bool(chosen and not wrong)
        self.start.setEnabled(ready)
        self.prepare.setEnabled(ready)

    def _busy(self, busy: bool, wrong: str = "") -> None:
        for w in (self.start, self.prepare, self.pages, self.name):
            w.setEnabled(not busy)
        if busy:
            self.start.setText("Making it…")
        else:
            self._check()
            if wrong:  # stays until something is changed
                self.problem.setText(f"<span style='color:{theme.BAD}'>{html.escape(wrong)}</span>")

    def _make(self, start: bool) -> None:
        self.later.stop()
        self._busy(True)
        given = self._base() | self._changes() | {"name": self.name.text().strip(), "simulators": self.simulators.value}
        if (seed := self.seed.read()[0]) is not None:
            given["seed"] = seed
        if self.starts.value > 1:
            given["random_starts"] = self.starts.value
        if self.until.text():
            given["until"] = round(self.until.read()[0] * 1e6)
        if given.get("from_run") and self.exploration.text():
            given["exploration"] = self.exploration.read()[0]
        if start and self.when.currentData():
            given["after"] = self.when.currentData()
        self.actions.do(self, "new_run", lambda made: self._made(made, start and "after" not in given), self._failed, **given)

    def _made(self, made: dict, start: bool) -> None:
        self.made.emit(made["run"])
        if start:  # the window shows how it goes; a simulator may take a while to open
            window = self.parent() or self.actions
            self.actions.do(window, "start", None, None, run=made["run"])
        self.accept()


def most_simulators() -> int:
    try:
        from polar.run.changes import most_simulators as most

        return most()
    except ImportError:
        import os

        return max(1, (os.cpu_count() or 3) - 2)
