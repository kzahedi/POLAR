"""Policy, Test: lets the chosen policy walk without random tries, also under other conditions, and shows this and all earlier results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QComboBox, QLineEdit, QWidget

from polar import conditions, tester
from polar.run.folder import Problem
from polar.rundata import RunData
from polar.window import theme, words
from polar.window.compare_panel import Table
from polar.window.forms import NumberEdit
from polar.window.plots import range_text
from polar.window.task_panel import reached
from polar.window.widgets import Scroll, button, column, dress, row, set_state, text

SIDE = 290


def called(policy: str, update: int | None) -> str:
    """The name of a policy as the lists of this tab have it."""
    of = f"update {update:,}" if update is not None else ""
    if policy == "teacher":
        return "Starting gait"
    return {"last": f"Newest, {of}", "best": f"Best, {of}"}.get(policy, words.title(of))


def label(t: dict) -> str:
    """A kept test in one line."""
    parts = [words.moment(t["time"]), called(t["policy"], t.get("update"))]
    parts += [f"series over {t['series']}"] if t.get("series") else []
    parts += [conditions.said(t["conditions"])] if t.get("conditions") else []
    parts.append(f"{t['episodes']} episode{'s' if t['episodes'] > 1 else ''}" + (" each" if t.get("series") else ""))
    return ", ".join(parts) + (", cancelled" if t.get("cancelled") else "")


def ended(ends: dict[str, int]) -> str:
    if len(ends) == 1:
        return next(iter(ends))
    return "<br>".join(f"{n} × {reason}" for reason, n in sorted(ends.items(), key=lambda e: -e[1]))


class TrialView(QWidget):
    def __init__(self, actions=None):
        super().__init__()
        self.actions, self.run, self.policy = actions, None, ""  # policy: as the commands call it
        self.waiting: set[Path] = set()  # runs for which this view has asked for a test
        self.cancelling = False
        self.kept: list[dict] = []
        self._read: tuple = ()
        self.episodes = NumberEdit(5, 1, 100, whole=True)
        self.fields = {c.name: NumberEdit(c.standard, c.low, c.high) for c in conditions.ALL}
        self.over = QComboBox()
        self.over.addItem("one test", "")
        for c in conditions.ALL:
            self.over.addItem(f"a series over {c.name}", c.name)
        self.over.currentIndexChanged.connect(lambda _: self._over())
        self.values = QLineEdit()
        self.values.setToolTip("Several values with commas between them")
        self.values_text = text("Each value is tested from the same starts.", "small", wrap=True)
        self.wrong = text("", "small", wrap=True)
        dress(self.wrong, "small", theme.BAD)
        self.go = button("Test now", "main", self._go)
        self.stop = button("Cancel", "", self._cancel)
        self.progress = text("", "small", wrap=True)
        for field in (self.episodes, *self.fields.values()):
            field.edited.connect(self._check)
        self.values.textEdited.connect(lambda _: self._check())

        lines = [row(text("Do"), None, self.over), self.values, self.values_text, row(text("Episodes"), None, self.episodes)]
        self.harder = QWidget()
        inside = column(gap=4)
        for c in conditions.ALL:
            unit = {"degrees": "°"}.get(c.unit, c.unit) or "×"
            sign = text(unit, "small")
            sign.setFixedWidth(12)
            inside.addLayout(row(text(words.title(c.name)), None, self.fields[c.name], sign))
            inside.addWidget(text(c.text + ".", "small", wrap=True))
            inside.addSpacing(6)
        self.harder.setLayout(inside)
        self.none = text("Other conditions, such as less friction, are only possible for a robot in YARS.", "small", wrap=True)
        side = Scroll(margins=(0, 4, theme.GAP, 0), gap=9)
        side.setFixedWidth(SIDE)
        for part in (*lines, self.harder, self.none, self.wrong, row(self.go, self.stop, None), self.progress):
            side.inner.addWidget(part) if isinstance(part, QWidget) else side.inner.addLayout(part)
        side.inner.addStretch(1)

        self.which = QComboBox()
        self.which.setMinimumWidth(320)
        self.which.setMaximumWidth(560)
        self.which.setMaxVisibleItems(24)
        self.which.currentIndexChanged.connect(lambda _: self._show())
        self.table = Table()
        self.note = text("", "muted", wrap=True)
        page = Scroll(margins=(0, 4, theme.GAP, 0), gap=10)
        page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)  # a long series is wide
        for part in (self.which, self.note, self.table):
            page.inner.addWidget(part)
        page.inner.addStretch(1)
        self.setLayout(row(side, page, gap=theme.GAP + 8, stretch_last=True))
        self.clock = QTimer(self, interval=300)
        self.clock.timeout.connect(self._look)
        self._over()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.clock.start()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.clock.stop()

    def show_run(self, run: RunData | None) -> None:
        self.run, self._read, self.kept = run, (), []
        possible = bool(run and conditions.of_task(run.task))
        self.harder.setVisible(possible)
        self.none.setVisible(not possible)
        self.over.setEnabled(possible)
        if not possible:
            self.over.setCurrentIndex(0)
        self._look()

    def show_policy(self, policy: str) -> None:
        self.policy = policy
        self._look()

    # What a person asks for

    def _over(self) -> None:
        name = self.over.currentData()
        self.values.setVisible(bool(name))
        self.values_text.setVisible(bool(name))
        if name:
            self.values.setText(", ".join(f"{v:g}" for v in conditions.USUAL[name]))
        for n, field in self.fields.items():
            field.setEnabled(n != name)
        self.episodes.set(2 if name else 5)
        self._check()

    def _wanted(self) -> tuple[dict, str]:
        """What to give to the command, and what is wrong with it."""
        name, given, wrong = self.over.currentData(), {}, ""
        episodes, bad = self.episodes.read()
        wrong = f"Episodes {bad}." if bad else ""
        set_state(self.episodes, "wrong" if bad else "")
        for n, field in self.fields.items():
            value, bad = field.read()
            set_state(field, "wrong" if bad and n != name else "")
            if n != name:
                wrong = wrong or (f"{words.title(n)} {bad}." if bad else "")
                given[n] = value
        out = {"episodes": episodes, "conditions": given if self.over.isEnabled() else {}}
        if name:
            try:
                values = [float(v.replace(words.MINUS, "-")) for v in self.values.text().split(",") if v.strip()]
                out |= {"condition": name, "values": conditions.series(name, values, self.run.task if self.run else {"uses_yars": True}) if values else None}
                if not values:
                    wrong = wrong or "A series needs at least two values."
            except (ValueError, Problem) as e:
                wrong = wrong or (f"{e}." if isinstance(e, Problem) else "The values of the series must be numbers with commas between them.")
        return out, wrong

    def _check(self) -> None:
        wrong = self._wanted()[1]
        self.wrong.setText(wrong)
        self.wrong.setVisible(bool(wrong))
        self.go.setEnabled(not wrong and bool(self.run and self.policy and self.actions) and not self._busy())

    def _go(self) -> None:
        given, wrong = self._wanted()
        run = self.run
        if wrong or not run or not self.policy:
            return
        self.waiting.add(run.folder)
        self.cancelling = False

        def done(_) -> None:
            self.waiting.discard(run.folder)
            if self.run and self.run.folder == run.folder:
                self._look(newest=True)

        def failed(message: str) -> None:
            done(None)
            self.actions.tell(message) if "was cancelled" in message else self.actions.problem(message)

        self.actions.do(self, "test_series" if "condition" in given else "test_policy", done, failed, run=str(run.folder), policy=self.policy, by="person", **given)
        self._look()

    def _cancel(self) -> None:
        self.cancelling = True
        self._look()
        self.actions.do(self, "cancel_test", run=str(self.run.folder))

    # What is going on and what came out

    def _busy(self) -> bool:
        return bool(self.run and (self.run.folder in self.waiting or tester.going(self.run.folder)))

    def _look(self, newest: bool = False) -> None:
        going, busy = tester.going(self.run.folder) if self.run else None, self._busy()
        self.go.setVisible(not busy)
        self.stop.setVisible(busy)
        self.stop.setEnabled(bool(going) and not self.cancelling)
        if not busy:
            self.cancelling = False
        said = ""
        if busy:
            said = "Cancelling…" if self.cancelling else f"Episode {min(going['done'] + 1, going['walks'])} of {going['walks']}, since {words.span(going['seconds'])}" if going else "Starting…"
        self.progress.setText(said)
        self.progress.setVisible(bool(said))
        self._check()
        if not self.run:
            return
        try:
            stat = (self.run.folder / tester.FILE).stat()
            now = stat.st_mtime_ns, stat.st_size
        except OSError:
            now = (0, 0)
        if now != self._read:
            newest = newest or len(self._read) == 0 or self.which.currentIndex() <= 0
            self._read, self.kept = now, tester.kept(self.run.folder, 200)[::-1]
            before = self.which.currentData()
            self.which.blockSignals(True)
            self.which.clear()
            for t in self.kept:
                self.which.addItem(label(t), t["time"])
            self.which.setCurrentIndex(0 if newest else max(0, self.which.findData(before)))
            self.which.blockSignals(False)
            self._show()
        elif newest and self.kept:
            self.which.setCurrentIndex(0)

    def _show(self) -> None:
        self.which.setVisible(bool(self.kept))
        self.table.setVisible(bool(self.kept))
        if not self.kept:
            self.note.setText("No tests yet. Their results are kept with the run and can be seen here again.")
            return
        t = self.kept[max(0, self.which.currentIndex())]
        rows, measures = t["rows"], {m["name"]: m for m in self.run.task.get("measures", [])}
        if t.get("series"):
            sign = "°" if t["series"] == "slope" else ""
            heads = [(f"{r['value']:g}{sign}".replace("-", words.MINUS), "") for r in rows]
            columns = [r["mean"] for r in rows]
            self.note.setText(f"Each column is another {t['series']}, the mean of {t['episodes']} episode{'s' if t['episodes'] > 1 else ''} from the same starts. ✓ means that the goal is reached.")
        else:
            heads = [(n, "") for n in ("Mean", "Lowest", "Highest")]
            episodes = rows[0]["episodes"]
            columns = [rows[0]["mean"], *({"return": pick(episodes, "return", f), "length": pick(episodes, "length", f), "measures": {n: pick([e["measures"] for e in episodes], n, f) for n in rows[0]["mean"]["measures"]}} for f in (np.min, np.max))]
            self.note.setText(("Under other conditions than usual: " + conditions.said(t["conditions"]) + ". " if t["conditions"] else "") + "✓ means that the goal is reached.")

        def cell(value: float | None, goal: tuple = (None, None)) -> str:
            sign = f"<span style='color:{theme.GOOD}'>✓</span> " if value is not None and reached(value, goal) else ""
            return sign + words.number(value)

        out = [("Return", [cell(c["return"]) for c in columns], ""), ("Episode length", [cell(c["length"]) for c in columns], "steps"), ("How they ended", [ended(c["ends"]) if "ends" in c else "" for c in columns], "")]
        for name in rows[0]["mean"]["measures"]:
            m = measures.get(name, {})
            goal, unit = tuple(m.get("goal") or (None, None)), m.get("unit", "")
            goes = range_text(*goal, unit)
            out.append((words.title(name), [cell(c["measures"].get(name), goal) for c in columns], f"goal {goes}" if goes else unit))
        self.table.show_rows(heads, out)


def pick(rows: list[dict], name: str, f) -> float | None:
    values = [r[name] for r in rows if r.get(name) is not None]
    return float(f(values)) if values else None
