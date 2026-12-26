"""Learn: does it learn, and if not, why? All curves of a run, with warnings in plain words."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QStackedWidget, QWidget

from polar.progress import ONLY_AROUND, last_change
from polar.rundata import RunData
from polar.window import rules, theme, words
from polar.window.columns import TEST, Columns, columns, smooth
from polar.window.plots import Mark, Picture, Plot, Series, range_text
from polar.window.widgets import Scroll, Segments, button, clear, column, row, text

SMOOTH = {"Smoothed to fit": 0, "Not smoothed": 1, "Mean of 5 updates": 5, "Mean of 20 updates": 20, "Mean of 100 updates": 100}
ORDER = ["Reward", "Measures", "Policy", "Critic", "Loss", "Gradients", "Data"]
ALWAYS = {
    "episode length": ("Reward", "steps", "How long the episodes last. If they get longer, the robot fails less often."),
    "steps per second": ("Data", "", "Decisions of the policy that all simulators together get through in one second of your time."),
    "simulators": ("Data", "", "How many were working."),
}
FIRST = 3  # so many curves of a group are open at first


@dataclass(frozen=True)
class Curve:
    """What a plot shows and what is to be said about it."""

    key: str
    title: str
    group: str
    parts: tuple[tuple[str, str, str], ...]  # metric, label, colour
    unit: str = ""
    text: str = ""
    usual: tuple[float | None, float | None] = (None, None)
    goal: tuple[float | None, float | None] = (None, None)

    @property
    def note(self) -> str:
        if any(g is not None for g in self.goal):
            return "goal " + range_text(*self.goal)
        return "usual " + range_text(*self.usual) if any(u is not None for u in self.usual) else ""


def curves(run: RunData, data: Columns) -> list[Curve]:
    """All curves of a run in a sensible order. A metric that nobody described is shown all the same."""
    there, blue = data.metrics.columns, theme.SERIES[0]
    returns = [n for n in there if n == "return" or n.startswith("return ") or n.startswith("return:")] or ["return"]
    returns.sort(key=lambda n: (n != "return", n))
    out = [Curve("return", "Return", "", tuple((n, "with exploration" if n == "return" and len(returns) > 1 else n.removeprefix("return").strip(" :") or n, c) for n, c in zip(returns, theme.SERIES)),
                 text="The weighted sum of all rewards of an episode. The band holds 8 of 10 episodes.")]
    terms = [t["name"] for t in run.task.get("rewards", [])]
    terms += [n[8:] for n in there if n.startswith("reward: ") and n[8:] not in terms]
    tests = set(data.tests.columns)
    test = lambda name: ((TEST + name, "tests, without exploration", theme.SERIES[1]),) if TEST + name in tests else ()
    if test("return"):
        parts = out[0].parts if len(returns) > 1 else (("return", "while learning", blue),)
        out = [Curve("return", "Return", "", (*parts, *((n, w, theme.SERIES[len(parts)]) for n, w, _ in test("return"))), text=out[0].text + " Tests always begin from the same starts.")]
    pieces = -(-len(terms) // 8)
    for some in np.array_split(np.array(terms, object), pieces) if pieces else []:
        start = terms.index(some[0])
        out.append(Curve(f"rewards {start}" if start else "rewards", "Reward terms" + (f", {start + 1} to {start + len(some)}" if pieces > 1 else ""), "Reward",
                         tuple((f"reward: {t}", t, c) for t, c in zip(some, theme.SERIES)), text="What each term adds to the return of an episode, with its weight."))
    done = {n for c in out for n, *_ in c.parts}
    for m in sorted(run.task.get("measures", []), key=lambda m: all(g is None for g in m.get("goal") or ())):
        name = f"measure: {m['name']}"
        out.append(Curve(name, words.title(m["name"]), "Measures", ((name, "while learning", blue), *test(name)) if test(name) else ((name, "", blue),), m.get("unit", ""), m.get("text", ""), goal=tuple(m.get("goal") or (None, None))))
    for m in run.method.get("metrics", []):
        short = m["name"].removeprefix("loss: ") if m.get("group") == "Loss" else m["name"]
        out.append(Curve(m["name"], words.title(short), m.get("group") or "Other", ((m["name"], "", blue),), m.get("unit", ""), m.get("text", ""), (m.get("low"), m.get("high"))))
    done |= {c.key for c in out}
    for name in there:
        if name not in done and name not in ("steps", "update", "time"):
            group, unit, says = ALWAYS.get(name, ("Measures" if name.startswith("measure: ") else "Loss" if name.startswith("loss: ") else "Other", "", ""))
            out.append(Curve(name, words.title(name.split(": ", 1)[-1]), group, ((name, "", blue),), unit, says))
    if there:
        out = [c for c in out if any(n in there for n, *_ in c.parts)]
    known = {g: i for i, g in enumerate(ORDER)}
    return sorted(out, key=lambda c: -1 if not c.group else known.get(c.group, len(ORDER)))


class LearnPanel(QWidget):
    title = "Learn"
    wants_run = Signal()  # to the window: there is nothing to see, offer a new run

    def __init__(self, actions=None):
        super().__init__()
        self.run: RunData | None = None
        self.data: Columns | None = None
        self.curves: list[Curve] = []
        self.plots: dict[str, Plot] = {}
        self.stale: set[str] = set()
        self.open: set[str] = set()  # groups that show all of their curves
        self.view: tuple[float, float] | None = None
        self.big: tuple[Curve, Plot] | None = None
        self.across = 0
        self._spread: tuple | None = None

        self.axis = Segments([("steps", "Steps"), ("update", "Updates"), ("time", "Time")], "steps")
        self.axis.changed.connect(self._new_axis)
        self.smooth = QComboBox()
        self.smooth.addItems(SMOOTH)
        self.smooth.currentIndexChanged.connect(lambda *_: self._draw_all())
        self.where = text("", "muted")
        self.whole = button("Show the whole run", "quiet", lambda: self._zoom(None))
        self.whole.hide()
        self.back = button("‹  All curves", "quiet", self._close_big)
        self.back.hide()
        bar = row(self.back, self.axis, self.smooth, self.whole, None, self.where, gap=theme.GAP)
        bar.setContentsMargins(24, 12, 24, 10)

        self.page = Scroll(margins=(24, 0, 24, 24), gap=6)
        self.page.verticalScrollBar().valueChanged.connect(lambda *_: self._draw_visible())
        self.alone = QWidget()
        self.alone.setLayout(column(margins=(24, 4, 24, 24), gap=10))
        self.nothing = text("", "muted", wrap=True)
        self.nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pages = QStackedWidget()
        for p in (self.page, self.alone, self.nothing):
            self.pages.addWidget(p)
        self.warnings = QWidget()
        self.warnings.setLayout(column(gap=5, margins=(0, 0, 0, 8)))
        self._said: list | None = None
        self.all_warnings = False
        self.setLayout(column(bar, self.pages, gap=0))
        self.layout().setStretch(1, 1)
        QShortcut(QKeySequence("Escape"), self, self._close_big, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.settle = QTimer(self, singleShot=True, interval=30)
        self.settle.timeout.connect(self._draw_visible)

    # What the window calls

    def show_run(self, run: RunData | None) -> None:
        self.run, self.view, self._spread, self._said = run, None, None, None
        self.data, self.all_warnings = None, False
        self.whole.hide()
        self._close_big()
        self.refresh()

    def refresh(self) -> None:
        run = self.run
        self.data = columns(run) if run else None
        if not self.data or not self.data.metrics.n:
            self.nothing.setText("Choose a run on the left, or make a new one." if not run else
                                 "Nothing learned yet.\nThe first curves come after the first update." if run.status else "This run is prepared.\nStart it on the left; the first curves come after the first update.")
            self.pages.setCurrentWidget(self.nothing)
            return
        found = curves(run, self.data)
        if found != self.curves:
            self.curves = found
            self._build()
        if self.pages.currentWidget() is self.nothing:
            self.pages.setCurrentWidget(self.page)
        if "return" in self.plots and (best := run.status.get("best")):
            self.plots["return"].note.setText(f"best {words.number(best['return'])} at update {best['update']:,}")
            self.plots["return"].note.setToolTip(f"Mean of {best['episodes']} episodes{' without exploration' if best.get('tested') else ''}. This policy is kept as \"best\".")
        self._warn()
        self._draw_all()

    # Building

    def _build(self) -> None:
        self.plots.clear()
        self.warnings.setParent(None)
        clear(self.page.inner)
        self.page.inner.addWidget(self.warnings)
        self.across = self._fitting()
        groups: dict[str, list[Curve]] = {}
        for c in self.curves:
            groups.setdefault(c.group, []).append(c)
        for name, members in groups.items():
            if not name:
                for c in members:
                    self.page.inner.addWidget(self._plot(c, 220))
                continue
            head = QHBoxLayout()
            head.setContentsMargins(0, 18, 0, 2)
            head.addWidget(text(name, "heading"))
            head.addStretch(1)
            everything = name in self.open
            if len(members) > FIRST:
                head.addWidget(button("Fewer" if everything else f"{len(members) - FIRST} more", "quiet", lambda n=name: self._toggle(n)))
            self.page.inner.addLayout(head)
            grid = QGridLayout()
            grid.setHorizontalSpacing(28)
            grid.setVerticalSpacing(14)
            place = 0
            for c in members if everything else members[:FIRST]:
                several = sum(not name.startswith(TEST) for name, *_ in c.parts)  # a second line for the tests needs no more room
                wide = 2 if self.across > 1 and (several > 4 or self.across == 3) and several > 1 and "," not in c.title else 1
                if place % self.across + wide > self.across:
                    place += self.across - place % self.across
                grid.addWidget(self._plot(c, 140), place // self.across, place % self.across, 1, wide, Qt.AlignmentFlag.AlignTop)
                place += wide
            for i in range(self.across):
                grid.setColumnStretch(i, 1)
                grid.setColumnMinimumWidth(i, 0)
            self.page.inner.addLayout(grid)
        self.page.inner.addStretch(1)

    def _plot(self, c: Curve, height: int) -> Plot:
        plot = Plot(c.title, c.note, c.unit, c.usual, c.goal, height, c.text)
        plot.pointed.connect(self._point)
        plot.zoomed.connect(lambda a, b: self._zoom((a, b)))
        plot.opened.connect(lambda: self.enlarge(c.key))
        self.plots[c.key] = plot
        return plot

    def _fitting(self) -> int:
        return 3 if self.width() >= 1080 else 2 if self.width() >= 640 else 1

    def _toggle(self, group: str) -> None:
        self.open ^= {group}
        at = self.page.verticalScrollBar().value()
        self._build()
        self._draw_all()
        QTimer.singleShot(0, self, lambda: self.page.verticalScrollBar().setValue(at))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.plots and self._fitting() != self.across:
            self._build()
            self.stale = set(self.plots)
        self.settle.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.settle.start()

    # Drawing

    def _draw_all(self) -> None:
        self.stale = set(self.plots)
        self._draw_visible()

    def _draw_visible(self) -> None:
        if not self.data:
            return
        if self.pages.currentWidget() is self.alone and self.big:
            self.big[1].draw(self._picture(self.big[0]), self.view)
            self._facts()
            return
        height = self.page.viewport().height()
        for c in self.curves:
            if c.key in self.stale and (plot := self.plots.get(c.key)):
                top = plot.mapTo(self.page.viewport(), plot.rect().topLeft()).y()
                if top < height + 60 and top + plot.height() > -60:
                    plot.draw(self._picture(c), self.view)
                    self.stale.discard(c.key)

    def _picture(self, c: Curve) -> Picture:
        axis, width = self.axis.value, SMOOTH[self.smooth.currentText()]
        series = []
        for metric, label, colour in c.parts:
            x, y = self.data.curve(metric, axis)
            series.append(Series(label, colour, x, y if metric.startswith(TEST) else smooth(y, width), y if width != 1 and len(c.parts) == 1 else None))
        spread = None
        if c.key == "return":
            now = self.data.episodes.n, axis
            if self._spread is None or self._spread[0][1] != axis or now[0] < self._spread[0][0] or now[0] - self._spread[0][0] > self.data.episodes.n // 500:
                self._spread = now, self.data.spread(axis)
            spread = self._spread[1][:3]
        x = self.data.x(axis)
        return Picture(series, spread, self._marks(axis, c.key), axis, (0.0, float(x[-1])) if len(x) else (0.0, 1.0))

    def _marks(self, axis: str, key: str) -> list[Mark]:
        out, updates, xs = [], self.data.metrics["update"], self.data.x(axis)
        for c in self.run.changes:
            if set(c.get("what", {})) <= ONLY_AROUND and key not in ("simulators", "steps per second"):
                continue  # changes only the speed, not what is learned
            u = c.get("update", 0)
            who = {"person": "you", "claude": "Claude", "polar": "POLAR"}.get(c.get("by"), c.get("by", ""))
            why = f"<br><i>{c['why']}</i>" if c.get("why") else ""
            says = f"<span style='color:{theme.MUTED}'>Update {u:,}, {words.moment(c.get('time', 0))}, by {who}</span><br>{words.change_text(c.get('what', {}))}{why}"
            out.append(Mark(float(np.interp(u, updates, xs)) if len(updates) else 0.0, says))
        return out

    # The line, zoom, one curve alone

    def _shown(self) -> list[Plot]:
        return [self.big[1]] if self.big else [p for p in self.plots.values() if not p.visibleRegion().isEmpty()]

    def _point(self, x: float | None) -> None:
        for plot in self._shown():
            plot.show_values(x)
        if x is None or not self.data:
            self.where.setText("")
            return
        xs = self.data.x(self.axis.value)
        i = min(int(np.searchsorted(xs, x)), len(xs) - 1)
        m = self.data.metrics
        self.where.setText(f"Update {int(m['update'][i]):,}  ·  {words.number(m['steps'][i])} steps  ·  {words.span(m['time'][i] - m['time'][0])}")

    def _new_axis(self) -> None:
        self.view = None
        self.whole.hide()
        self._draw_all()

    def _zoom(self, view: tuple[float, float] | None) -> None:
        self.view = view if view and view[1] > view[0] else None
        self.whole.setVisible(self.view is not None)
        self._draw_all()

    def enlarge(self, key: str) -> None:
        """Shows one curve alone, or all of them again if it is the one alone."""
        if self.big:
            self._close_big()
            return
        c = next((c for c in self.curves if c.key == key), None)
        if not c:
            return
        clear(self.alone.layout())
        plot = Plot(c.title, c.note, c.unit, c.usual, c.goal, 300)
        plot.canvas.setMinimumHeight(200)
        plot.canvas.setMaximumHeight(16_000)
        plot.pointed.connect(self._point)
        plot.zoomed.connect(lambda a, b: self._zoom((a, b)))
        plot.opened.connect(self._close_big)
        self.facts = text("", "muted", wrap=True)
        if c.text:
            self.alone.layout().addWidget(text(c.text, "muted", wrap=True))
        self.alone.layout().addWidget(plot, 1)
        self.alone.layout().addWidget(self.facts)
        self.big = c, plot
        self.back.show()
        self.pages.setCurrentWidget(self.alone)
        self._draw_visible()

    def _facts(self) -> None:
        parts = []
        for metric, label, _ in self.big[0].parts:
            x, y = self.data.curve(metric, "update")
            if len(y):
                name = f"{words.title(label)}: " if label else ""
                parts.append(f"{name}last {words.number(float(y[-1]))}, lowest {words.number(float(y.min()))} at update {int(x[y.argmin()]):,}, highest {words.number(float(y.max()))} at update {int(x[y.argmax()]):,}" if metric.startswith(TEST) else f"{name}mean of the last 50 updates {words.number(float(y[-50:].mean()))}, lowest {words.number(float(y.min()))} at update {int(x[y.argmin()]):,}, highest {words.number(float(y.max()))} at update {int(x[y.argmax()]):,}")
        self.facts.setText("<br>".join(parts))

    def _close_big(self) -> None:
        if self.big:
            self.big = None
            self.back.hide()
            self.pages.setCurrentWidget(self.page)
            self._draw_all()

    # Warnings

    def _more_warnings(self) -> None:
        self.all_warnings, self._said = True, None
        self._warn()

    def _warn(self) -> None:
        weights = {n: w for n, w in self.run.config.get("rewards", {}).items()}
        found = rules.look(self.data, self.run.method, weights, last_change(self.run.changes))
        if found == self._said:
            return
        self._said = found
        clear(self.warnings.layout())
        few = 2 if len(found) > 3 and not self.all_warnings else len(found)
        for w in found[:few]:
            sign = text("▲", "small")
            sign.setStyleSheet(sign.styleSheet() + f"color: {theme.BAD if w.serious else theme.WARN};")
            says = text(f"{w.what} <span style='color:{theme.MUTED}'>{w.helps}</span>", "normal", wrap=True)
            line = row(sign, says, gap=8)
            line.setAlignment(sign, Qt.AlignmentFlag.AlignTop)
            sign.setContentsMargins(0, 2, 0, 0)
            line.setStretch(1, 1)
            if w.metric and any(c.key == w.metric for c in self.curves):
                line.addWidget(button("Show", "quiet", lambda k=w.metric: self.enlarge(k)), 0, Qt.AlignmentFlag.AlignTop)
            self.warnings.layout().addLayout(line)
        if few < len(found):
            more = row(button(f"{len(found) - few} more warnings", "quiet", self._more_warnings), None)
            more.setContentsMargins(8, 0, 0, 0)
            self.warnings.layout().addLayout(more)
        self.warnings.setVisible(bool(found))
