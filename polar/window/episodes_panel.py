"""What the agent experienced: a recorded episode step by step."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QBoxLayout, QCheckBox, QHeaderView, QScrollArea, QSizePolicy, QSplitter, QTableView, QWidget

from polar.policy import Policy
from polar.rundata import RunData

from . import theme
from .policy_panel import chooser, fill
from .view_model import Steps, contacts, recording
from .view_parts import Ranked, brief, number
from .view_timeline import Timeline
from .view_tracks import tracks_of
from .widgets import button, column, row, rule, text

MOST = 400  # episodes in the list


class _Episodes(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.rows: list[dict] = []
        self.measures: list[dict] = []

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else 4 + len(self.measures)

    def headerData(self, k, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and k < self.columnCount():
            if role == Qt.ItemDataRole.DisplayRole:
                return (["Episode", "Return", "End", "Steps"] + [m["name"] for m in self.measures])[k]
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return int(Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if k in (0, 2) else Qt.AlignmentFlag.AlignRight))
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        e, k = self.rows[index.row()], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if k < 4:
                return (f"{'●' if e.get('recording') else ' '} {e['episode']:,}", number(e.get("return") or 0.0), e.get("ended") or "time is up", f"{e.get('length', 0):,}")[k]
            v = e.get("measures", {}).get(self.measures[k - 4]["name"])
            return "–" if v is None else number(v)
        if role == Qt.ItemDataRole.ForegroundRole:
            if not e.get("recording"):
                return QColor(theme.FAINT)
            return QColor(theme.WARN) if k == 2 and e.get("ended") else None
        if role == Qt.ItemDataRole.TextAlignmentRole and k not in (0, 2):
            return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        if role == Qt.ItemDataRole.ToolTipRole and not e.get("recording"):
            return "Not recorded step by step"
        return None


def nearest_policy(run: RunData, version: int) -> Policy | None:
    """The saved policy that is closest to an update."""
    files = run.policies()
    try:
        return Policy.load(min(files, key=lambda p: abs(int(p.stem) - version))) if files else None
    except (OSError, ValueError, KeyError):
        return None


class EpisodesPanel(QWidget):
    title = "Episodes"

    def __init__(self):
        super().__init__()
        self.run: RunData | None = None
        self.recording: Steps | None = None
        self.policy: Policy | None = None
        self.chosen: int | None = None  # number of the episode
        self._count = -1

        self.list, self.model = QTableView(), _Episodes()
        self.list.setModel(self.model)
        self.list.setShowGrid(False)
        self.list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.verticalHeader().hide()
        self.list.verticalHeader().setDefaultSectionSize(22)
        self.list.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.list.setStyleSheet(f"QTableView {{ font-size: {theme.SMALL}px; }} QHeaderView::section {{ font-size: {theme.SMALL}px; padding: 3px 5px; }}")
        self.list.selectionModel().currentRowChanged.connect(self._clicked)
        self.only = QCheckBox("Only recorded ones", checked=True)
        self.only.toggled.connect(lambda _: self._fill())
        self.moment = text("", "strong", wrap=True)
        self.moment_2 = text("", "small", wrap=True)
        self.influence = Ranked()
        side = QWidget()
        side.setMinimumWidth(190)
        side.setLayout(column(self.list, self.only, rule(), self.moment, self.moment_2, self.influence, gap=8))
        side.layout().setStretch(0, 4)
        side.layout().setStretch(5, 5)

        self.about = text("", "small", wrap=True)
        self.joint = chooser("The command that is drawn with its spread, and explained on the left", 160)
        self.joint.currentIndexChanged.connect(lambda _: self._draw())
        self.signal = chooser("Anything the robot reports", 160)
        self.signal.currentIndexChanged.connect(lambda _: self._draw())
        self.play = button("Play", clicked=self._play, tip="In real time")
        self.play.setCheckable(True)
        self.before = button("‹", clicked=lambda: self._jump(-1), tip="The surprise before")
        self.after = button("›", clicked=lambda: self._jump(1), tip="The next surprise")
        for b in (self.before, self.after):
            b.setFixedWidth(28)
            b.setStyleSheet("padding: 0;")
        self.time = Timeline()
        self.time.moved.connect(lambda _: self._explain())
        self.time.row_clicked.connect(self._row)
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.time)
        moving = row(self.play, text("Surprises", "muted"), self.before, self.after, None)
        chosen = row(self.joint, self.signal, None)
        chosen.setStretch(0, 1)
        chosen.setStretch(1, 1)
        chosen.setStretch(2, 0)
        self.bar = QWidget()
        self.bar.setLayout(row(moving, chosen))  # under each other if there is little room
        for box in (self.joint, self.signal):
            box.setMaximumWidth(210)
            box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.empty = text("", "muted", wrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main = QWidget()
        main.setLayout(column(self.about, self.bar, self.scroll, self.empty, gap=8))
        for i in (2, 3):
            main.layout().setStretch(i, 1)
        side.layout().setContentsMargins(0, 0, theme.GAP, 0)
        main.layout().setContentsMargins(theme.GAP, 0, 0, 0)
        main.setMinimumWidth(380)
        self.halves = QSplitter()  # the left side can be made smaller, or folded away
        self.halves.addWidget(side)
        self.halves.addWidget(main)
        self.halves.setHandleWidth(1)
        self.halves.setCollapsible(1, False)
        self.main, self.words = main, ("", "")
        main.installEventFilter(self)
        self.halves.setStretchFactor(1, 1)
        self.halves.setSizes([288, 1000])
        self.setLayout(column(self.halves, margins=(0, theme.GAP, 0, 0)))
        self.clock = QTimer(self, interval=40)
        self.clock.timeout.connect(self._tick)
        self._show_recording(None)

    def eventFilter(self, what, event) -> bool:
        if event.type() == QEvent.Type.Resize:  # of the right half
            self._arrange()
        return False

    def _arrange(self) -> None:
        narrow = self.main.width() < 640
        self.bar.layout().setDirection(QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight)
        self.about.setText(self.words[0] if narrow else "  ".join(self.words))  # the measures are in the list too
        self.about.setToolTip(self.words[1])

    # The run

    def show_run(self, run: RunData | None) -> None:
        self.run, self.chosen, self.recording, self._count = run, None, None, -1
        self.play.setChecked(False)
        self.clock.stop()
        self.refresh()

    def refresh(self) -> None:
        if self.run is None:
            self.model.beginResetModel()
            self.model.rows = []
            self.model.endResetModel()
            return self._show_recording(None)
        if len(self.run.episodes) != self._count:
            self._count = len(self.run.episodes)
            self._fill()

    def _fill(self) -> None:
        if self.run is None:
            return
        there = {p.name for p in self.run.recordings()}
        rows = []
        for e in reversed(self.run.episodes):
            recorded = e.get("recording") in there
            if recorded or not self.only.isChecked():
                rows.append(e if recorded else {k: v for k, v in e.items() if k != "recording"})
            if len(rows) == MOST:
                break
        columns = len(self.model.measures), len(self.model.rows)
        self.list.selectionModel().blockSignals(True)
        self.model.beginResetModel()
        self.model.rows, self.model.measures = rows, self.run.task.get("measures", [])
        self.model.endResetModel()
        if columns != (len(self.model.measures), len(rows)) or not columns[1]:
            m = self.list.fontMetrics()
            for k, wide in enumerate([68, 58, 84, 50] + [m.horizontalAdvance(x["name"]) + 14 for x in self.model.measures]):
                self.list.setColumnWidth(k, wide)
        numbers = [e["episode"] for e in rows]
        if self.chosen in numbers:
            self.list.selectRow(numbers.index(self.chosen))
        self.list.selectionModel().blockSignals(False)
        if self.chosen is None:
            first = next((k for k, e in enumerate(rows) if e.get("recording")), None)
            if first is None:
                self._show_recording(None)
            else:
                self.list.selectRow(first)

    def _clicked(self, now: QModelIndex, before: QModelIndex | None = None) -> None:
        if not now.isValid() or now.row() >= len(self.model.rows):
            return
        e = self.model.rows[now.row()]
        self.chosen = e["episode"]
        found = None
        if e.get("recording"):
            try:
                found = recording(self.run.folder / "recordings" / e["recording"], self.run)
            except (OSError, ValueError, KeyError):
                pass
        self._show_recording(found, e)

    # The episode

    def _show_recording(self, r: Steps | None, episode: dict | None = None) -> None:
        self.recording = r
        for w in (self.bar, self.scroll, self.influence):
            w.setVisible(r is not None)
        self.empty.setVisible(r is None)
        if episode:
            measures = "  ".join(f"{m['name']} {number(episode['measures'][m['name']])}{' ' + m['unit'] if m.get('unit') else ''}" for m in self.model.measures if episode.get("measures", {}).get(m["name"]) is not None)
            self.words = (f"Episode {episode['episode']:,} at update {episode.get('update', 0):,}{', walked by the teacher' if episode.get('teacher') else ''}: return {number(episode.get('return') or 0.0)}, {episode.get('ended') or 'time is up'}.", measures)
        else:
            self.words = ("", "")
        self._arrange()
        if r is None:
            self.moment.setText("")
            self.moment_2.setText("")
            self.empty.setText("Choose a run to see its episodes" if self.run is None else "This episode was not recorded step by step. The ones with a dot were." if episode else "No episode is recorded yet. Some of them are, while the agent learns.")
            return
        fill(self.joint, r.action_names)
        fill(self.signal, [brief(n) for n in r.signal_names] or ["no signals"])
        self.joint.setVisible(not r.discrete)
        self.policy = nearest_policy(self.run, r.version)
        if self.policy is not None and (self.policy.kind == "table" or self.policy.observation_names != r.observation_names):
            self.policy = None
        self.jumps = r.surprises()
        self.feet = contacts(r.signal_names, r.signals, r.observation_names, r.observations)
        self.time.view = (0.0, 1e9)
        self._draw(0)
        self._explain()

    def _draw(self, now: int | None = None) -> None:
        r = self.recording
        if r is None:
            return
        k = max(self.joint.currentIndex(), 0)
        self.time.chosen_rows["Commands"] = k
        tracks = tracks_of(r, self.feet, k, max(self.signal.currentIndex(), 0), self.jumps)
        self.time.show_tracks(tracks, r.dt, now, keep_view=True)
        if now is None:
            self._explain()

    def _row(self, track: str, k: int) -> None:
        if track == "Commands":
            self.joint.setCurrentIndex(k)

    def _explain(self) -> None:
        """The chosen moment in words, and what moved the joint."""
        r, t = self.recording, self.time.now
        if r is None:
            return
        s = float(r.surprise[t]) if r.known else 0.0
        size = float(np.std(r.surprise)) if r.known else 1.0
        self.moment.setText(f"At {t * r.dt:.2f} s")
        lines = [f"The critic expected {number(float(r.values[t]))}, and {number(float(r.came[t]))} came in the end."] if r.known else []
        if r.known:
            lines.append("This step went about as it expected." if abs(s) < size else f"This single step was {'better' if s > 0 else 'worse'} than it expected, by {number(abs(s))}.")
        if r.states[t] >= 0:
            labels = self.run.task.get("states", [])
            lines.append(f"State: {labels[int(r.states[t])] if int(r.states[t]) < len(labels) else int(r.states[t])}")
        if self.policy is None:
            self.influence.setVisible(False)
            return self.moment_2.setText("\n".join(lines))
        self.influence.setVisible(True)
        k = int(r.actions[t]) if r.discrete else max(self.joint.currentIndex(), 0)
        usual = self.policy.spread_seen
        lines.append(f"Below: how much each observation moves it by its usual change, with the policy of update {self.policy.version:,}.")
        self.moment_2.setText("\n".join(lines))
        names = [brief(n) for n in r.observation_names]
        x = r.observations[t]
        parts = [(f"Influence on {brief(r.action_names[k])}", names, self.policy.influence(x)[k] * usual)]
        value = self.policy.attention(x) * usual
        if value.any():
            parts.append(("Influence on the expected return", names, value))
        self.influence.show_values(*parts, own_scale=True)

    # Moving along

    def _jump(self, by: int) -> None:
        there = [t for t in self.jumps if (t > self.time.now if by > 0 else t < self.time.now)] if self.recording else []
        if there:
            self.time.go(there[0] if by > 0 else there[-1])

    def _play(self) -> None:
        if self.play.isChecked() and self.recording is not None:
            if self.time.now >= len(self.recording) - 1:
                self.time.go(0)
            self._rest = 0.0
            self.clock.start()
        else:
            self.clock.stop()

    def _tick(self) -> None:
        if self.recording is None or self.time.now >= len(self.recording) - 1:
            self.play.setChecked(False)
            return self.clock.stop()
        self._rest += 0.04 / self.recording.dt
        steps, self._rest = int(self._rest), self._rest % 1
        self.time.go(self.time.now + steps)
