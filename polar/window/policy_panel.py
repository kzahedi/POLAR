"""What the agent has learned: its network with weights, or its table p(a|s), for any saved policy. And how well it does in a test."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QComboBox, QLineEdit, QScrollArea, QSlider, QStackedWidget, QWidget

from polar.policy import Policy
from polar.rundata import RunData

from . import theme
from .view_map import MapView
from .view_matrix import Histogram, MatrixView
from .view_model import Saved, Steps, recording, saved
from .view_network import NetworkView
from .view_parts import Ranked, brief
from .view_table import TableView
from .view_trial import TrialView
from .widgets import Segments, button, column, row, text

NEAR_ZERO = 0.01  # of the largest weight of the layer
SIDE = 236
NARROW = 800  # pixels


def chooser(tip: str, width: int = 150) -> QComboBox:
    box = QComboBox()
    box.setMinimumWidth(width)
    box.setMaxVisibleItems(24)
    box.setToolTip(tip)
    return box


def fill(box: QComboBox, words: list[str], keep: str | None = None) -> None:
    """New choices without a word to anybody, and the old choice if it is still there."""
    if [box.itemText(i) for i in range(box.count())] == words:
        return
    now = keep or box.currentText()
    box.blockSignals(True)
    box.clear()
    box.addItems(words)
    box.setCurrentIndex(max(box.findText(now), 0) if words else -1)
    box.blockSignals(False)


class PolicyPanel(QWidget):
    title = "Policy"

    def __init__(self, actions=None):
        super().__init__()
        self.actions = actions
        self.run: RunData | None = None
        self.policy: Policy | None = None
        self.other: Policy | None = None
        self.choices: list[Saved] = []
        self.recording: Steps | None = None
        self._seen: tuple = ()
        self._known: dict[str, tuple[float, Policy]] = {}

        self.which = chooser("Newest follows the learning", 140)
        self.which.currentIndexChanged.connect(lambda _: self._load())
        self.against = chooser("Shows how the weights changed since then", 140)
        self.against.currentIndexChanged.connect(lambda _: self._load())
        self.what = Segments([("look", "Look"), ("test", "Test")], "look")
        self.save_as = button("Export", clicked=self._export, tip="Makes a folder with this policy for use without POLAR: numbers, names, ranges, and an example that needs only numpy")
        self.net = Segments([("policy", "Policy"), ("critic", "Critic")], "policy")
        self.kind = Segments([("structure", "Structure"), ("weights", "Weights"), ("map", "Map")], "structure")
        self.numbers = Segments([("p", "p(a|s)"), ("q", "Q(s, a)")], "p")
        for s in (self.what, self.net, self.kind, self.numbers):
            s.changed.connect(lambda _: self._show())
            s.setMinimumWidth(s.sizeHint().width())
        self.search = QLineEdit(placeholderText="Search the states")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(240)
        self.since = text("Change since", "muted")
        self.about = text("", "small", wrap=True)
        self.pages, self.sides = QStackedWidget(), []
        self.empty = text("Choose a run", "muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for page in (self.empty, self._structure_page(), self._weights_page(), self._map_page(), self._table_page(), self._test_page()):
            self.pages.addWidget(page)
        top = row(self.which, self.what, self.kind, self.net, self.numbers, self.search, None, gap=theme.GAP)
        second = row(self.about, self.since, self.against, self.save_as, gap=theme.GAP)
        second.setStretch(0, 1)
        self.setLayout(column(top, second, self.pages, gap=8, margins=(0, theme.GAP, 0, 0)))
        self.layout().setStretch(2, 1)
        self._bar(False, False)

    def resizeEvent(self, event) -> None:
        """In a narrow window the network gets all the room; the values stand next to the names anyway."""
        super().resizeEvent(event)
        for side in self.sides:
            side.setVisible(self.width() >= NARROW)

    # The pages

    def _structure_page(self) -> QWidget:
        page = QWidget()
        self.network = NetworkView()
        self.network.selected.connect(lambda *_: self._details())
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.network)
        self.share = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=100, value=43)
        self.share_text = text("", "small")
        self._later = QTimer(self, singleShot=True, interval=25)
        self._later.timeout.connect(self._share)
        self.share.valueChanged.connect(lambda _: self._later.start())
        self.detail_title = text("", "strong", wrap=True)
        self.detail_text = text("", "small", wrap=True)
        self.details = Ranked()
        self.histogram = Histogram()
        side = QWidget()
        side.setFixedWidth(SIDE)
        side.setLayout(column(self.detail_title, self.detail_text, self.details, None, self.histogram, gap=8))
        self.sides.append(side)
        self.share.setFixedWidth(160)
        page.setLayout(column(row(self.share_text, self.share, None, gap=theme.GAP), row(scroll, side, gap=theme.GAP + 4), gap=8))
        page.layout().itemAt(1).layout().setStretch(0, 1)
        page.layout().setStretch(1, 1)
        return page

    def _weights_page(self) -> QWidget:
        page = QWidget()
        self.layer = chooser("Which weights", 210)
        self.layer.currentIndexChanged.connect(lambda _: self._matrix())
        self.matrix = MatrixView()
        scroll = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        scroll.setWidget(self.matrix)
        self.histogram_2 = Histogram()
        self.histogram_2.setMaximumHeight(230)
        side = QWidget()
        side.setFixedWidth(SIDE)
        self.layer_text = text("", "small", wrap=True)
        side.setLayout(column(self.layer, self.layer_text, text("How often each size occurs", "strong"), self.histogram_2, None, gap=8))
        page.setLayout(row(scroll, side, gap=theme.GAP + 4))
        page.layout().setStretch(0, 1)
        return page

    def _map_page(self) -> QWidget:
        page = QWidget()
        self.map = MapView()
        self.map_x, self.map_y, self.map_action = chooser("From left to right", 100), chooser("From bottom to top", 100), chooser("", 100)
        self.map_episode = chooser("An episode that was recorded", 100)
        self.moment = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=0)
        self.moment_text = text("", "small", wrap=True)
        for box in (self.map_x, self.map_y, self.map_action):
            box.currentIndexChanged.connect(lambda _: self._draw_map())
        self.map_episode.currentIndexChanged.connect(lambda _: self._pick_episode())
        self._map_later = QTimer(self, singleShot=True, interval=20)
        self._map_later.timeout.connect(self._draw_map)
        self.moment.valueChanged.connect(lambda _: self._map_later.start())
        side = QWidget()
        side.setFixedWidth(SIDE)
        side.setLayout(column(
            text("Left to right", "small"), self.map_x, text("Bottom to top", "small"), self.map_y, text("Command", "small"), self.map_action,
            text("Everything else stays as in", "small"), self.map_episode, self.moment, self.moment_text,
            button("The two that matter most here", clicked=self._most_important, tip="The two observations to which the critic reacts most at this moment"), None, gap=6))
        page.setLayout(row(self.map, side, gap=theme.GAP + 4))
        page.layout().setStretch(0, 1)
        return page

    def _table_page(self) -> QWidget:
        page = QWidget()
        self.table = TableView()
        self.search.textChanged.connect(self.table.search)
        page.setLayout(column(self.table))
        return page

    def _test_page(self) -> QWidget:
        self.tests = TrialView(self.actions)
        return self.tests

    def _export(self) -> None:
        file = self._path(self.which)
        if file and self.run:
            self.actions.do(self, "export_policy", lambda found: self.actions.tell(f"Update {found['update']:,} is in the folder {found['folder']}"), run=str(self.run.folder), policy=file.stem)

    # The run

    def show_run(self, run: RunData | None) -> None:
        self.run, self.policy, self.other, self.recording, self._known, self._seen = run, None, None, None, {}, ()
        self.which.blockSignals(True)
        self.which.setCurrentIndex(0)
        self.which.blockSignals(False)
        self.against.setCurrentIndex(0)
        self.tests.show_run(run)
        self.refresh()

    def refresh(self) -> None:
        self.choices = saved(self.run)
        names = [c.name for c in self.choices]
        fill(self.which, names)
        fill(self.against, ["nothing"] + [n for n in names if n != "Newest"])
        self._load()

    def _path(self, box: QComboBox):
        return next((c.path for c in self.choices if c.name == box.currentText()), None)

    def _read(self, path) -> tuple[float, Policy] | None:
        """From the file if it is new."""
        try:
            time = path.stat().st_mtime
            if self._known.get(str(path), (None,))[0] != time:
                self._known[str(path)] = (time, Policy.load(path))
            if len(self._known) > 12:
                self._known.pop(next(iter(self._known)))
            return self._known.get(str(path)) or (time, Policy.load(path))
        except (OSError, ValueError, KeyError):  # thinned out, or not a policy
            return None

    def _load(self) -> None:
        one, two = self._path(self.which), self._path(self.against)
        now = self._read(one) if one else None
        before = self._read(two) if two else None
        seen = (str(one), now and now[0], str(two), before and before[0])
        if seen == self._seen:
            return
        self.tests.show_policy(one.stem if now else "")
        self._seen, self.policy, self.other = seen, now and now[1], before and before[1]
        self._show()

    # Drawing

    def _bar(self, network: bool, table: bool, test: bool = False) -> None:
        for w, on in ((self.which, network or table), (self.kind, network), (self.net, network and self.kind.value != "map"), (self.numbers, table), (self.search, table),
                      (self.since, network or table), (self.against, network or table), (self.about, network or table)):
            w.setVisible(on)
        self.what.setVisible(network or table or test)
        self.save_as.setVisible((network or table or test) and self.actions is not None)
        if test:
            self.which.setVisible(True)
            self.about.setVisible(True)
        for w in (self.since, self.against):
            w.setVisible((network and self.kind.value != "map") or table)

    def _show(self) -> None:
        p = self.policy
        if p is None:
            self._bar(False, False)
            self.empty.setText("Choose a run to see its policy" if self.run is None else "No policy is saved yet. The first one appears here by itself.")
            return self.pages.setCurrentIndex(0)
        if self.what.value == "test":
            self._bar(False, False, True)
            self.about.setText(f"Update {p.version:,}.  The policy acts without random tries, always from the same starts. The run learns nothing from it.")
            self.about.setToolTip("")
            return self.pages.setCurrentIndex(5)
        if p.kind == "table":
            self._bar(False, True)
            self.pages.setCurrentIndex(4)
            return self._show_table()
        self._bar(True, False)
        self._prepare()
        self.pages.setCurrentIndex(["structure", "weights", "map"].index(self.kind.value) + 1)
        if self.kind.value == "structure":
            self.network.show_network(self.weights, self.inputs, self.outputs, self.last_word, self.order_by)
            self._share()
            self.histogram.show_weights(self.named, 0 if self.other else NEAR_ZERO * self.largest)
            self._details()
        elif self.kind.value == "weights":
            fill(self.layer, [n for n, _ in self.named])
            self.histogram_2.show_weights(self.named, 0 if self.other else NEAR_ZERO * self.largest)
            self._matrix()
        else:
            self._prepare_map()

    def _layers(self, p: Policy) -> list:
        return p.critic_layers() if self.net.value == "critic" and self.kind.value != "map" else p.layers()

    def _prepare(self) -> None:
        """The weights to show, or how they changed."""
        p = self.policy
        critic = self._layers(p) is p.critic_layers()
        self.layers = self._layers(p)
        self.inputs = p.critic_input_names() if critic else p.observation_names
        self.outputs = ["expected return"] if critic else p.action_names
        self.last_word = "value" if critic else "actions" if p.kind == "categorical" else "commands"
        weights = [w for w, _ in self.layers]
        self.weights, self.order_by, words = weights, None, ""
        if self.other is not None:
            before = [w for w, _ in self._layers(self.other)] if self.other.kind != "table" else []
            if [w.shape for w in before] == [w.shape for w in weights]:
                self.weights = [w - b for w, b in zip(weights, before)]
                self.order_by = weights
                much = np.sqrt(sum(float((d ** 2).sum()) for d in self.weights) / max(sum(float((b ** 2).sum()) for b in before), 1e-12))
                words = f"Shown is the change since {self.against.currentText().lower()}: {much:.1%} of the size of the weights."
            else:
                words = "The other policy has a network of another size, so there is no change to show."
        self.largest = max((float(np.abs(w).max(initial=0)) for w in weights), default=1.0)
        sizes = [w.shape[1] for w in weights[:-1]]
        count = sum(w.size for w in weights)
        zero = sum(int((np.abs(w) < NEAR_ZERO * np.abs(w).max(initial=1e-9)).sum()) for w in weights)
        names = ["Observations"] + [f"Layer {k + 1}" for k in range(len(sizes))] + [self.last_word.capitalize()]
        self.named = [(f"{a} → {b.lower()}", w) for a, b, w in zip(names, names[1:], self.weights)]
        self.about.setText(f"Update {p.version:,}.  {len(self.inputs)} inputs, {' + '.join(map(str, sizes)) or 'no'} neurons, {len(self.outputs)} {self.last_word}.  "
                           f"{count:,} weights, {zero / max(count, 1):.0%} near zero.  {words}")
        self.about.setToolTip("Near zero: less than a hundredth of the largest weight of the same layer")

    def _share(self) -> None:
        share = 0.002 * 500 ** (self.share.value() / 100)
        self.network.set_share(share)
        shown, all_ = self.network.shown(), sum(w.size for w in self.network.weights)
        self.share_text.setText(f"All {all_:,} connections" if share >= 0.999 else f"The strongest {share:.1%} of each large layer, {shown:,} of {all_:,} connections")

    def _details(self) -> None:
        layer, i = self.network.choice
        chosen = layer >= 0
        self.details.setVisible(chosen)
        self.histogram.setVisible(True)
        if not chosen:
            changed = self.other is not None and self.order_by is not None
            self.detail_title.setText("What changed" if changed else "How to read it")
            self.detail_text.setText(
                f"<span style='color:{theme.POSITIVE}'>Blue</span> connections {'became larger' if changed else 'pass on the same sign'}, <span style='color:{theme.NEGATIVE}'>red</span> ones "
                f"{'became smaller' if changed else 'turn it round'}. Thick is strong.<br><br>Neurons stand near what they listen to. Grey bars show how strongly an observation is used and how strongly a command is driven."
                "<br><br>Click an observation, a neuron or a command to see all its connections.")
            self.side_stretch(False)
            return
        self.side_stretch(True)
        self.detail_title.setText(self.network.name(layer, i)[:1].upper() + self.network.name(layer, i)[1:])
        self.detail_text.setText(f"Bias {float(self.layers[layer - 1][1][i]):+.3f}".replace("-", "−") if layer > 0 and self.order_by is None else "")
        self.detail_text.setVisible(bool(self.detail_text.text()))
        parts = []
        if layer > 0:
            w = self.weights[layer - 1][:, i]
            parts.append(("Listens to", [brief(self.network.name(layer - 1, k)) for k in range(len(w))], w))
        if layer < len(self.weights):
            w = self.weights[layer][i]
            parts.append(("Acts on", [brief(self.network.name(layer + 1, k)) for k in range(len(w))], w))
        self.details.show_values(*parts)

    def side_stretch(self, chosen: bool) -> None:
        self.detail_text.setVisible(True)
        side = self.details.parentWidget().layout()
        side.setStretch(2, 1 if chosen else 0)
        side.setStretch(3, 0 if chosen else 1)
        self.histogram.setFixedHeight(130 if chosen else 190)

    def _matrix(self) -> None:
        k = self.layer.currentIndex()
        if not 0 <= k < len(self.weights):
            return
        w, last = self.weights[k], k == len(self.weights) - 1
        neurons = lambda n, layer: [f"{layer}.{i + 1}" for i in range(n)]
        if last and k > 0:  # names always stand on the left
            self.matrix.show_values(w.T, self.outputs, neurons(w.shape[0], k), column_word="neuron", arrow=" ← ")
        else:
            rows = self.inputs if k == 0 else [f"neuron {n}" for n in neurons(w.shape[0], k)]
            self.matrix.show_values(w, rows, self.outputs if last else neurons(w.shape[1], k + 1), column_word="" if last else "neuron", arrow=" → ")
        zero = float((np.abs(w) < NEAR_ZERO * np.abs(w).max(initial=1e-9)).mean())
        self.layer_text.setText(f"{w.size:,} weights from {number_words(w.min())} to {number_words(w.max())}, {zero:.0%} near zero")

    # The map

    def _prepare_map(self) -> None:
        p = self.policy
        fill(self.map_x, p.observation_names)
        fill(self.map_y, p.observation_names)
        fill(self.map_action, p.action_names)
        files = self.run.recordings()[::-1] if self.run else []
        self._files = {f"Episode {int(f.stem):,}" if f.stem.isdigit() else f.stem: f for f in files}
        fill(self.map_episode, list(self._files) or ["the usual values"])
        new = self.recording is None
        if new:
            self._pick_episode(draw=False)
        if self.map_x.currentIndex() == self.map_y.currentIndex():
            return self._most_important()
        self._draw_map()

    def _pick_episode(self, draw: bool = True) -> None:
        file = getattr(self, "_files", {}).get(self.map_episode.currentText())
        self.recording = None
        if file and self.run:
            try:
                self.recording = recording(file, self.run)
            except (OSError, ValueError, KeyError):
                pass
        if self.recording is not None and self.recording.observations.shape[1] != len(self.policy.observation_names):
            self.recording = None
        self.moment.blockSignals(True)
        self.moment.setRange(0, max(len(self.recording) - 1, 0) if self.recording else 0)
        self.moment.setValue(self.moment.maximum() // 3)
        self.moment.blockSignals(False)
        self.moment.setEnabled(self.recording is not None)
        if draw:
            self._draw_map()

    def _held(self) -> np.ndarray:
        return self.recording.observations[self.moment.value()] if self.recording else self.policy.mean_seen

    def _most_important(self) -> None:
        if self.policy is None:
            return
        size = np.abs(self.policy.attention(self._held())) * self.policy.spread_seen
        if not size.any():
            size = np.abs(self.policy.influence(self._held())).sum(0) * self.policy.spread_seen
        best = np.argsort(-size)[:2]
        for box, i in zip((self.map_x, self.map_y), best if len(best) == 2 else (0, 0)):
            box.blockSignals(True)
            box.setCurrentIndex(int(i))
            box.blockSignals(False)
        self._draw_map()

    def _draw_map(self) -> None:
        p = self.policy
        if p is None or p.kind == "table" or self.map_x.currentIndex() < 0:
            return
        channels = self.run.task.get("observations", []) if self.run else []
        if [c["name"] for c in channels] != p.observation_names:
            channels = [{"name": n, "low": -1, "high": 1} for n in p.observation_names]
        r = self.recording
        self.map.show_map(p, self._held(), self.map_x.currentIndex(), self.map_y.currentIndex(), self.map_action.currentIndex(), channels, self.map_action.currentText(), r.observations if r else None)
        self.moment_text.setText((f"At {self.moment.value() * r.dt:.2f} s, the circle. " if r else "No episode is recorded yet, so the others keep their mean. ") + ("Dots: where the robot was in this episode. Far from them the map is a guess." if r else ""))

    # The table

    def _show_table(self) -> None:
        p, q = self.policy, self.numbers.value == "q"
        values, words = p.q() if q else p.table(), ""
        if self.other is not None and self.other.kind == "table" and self.other.table().shape == p.table().shape:
            before = self.other.q() if q else self.other.table()
            values = values - before
            words = f"  Shown is the change since {self.against.currentText().lower()}."
        visits = p.visits().sum(1)
        self.table.show_table(values, p.state_names, p.action_names, visits, q or bool(words))
        never = int((visits == 0).sum())
        kind = "Q(s, a) is the return expected after this action." if q else "Each row adds up to 1."
        self.about.setText(f"Update {p.version:,}.  {len(p.state_names):,} states, {len(p.action_names)} actions, {int(visits.sum()):,} visits.  "
                           f"{f'{never:,} states were never visited and are faded.' if never else ''}  {words or kind}")
        self.about.setToolTip("Click a heading to sort")


def number_words(v: float) -> str:
    return f"{v:.2f}".replace("-", "−")
