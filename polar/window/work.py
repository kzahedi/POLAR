"""Long work away from the window, so that it never waits."""

from __future__ import annotations

import threading
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, Signal, Slot
from shiboken6 import isValid


class _Relay(QObject):
    """Lives in the thread of the window and brings results there."""

    came = Signal(object, object, object)

    def __init__(self) -> None:
        super().__init__()
        self.came.connect(self.deliver, Qt.ConnectionType.QueuedConnection)

    @Slot(object, object, object)
    def deliver(self, owner: QObject | None, call: Callable, value: Any) -> None:
        if owner is None or isValid(owner):
            call(value)


_relay: _Relay | None = None


def background(owner: QObject | None, work: Callable[[], Any], then: Callable[[Any], None] | None = None, failed: Callable[[str], None] | None = None) -> None:
    """Runs work() in a thread of its own, then then(result) or failed(message) in the window. Nothing is called if the owner is gone by then."""
    global _relay
    if _relay is None or not isValid(_relay):
        _relay = _Relay()
    relay = _relay

    def run() -> None:
        call, value = then, None
        try:
            value = work()
        except Exception as e:  # noqa: BLE001 - whatever went wrong is told to the person
            call, value = failed, str(e) or type(e).__name__
        if call is not None and isValid(relay):
            relay.came.emit(owner, call, value)

    threading.Thread(target=run, daemon=True).start()
