"""The door for MCP: a socket that only this user can open. What comes in is done like something the person clicked, and can be seen in the window.

One line of JSON each way: {"do": name, "with": {...}} -> {"done": ...} or {"problem": "..."}.
"""

from __future__ import annotations

import fcntl
import json
import os
from functools import partial
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject
from PySide6.QtNetwork import QLocalServer, QLocalSocket

LONGEST = 4_000_000  # bytes in one line
Answer = Callable[[dict], None]
HOME = Path.home() / ".polar"


class Door(QObject):
    """`handle(name, given, answer)` runs in the window; it calls answer once, now or later. `open` is False if another window has the socket."""

    def __init__(self, path: Path, handle: Callable[[str, dict, Answer], None], parent: QObject | None = None):
        super().__init__(parent)
        self.path, self.handle, self.open, self.waiting = path, handle, False, {}
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.server.newConnection.connect(self._came)
        self.lock = None
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        lock = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held as long as the window lives, however it ends
        except BlockingIOError:
            os.close(lock)
            return
        self.lock = lock
        path.unlink(missing_ok=True)  # left over: whoever made it does not live any more
        self.open = self.server.listen(str(path))

    def close(self) -> None:
        if self.lock is None:
            return
        self.waiting.clear()
        self.server.close()
        self.path.unlink(missing_ok=True)
        os.close(self.lock)
        self.lock, self.open = None, False

    def _came(self) -> None:
        while socket := self.server.nextPendingConnection():
            socket.readyRead.connect(partial(self._read, socket))
            socket.disconnected.connect(partial(self._gone, socket))
            self.waiting[socket] = b""
            self._read(socket)

    def _gone(self, socket: QLocalSocket) -> None:
        if self.waiting.pop(socket, None) is not None:
            socket.deleteLater()

    def _read(self, socket: QLocalSocket) -> None:
        if socket not in self.waiting:
            return
        data = self.waiting[socket] + bytes(socket.readAll())
        *lines, rest = data.split(b"\n")
        self.waiting[socket] = rest
        if len(rest) > LONGEST:
            self._answer(socket, {"problem": "The message is too long."})
            socket.disconnectFromServer()
            return
        for line in lines:
            if line.strip():
                self._do(partial(self._answer, socket), line)

    def _do(self, answer: Answer, line: bytes) -> None:
        try:
            message = json.loads(line)
            name, given = message["do"], message.get("with") or {}
            if not isinstance(name, str) or not isinstance(given, dict):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            answer({"problem": 'This is not a command. It looks like this: {"do": "status", "with": {}}'})
            return
        try:
            self.handle(name, given, answer)
        except Exception as e:  # noqa: BLE001 - whoever asked has to hear about it
            answer({"problem": str(e) or type(e).__name__})

    def _answer(self, socket: QLocalSocket, what: dict[str, Any]) -> None:
        if socket in self.waiting:
            socket.write(json.dumps(what, ensure_ascii=False, default=str).encode() + b"\n")
            socket.flush()
