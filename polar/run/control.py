"""The control socket of a run: one line of JSON each way."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import socket
import stat
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polar.run.folder import Problem

LONGEST = 100  # characters; macOS allows 103 for the path of a socket


def socket_folder() -> Path:
    """A folder that only this user can open, with a short path."""
    folder = Path(tempfile.gettempdir()) / f"polar-{os.getuid()}"
    if len(str(folder)) > LONGEST - 20:
        folder = Path("/tmp") / f"polar-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != os.getuid() or found.st_mode & 0o077:
        raise Problem(f"The folder {folder} for the connections is not safe: it must belong to you and only you may open it")
    return folder


def socket_path(run: Path) -> Path:
    return socket_folder() / f"{hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:12]}.sock"


def read_line(connection: socket.socket, most: int = 64_000_000) -> bytes:
    data = bytearray()
    while not data.endswith(b"\n"):
        more = connection.recv(65536)
        if not more:
            break
        data += more
        if len(data) > most:
            raise Problem("The message is too long")
    return bytes(data)


def ask(path: str | Path, do: str, given: dict | None = None, seconds: float = 120.0) -> Any:
    """Sends one command to a socket and returns what comes back under "done"."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(seconds)
        try:
            s.connect(str(path))
            s.sendall(json.dumps({"do": do, "with": given or {}}).encode() + b"\n")
            line = read_line(s)
        except TimeoutError:
            raise Problem(f'No answer to "{do}" within {seconds:.0f} seconds') from None
        except OSError as e:
            raise Problem(f'"{do}" did not get through: {e.strerror or e}') from None
    if not line:
        raise Problem(f'The other side ended before it answered "{do}"')
    answer = json.loads(line)
    if "problem" in answer:
        raise Problem(answer["problem"])
    return answer.get("done")


@dataclass
class Request:
    """A command that waits for its answer."""

    do: str
    given: dict
    answers: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)

    def done(self, value: Any = True) -> None:
        self.answers.put({"done": value})

    def problem(self, text: str) -> None:
        self.answers.put({"problem": text})


class Control:
    """Listens on the socket and puts the commands into `requests`. `wake` is a connection that becomes readable when there is one."""

    def __init__(self, path: Path):
        self.path, self.requests = path, queue.SimpleQueue()
        self.wake, self._bell = socket.socketpair()
        self._serving: list[threading.Thread] = []
        self.wake.setblocking(False)
        path.unlink(missing_ok=True)
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.bind(str(path))
        os.chmod(path, 0o600)
        self._socket.listen(16)
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        while True:
            try:
                connection, _ = self._socket.accept()
            except OSError:
                return
            thread = threading.Thread(target=self._serve, args=(connection,), daemon=True)
            self._serving = [t for t in self._serving if t.is_alive()] + [thread]
            thread.start()

    def _serve(self, connection: socket.socket) -> None:
        with connection:
            try:
                connection.settimeout(10)
                line = read_line(connection)
                connection.settimeout(None)
                if not line:
                    return
                message = json.loads(line)
                request = Request(str(message["do"]), dict(message.get("with") or {}))
                if request.do == "ping":  # answered at once, also while the learner calculates
                    answer = {"done": "here"}
                else:
                    self.requests.put(request)
                    self.ring()
                    answer = request.answers.get()
            except (ValueError, KeyError, TypeError, AttributeError):
                answer = {"problem": 'That is not a command. It looks like this: {"do": "ping", "with": {}}'}
            except (OSError, Problem):
                return
            try:
                connection.sendall(json.dumps(answer).encode() + b"\n")
            except OSError:
                pass  # nobody waits any more

    def ring(self) -> None:
        self._bell.send(b"!")

    def waiting(self) -> list[Request]:
        """All commands that came in since the last time."""
        try:
            while self.wake.recv(4096):
                pass
        except BlockingIOError:
            pass
        found = []
        while not self.requests.empty():
            found.append(self.requests.get())
        return found

    def close(self) -> None:
        self.path.unlink(missing_ok=True)
        self._socket.close()
        for request in self.waiting():
            request.problem("The run has just ended")
        for thread in self._serving:  # so that the last answers get out
            thread.join(1)
