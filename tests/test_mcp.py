import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from polar.commands import Commands
from polar.mcp import TOOLS
from polar.run.control import read_line
from stubs import kill_all, wait_for

PNG = base64.b64encode(b"\x89PNG" + bytes(300)).decode()


class Client:
    """Claude's side: starts `polar mcp` and speaks with it."""

    def __init__(self, home: Path):
        self.process = subprocess.Popen([sys.executable, "-m", "polar", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=os.environ | {"HOME": str(home)})
        self.number = 0

    def send(self, message) -> None:
        self.process.stdin.write((message if isinstance(message, str) else json.dumps(message)) + "\n")
        self.process.stdin.flush()

    def answer(self) -> dict:
        return json.loads(self.process.stdout.readline())

    def ask(self, method: str, **given) -> dict:
        self.number += 1
        self.send({"jsonrpc": "2.0", "id": self.number, "method": method, "params": given})
        answer = self.answer()
        assert answer["id"] == self.number
        return answer

    def tool(self, tool: str, /, **given):
        result = self.ask("tools/call", name=tool, arguments=given)["result"]
        text = result["content"][0].get("text")
        return (result["isError"], text) if result["isError"] else json.loads(text) if text else result["content"][0]


@pytest.fixture
def home():
    folder = Path(tempfile.mkdtemp(prefix="polar"))  # short, because of the path of the socket
    (folder / ".polar").mkdir()
    yield folder
    kill_all(Commands(folder / "POLAR" / "runs"))
    shutil.rmtree(folder)


@pytest.fixture
def claude(home):
    client = Client(home)
    yield client
    client.process.stdin.close()
    assert client.process.wait(20) == 0  # it ends by itself when Claude is gone


@pytest.mark.parametrize("asked, gets", [("2025-06-18", "2025-06-18"), ("2025-03-26", "2025-03-26"), ("2024-11-05", "2024-11-05"), ("1999-01-01", "2025-06-18")])
def test_greeting(claude, asked, gets):
    r = claude.ask("initialize", protocolVersion=asked, capabilities={}, clientInfo={"name": "test", "version": "1"})["result"]
    assert r["protocolVersion"] == gets and r["serverInfo"]["name"] == "polar" and "tools" in r["capabilities"] and r["instructions"]


def test_protocol(claude):
    claude.send({"jsonrpc": "2.0", "method": "notifications/initialized"})  # no answer
    assert claude.ask("ping")["result"] == {}
    tools = {t["name"]: t for t in claude.ask("tools/list")["result"]["tools"]}
    assert set(tools) == set(TOOLS) >= {"status", "tasks", "methods", "new_run", "start", "pause", "continue", "stop", "settings", "change_settings", "metrics", "episodes", "policies", "policy", "test_policy", "log", "show", "picture"}
    assert all(t["description"] and t["inputSchema"]["type"] == "object" and "command" not in t for t in tools.values())
    assert claude.ask("dance")["error"]["code"] == -32601
    assert claude.ask("tools/call", name="dance")["error"]["code"] == -32602
    claude.send("{nonsense")
    assert claude.answer()["error"]["code"] == -32700
    claude.send([{"jsonrpc": "2.0", "id": "a", "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"}, {"jsonrpc": "2.0", "id": "b", "method": "ping"}])
    assert [a["id"] for a in claude.answer()] == ["a", "b"]


def test_a_whole_run_without_the_window(claude, home):
    assert claude.tool("status") == {"folder": str(home / "POLAR" / "runs"), "runs": []}
    assert claude.tool("tasks", task="pole")["name"]
    made = claude.tool("new_run", task="pole", name="r", settings={"steps_per_update": 2000}, simulators=1)
    assert made["state"] == "stopped"
    assert claude.tool("start", run="r")["state"] == "running"
    assert claude.tool("change_settings", simulators=2, rewards={"balanced": 2}, why="faster")["what"]["simulators"] == [1, 2]
    assert claude.tool("change_settings", rewards={"forwards": 1}, why="x") == (True, 'There is no reward term "forwards"; there are: balanced, away from the middle')
    assert claude.tool("change_settings", simulators=1) == (True, '"change_settings" needs "why"')
    assert claude.tool("stop", when=1)[1].startswith('"stop" does not know "when"')
    wait_for(lambda: claude.tool("status", run="r")["update"] >= 3)
    assert claude.tool("test_policy", policy="last", episodes=2)["mean"]["return"] > 0
    kept = claude.tool("policy_tests")
    assert kept["going_on"] is None and [(t["by"], t["policy"]) for t in kept["tests"]] == [("claude", "last")]
    assert claude.tool("cancel_test") == {"run": "r", "cancelled": False}
    assert claude.tool("test_series", condition="friction")[1].startswith('There is no condition "friction" for this task')
    exported = claude.tool("export_policy", policy="last")
    assert Path(exported["folder"]).parent == (home / "POLAR" / "exports").resolve() and "policy.py" in exported["files"]
    assert len(claude.tool("metrics", names=["return"], points=2)["values"]["return"]) == 2
    assert claude.tool("policy")["layers"]
    changed = claude.tool("log")["changes"]
    assert [(x["by"], x["why"]) for x in changed] == [("claude", "faster")]
    assert claude.tool("pause")["state"] == "paused" and claude.tool("continue")["state"] == "running"
    assert claude.tool("stop")["state"] == "stopped"
    assert claude.tool("picture") == (True, "The window of POLAR is not open. Ask the person to open it with: polar")


def test_goes_through_the_window_if_it_is_open(claude, home):
    asked = []
    door = socket.socket(socket.AF_UNIX)
    door.bind(str(home / ".polar" / "window.sock"))
    door.listen()

    def window():
        while True:
            try:
                connection, _ = door.accept()
            except OSError:
                return
            with connection:
                if line := read_line(connection):
                    asked.append(json.loads(line))
                    do = asked[-1]["do"]
                    answer = {"done": {"picture": PNG, "run": "", "tab": "Learn"}} if do == "picture" else {"problem": "No such tab"} if do == "show" else {"done": {"ok": 1}}
                    connection.sendall(json.dumps(answer).encode() + b"\n")

    threading.Thread(target=window, daemon=True).start()
    assert claude.tool("change_settings", simulators=2, why="w") == {"ok": 1}
    assert asked[-1] == {"do": "change", "with": {"simulators": 2, "why": "w", "by": "claude"}}
    assert claude.tool("picture") == {"type": "image", "data": PNG, "mimeType": "image/png"}
    assert claude.tool("show", tab="Policies") == (True, "No such tab")
    claude.tool("tasks", task="pole")
    assert asked[-1] == {"do": "task", "with": {"task": "pole"}}
    door.close()  # the window was killed, its file is still there
    assert claude.tool("status")["runs"] == []
