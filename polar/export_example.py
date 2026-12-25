"""Uses a policy that was exported from POLAR. Needs only numpy.

    from policy import Policy
    p = Policy()                      # reads policy.json and weights.npz beside this file
    inputs = p.scale(values)          # what the robot reports, in the units and the order of "inputs" in policy.json
    action = p.act(inputs)            # -1..1 for each command, or the number of the chosen action
    commands = p.in_units(action)     # in the units of "commands" in policy.json

What has to happen between action and motor is written in README.md. Run this file to check that it gives the same answers as POLAR.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Policy:
    def __init__(self, folder=HERE):
        self.about = json.loads((Path(folder) / "policy.json").read_text(encoding="utf-8"))
        with np.load(Path(folder) / "weights.npz") as f:
            self.numbers = {name: f[name] for name in f.files}
        self.kind = self.about["kind"]

    def scale(self, values):
        """Values in the units of the robot become -1..1 (a little more if one is outside of its range)."""
        low, high = (np.array([i[k] for i in self.about["inputs"]]) for k in ("low", "high"))
        return np.clip(2 * (np.asarray(values, float) - low) / (high - low) - 1, -5, 5).astype(np.float32)

    def act(self, inputs=None, state=-1):
        """What POLAR does without exploration. `state`: only for a table, the number of the state."""
        if self.kind == "table":
            return int(self.numbers["p"][state].argmax())
        n = self.numbers
        x = (np.asarray(inputs, np.float32) - n["mean"]) / n["spread"]
        x = np.clip(x, -10, 10).astype(np.float32)
        last = self.about["layers"]
        for k in range(1, last + 1):
            x = x.dot(n[f"layer {k} weights"]) + n[f"layer {k} bias"]
            if k < last:
                x = np.tanh(x) if self.about["activation"] == "tanh" else np.maximum(x, 0)
        if self.kind == "categorical":
            return int(x.argmax())
        return np.tanh(x) if self.kind == "squashed" else x

    def in_units(self, action):
        """Cuts off at -1 and 1 and gives the units of the robot. Only for commands, not for choices."""
        low, high = (np.array([c[k] for c in self.about["commands"]]) for k in ("low", "high"))
        return low + (np.clip(action, -1, 1) + 1) / 2 * (high - low)


if __name__ == "__main__":
    policy = Policy()
    worst = 0.0
    for e in json.loads((HERE / "examples.json").read_text()):
        found = policy.act(e["inputs"], e["state"])
        worst = max(worst, float(np.abs(np.asarray(found, float) - np.asarray(e["action"], float)).max()))
    print(f"Largest difference from POLAR: {worst:.2g}")
    raise SystemExit(worst > 1e-5)
