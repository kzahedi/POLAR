"""python -m polar.fake <folder> [--grow]: a run with invented numbers, to work on the window without a robot. --grow adds an update every second."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

LEGS = [f"{pair} {side}" for pair in ("front", "centre", "rear") for side in ("left", "right")]
JOINTS = ["Fe-Ma 1", "Fe-Ma 2", "Fe-Ti", "Ti-Ta"]
OBSERVATIONS = [f"sensor {l} {j}" for l in LEGS for j in JOINTS] + [f"contact {l}" for l in LEGS] + ["clock sine", "clock cosine"]
ACTIONS = [f"{l} {j}" for l in LEGS for j in JOINTS]
REWARDS = [("forward", 1.0), ("sliding feet", -0.5), ("rocking body", -0.2), ("jerky joints", -0.05)]
MEASURES = [("Step length", 0, 3, "m", (2.2, None)), ("Slipping", 0, 1, "", (None, 0.2)), ("Tripod", 0, 1, "", (0.5, 0.85)), ("Feet on the ground", 0, 1, "", (0.5, None)), ("Unevenness", 0, 0.6, "", (None, 0.1)), ("Speed", 0, 1, "m/s", (0.35, None))]
METRICS = [("loss: policy", "Loss"), ("loss: value", "Loss"), ("loss: entropy", "Loss"), ("KL", "Policy"), ("clipped", "Policy"), ("entropy", "Policy"), ("explained variance", "Critic"), ("gradient", "Gradients")]


def make(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("policies", "recordings"):
        (folder / name).mkdir(exist_ok=True)
    write = lambda name, value: (folder / f"{name}.json").write_text(json.dumps(value, indent=1))
    write("config", {"format": "polar-run", "version": 1, "created": datetime.now().isoformat(timespec="seconds"), "task": {"file": "svenja", "settings": {}}, "method": {"name": "PPO", "settings": {"learning_rate": 3e-4, "steps_per_update": 8000}}, "losses": {"policy": {"weight": 1.0, "on": True}, "value": {"weight": 0.5, "on": True}, "entropy": {"weight": 0.001, "on": True}}, "rewards": dict(REWARDS), "simulators": 2, "seed": 1, "until": 10_000_000, "options": {"solver_iterations": 125}})
    write("task", {"name": "Svenja walks", "observations": [{"name": n, "low": -1, "high": 1, "unit": ""} for n in OBSERVATIONS], "actions": [{"name": n, "low": -1, "high": 1, "unit": ""} for n in ACTIONS], "discrete": False, "states": [], "rewards": [{"name": n, "weight": w, "text": "", "on": True} for n, w in REWARDS], "measures": [{"name": n, "low": a, "high": b, "unit": u, "goal": list(g), "text": ""} for n, a, b, u, g in MEASURES], "ends": ["fell", "turned round"], "discount": 0.99, "steps_per_second": 50, "physics_per_second": 200, "solver_iterations": 125, "robot_solver_iterations": 250, "max_steps": 1000, "settings": [], "has_teacher": True, "uses_yars": True, "text": "Invented numbers"})
    write("method", {"name": "PPO", "text": "Small safe steps", "settings": [{"name": "learning_rate", "kind": "number", "standard": 3e-4, "text": "Size of the steps", "low": 1e-6, "high": 1e-2, "choices": [], "unit": "", "live": True, "group": "Learning"}, {"name": "steps_per_update", "kind": "whole", "standard": 8000, "text": "Steps that are collected before the method learns from them.", "low": 50, "high": 1_000_000, "choices": [], "unit": "", "live": True, "group": "Data"}], "losses": [{"name": n, "weight": w, "text": "", "on": True} for n, w in (("policy", 1.0), ("value", 0.5), ("entropy", 0.001))], "metrics": [{"name": n, "group": g, "text": "", "low": None, "high": None, "unit": ""} for n, g in METRICS]})
    (folder / "changes.jsonl").write_text(json.dumps({"time": time.time(), "steps": 400_000, "update": 50, "by": "claude", "what": {"rewards/sliding feet": [-0.3, -0.5]}, "why": "The feet still slide"}) + "\n")
    for name in ("metrics", "episodes"):
        (folder / f"{name}.jsonl").write_text("")


def update(folder: Path, u: int, g: np.random.Generator) -> None:
    good = 1 - np.exp(-u / 60)
    noise = lambda s: float(g.normal(0, s))
    v = {"return": 300 * good + noise(15), "episode length": 1000 * min(1, 0.3 + good) + noise(10), "steps per second": 1200 + noise(30), "simulators": 2}
    v |= {f"reward: {n}": w * 400 * (good if w > 0 else 1 - 0.6 * good) + noise(8) for n, w in REWARDS}
    v |= dict(zip([f"measure: {m[0]}" for m in MEASURES], [2.4 * good + noise(0.05), 0.6 - 0.45 * good + noise(0.02), 0.6 * good + noise(0.02), 0.45 + 0.1 * good, 0.35 - 0.25 * good + noise(0.01), 0.45 * good + noise(0.01)]))
    v |= {"loss: policy": -0.02 + noise(0.004), "loss: value": 0.5 * np.exp(-u / 40) + 0.05 + abs(noise(0.02)), "loss: entropy": -10 + 4 * good, "KL": 0.01 + abs(noise(0.004)), "clipped": 0.12 + noise(0.02), "entropy": 10 - 4 * good, "explained variance": 0.9 * good + noise(0.02), "gradient": 0.6 + abs(noise(0.1))}
    with open(folder / "metrics.jsonl", "a") as f:
        f.write(json.dumps({"update": u, "steps": u * 8000, "time": time.time(), "values": v}) + "\n")
    with open(folder / "episodes.jsonl", "a") as f:
        for k in range(8):
            f.write(json.dumps({"episode": u * 8 + k, "steps": u * 8000, "update": u, "actor": k % 2, "length": 1000, "return": v["return"] + noise(20), "ended": "" if good > 0.4 else "fell", "rewards": {n: v[f"reward: {n}"] / w for n, w in REWARDS}, "measures": {m[0]: v[f"measure: {m[0]}"] for m in MEASURES}}) + "\n")
    (folder / "status.json").write_text(json.dumps({"state": "running", "update": u, "steps": u * 8000, "episodes": u * 8, "simulators": 2, "working": 2, "lent": 0, "steps_per_second": v["steps per second"], "pid": 0, "socket": "", "message": "", "time": time.time()}))


if __name__ == "__main__":
    folder, g = Path(sys.argv[1]), np.random.default_rng(1)
    make(folder)
    for u in range(1, 121):
        update(folder, u, g)
    while "--grow" in sys.argv:
        time.sleep(1)
        u += 1
        update(folder, u, g)
