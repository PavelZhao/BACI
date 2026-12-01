"""Paper task scopes and evaluation counts."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_registry(name: str):
    with (ROOT / "configs" / f"{name}.json").open() as f:
        return json.load(f)


def ogbench_goal_ids(category: str):
    if category == "visual-manipulation":
        raise ValueError("Visual manipulation is an aggregate row; use the pixel-task list from the upstream benchmark config.")
    return [f"{category}-singletask-task{i}-v0" for i in range(1, 6)]


def d4rl_domain(task: str):
    if task.startswith("antmaze-"):
        return "antmaze"
    if task.startswith(("halfcheetah-", "hopper-", "walker2d-")):
        return "mujoco"
    return "adroit"
