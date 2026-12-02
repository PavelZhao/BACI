"""Paper task scopes and evaluation counts."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_registry(name: str):
    with (ROOT / "configs" / f"{name}.json").open() as f:
        return json.load(f)


# Canonical OGBench IDs in GFP ICLR 2026 Table 9 and FAC ICLR 2026 Table 3.
OGBENCH_VISUAL_GOALS = (
    "visual-cube-single-play-singletask-task1-v0",
    "visual-cube-double-play-singletask-task1-v0",
    "visual-scene-play-singletask-task1-v0",
    "visual-puzzle-3x3-play-singletask-task1-v0",
    "visual-puzzle-4x4-play-singletask-task1-v0",
)


def ogbench_goal_ids(category: str):
    if category == "visual-manipulation":
        return list(OGBENCH_VISUAL_GOALS)
    if category.startswith("humanoid-"):
        category = "humanoidmaze-" + category.removeprefix("humanoid-")
    elif category.startswith("antsoccer-"):
        category = "antsoccer-arena-" + category.removeprefix("antsoccer-")
    return [f"{category}-singletask-task{i}-v0" for i in range(1, 6)]


def d4rl_domain(task: str):
    if task.startswith("antmaze-"):
        return "antmaze"
    if task.startswith(("halfcheetah-", "hopper-", "walker2d-")):
        return "mujoco"
    return "adroit"
