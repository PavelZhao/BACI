"""Print commands for one paper cohort; never launch training."""
from __future__ import annotations
import argparse
import json
import shlex
from pathlib import Path
from .task_registry import load_registry, ogbench_goal_ids, d4rl_domain

FAC_OGBENCH = frozenset("""
antmaze-large-navigate antmaze-giant-navigate humanoid-medium-navigate
humanoid-large-navigate antsoccer-navigate cube-single-play cube-double-play
puzzle-3x3-play puzzle-4x4-play scene-play
""".split())


def benchmark_tasks(benchmark, backbone, visual_goals=()):
    registry = load_registry(benchmark)
    coverage = []
    if benchmark == "ogbench":
        for category in registry["categories"]:
            if category == "visual-manipulation":
                coverage.extend((goal, category) for goal in visual_goals)
            elif backbone == "gfp" or category in FAC_OGBENCH:
                coverage.extend((goal, category) for goal in ogbench_goal_ids(category))
    else:
        for task in registry["tasks"]:
            domain = d4rl_domain(task)
            if (backbone == "gfp" and domain == "mujoco"
                    or backbone == "fac" and domain == "adroit" and "-expert-" in task):
                continue
            coverage.append((task, None))
    return coverage


def commands(benchmark, backbone, config_root, output_root, visual_goals=(), state_only=False):
    config_root, output_root = Path(config_root), Path(output_root)
    registry = load_registry(benchmark)["evaluation"]
    if benchmark == "ogbench" and not state_only:
        if not isinstance(visual_goals, list) or any(not isinstance(x, str) or not x for x in visual_goals) or len(set(visual_goals)) != 5 or len(visual_goals) != 5:
            raise ValueError("full OGBench requires five distinct verified --visual-goals IDs, or use --state-only")
    pairs = benchmark_tasks(benchmark, backbone, visual_goals)
    if len({task for task, _ in pairs}) != len(pairs):
        raise ValueError("duplicate task IDs in the benchmark plan")
    for seed in range(registry["training_seeds"]):
        for task, category in pairs:
            if "/" in task or task in (".", ".."):
                raise ValueError("task IDs must be single path components")
            episodes = (registry["episodes_per_goal"] if benchmark == "ogbench"
                        else registry["episodes"][d4rl_domain(task)])
            yield [
                "python", "-m", "experiments.run_experiment", "--loader", backbone,
                "--loader-config", str(config_root / backbone / task / f"seed{seed}.json"),
                "--output", str(output_root / benchmark / backbone / task / f"seed{seed}"),
                "--seed", str(seed), "--t", "1", "--p", "0.5",
                "--eval-episodes", str(episodes), "--benchmark", benchmark,
                "--cohort", "benchmark", "--expected-task", task,
                *([] if category is None else ["--category", category]),
            ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", choices=["ogbench", "d4rl"], required=True)
    ap.add_argument("--backbone", choices=["gfp", "fac"], required=True)
    ap.add_argument("--config-root", default="loader_configs")
    ap.add_argument("--output-root", default="runs")
    visual = ap.add_mutually_exclusive_group()
    visual.add_argument("--visual-goals", type=Path, help="JSON list of the five verified visual category goal IDs")
    visual.add_argument("--state-only", action="store_true", help="OGBench state-based subset; not the full Table 1")
    args = ap.parse_args()
    goals = json.loads(args.visual_goals.read_text()) if args.visual_goals else []
    if args.benchmark != "ogbench" and (args.visual_goals or args.state_only):
        ap.error("visual options apply only to OGBench")
    try:
        for line in commands(args.benchmark, args.backbone, args.config_root, args.output_root, goals, args.state_only):
            print(shlex.join(line))
    except ValueError as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
