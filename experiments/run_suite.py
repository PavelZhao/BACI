"""Generate the command plan for the paper's fixed benchmark protocol."""
from __future__ import annotations
import argparse
from .task_registry import load_registry, ogbench_goal_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["ogbench", "d4rl"], required=True)
    ap.add_argument("--backbone", choices=["gfp", "fac"], required=True)
    ap.add_argument("--loader", required=True)
    ap.add_argument("--config-root", default="loader_configs")
    ap.add_argument("--output-root", default="runs")
    args = ap.parse_args()
    registry = load_registry(args.benchmark)
    if args.benchmark == "ogbench":
        tasks = []
        for category in registry["categories"]:
            if category == "visual-manipulation":
                continue
            tasks.extend(ogbench_goal_ids(category))
    else:
        tasks = registry["tasks"]
    for seed in range(10):
        for task in tasks:
            cfg = f"{args.config_root}/{args.backbone}/{task}.json"
            out = f"{args.output_root}/{args.benchmark}/{args.backbone}/{task}/seed{seed}"
            print(
                "python -m experiments.run_refinement"
                f" --loader {args.loader} --loader-config {cfg} --output {out} --seed {seed} --t 1 --p 0.5"
            )


if __name__ == "__main__":
    main()
