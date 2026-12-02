"""Produce one mean and sample SD per task/category across independent backbone seeds."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from .task_registry import d4rl_domain, load_registry


def aggregate(rows, *, allow_incomplete=False):
    groups = defaultdict(lambda: defaultdict(dict))
    checkpoints = defaultdict(set)
    for row in rows:
        # Explicit cohort IDs prevent matched/repeat-fit runs from entering these tables.
        if row["cohort"] != "benchmark":
            raise ValueError("only benchmark cohort records belong in Tables 1–2")
        if (row["t"], row["p"]) != (1, 0.5):
            raise ValueError("Tables 1–2 use BACI with t=1 and p=.5")
        benchmark, backbone, task = (row[k] for k in ("benchmark", "backbone", "task"))
        evaluation = load_registry(benchmark)["evaluation"]
        target_episodes = evaluation["episodes_per_goal"] if benchmark == "ogbench" else evaluation["episodes"][d4rl_domain(task)]
        if evaluation["training_seeds"] != 10 or row["episodes"] != target_episodes:
            raise ValueError("evaluation budget does not match the paper protocol")
        seed = row["training_seed"]
        if type(seed) is not int or not 0 <= seed < 10:
            raise ValueError("expected an explicit backbone training seed in 0..9")
        key = (benchmark, backbone, row["category"] if benchmark == "ogbench" else task)
        value = float(row["score"])
        if not math.isfinite(value) or (benchmark == "ogbench" and not 0 <= value <= 100):
            raise ValueError("invalid benchmark score")
        if task in groups[key][seed]:
            raise ValueError(f"duplicate task/seed record: {key} {seed} {task}")
        identity = row["checkpoint_id"]
        if not isinstance(identity, str) or not identity:
            raise ValueError("missing checkpoint identity")
        if identity in checkpoints[(benchmark, backbone, task)]:
            raise ValueError("same checkpoint declared for different training seeds")
        checkpoints[(benchmark, backbone, task)].add(identity)
        groups[key][seed][task] = value
    if not groups:
        raise ValueError("no benchmark records")
    output = []
    for (benchmark, backbone, scope), seeds in sorted(groups.items()):
        goal_sets = {frozenset(tasks) for tasks in seeds.values()}
        if len(goal_sets) != 1 or len(next(iter(goal_sets))) != (5 if benchmark == "ogbench" else 1):
            raise ValueError(f"incomplete or inconsistent goal coverage: {backbone} {scope}")
        if not allow_incomplete and set(seeds) != set(range(10)):
            raise ValueError(f"missing training seeds: {backbone} {scope}")
        seed_scores = {seed: statistics.mean(tasks.values()) for seed, tasks in seeds.items()}
        values = list(seed_scores.values())
        output.append({
            "benchmark": benchmark, "backbone": backbone, "scope": scope,
            "n_training_seeds": len(values), "seed_scores": seed_scores,
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) > 1 else None,
        })
    return output


def validate_coverage(rows, benchmark, backbone, *, state_only=False, visual_goals=()):
    from .run_suite import benchmark_tasks
    from .task_registry import OGBENCH_VISUAL_GOALS
    if visual_goals and tuple(visual_goals) != OGBENCH_VISUAL_GOALS:
        raise ValueError("visual IDs differ from the canonical published five-goal set")
    visual_goals = () if state_only else OGBENCH_VISUAL_GOALS
    expected = {(task, category, seed) for task, category in benchmark_tasks(benchmark, backbone, visual_goals)
                for seed in range(10)}
    actual = {(r['task'], r.get('category'), r['training_seed']) for r in rows
              if r['benchmark'] == benchmark and r['backbone'] == backbone}
    if len(actual) != len(rows) or actual != expected:
        raise ValueError(f'cohort does not match the declared paper plan: {len(expected-actual)} missing, '
                         f'{len(actual-expected)} unexpected, or records from another cohort')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path, help="A directory of evaluation.json files or a JSONL file")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--benchmark", choices=("ogbench", "d4rl"), required=True)
    ap.add_argument("--backbone", choices=("gfp", "fac"), required=True)
    visual = ap.add_mutually_exclusive_group()
    visual.add_argument("--state-only", action="store_true")
    visual.add_argument("--visual-goals", type=Path)
    ap.add_argument("--allow-incomplete", action="store_true", help="Debug only; not a complete paper benchmark")
    args = ap.parse_args()
    rows = ([json.loads(p.read_text()) for p in sorted(args.input.rglob("evaluation.json"))]
            if args.input.is_dir() else
            [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()])
    if args.benchmark != 'ogbench' and (args.state_only or args.visual_goals):
        ap.error('visual options apply only to OGBench')
    goals = json.loads(args.visual_goals.read_text()) if args.visual_goals else []
    args.output.unlink(missing_ok=True)
    if not args.allow_incomplete:
        validate_coverage(rows, args.benchmark, args.backbone, state_only=args.state_only, visual_goals=goals)
    result = dict(scope='debug' if args.allow_incomplete else 'state-only' if args.state_only else 'declared-paper-plan',
                  benchmark=args.benchmark, backbone=args.backbone,
                  groups=aggregate(rows, allow_incomplete=args.allow_incomplete))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix+'.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
