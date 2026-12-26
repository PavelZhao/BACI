"""Produce one mean and sample SD per task/category across independent backbone seeds."""
from __future__ import annotations
import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from .fit_provenance import verify_fitted_artifact
from .model_identity import critic_identity, require_backbone_identity
from .task_registry import d4rl_domain, load_registry


MAIN_FIT_SETTINGS = {
    "critic_updates": 50_000, "batch_size": 256, "learning_rate": 3e-4,
    "tau": .005, "t": 1., "radius": .15, "margin": .10, "distance_weight": .25,
}


def _check_main_settings(row):
    expected = {"cohort": "benchmark", "mode": "fitted",
                "critic_repeat": 0, "p": .5,
                **{k: MAIN_FIT_SETTINGS[k] for k in ("t", "radius", "margin", "distance_weight")}}
    for key, value in expected.items():
        actual = row.get(key)
        allowed_types = (int, float) if type(value) is float else (type(value),)
        if type(actual) not in allowed_types or actual != value:
            raise ValueError(f"Tables 1–2 require {key}={value!r} for {row.get('task')}; got {actual!r}")
    if row.get("fit_origin") not in ("fresh", "reused"):
        raise ValueError("Tables 1–2 require a documented critic fit origin")
    if not all(type(row.get(k)) is int for k in ("training_seed", "evaluation_seed", "fit_seed")) or (
        row["training_seed"] != row["evaluation_seed"] or row["training_seed"] != row["fit_seed"]
    ):
        raise ValueError("Tables 1–2 require the fit and evaluation seed to match the backbone seed")
    cid = row.get("decision_critic_id")
    if not isinstance(cid, str) or not re.fullmatch(r"[0-9a-f]{64}", cid):
        raise ValueError("Tables 1–2 require a recorded decision critic identity")
    fit = row.get("fit_settings")
    if not isinstance(fit, dict) or fit.keys() != MAIN_FIT_SETTINGS.keys() or any(
        type(fit[k]) not in ((int, float) if type(v) is float else (type(v),)) or fit[k] != v
        for k, v in MAIN_FIT_SETTINGS.items()
    ):
        raise ValueError("Tables 1–2 require the recorded default critic fit settings")


def read_evaluation(path):
    row = json.loads(path.read_text(encoding="utf-8"))
    if row.get("cohort") != "benchmark":
        return row
    if any(k in row for k in ("fit_settings", "fit_origin", "fit_seed")):
        if row.get("fit_origin") in ("fresh", "reused"):
            verify_fitted_artifact(path, row, "Main benchmark")
        return row
    # Existing main runs can be checked from their own fit receipt and saved critic.
    # Do not infer missing settings from the directory name or a cohort label.
    try:
        fit = json.loads(path.with_name("critic_fit.json").read_text(encoding="utf-8"))
        digest = critic_identity(path.with_name("decision_critic.msgpack").read_bytes())
    except OSError:
        return row
    identity_fields = ("backbone", "task", "training_seed", "checkpoint_id",
                       "critic_repeat", "decision_critic_id")
    if (not all(k in fit and k in row and fit[k] == row[k] for k in identity_fields)
            or fit.get("fit_seed") != row.get("evaluation_seed")
            or type(row.get("evaluation_seed")) is not int
            or row["evaluation_seed"] != row.get("training_seed")
            or digest != row["decision_critic_id"]):
        raise ValueError(f"Tables 1–2: existing fit does not match evaluation: {path}")
    return {**row, "fit_origin": "fresh", "fit_seed": fit["fit_seed"], "fit_settings": fit.get("fit_settings")}


def _validate_reported_score(row, benchmark, target_episodes):
    def number(value, name):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid benchmark metric: {name}")
        return value

    def agrees(observed, expected, name):
        if not math.isclose(number(observed, name), expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"inconsistent benchmark metric: {name}")

    score = number(row.get("score"), "score")
    field = "ogbench_success_pct" if benchmark == "ogbench" else "d4rl_normalized_return"
    agrees(row.get(field), score, field)
    if benchmark == "ogbench":
        if not 0 <= score <= 100:
            raise ValueError("OGBench score must be between 0 and 100")
        count = score * target_episodes / 100
        if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-8):
            raise ValueError("OGBench score must represent a whole number of successful episodes")
        agrees(row.get("success_mean"), score / 100, "success_mean")
    if "episode_outcomes" in row:
        outcomes = row["episode_outcomes"]
        seed = row["evaluation_seed"]
        if not isinstance(outcomes, list) or len(outcomes) != target_episodes or any(
            not isinstance(item, dict)
            or type(item.get("episode")) is not int or item["episode"] != i
            or type(item.get("reset_seed")) is not int or item["reset_seed"] != seed * 100_000 + i
            for i, item in enumerate(outcomes)
        ):
            raise ValueError("episode outcomes do not match the evaluation protocol")
        returns = [number(item.get("return"), "episode return") for item in outcomes]
        agrees(row.get("return_mean"), statistics.mean(returns), "return_mean")
        agrees(row.get("return_std_episode"), statistics.stdev(returns) if len(returns) > 1 else 0, "return_std_episode")
        if benchmark == "ogbench":
            successes = [number(item.get("success"), "episode success") for item in outcomes]
            if any(x not in (0, 1) for x in successes):
                raise ValueError("OGBench episode success must be binary")
            agrees(score, 100 * statistics.mean(successes), "OGBench episode success rate")
    return score


def aggregate(rows, *, allow_incomplete=False):
    groups = defaultdict(lambda: defaultdict(dict))
    checkpoints = defaultdict(set)
    for row in rows:
        _check_main_settings(row)
        benchmark, backbone, task = (row[k] for k in ("benchmark", "backbone", "task"))
        evaluation = load_registry(benchmark)["evaluation"]
        target_episodes = evaluation["episodes_per_goal"] if benchmark == "ogbench" else evaluation["episodes"][d4rl_domain(task)]
        if evaluation["training_seeds"] != 10 or row["episodes"] != target_episodes:
            raise ValueError("evaluation budget does not match the paper protocol")
        seed = row["training_seed"]
        if type(seed) is not int or not 0 <= seed < 10:
            raise ValueError("expected an explicit backbone training seed in 0..9")
        key = (benchmark, backbone, row["category"] if benchmark == "ogbench" else task)
        value = _validate_reported_score(row, benchmark, target_episodes)
        if task in groups[key][seed]:
            raise ValueError(f"duplicate task/seed record: {key} {seed} {task}")
        identity = require_backbone_identity(row.get("checkpoint_id"))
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
    from_run_dirs = args.input.is_dir()
    rows = ([read_evaluation(p) for p in sorted(args.input.rglob("evaluation.json"))]
            if from_run_dirs else
            [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()])
    if args.benchmark != 'ogbench' and (args.state_only or args.visual_goals):
        ap.error('visual options apply only to OGBench')
    goals = json.loads(args.visual_goals.read_text()) if args.visual_goals else []
    args.output.unlink(missing_ok=True)
    if not args.allow_incomplete:
        validate_coverage(rows, args.benchmark, args.backbone, state_only=args.state_only, visual_goals=goals)
    result = dict(scope='debug' if args.allow_incomplete else 'state-only' if args.state_only else 'declared-paper-plan',
                  fit_evidence='verified_artifacts' if from_run_dirs else 'records_only',
                  benchmark=args.benchmark, backbone=args.backbone,
                  groups=aggregate(rows, allow_incomplete=args.allow_incomplete))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix+'.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
