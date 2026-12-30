"""Summarize paired FQE/BACI Puzzle rollouts (Table 5 protocol)."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .aggregate import MAIN_FIT_SETTINGS
from .evaluation_records import evaluation_score
from .fit_provenance import verify_fitted_artifact

from .model_identity import require_backbone_identity


def _outcomes(run):
    require_backbone_identity(run.get("checkpoint_id"))
    if run.get("episodes") != 25 or run.get("p") != 1 or run.get("mode") != "fitted" or run.get("benchmark") != "ogbench" or run.get("cohort") != "matched":
        raise ValueError("Table 5 requires fitted OGBench matched runs at p=1, 25 episodes per goal")
    evaluation_score(run, require_metric=False)
    rows = run.get("episode_outcomes", [])
    result = {}
    for row in rows:
        key = (row["episode"], row["reset_seed"])
        if key in result or row.get("success") not in (0, 1):
            raise ValueError("Need unique episode/reset IDs and a binary success for every episode")
        result[key] = int(row["success"])
    seed = run.get("evaluation_seed")
    if type(seed) is not int or set(result) != {(i, seed * 100_000 + i) for i in range(25)}:
        raise ValueError("Missing or inconsistent episode/reset IDs; use --record-episodes")
    return result


def summarize(pairs, *, resamples=20000, seed=0):
    """Return counts, success, and a goal-stratified paired percentile interval."""
    if len(pairs) != 5 or resamples < 2:
        raise ValueError("Provide the five goal pairs and at least two resamples")
    goals, group, differences = set(), None, []
    fqe_success = baci_success = only_fqe = only_baci = 0
    for fqe, baci in pairs:
        fields = ("task", "backbone", "checkpoint_id", "evaluation_seed", "training_seed",
                  "critic_repeat", "radius", "margin", "distance_weight")
        if any(fqe.get(k) is None or fqe[k] != baci.get(k) for k in fields):
            raise ValueError("Each pair must share task, backbone, checkpoint, settings and seeds")
        if (fqe.get("t"), baci.get("t")) != (0, 1):
            raise ValueError("Pass FQE (t=0) first, then BACI (t=1)")
        match = re.fullmatch(r"(puzzle-(?:3x3|4x4)-.+-singletask)-task([1-5])-v[0-9]+", fqe["task"])
        if not match or match[2] in goals:
            raise ValueError("Expected five distinct Puzzle-3x3 or Puzzle-4x4 goals")
        this_group = (fqe["backbone"], match[1])
        if group is not None and group != this_group:
            raise ValueError("Do not mix backbone or Puzzle category in a row")
        group = this_group
        goals.add(match[2])
        a, b = _outcomes(fqe), _outcomes(baci)
        diffs = [b[key] - a[key] for key in sorted(a)]
        differences.append(diffs)
        fqe_success += sum(a.values())
        baci_success += sum(b.values())
        only_fqe += diffs.count(-1)
        only_baci += diffs.count(1)
    n = 125
    rng = random.Random(seed)
    samples = sorted(sum(sum(rng.choices(d, k=len(d))) for d in differences) for _ in range(resamples))

    def percentile(q):
        x = q * (resamples - 1)
        lo = int(x)
        return (samples[lo] + (x - lo) * (samples[min(lo + 1, resamples - 1)] - samples[lo])) * 100 / n

    return {"backbone": group[0], "category": group[1], "episode_pairs": n,
            "fqe_success_pct": fqe_success * 100 / n, "baci_success_pct": baci_success * 100 / n,
            "delta_pp": (baci_success - fqe_success) * 100 / n,
            "only_baci": only_baci, "only_fqe": only_fqe,
            "paired_ci95_pp": [percentile(.025), percentile(.975)],
            "interval_method": "goal-stratified paired percentile bootstrap",
            "bootstrap_resamples": resamples, "bootstrap_seed": seed}


def _read_puzzle_run(path):
    row = json.loads(path.read_text(encoding="utf-8"))
    t = row.get("t")
    if type(t) not in (int, float) or t not in (0, 1):
        raise ValueError("Paired Puzzle requires FQE (t=0) or BACI (t=1)")
    expected = {**MAIN_FIT_SETTINGS, "t": float(t)}
    if (row.get("fit_origin") != "fresh" or row.get("fit_settings") != expected
            or row.get("training_seed") != 0 or row.get("critic_repeat") != 0
            or type(row.get("evaluation_seed")) is not int
            or row.get("fit_seed") != row["evaluation_seed"]):
        raise ValueError("Paired Puzzle critic fit settings do not match the protocol")
    return verify_fitted_artifact(path, row, "Paired Puzzle")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", action="append", required=True, nargs=2, metavar=("FQE_JSON", "BACI_JSON"))
    ap.add_argument("--resamples", type=int, default=20000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    args = ap.parse_args()
    try:
        pairs = [[_read_puzzle_run(Path(f)) for f in pair] for pair in args.pair]
        print(json.dumps(summarize(pairs, resamples=args.resamples, seed=args.bootstrap_seed), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
