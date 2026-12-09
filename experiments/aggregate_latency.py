"""Aggregate the Section 5.3 deployment latency cohort without mixing tasks.

Manifest JSON maps "gfp" and "fac" to each backbone's 15 task IDs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def aggregate(records, task_manifest):
    if set(task_manifest) != {"gfp", "fac"}:
        raise ValueError("Supply both GFP and FAC task lists")
    needed = set()
    for backbone, tasks in task_manifest.items():
        if (not isinstance(tasks, list) or len(tasks) != 15
                or not all(isinstance(t, str) and t for t in tasks) or len(set(tasks)) != 15):
            raise ValueError(f"Expected 15 distinct task IDs for {backbone}")
        needed.update((backbone, task) for task in tasks)
    observed, runtimes = {}, set()
    runtime_fields = ("backend", "device_kind", "jax_version", "jaxlib_version")
    for row in records:
        key = row["backbone"], row["task"]
        if key not in needed or key in observed:
            raise ValueError(f"Unexpected or duplicate latency row: {key}")
        if (row["warmups"], row["calls"], row["p"]) != (5, 100, .5):
            raise ValueError("Require 5 warm-ups, 100 timed calls and default BACI execution p=.5")
        if row["fit_settings"]["t"] != 1:
            raise ValueError("Require the recursive BACI critic (t=1)")
        if "median_ms" not in row:
            raise ValueError("Paper aggregation requires per-task median_ms, not mean-only latency rows")
        row_times = row["median_ms"]
        if set(row_times) != {"actor", "flow", "baci"} or not all(
                type(v) in (float, int) and math.isfinite(v) and v > 0 for v in row_times.values()):
            raise ValueError(f"Invalid timing values for {key}")
        runtime = tuple(row.get(name) for name in runtime_fields)
        if not all(isinstance(value, str) and value.strip() for value in runtime):
            raise ValueError(f"Missing timing runtime metadata for {key}")
        backend, kind, _, _ = runtime
        if backend != "cpu" and kind.lower() in {"gpu", "cuda", "rocm", "unknown"}:
            raise ValueError(f"Missing specific accelerator model for {key}")
        runtimes.add(runtime)
        observed[key] = row_times
    if set(observed) != needed or len(runtimes) != 1:
        raise ValueError("Incomplete paper cohort or mixed timing runtimes")
    groups = {}
    for backbone, tasks in task_manifest.items():
        timings = [observed[backbone, task] for task in tasks]
        groups[backbone] = {"n_tasks": len(tasks), "tasks": tasks,
                            "mean_task_median_ms": {name: mean(r[name] for r in timings)
                                        for name in ("actor", "flow", "baci")},
                            "mean_per_task_median_baci_actor_ratio": mean(r["baci"] / r["actor"]
                                                                   for r in timings)}
    return {"protocol": "baci-section-5.3-latency", **dict(zip(runtime_fields, runtimes.pop())), "groups": groups}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True, help="Directory containing per-run latency.json files")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.input.rglob("latency.json"))]
        report = aggregate(rows, manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
