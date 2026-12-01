"""Aggregate seed-level paper metrics without treating episodes as training replicates."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    groups = defaultdict(list)
    for row in rows:
        key = (row["benchmark"], row["backbone"], row["task"], row["mode"])
        groups[key].append(float(row["score"]))
    summary = []
    for key, values in sorted(groups.items()):
        arr = np.asarray(values, dtype=float)
        summary.append({
            "benchmark": key[0], "backbone": key[1], "task": key[2], "mode": key[3],
            "n_training_seeds": int(len(arr)),
            "mean": float(arr.mean()),
            "sample_std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
        })
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
