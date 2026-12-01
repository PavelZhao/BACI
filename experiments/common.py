from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def sample_batch(dataset, rng: np.random.Generator, batch_size: int):
    n = len(dataset["observations"])
    idx = rng.integers(0, n, size=batch_size)
    return {k: np.asarray(v)[idx] for k, v in dataset.items() if k in {
        "observations", "actions", "rewards", "masks", "next_observations"
    }}


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
