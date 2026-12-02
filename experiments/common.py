from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def sample_batch(dataset, rng: np.random.Generator, batch_size: int):
    n = len(dataset["observations"])
    idx = rng.integers(0, n, size=batch_size)
    # Upstream visual datasets stack history at sampled indices within an episode.
    sampled = dataset.sample(batch_size, idxs=idx) if callable(getattr(dataset, "sample", None)) else None
    source = sampled if sampled is not None else dataset
    return {k: np.asarray(v) if sampled is not None else np.asarray(v)[idx] for k, v in source.items() if k in {
        "observations", "actions", "rewards", "masks", "next_observations"
    }}


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
