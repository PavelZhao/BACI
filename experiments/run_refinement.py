"""Generic BACI refinement loop.

This entry point is intentionally backbone-agnostic. A small project-specific loader
must return `(adapter, dataset)` for a restored GFP or FAC checkpoint. See the README.
"""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import jax

from baci.refinement import BACIConfig, DecisionCriticRefiner
from .common import sample_batch, append_jsonl
from .fit_provenance import claim_output_directory


def load_factory(spec: str):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loader", required=True, help="Python factory module:function -> (adapter, dataset)")
    ap.add_argument("--loader-config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.loader_config) as f:
        loader_config = json.load(f)
    try:
        out = claim_output_directory(Path(args.output))
    except FileExistsError:
        ap.error("output directory already exists; use a new path for each attempt")
    adapter, dataset = load_factory(args.loader)(loader_config)
    cfg = BACIConfig(t=args.t, p=args.p)
    refiner = DecisionCriticRefiner(adapter, cfg)
    state = refiner.init(args.seed + 70_000)
    rng = np.random.default_rng(args.seed + 22_000)

    for step in range(1, cfg.critic_updates + 1):
        batch = sample_batch(dataset, rng, cfg.batch_size)
        state, metrics = refiner.update(state, batch)
        if step == 1 or step % 1000 == 0 or step == cfg.critic_updates:
            row = {"step": step}
            row.update({k: float(np.asarray(jax.device_get(v))) for k, v in metrics.items()})
            append_jsonl(out / "training_metrics.jsonl", row)

    import flax.serialization
    payload = flax.serialization.to_bytes(state)
    (out / "baci_decision_critic.msgpack").write_bytes(payload)
    (out / "config.json").write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
