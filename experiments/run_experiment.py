"""Train a BACI decision critic and evaluate one task/checkpoint."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import jax
import flax.serialization

from baci.refinement import BACIConfig, DecisionCriticRefiner
from .common import sample_batch, append_jsonl
from .evaluate import evaluate_policy


def _factory(path):
    module, name = path.split(":", 1)
    return getattr(importlib.import_module(module), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loader", choices=["gfp", "fac"], required=True)
    ap.add_argument("--loader-config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--eval-episodes", type=int, required=True)
    args = ap.parse_args()

    from .loaders import load_gfp, load_fac
    loader = load_gfp if args.loader == "gfp" else load_fac
    spec = json.loads(Path(args.loader_config).read_text())
    spec["seed"] = args.seed
    adapter, dataset, env_factory = loader(spec)

    cfg = BACIConfig(t=args.t, p=args.p)
    refiner = DecisionCriticRefiner(adapter, cfg)
    state = refiner.init(args.seed + 70_000)
    rng = np.random.default_rng(args.seed + 22_000)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    for step in range(1, cfg.critic_updates + 1):
        state, metrics = refiner.update(state, sample_batch(dataset, rng, cfg.batch_size))
        if step == 1 or step % 1000 == 0 or step == cfg.critic_updates:
            append_jsonl(out / "training_metrics.jsonl", {
                "step": step,
                **{k: float(np.asarray(jax.device_get(v))) for k, v in metrics.items()},
            })

    (out / "decision_critic.msgpack").write_bytes(flax.serialization.to_bytes(state))
    score = evaluate_policy(env_factory, refiner, state, args.seed, args.eval_episodes, p=args.p)
    record = {
        "backbone": args.loader,
        "task": spec["env_name"],
        "seed": args.seed,
        "t": args.t,
        "p": args.p,
        **score,
    }
    (out / "evaluation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
