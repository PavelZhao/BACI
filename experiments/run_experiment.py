"""Train a BACI decision critic and evaluate one task/checkpoint."""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import jax
import flax.serialization

from baci.refinement import BACIConfig, DecisionCriticRefiner
from .common import sample_batch, append_jsonl
from .evaluate import evaluate_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loader", choices=["gfp", "fac"], required=True)
    ap.add_argument("--loader-config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--eval-episodes", type=int, required=True)
    ap.add_argument("--benchmark", choices=["ogbench", "d4rl"])
    ap.add_argument("--cohort", choices=["benchmark", "matched", "diagnostic"], default="diagnostic")
    ap.add_argument("--expected-task")
    ap.add_argument("--category")
    args = ap.parse_args()
    if args.eval_episodes < 1 or not (0 <= args.t <= 1 and 0 <= args.p <= 1):
        ap.error("positive episodes and t,p in [0,1] required")

    from .loaders import load_gfp, load_fac
    loader = load_gfp if args.loader == "gfp" else load_fac
    spec = json.loads(Path(args.loader_config).read_text())
    if args.expected_task and spec["env_name"] != args.expected_task:
        ap.error("loader configuration does not match the planned task")
    if args.cohort == "benchmark":
        from .task_registry import d4rl_domain, load_registry
        if not args.benchmark or (args.t, args.p) != (1, .5):
            ap.error("a main benchmark requires an explicit benchmark and t=1,p=.5")
        reg = load_registry(args.benchmark)["evaluation"]
        if not (0 <= args.seed < reg["training_seeds"]) or type(spec.get("seed")) is not int or spec["seed"] != args.seed:
            ap.error("use a loader config declaring this checkpoint's backbone training seed")
        expected = (reg["episodes_per_goal"] if args.benchmark == "ogbench"
                    else reg["episodes"][d4rl_domain(spec["env_name"])])
        if args.eval_episodes != expected:
            ap.error(f"this paper configuration requires {expected} evaluation episodes")
        if args.benchmark == "ogbench" and not args.category:
            ap.error("OGBench benchmark runs need a category")
    if args.cohort == "matched" and args.eval_episodes != 25:
        ap.error("the matched cohort uses 25 evaluation episodes")
    if args.cohort != "benchmark":
        spec.setdefault("seed", args.seed)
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
    score = evaluate_policy(env_factory, refiner, state, args.seed, args.eval_episodes, p=args.p,
                            benchmark=args.benchmark)
    checkpoint_id = hashlib.blake2b(
        (str(Path(spec["checkpoint_dir"]).resolve()) + ":" + str(spec["checkpoint_epoch"])).encode()
    ).hexdigest()
    record = {
        "backbone": args.loader,
        "task": spec["env_name"],
        "training_seed": spec["seed"],
        "evaluation_seed": args.seed,
        "checkpoint_id": checkpoint_id,
        "benchmark": args.benchmark,
        "cohort": args.cohort,
        "category": args.category,
        "score": score.get("d4rl_normalized_return" if args.benchmark == "d4rl" else "ogbench_success_pct"),
        "t": args.t,
        "p": args.p,
        **score,
    }
    (out / "evaluation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
