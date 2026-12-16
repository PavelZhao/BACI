"""Train a BACI decision critic and evaluate one task/checkpoint."""
from __future__ import annotations
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from .fit_provenance import claim_output_directory
from .model_identity import backbone_identity, critic_identity, validate_reused_critic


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
    ap.add_argument("--time-actions", action="store_true", help="Also write synchronized batch-one latency for Actor, Flow and BACI")
    ap.add_argument("--record-episodes", action="store_true", help="Include episode IDs, reset seeds and outcomes in evaluation.json")
    ap.add_argument("--expected-task")
    ap.add_argument("--category")
    ap.add_argument("--mode", choices=["fitted", "actor", "flow", "q_select"], default="fitted")
    ap.add_argument("--reuse-critic", type=Path, help="Reuse a fitted run directory, e.g. for the same-critic p sweep")
    ap.add_argument("--critic-repeat", type=int, default=0, help="Repeat fitting without changing the backbone or evaluation resets")
    ap.add_argument("--radius", type=float, default=0.15)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--distance-weight", type=float, default=0.25)
    args = ap.parse_args()
    if args.eval_episodes < 1 or not (0 <= args.t <= 1 and 0 <= args.p <= 1):
        ap.error("positive episodes and t,p in [0,1] required")

    spec = json.loads(Path(args.loader_config).read_text())
    if args.loader == 'gfp' and args.benchmark is not None:
        if spec.get('benchmark', args.benchmark).lower() != args.benchmark:
            ap.error('loader benchmark does not match the requested benchmark')
        spec['benchmark'] = {'ogbench': 'OGBench', 'd4rl': 'D4RL'}[args.benchmark]
    if args.expected_task and spec["env_name"] != args.expected_task:
        ap.error("loader configuration does not match the planned task")
    if (args.critic_repeat < 0 or not 0 <= args.radius <= 1
            or not all(math.isfinite(v) and v >= 0 for v in (args.margin, args.distance_weight))):
        ap.error("invalid repeat index, radius or replacement cost")
    if args.time_actions and (args.mode, args.t) != ("fitted", 1):
        ap.error("--time-actions requires a fitted BACI critic (t=1)")
    if args.reuse_critic and args.mode != "fitted":
        ap.error("--reuse-critic applies only to fitted selection")
    if args.cohort == "benchmark":
        if (args.mode, args.critic_repeat, args.radius, args.margin, args.distance_weight) != ("fitted", 0, .15, .10, .25):
            ap.error("use the paper default method for Tables 1–2")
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
    fit_seed = args.seed + 1_000_003 * args.critic_repeat
    if args.seed < 0 or fit_seed + 70_000 >= 2**32:
        ap.error("evaluation and fit seeds must fit the supported seed range")
    try:
        out = claim_output_directory(Path(args.output))
    except FileExistsError:
        ap.error("output directory already exists; use a new path for each attempt")
    import numpy as np
    import jax
    import flax.serialization
    from baci.refinement import BACIConfig, DecisionCriticRefiner
    from .common import sample_batch, append_jsonl
    from .evaluate import evaluate_policy
    from .loaders import load_gfp, load_fac

    loader = load_gfp if args.loader == "gfp" else load_fac
    adapter, dataset, env_factory = loader(spec)
    cfg = BACIConfig(t=args.t, p=args.p, radius=args.radius, margin=args.margin,
                     distance_weight=args.distance_weight)
    refiner = DecisionCriticRefiner(adapter, cfg)
    state = refiner.init(fit_seed + 70_000)
    rng = np.random.default_rng(fit_seed + 22_000)
    checkpoint_id = backbone_identity(args.loader, adapter, frame_stack=spec.get("frame_stack"))
    fit_settings = asdict(cfg)
    fit_settings.pop("p")  # execution p has no role in fitting
    fit_metadata = {
        "backbone": args.loader, "task": spec["env_name"],
        "training_seed": spec["seed"], "checkpoint_id": checkpoint_id,
        "critic_repeat": args.critic_repeat, "fit_seed": fit_seed,
        "fit_settings": fit_settings,
    }
    critic_id = None
    if args.reuse_critic:
        metadata = json.loads((args.reuse_critic / "critic_fit.json").read_text())
        saved_critic = (args.reuse_critic / "decision_critic.msgpack").read_bytes()
        try:
            critic_id = validate_reused_critic(fit_metadata, metadata, saved_critic)
        except ValueError as exc:
            ap.error(str(exc))
        state = flax.serialization.from_bytes(state, saved_critic)
        if args.cohort == "benchmark" or args.time_actions:
            (out / "decision_critic.msgpack").write_bytes(saved_critic)
            (out / "critic_fit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    elif args.mode == "fitted":
        for step in range(1, cfg.critic_updates + 1):
            state, metrics = refiner.update(state, sample_batch(dataset, rng, cfg.batch_size))
            if step == 1 or step % 1000 == 0 or step == cfg.critic_updates:
                append_jsonl(out / "training_metrics.jsonl", {
                    "step": step,
                    **{k: float(np.asarray(jax.device_get(v))) for k, v in metrics.items()},
                })
        saved_critic = flax.serialization.to_bytes(state)
        (out / "decision_critic.msgpack").write_bytes(saved_critic)
        critic_id = critic_identity(saved_critic)
        (out / "critic_fit.json").write_text(
            json.dumps({**fit_metadata, "decision_critic_id": critic_id}, indent=2), encoding="utf-8"
        )

    score = evaluate_policy(env_factory, refiner, state, args.seed, args.eval_episodes, p=args.p,
                            benchmark=args.benchmark, mode=args.mode, record_episodes=args.record_episodes)
    record = {
        "backbone": args.loader,
        "task": spec["env_name"],
        "training_seed": spec["seed"],
        "evaluation_seed": args.seed,
        "checkpoint_id": checkpoint_id,
        "decision_critic_id": critic_id,
        "benchmark": args.benchmark,
        "cohort": args.cohort,
        "fit_settings": fit_settings if args.mode == "fitted" else None,
        "fit_seed": fit_seed if args.mode == "fitted" else None,
        "fit_origin": ("reused" if args.reuse_critic else "fresh") if args.mode == "fitted" else None,
        "category": args.category,
        "score": score.get("d4rl_normalized_return" if args.benchmark == "d4rl" else "ogbench_success_pct"),
        "t": args.t if args.mode == "fitted" else None,
        "mode": args.mode,
        "critic_repeat": args.critic_repeat,
        "radius": args.radius,
        "margin": args.margin,
        "distance_weight": args.distance_weight,
        "p": args.p,
        **score,
    }
    (out / "evaluation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if args.time_actions:
        from .latency import time_actions
        env = env_factory()
        try:
            observation, _ = env.reset(seed=args.seed * 100_000)
            result = time_actions(refiner, state, np.asarray(observation), args.seed, p=args.p)
        finally:
            env.close()
        (out / "latency.json").write_text(json.dumps({**fit_metadata, "decision_critic_id": critic_id, "p": args.p, **result}, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
