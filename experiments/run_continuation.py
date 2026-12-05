"""Run the Section 5.3 matched continuation diagnostic on OGBench.

A state is a deterministic episode replay coordinate, not merely an observation.
Each of the four branches in a pair replays the same prefix in a fresh env.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

from .continuation import continuation_gaps
from .model_identity import backbone_identity, critic_identity, require_backbone_identity

BACKBONES = ("gfp", "fac")
GOAL_ID = re.compile(r".+-singletask-task[1-5]-v[0-9]+")


def _seed(x):
    return type(x) is int and 0 <= x < 2**32


def validate_manifest(manifest):
    if manifest["gap_objective"] not in ("raw_reward", "cost_adjusted"):
        raise ValueError("Choose raw_reward or cost_adjusted; do not mix objectives within a cohort")
    seeds = manifest["paired_rollout_seeds"]
    if (len(seeds) != 16 or not all(_seed(x) for x in seeds)
            or len(set(seeds)) != 16 or not _seed(manifest["candidate_seed"])):
        raise ValueError("Provide a candidate seed and 16 distinct uint32 paired rollout seeds")
    tasks = manifest["tasks"]
    if not (6 <= len(tasks) <= 12):
        raise ValueError("Provide six goal-specific tasks, with a row for each included backbone")
    totals = dict.fromkeys(BACKBONES, 0)
    keys = set()
    for row in tasks:
        task, backbone = row["task"], row["backbone"]
        k = backbone, task
        if backbone not in BACKBONES or not GOAL_ID.fullmatch(task) or k in keys:
            raise ValueError("Use distinct (backbone, OGBench goal ID) entries")
        keys.add(k)
        if row["prefix_policy"] not in ("actor", "selector"):
            raise ValueError("Record actor or selector as the prefix policy")
        if not isinstance(row["selector_p"], (int, float)) or not 0 <= row["selector_p"] <= 1:
            raise ValueError("Record the selector execution probability in [0,1]")
        if row["discount"] != "checkpoint" and (not isinstance(row["discount"], (int, float)) or not 0 <= row["discount"] <= 1):
            raise ValueError("Record the continuation discount in [0,1], or use checkpoint")
        if not _seed(row["prefix_policy_seed"]):
            raise ValueError("Record a uint32 prefix policy seed per task")
        if "critic_repeat" in row and (type(row["critic_repeat"]) is not int or row["critic_repeat"] < 0):
            raise ValueError("critic_repeat must be a nonnegative integer")
        if ("states" in row) == ("selection" in row):
            raise ValueError("Use explicit states or a deterministic eligible-state selection plan")
        if "states" in row:
            coordinates = set()
            for state in row["states"]:
                reset, steps = state["reset_seed"], state["prefix_steps"]
                if not _seed(reset) or type(steps) is not int or not 0 <= steps < 2**32:
                    raise ValueError("Use uint32 reset_seed and prefix_steps")
                coordinates.add((reset, steps))
            n = len(row["states"])
            if len(coordinates) != n:
                raise ValueError("Duplicate replay coordinates within a task entry")
        else:
            pick = row["selection"]
            resets = pick["reset_seeds"]
            n = pick["count"]
            if (not resets or not all(_seed(x) for x in resets)
                    or len(set(resets)) != len(resets) or type(n) is not int
                    or type(pick["max_prefix_steps"]) is not int
                    or not 0 <= pick["max_prefix_steps"] < 2**32
                    or type(pick["stride"]) is not int or pick["stride"] < 1):
                raise ValueError("Invalid deterministic state selection plan")
        if n < 1:
            raise ValueError("Each task must contribute at least one state")
        totals[backbone] += n
    if len({task for _, task in keys}) != 6 and len(keys) != 6:
        raise ValueError("Expected six goal IDs, or six goal–backbone entries if goals are shared")
    if totals != {"gfp": 36, "fac": 36}:
        raise ValueError(f"Expected 36 states per backbone, got {totals}")


def replay_prefix(env_factory, policy, reset_seed, prefix_steps):
    """Restore full episode/wrapper state by replaying seeded actions on a fresh env."""
    env = env_factory()
    try:
        obs, _ = env.reset(seed=reset_seed)
        for step in range(prefix_steps):
            obs, _, terminated, truncated, _ = env.step(policy(obs, reset_seed, step))
            if terminated or truncated:
                raise ValueError("Replay prefix crossed episode termination or truncation")
        return env, obs
    except BaseException:
        env.close()
        raise


def select_states(env_factory, policy, candidates, selection):
    """Select first eligible coordinates in manifest reset order and time order."""
    picked = []
    for reset_seed in selection["reset_seeds"]:
        env = env_factory()
        try:
            obs, _ = env.reset(seed=reset_seed)
            for step in range(selection["max_prefix_steps"] + 1):
                if step % selection["stride"] == 0:
                    _, _, eligible, _ = candidates(obs, reset_seed, step)
                    if eligible:
                        picked.append({"reset_seed": reset_seed, "prefix_steps": step})
                        if len(picked) == selection["count"]:
                            return picked
                if step == selection["max_prefix_steps"]:
                    break
                obs, _, terminated, truncated, _ = env.step(policy(obs, reset_seed, step))
                if terminated or truncated:
                    break
        finally:
            env.close()
    raise ValueError(f"Found only {len(picked)} eligible coordinates; requested {selection['count']}")


def evaluate_task(env_factory, prefix_policy, candidates, actor, selector, selector_with_cost,
                  row, seeds, gap_objective):
    import numpy as np

    coords = row.get("states")
    if coords is None:
        coords = select_states(env_factory, prefix_policy, candidates, row["selection"])
    records = []
    for entry in coords:
        reset, steps = entry["reset_seed"], entry["prefix_steps"]
        env, obs = replay_prefix(env_factory, prefix_policy, reset, steps)
        try:
            expected = np.array(obs, copy=True)
            actor_first, flow_first, eligible, first_cost = candidates(obs, reset, steps)
        finally:
            env.close()
        if not eligible:
            raise ValueError(f"Ineligible state for {row['task']}: reset={reset}, step={steps}")

        def restore(_paired_seed):
            env, obs = replay_prefix(env_factory, prefix_policy, reset, steps)
            if not np.array_equal(expected, np.asarray(obs)):
                env.close()
                raise ValueError("Replay observation differs; cannot align continuation branches")
            return env, obs

        result = continuation_gaps(restore, actor_first, flow_first, actor, selector, seeds,
                                   discount=row["discount"], horizon=128,
                                   flow_first_cost=first_cost if gap_objective == "cost_adjusted" else 0.0,
                                   selector_with_cost=selector_with_cost if gap_objective == "cost_adjusted" else None)
        records.append({**entry, **result})
    return records


def validate_critic_provenance(row, spec, fit, evaluation, saved_critic, default_settings, checkpoint_id):
    """Bind the continuation selector to the completed fitted run and critic bytes."""
    require_backbone_identity(checkpoint_id)
    expected = {"checkpoint_id": checkpoint_id, "backbone": row["backbone"], "task": row["task"],
                "training_seed": spec["seed"], "fit_settings": default_settings}
    if any(fit.get(key) != value for key, value in expected.items()):
        raise ValueError("Use the fitted t=1 BACI critic for this exact task, checkpoint and default method settings")
    repeat = fit.get("critic_repeat")
    if type(repeat) is not int or repeat < 0 or ("critic_repeat" in row and row["critic_repeat"] != repeat):
        raise ValueError("Fitted critic repeat does not match the continuation manifest")
    seed = evaluation.get("evaluation_seed")
    fit_seed = fit.get("fit_seed")
    if not _seed(seed) or not _seed(fit_seed) or fit_seed != seed + 1_000_003 * repeat or not _seed(fit_seed + 70_000):
        raise ValueError("Fitted critic seed does not match the completed evaluation and repeat")
    digest = critic_identity(saved_critic)
    if fit.get("decision_critic_id") != digest:
        raise ValueError("Fit metadata does not identify the same fitted BACI critic contents")
    expected_eval = {k: fit[k] for k in ("checkpoint_id", "backbone", "task", "training_seed", "critic_repeat")}
    expected_eval.update({"benchmark": "ogbench", "mode": "fitted", "t": 1,
                          "radius": default_settings["radius"], "margin": default_settings["margin"],
                          "distance_weight": default_settings["distance_weight"], "decision_critic_id": digest})
    if "critic_repeat" in row:
        expected_eval.update({"cohort": "diagnostic", "episodes": 100, "p": .5})
    if any(evaluation.get(key) != value for key, value in expected_eval.items()):
        raise ValueError("Completed evaluation does not identify the same fitted BACI critic and settings")
    return {"checkpoint_id": checkpoint_id, "decision_critic_id": digest, "critic_repeat": repeat,
            "fit_seed": fit_seed, "evaluation_seed": seed}


def _load_task(row, candidate_seed):
    import flax.serialization
    import jax
    import numpy as np

    from baci.operator import candidate_statistics
    from baci.refinement import BACIConfig, DecisionCriticRefiner
    from .loaders import load_fac, load_gfp

    spec = json.loads(Path(row["loader_config"]).read_text(encoding="utf-8"))
    if spec["env_name"] != row["task"] or str(spec.get("benchmark", "ogbench")).lower() != "ogbench":
        raise ValueError("Loader config does not identify the requested OGBench goal")
    fit_dir = Path(row["fitted_run"])
    fit = json.loads((fit_dir / "critic_fit.json").read_text(encoding="utf-8"))
    evaluation = json.loads((fit_dir / "evaluation.json").read_text(encoding="utf-8"))
    saved_critic = (fit_dir / "decision_critic.msgpack").read_bytes()
    default_settings = asdict(BACIConfig())
    default_settings.pop("p")
    loader = load_gfp if row["backbone"] == "gfp" else load_fac
    adapter, _, env_factory = loader(spec)
    checkpoint_id = backbone_identity(row["backbone"], adapter, frame_stack=spec.get("frame_stack"))
    row["_fit_provenance"] = validate_critic_provenance(
        row, spec, fit, evaluation, saved_critic, default_settings, checkpoint_id
    )
    if row["discount"] == "checkpoint":
        row["discount"] = float(adapter.discount)
        if not 0 <= row["discount"] <= 1:
            raise ValueError("Checkpoint discount is outside [0,1]")
    refiner = DecisionCriticRefiner(adapter, BACIConfig())
    state = refiner.init(fit["fit_seed"] + 70_000)
    state = flax.serialization.from_bytes(state, saved_critic)

    def key(root_seed, step):
        return jax.random.fold_in(jax.random.PRNGKey(root_seed), step)

    def actor_call(obs, rng_key):
        return np.asarray(adapter.actor_action(np.asarray(obs), jax.random.split(rng_key, 3)[0]))

    def selector_call(obs, rng_key):
        action, _ = refiner.act(state, np.asarray(obs), rng_key, p=row["selector_p"])
        return np.asarray(action)

    def prefix(obs, reset_seed, step):
        action = actor_call if row["prefix_policy"] == "actor" else selector_call
        return action(obs, jax.random.fold_in(key(row["prefix_policy_seed"], reset_seed), step))

    def candidates(obs, reset_seed, step):
        obs = np.asarray(obs)
        ak, fk = jax.random.split(jax.random.fold_in(key(candidate_seed, reset_seed), step))
        a = adapter.actor_action(obs, ak)
        f = adapter.flow_action(obs, fk)
        cfg = refiner.config
        c, e, _ = candidate_statistics(a, f, cfg.margin, cfg.distance_weight, cfg.radius)
        return np.asarray(a), np.asarray(f), bool(e), float(c)

    def actor(obs, paired_seed, step):
        return actor_call(obs, key(paired_seed, step))

    def selector(obs, paired_seed, step):
        return selector_call(obs, key(paired_seed, step))

    def selector_with_cost(obs, paired_seed, step):
        action, info = refiner.act(state, np.asarray(obs), key(paired_seed, step), p=row["selector_p"])
        return np.asarray(action), float(info["replacement_cost"]) if bool(info["executed_flow"]) else 0.0

    return env_factory, prefix, candidates, actor, selector, selector_with_cost


def run(manifest, *, load_task=_load_task):
    validate_manifest(manifest)
    objective = manifest["gap_objective"]
    entries = []
    counts = dict.fromkeys(BACKBONES, 0)
    for task_row in manifest["tasks"]:
        row = dict(task_row)
        components = load_task(row, manifest["candidate_seed"])
        records = evaluate_task(*components, row, manifest["paired_rollout_seeds"], objective)
        counts[row["backbone"]] += sum(r["negative_to_positive"] for r in records)
        entries.append({"task": row["task"], "backbone": row["backbone"], "states": records,
                        **({"fit": row["_fit_provenance"]} if "_fit_provenance" in row else {})})
    return {"protocol": "baci-section-5.3-continuation", "gap_objective": objective, "horizon": 128,
            "episode_pairs_per_state_per_policy": 16, "eligible_states_per_backbone": 36,
            "negative_to_positive_by_backbone": counts, "tasks": entries}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        report = run(manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        target = args.output.with_suffix(args.output.suffix + ".tmp")
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        target.replace(args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
