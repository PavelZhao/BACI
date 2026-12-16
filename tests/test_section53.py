"""Synthetic tests; no MuJoCo, pretrained policy, or logged trajectories needed."""
from math import isclose

from unittest import TestCase

from experiments.aggregate import MAIN_FIT_SETTINGS
from experiments.aggregate_latency import aggregate
from experiments.paper_tables import DEFAULT_RUN_ROOT, commands
from experiments.run_continuation import evaluate_task, run, validate_critic_provenance, validate_manifest


class PairedMDP:
    def __init__(self):
        self.state = None

    def reset(self, *, seed):
        self.state = "prefix"
        self.seed = seed
        return self.state, {}

    def step(self, action):
        if self.state == "prefix":
            assert action == 0
            self.state = "x"
            return self.state, 0., False, False, {}
        if self.state == "x" and action == 1:
            self.state = "y"
            return self.state, -1., False, False, {}
        return self.state, 3. if self.state == "y" and action == 1 else 0., True, False, {}

    def close(self):
        pass


def _zero(obs, seed, step):
    return 0


def _one(obs, seed, step):
    return 1


def _candidates(obs, seed, step):
    return 0, 1, obs == "x", .2


def _one_with_cost(obs, seed, step):
    return 1, .3


def _task(b, i):
    return {"backbone": b, "task": f"cube-double-play-singletask-task{i}-v0",
            "discount": .9, "selector_p": 1., "prefix_policy": "actor",
            "prefix_policy_seed": 20, "selection": {"reset_seeds": list(range(12)),
            "max_prefix_steps": 2, "stride": 1, "count": 12}}


def _manifest():
    return {"candidate_seed": 31, "gap_objective": "raw_reward", "paired_rollout_seeds": list(range(16)),
            "tasks": [_task(b, i) for b in ("gfp", "fac") for i in range(1, 4)]}


def test_saved_replay_coordinates_and_state_selection_agree():
    row = _task("gfp", 1)
    kwargs = (PairedMDP, _zero, _candidates, _zero, _one, _one_with_cost)
    selected = evaluate_task(*kwargs, row, range(16), "raw_reward")
    assert len(selected) == 12
    assert all(x["prefix_steps"] == 1 and x["negative_to_positive"] for x in selected)
    assert isclose(selected[0]["actor_gap"], -1.)
    assert isclose(selected[0]["selector_gap"], 1.7)
    row.pop("selection")
    row["states"] = [{k: x[k] for k in ("reset_seed", "prefix_steps")} for x in selected]
    assert evaluate_task(*kwargs, row, range(16), "raw_reward") == selected
    with_cost = evaluate_task(*kwargs, row, range(16), "cost_adjusted")
    assert isclose(with_cost[0]["actor_gap"], -1.2)
    assert isclose(with_cost[0]["selector_gap"], 1.23)


def test_paper_cohort_and_eligibility():
    manifest = _manifest()
    data = run(manifest, load_task=lambda *_: (PairedMDP, _zero, _candidates, _zero, _one, _one_with_cost))
    assert data["negative_to_positive_by_backbone"] == {"gfp": 36, "fac": 36}
    manifest["tasks"][0]["selection"]["count"] = 10
    with TestCase().assertRaisesRegex(ValueError, "36 states"):
        validate_manifest(manifest)
    row = _task("gfp", 1)
    row.pop("selection")
    row["states"] = [{"reset_seed": 4, "prefix_steps": 0}]
    with TestCase().assertRaisesRegex(ValueError, "Ineligible state"):
        evaluate_task(PairedMDP, _zero, _candidates, _zero, _one, _one_with_cost, row, range(16), "raw_reward")


def test_latency_means_the_individual_ratios_and_rejects_missing_tasks():
    plans = {b: [f"task{k}" for k in range(15)] for b in ("gfp", "fac")}
    rows = [{"backbone": b, "task": name, "warmups": 5, "calls": 100, "p": .5,
             "fit_settings": dict(MAIN_FIT_SETTINGS), "backend": "cpu", "device_kind": "cpu",
             "jax_version": "0.4.38", "jaxlib_version": "0.4.38",
             "median_ms": {"actor": k + 1, "flow": 3, "baci": 2 * (k + 1) if k else 20}}
            for b, names in plans.items() for k, name in enumerate(names)]
    score = aggregate(rows, plans)["groups"]["gfp"]
    assert score["n_tasks"] == 15
    assert isclose(score["mean_per_task_median_baci_actor_ratio"], (20 + 2 * 14) / 15)
    assert not isclose(score["mean_per_task_median_baci_actor_ratio"],
                      score["mean_task_median_ms"]["baci"] / score["mean_task_median_ms"]["actor"])
    with TestCase().assertRaisesRegex(ValueError, "Incomplete"):
        aggregate(rows[:-1], plans)
    rows[0]["mean_ms"] = rows[0].pop("median_ms")
    with TestCase().assertRaisesRegex(ValueError, "median_ms"):
        aggregate(rows, plans)


def test_reference_manifests_match_the_paper_counts():
    import json
    from pathlib import Path
    cfg = Path(__file__).resolve().parents[1] / "configs"
    manifest = json.loads((cfg / "continuation_paper.json").read_text())
    validate_manifest(manifest)
    assert len({r["task"] for r in manifest["tasks"]}) == 6
    assert len(manifest["paired_rollout_seeds"]) == 16
    plan = {c[c.index("--output") + 1] for c in commands("6", "loader_configs", DEFAULT_RUN_ROOT, 20)}
    assert len(manifest["tasks"]) == 12
    assert all(r["critic_repeat"] == 1 and r["fitted_run"] in plan for r in manifest["tasks"])
    fixed = json.loads((cfg / "latency_paper.json").read_text())
    assert set(fixed) == {"gfp", "fac"}
    assert all(len(ids) == len(set(ids)) == 15 for ids in fixed.values())



def test_continuation_fit_provenance_rejects_wrong_repeat_seed_and_bytes():
    from experiments.model_identity import critic_identity

    weight_bytes = b"synthetic, not a checkpoint"
    row = {"backbone": "gfp", "task": "dummy-singletask-task1-v0", "critic_repeat": 1}
    spec = {"checkpoint_dir": "dummy", "checkpoint_epoch": 9, "seed": 0}
    checkpoint = "weights-v1:" + "a" * 64
    settings = {"radius": .15, "margin": .10, "distance_weight": .25, "t": 1}
    fit = {**row, "fit_settings": settings, "fit_seed": 1_000_023,
           "checkpoint_id": checkpoint, "training_seed": 0,
           "decision_critic_id": critic_identity(weight_bytes)}
    evaluation = {**row, "evaluation_seed": 20, "checkpoint_id": checkpoint, "training_seed": 0,
                  "decision_critic_id": critic_identity(weight_bytes),
                  **settings, "benchmark": "ogbench", "mode": "fitted", "p": .5,
                  "cohort": "diagnostic", "episodes": 100}
    out = validate_critic_provenance(row, spec, fit, evaluation, weight_bytes, settings, checkpoint)
    assert out["critic_repeat"] == 1 and out["evaluation_seed"] == 20
    with TestCase().assertRaisesRegex(ValueError, "repeat"):
        validate_critic_provenance(row, spec, dict(fit, critic_repeat=2), evaluation, weight_bytes, settings, checkpoint)
    with TestCase().assertRaisesRegex(ValueError, "seed"):
        validate_critic_provenance(row, spec, dict(fit, fit_seed=13), evaluation, weight_bytes, settings, checkpoint)
    with TestCase().assertRaisesRegex(ValueError, "same fitted BACI critic"):
        validate_critic_provenance(row, spec, fit, evaluation, b"wrong", settings, checkpoint)
    with TestCase().assertRaisesRegex(ValueError, "exact task, checkpoint"):
        validate_critic_provenance(row, spec, fit, evaluation, weight_bytes, settings, "weights-v1:" + "b" * 64)
