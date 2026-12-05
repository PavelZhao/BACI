from types import SimpleNamespace
import shutil

from flax.serialization import msgpack_restore, msgpack_serialize
import numpy as np
import pytest

from experiments.model_identity import (
    backbone_identity, critic_identity, require_backbone_identity, validate_reused_critic,
)


def gfp(path):
    state = msgpack_restore(path.read_bytes())
    return SimpleNamespace(agent=SimpleNamespace(
        config={"discount": .99, "flow_steps": 10},
        network=SimpleNamespace(params=state),
    ))


def test_identity_tracks_actual_loaded_weights_not_path(tmp_path):
    first = tmp_path / "params_9.msgpack"
    moved = tmp_path / "copied.msgpack"
    first.write_bytes(msgpack_serialize({"actor": np.array([0, 1], dtype=np.float32)}))
    shutil.copyfile(first, moved)
    original = backbone_identity("gfp", gfp(first))
    assert require_backbone_identity(original) == backbone_identity("gfp", gfp(moved))
    first.write_bytes(msgpack_serialize({"actor": np.array([0, 2], dtype=np.float32)}))
    assert backbone_identity("gfp", gfp(first)) != original
    assert backbone_identity("gfp", gfp(moved), frame_stack=3) != original
    with pytest.raises(ValueError, match="path-only"):
        require_backbone_identity("1" * 128)


def test_fac_covers_both_networks_and_config():
    agent = SimpleNamespace(config={"discount": .99},
                            ac_network=SimpleNamespace(params={"actor": np.ones(2), "critic": np.zeros(1)}),
                            bc_network=SimpleNamespace(params={"flow": np.zeros(2)}))
    adapter = SimpleNamespace(agent=agent)
    start = backbone_identity("fac", adapter)
    agent.ac_network.params = dict(reversed(list(agent.ac_network.params.items())))
    assert backbone_identity("fac", adapter) == start
    agent.bc_network.params["flow"][0] = 1
    assert backbone_identity("fac", adapter) != start
    agent.bc_network.params["flow"][0] = 0
    assert backbone_identity("fac", adapter) == start
    agent.config["discount"] = .98
    assert backbone_identity("fac", adapter) != start


def test_reused_critic_checks_bytes_as_well_as_model():
    settings = {"checkpoint_id": "weights-v1:" + "1" * 64, "fit_seed": 10}
    data = b"fitted critic"
    meta = {**settings, "decision_critic_id": critic_identity(data)}
    assert validate_reused_critic(settings, meta, data) == meta["decision_critic_id"]
    with pytest.raises(ValueError, match="Saved critic contents"):
        validate_reused_critic(settings, meta, b"replacement")
    with pytest.raises(ValueError, match="backbone identity"):
        validate_reused_critic(dict(settings, checkpoint_id="weights-v1:" + "2" * 64), meta, data)


def test_experiment_entrypoint_emits_identity_of_loaded_backbone(monkeypatch, tmp_path):
    import json
    import sys
    from experiments import evaluate, loaders, run_experiment
    import baci.refinement as refinement

    class Refiner:
        def __init__(self, adapter, config):
            pass

        def init(self, seed):
            return {}

    monkeypatch.setattr(refinement, "DecisionCriticRefiner", Refiner)
    monkeypatch.setattr(loaders, "load_gfp", lambda spec: (
        gfp(tmp_path / spec["checkpoint_dir"]), None, None
    ))
    monkeypatch.setattr(evaluate, "evaluate_policy", lambda *args, **kwargs: {})
    config = tmp_path / "run.json"

    def run(path, output):
        config.write_text(json.dumps({"env_name": "toy", "checkpoint_dir": str(path),
                                      "checkpoint_epoch": 9, "seed": 0}))
        out = tmp_path / output
        monkeypatch.setattr(sys, "argv", ["run_experiment", "--loader", "gfp", "--loader-config", str(config),
                                         "--output", str(out), "--seed", "0", "--eval-episodes", "1",
                                         "--mode", "actor"])
        run_experiment.main()
        return json.loads((out / "evaluation.json").read_text())["checkpoint_id"]

    first = tmp_path / "params_9"
    second = tmp_path / "relocated"
    first.write_bytes(msgpack_serialize({"actor": np.zeros(2, dtype=np.float32)}))
    shutil.copyfile(first, second)
    model = run(first, "original")
    assert run(second, "copied") == model
    first.write_bytes(msgpack_serialize({"actor": np.ones(2, dtype=np.float32)}))
    assert run(first, "overwritten") != model
