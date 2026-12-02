"""Load public GFP/FAC checkpoints into BACI adapters.

The loader configs use only relative or user-supplied paths; no machine-specific
paths are embedded in the release.
"""
from __future__ import annotations
import importlib
import json
import sys
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import yaml

from baci.adapters import GFPAdapter, FACAdapter


def _read_config(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    return yaml.safe_load(path.read_text())


def _to_numpy_dataset(dataset):
    if hasattr(dataset, "_dict"):
        dataset = dataset._dict
    if hasattr(dataset, "items"):
        return {k: np.asarray(v) for k, v in dataset.items()}
    return {k: np.asarray(dataset[k]) for k in ["observations", "actions", "rewards", "masks", "next_observations"]}


def _checkpoint_inputs(dataset, spec, agent_cfg):
    """Preserve upstream episode-aware frame stacks for visual checkpoints."""
    visual = spec["env_name"].startswith("visual-")
    stack = spec.get("frame_stack")
    if visual:
        if type(stack) is not int or stack < 1 or not agent_cfg.get("encoder"):
            raise ValueError("visual checkpoints require their explicit frame_stack and encoder")
        if not callable(getattr(dataset, "sample", None)) or not hasattr(dataset, "frame_stack"):
            raise ValueError("this upstream dataset does not expose indexed frame stacking")
        dataset.frame_stack = stack
        example = dataset.sample(1, idxs=np.array([0]))
        return dataset, example["observations"], example["actions"]
    if stack is not None:
        raise ValueError("set frame_stack only for a compatible visual checkpoint")
    dataset = _to_numpy_dataset(dataset)
    return dataset, dataset["observations"][:1], dataset["actions"][:1]


def _check_eval_shape(dataset_observations, env, seed):
    obs, _ = env.reset(seed=seed)
    if np.shape(obs) != np.shape(dataset_observations)[1:]:
        raise ValueError(f"checkpoint input shape mismatch: data={np.shape(dataset_observations)[1:]}, eval={np.shape(obs)}")


@contextmanager
def _upstream_path(root):
    root = str(Path(root).resolve())
    sys.path.insert(0, root)
    try:
        yield
    finally:
        if sys.path and sys.path[0] == root:
            sys.path.pop(0)
        for prefix in ("agents", "envs", "utils"):
            stale = [k for k in list(sys.modules) if k == prefix or k.startswith(prefix + ".")]
            for key in stale:
                mod = sys.modules.get(key)
                f = getattr(mod, "__file__", "") or ""
                if f.startswith(root):
                    del sys.modules[key]


def _gfp_d4rl_inputs(d4rl_utils, env_name):
    """Use GFP's own dataset, environment and action preprocessing."""
    def build():
        env = d4rl_utils.make_env(env_name)
        env.reset()
        return env
    env = build()
    try:
        data = d4rl_utils.get_dataset(env, env_name)
        clipped = np.clip(data['actions'], -1 + 1e-5, 1 - 1e-5)
        data = data.copy(add_or_replace={'actions': clipped})
        return env, build, data
    except Exception:
        env.close()
        raise


def load_gfp(spec):
    """Return `(GFPAdapter, dataset, env_factory)` from an official GFP checkpoint.

    Required spec keys:
      upstream_root, checkpoint_dir, checkpoint_epoch, env_name, benchmark,
      config_file, seed
    """
    with _upstream_path(spec["upstream_root"]):
        from agents.gfp import GFPAgent
        from envs.env_utils import make_env_and_datasets
        from utils.flax_utils import restore_agent

        cfg_all = _read_config(spec["config_file"])
        agent_cfg = dict(cfg_all.get("agent", cfg_all))
        benchmark = spec.get("benchmark", "OGBench")
        env_name = spec["env_name"]
        if benchmark.lower() == 'd4rl':
            if any(env_name.startswith(prefix) for prefix in ('pen-', 'hammer-', 'relocate-', 'door-')):
                import d4rl.hand_manipulation_suite  # upstream environment registration
            from envs import d4rl_utils
            env, eval_env_factory, train_dataset = _gfp_d4rl_inputs(d4rl_utils, env_name)
        else:
            try:
                env, eval_env_factory, train_dataset, _ = make_env_and_datasets(benchmark, env_name, frame_stack=spec.get("frame_stack"))
            except TypeError:
                if env_name.startswith("visual-"):
                    raise ValueError("the selected GFP checkout lacks the documented visual loader") from None
                env, train_dataset, _ = make_env_and_datasets(env_name)
                def eval_env_factory():
                    import ogbench
                    return ogbench.make_env_and_datasets(env_name, env_only=True)

        dataset, example_observations, example_actions = _checkpoint_inputs(train_dataset, spec, agent_cfg)
        agent = GFPAgent.create(
            int(spec.get("seed", 0)),
            example_observations,
            example_actions,
            agent_cfg,
        )
        agent = restore_agent(agent, spec["checkpoint_dir"], int(spec["checkpoint_epoch"]))
        env.close()
        validation_env = eval_env_factory()
        try:
            _check_eval_shape(example_observations, validation_env, int(spec.get("seed", 0)))
        finally:
            validation_env.close()
        return GFPAdapter(agent), dataset, eval_env_factory


def load_fac(spec):
    """Return `(FACAdapter, dataset, env_factory)` from an official FAC checkpoint.

    Required spec keys:
      upstream_root, checkpoint_dir, checkpoint_epoch, env_name,
      config_file, seed
    """
    with _upstream_path(spec["upstream_root"]):
        from agents.fac import FACAgent
        from envs.env_utils import make_env_and_datasets
        from utils.flax_utils import restore_agent

        cfg_all = _read_config(spec["config_file"])
        agent_cfg = dict(cfg_all.get("agent", cfg_all))
        env_name = spec["env_name"]
        env, eval_env, train_dataset, _ = make_env_and_datasets(env_name, frame_stack=spec.get("frame_stack"))
        dataset, example_observations, example_actions = _checkpoint_inputs(train_dataset, spec, agent_cfg)
        agent = FACAgent.create(
            int(spec.get("seed", 0)),
            example_observations,
            example_actions,
            agent_cfg,
        )
        agent = restore_agent(agent, spec["checkpoint_dir"], int(spec["checkpoint_epoch"]))
        env.close()

        try:
            _check_eval_shape(example_observations, eval_env, int(spec.get("seed", 0)))
        finally:
            eval_env.close()

        if "singletask" in env_name:
            import ogbench
            from envs.env_utils import EpisodeMonitor, FrameStackWrapper
            def eval_env_factory():
                fresh = EpisodeMonitor(ogbench.make_env_and_datasets(env_name, env_only=True),
                                       filter_regexes=['.*privileged.*', '.*proprio.*'])
                return FrameStackWrapper(fresh, spec["frame_stack"]) if spec.get("frame_stack") else fresh
        else:
            from envs import d4rl_utils
            def eval_env_factory():
                return d4rl_utils.make_env(env_name)
        return FACAdapter(agent), dataset, eval_env_factory
