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
        try:
            env, eval_env_factory, train_dataset, _ = make_env_and_datasets(benchmark, env_name)
        except TypeError:
            env, train_dataset, _ = make_env_and_datasets(env_name)
            def eval_env_factory():
                import ogbench
                return ogbench.make_env_and_datasets(env_name, env_only=True)

        dataset = _to_numpy_dataset(train_dataset)
        agent = GFPAgent.create(
            int(spec.get("seed", 0)),
            dataset["observations"][:1],
            dataset["actions"][:1],
            agent_cfg,
        )
        agent = restore_agent(agent, spec["checkpoint_dir"], int(spec["checkpoint_epoch"]))
        env.close()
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
        env, eval_env, train_dataset, _ = make_env_and_datasets(env_name)
        dataset = _to_numpy_dataset(train_dataset)
        agent = FACAgent.create(
            int(spec.get("seed", 0)),
            dataset["observations"][:1],
            dataset["actions"][:1],
            agent_cfg,
        )
        agent = restore_agent(agent, spec["checkpoint_dir"], int(spec["checkpoint_epoch"]))
        env.close()

        def eval_env_factory():
            new_env, _, _, _ = make_env_and_datasets(env_name)
            return new_env

        try:
            eval_env.close()
        except Exception:
            pass
        return FACAdapter(agent), dataset, eval_env_factory
