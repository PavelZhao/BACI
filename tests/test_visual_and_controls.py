"""CPU-only checks using synthetic observations, without benchmark assets."""
import unittest

import jax.numpy as jnp
import numpy as np

from baci.operator import menu_value
from experiments.common import sample_batch
from experiments.evaluate import evaluate_policy
from experiments.loaders import _checkpoint_inputs, _check_eval_shape


class TinyStackDataset:
    frame_stack = None
    def __getitem__(self, key):
        return np.zeros((3, 2, 2, 3))
    def sample(self, batch_size, *, idxs):
        self.last_indices = idxs
        return {"observations": np.zeros((batch_size, 2, 2, self.frame_stack * 3)),
                "next_observations": np.ones((batch_size, 2, 2, self.frame_stack * 3)),
                "actions": np.zeros((batch_size, 1))}


class TinyEnv:
    def reset(self, seed):
        return np.zeros((2, 2, 9)), {}
    def step(self, action):
        return np.zeros((2, 2, 9)), float(action[0]), True, False, {"success": 1}
    def close(self):
        pass


class Adapter:
    def actor_action(self, obs, key):
        return np.array([.25])
    def flow_action(self, obs, key):
        return np.array([.75])


class Refiner:
    adapter = Adapter()
    def act(self, state, obs, key, p):
        return np.array([state]), {}


class VisualAndControlTests(unittest.TestCase):
    def test_visual_frames_pass_through_native_sampler(self):
        ds = TinyStackDataset()
        spec = {"env_name": "visual-cube-single-play-singletask-task1-v0", "frame_stack": 3}
        loader_result, example_obs, _ = _checkpoint_inputs(ds, spec, {"encoder": "impala_small"})
        self.assertIs(loader_result, ds)
        self.assertEqual(example_obs.shape, (1,2,2,9))
        batch = sample_batch(ds, np.random.default_rng(0), 2)
        self.assertEqual(batch["next_observations"].shape, (2,2,2,9))
        _check_eval_shape(example_obs, TinyEnv(), 0)
        with self.assertRaises(ValueError):
            _check_eval_shape(example_obs[..., :3], TinyEnv(), 0)
        with self.assertRaises(ValueError):
            _checkpoint_inputs(ds, {"env_name": spec["env_name"]}, {"encoder": "impala_small"})

    def test_evaluation_routes_actor_flow_and_critic_modes(self):
        for mode, value in (("actor", .25), ("flow", .75), ("q_select", .5), ("fitted", .5)):
            report = evaluate_policy(TinyEnv, Refiner(), .5, 0, 2, p=.5, benchmark="ogbench", mode=mode)
            self.assertEqual(report["return_mean"], value)
            self.assertEqual(report["ogbench_success_pct"], 100.0)

    def test_ineligible_flow_cannot_poison_actor_backup(self):
        value = menu_value(jnp.array([2.0]), jnp.array([np.nan]), jnp.array([np.nan]), jnp.array([False]), 1.0)
        self.assertEqual(float(value[0]), 2.0)


if __name__ == "__main__":
    unittest.main()
