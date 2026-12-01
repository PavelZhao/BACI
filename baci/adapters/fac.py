"""Adapter for the public Flow Actor-Critic agent object."""
from __future__ import annotations
import jax
import jax.numpy as jnp


class FACAdapter:
    def __init__(self, agent):
        self.agent = agent
        self.discount = float(agent.config["discount"])

    def actor_action(self, observations, key):
        return self.agent.sample_actions(observations=observations, seed=key)

    def flow_action(self, observations, key):
        noises = jax.random.normal(
            key,
            (*observations.shape[:-len(self.agent.config["ob_dims"])], self.agent.config["action_dim"]),
        )
        return self.agent.compute_flow_actions(observations, noises)

    def initial_target_critic_params(self):
        return self.agent.ac_network.params["modules_target_critic"]

    def q_values(self, critic_params, observations, actions):
        full = dict(self.agent.ac_network.params)
        full["modules_critic"] = critic_params
        return self.agent.ac_network.select("critic")(observations, actions=actions, params=full)
