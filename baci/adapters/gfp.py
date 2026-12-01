"""Adapter for the public Guided Flow Policy agent object."""
from __future__ import annotations


class GFPAdapter:
    def __init__(self, agent):
        self.agent = agent
        self.discount = float(agent.config["discount"])

    def actor_action(self, observations, key):
        return self.agent.sample_actions(observations=observations, seed=key)

    def flow_action(self, observations, key):
        return self.agent.sample_flow_actions(observations=observations, seed=key)

    def initial_target_critic_params(self):
        return self.agent.network.params["modules_target_critic"]

    def q_values(self, critic_params, observations, actions):
        full = dict(self.agent.network.params)
        full["modules_critic"] = critic_params
        return self.agent.network.select("critic")(observations, actions, params=full)
