"""BACI decision-critic refinement with frozen actor and flow generators."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, NamedTuple
import jax
import jax.numpy as jnp

from .operator import candidate_statistics, menu_value, select_action
from .optim import Adam, apply_updates


@dataclass(frozen=True)
class BACIConfig:
    critic_updates: int = 50_000
    batch_size: int = 256
    learning_rate: float = 3e-4
    tau: float = 0.005
    t: float = 1.0
    p: float = 0.5
    radius: float = 0.15
    margin: float = 0.10
    distance_weight: float = 0.25


class DecisionCriticState(NamedTuple):
    params: Any
    target_params: Any
    opt_state: Any
    rng: Any
    step: Any


class DecisionCriticRefiner:
    """Fits the BACI decision critic while treating the backbone as immutable."""

    def __init__(self, adapter, config: BACIConfig):
        self.adapter = adapter
        self.config = config
        self.optimizer = Adam(config.learning_rate)

    def init(self, seed: int = 0):
        params = self.adapter.initial_target_critic_params()
        return DecisionCriticState(
            params=params,
            target_params=params,
            opt_state=self.optimizer.init(params),
            rng=jax.random.PRNGKey(seed),
            step=jnp.asarray(0, jnp.int32),
        )

    def _q_min(self, params, observations, actions):
        values = self.adapter.q_values(params, observations, actions)
        return jnp.min(values, axis=0)

    def update(self, state: DecisionCriticState, batch):
        cfg = self.config
        rng, actor_key, flow_key = jax.random.split(state.rng, 3)
        next_obs = batch["next_observations"]
        actor = self.adapter.actor_action(next_obs, actor_key)
        flow = self.adapter.flow_action(next_obs, flow_key)
        cost, eligible, distance = candidate_statistics(
            actor, flow, cfg.margin, cfg.distance_weight, cfg.radius
        )
        q_actor = self._q_min(state.target_params, next_obs, actor)
        q_flow = self._q_min(state.target_params, next_obs, flow)
        continuation = menu_value(q_actor, q_flow, cost, eligible, cfg.t)
        target = jax.lax.stop_gradient(
            batch["rewards"] + self.adapter.discount * batch["masks"] * continuation
        )

        def loss_fn(params):
            q = self.adapter.q_values(params, batch["observations"], batch["actions"])
            return jnp.mean(jnp.square(q - target[None, ...]))

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        updates, opt_state = self.optimizer.update(grads, state.opt_state)
        params = apply_updates(state.params, updates)
        target_params = jax.tree_util.tree_map(
            lambda p, t: cfg.tau * p + (1.0 - cfg.tau) * t,
            params,
            state.target_params,
        )
        new_state = DecisionCriticState(params, target_params, opt_state, rng, state.step + 1)
        metrics = {
            "critic_loss": loss,
            "eligible_rate": jnp.mean(eligible.astype(jnp.float32)),
            "mean_distance": jnp.mean(distance),
            "accepted_if_available_rate": jnp.mean(
                (eligible & (q_flow - q_actor > cost)).astype(jnp.float32)
            ),
        }
        return new_state, metrics

    def act(self, state: DecisionCriticState, observation, key, p: float | None = None):
        cfg = self.config
        p = cfg.p if p is None else float(p)
        actor_key, flow_key, coin_key = jax.random.split(key, 3)
        actor = self.adapter.actor_action(observation, actor_key)
        flow = self.adapter.flow_action(observation, flow_key)
        cost, eligible, distance = candidate_statistics(
            actor, flow, cfg.margin, cfg.distance_weight, cfg.radius
        )
        q_actor = self._q_min(state.params, observation, actor)
        q_flow = self._q_min(state.params, observation, flow)
        action, executed, accepted = select_action(
            actor, flow, q_actor, q_flow, cost, eligible, p, coin_key
        )
        return action, {
            "executed_flow": executed,
            "accepted_flow": accepted,
            "eligible": eligible,
            "distance": distance,
            "replacement_cost": cost,
            "estimated_advantage": q_flow - q_actor,
        }
