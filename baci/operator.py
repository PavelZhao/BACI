"""Pure JAX BACI candidate and selection operators."""
from __future__ import annotations
import jax
import jax.numpy as jnp


def candidate_statistics(actor_action, flow_action, margin: float, distance_weight: float, radius: float):
    """Return replacement cost, eligibility, and normalized squared distance.

    For clipped actions in [-1, 1]^d, the distance is in [0, 1].
    """
    actor_action = jnp.asarray(actor_action)
    flow_action = jnp.asarray(flow_action)
    distance = jnp.mean(jnp.square(flow_action - actor_action), axis=-1) / 4.0
    finite = jnp.all(jnp.isfinite(actor_action), axis=-1) & jnp.all(jnp.isfinite(flow_action), axis=-1)
    distinct = jnp.max(jnp.abs(flow_action - actor_action), axis=-1) > 0.0
    eligible = finite & distinct & (distance <= radius)
    cost = margin + distance_weight * distance
    return cost, eligible, distance


def menu_value(q_actor, q_flow, cost, eligible, t: float):
    """Cost-adjusted recursive continuation used by the BACI Bellman target."""
    q_actor = jnp.asarray(q_actor)
    q_flow = jnp.asarray(q_flow)
    eligible = jnp.asarray(eligible, dtype=bool)
    advantage = jnp.where(eligible, q_flow - q_actor - cost, 0.0)
    return q_actor + jnp.asarray(t, q_actor.dtype) * jax.nn.relu(advantage)


def select_action(actor_action, flow_action, q_actor, q_flow, cost, eligible, p: float, key):
    """Select an unchanged flow proposal or fall back to the already sampled actor action."""
    accepted = eligible & (q_flow - q_actor > cost)
    execute = accepted & jax.random.bernoulli(key, p=jnp.asarray(p), shape=accepted.shape)
    action = jnp.where(execute[..., None], flow_action, actor_action)
    return action, execute, accepted
