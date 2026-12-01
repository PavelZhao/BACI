"""Small self-contained Adam optimizer used by the decision critic."""
from __future__ import annotations
from typing import Any, NamedTuple
import math
import jax
import jax.numpy as jnp


class AdamState(NamedTuple):
    count: Any
    first: Any
    second: Any


class Adam:
    def __init__(self, learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def init(self, params):
        zero = jax.tree_util.tree_map(jnp.zeros_like, params)
        return AdamState(jnp.asarray(0, jnp.int32), zero, zero)

    def update(self, grads, state: AdamState):
        count = state.count + 1
        first = jax.tree_util.tree_map(
            lambda m, g: self.beta1 * m + (1.0 - self.beta1) * g,
            state.first,
            grads,
        )
        second = jax.tree_util.tree_map(
            lambda v, g: self.beta2 * v + (1.0 - self.beta2) * jnp.square(g),
            state.second,
            grads,
        )
        bc1 = -jnp.expm1(count * math.log(self.beta1))
        bc2 = -jnp.expm1(count * math.log(self.beta2))
        updates = jax.tree_util.tree_map(
            lambda m, v: -self.lr * (m / bc1) / (jnp.sqrt(v / bc2) + self.eps),
            first,
            second,
        )
        return updates, AdamState(count, first, second)


def apply_updates(params, updates):
    return jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
