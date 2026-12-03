"""Synchronized batch-one Actor, Flow, and BACI inference call timing."""
from __future__ import annotations

from statistics import mean, median
from time import perf_counter_ns

import jax


def time_actions(refiner, state, observation, seed, *, p=.5, calls=100, warmups=5):
    if calls < 1 or warmups < 0:
        raise ValueError("Use positive calls and nonnegative warmups")
    root = jax.random.PRNGKey(seed)
    result = {}
    medians = {}
    for mode in ("actor", "flow", "baci"):
        times = []
        for i in range(warmups + calls):
            key = jax.random.fold_in(root, i)
            actor_key, flow_key, _ = jax.random.split(key, 3)
            jax.block_until_ready((key, actor_key, flow_key))
            start = perf_counter_ns()
            if mode == "actor":
                action = refiner.adapter.actor_action(observation, actor_key)
            elif mode == "flow":
                action = refiner.adapter.flow_action(observation, flow_key)
            else:
                action, _ = refiner.act(state, observation, key, p=p)
            jax.block_until_ready(action)
            elapsed = perf_counter_ns() - start
            if i >= warmups:
                times.append(elapsed / 1_000_000)
        result[mode] = mean(times)
        medians[mode] = median(times)
    return {"mean_ms": result, "median_ms": medians,
            "baci_actor_ratio": result["baci"] / result["actor"],
            "median_baci_actor_ratio": medians["baci"] / medians["actor"],
            "warmups": warmups, "calls": calls, "backend": jax.default_backend()}
