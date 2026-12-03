"""Paired continuation diagnostic with caller-supplied simulator restoration."""
from __future__ import annotations

from statistics import mean


def continuation_gaps(restore, actor_first, flow_first, actor_policy, selector_policy,
                      seeds, *, discount, horizon=128, flow_first_cost=0.0,
                      selector_with_cost=None):
    """Compare forced first actions under actor-only and selector continuation.

    restore(seed) returns (env, observation), with a fresh env restored to the
    same eligible state, goal and time-limit state on every call. Both first
    actions must be fixed at this state. A continuation is called as
    policy(observation, seed, step). Restore must align simulator randomness
    within each pair when the environment supports it.
    Optional costs enter the return only at executed replacements. For the
    selector branch, selector_with_cost(obs, seed, step) returns (action, cost).
    """
    seeds = tuple(seeds)
    if len(seeds) != 16 or len(set(seeds)) != 16 or horizon < 1 or not 0 <= discount <= 1:
        raise ValueError("Use 16 distinct paired seeds, a positive horizon and discount in [0,1]")

    def rollout(initial_action, initial_cost, policy, seed, with_cost):
        env, obs = restore(seed)
        score, weight = 0.0, 1.0
        try:
            for step in range(horizon):
                if step == 0:
                    action, cost = initial_action, initial_cost
                elif with_cost:
                    action, cost = policy(obs, seed, step)
                else:
                    action, cost = policy(obs, seed, step), 0.0
                obs, reward, terminated, truncated, _ = env.step(action)
                score += weight * (float(reward) - float(cost))
                if terminated or truncated:
                    break
                weight *= discount
        finally:
            env.close()
        return score

    result = {}
    for name, policy, with_cost in (("actor", actor_policy, False),
                                    ("selector", selector_with_cost or selector_policy,
                                     selector_with_cost is not None)):
        deltas = [rollout(flow_first, flow_first_cost, policy, seed, with_cost)
                  - rollout(actor_first, 0.0, policy, seed, with_cost) for seed in seeds]
        result[name + "_gap"] = mean(deltas)
        result[name + "_paired_differences"] = deltas
    result["negative_to_positive"] = result["actor_gap"] < 0 < result["selector_gap"]
    return result
