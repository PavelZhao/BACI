"""Paired continuation diagnostic with caller-supplied simulator restoration."""
from __future__ import annotations

from statistics import mean


def continuation_gaps(restore, actor_first, flow_first, actor_policy, selector_policy,
                      seeds, *, discount, horizon=128):
    """Compare forced first actions under actor-only and selector continuation.

    restore(seed) returns (env, observation), with a fresh env restored to the
    same eligible state, goal and time-limit state on every call. Both first
    actions must be fixed at this state. A continuation is called as
    policy(observation, seed, step). Restore must align simulator randomness
    within each pair when the environment supports it.
    """
    seeds = tuple(seeds)
    if len(seeds) != 16 or len(set(seeds)) != 16 or horizon < 1 or not 0 <= discount <= 1:
        raise ValueError("Use 16 distinct paired seeds, a positive horizon and discount in [0,1]")

    def rollout(initial_action, policy, seed):
        env, obs = restore(seed)
        score, weight = 0.0, 1.0
        try:
            for step in range(horizon):
                action = initial_action if step == 0 else policy(obs, seed, step)
                obs, reward, terminated, truncated, _ = env.step(action)
                score += weight * float(reward)
                if terminated or truncated:
                    break
                weight *= discount
        finally:
            env.close()
        return score

    result = {}
    for name, policy in (("actor", actor_policy), ("selector", selector_policy)):
        deltas = [rollout(flow_first, policy, seed) - rollout(actor_first, policy, seed) for seed in seeds]
        result[name + "_gap"] = mean(deltas)
        result[name + "_paired_differences"] = deltas
    result["negative_to_positive"] = result["actor_gap"] < 0 < result["selector_gap"]
    return result
