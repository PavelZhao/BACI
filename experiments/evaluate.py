"""Environment evaluation for a fitted BACI critic."""
from __future__ import annotations
import numpy as np
import jax


def evaluate_policy(env_factory, refiner, state, seed: int, episodes: int, p: float | None = None):
    returns = []
    successes = []
    for episode in range(episodes):
        env = env_factory()
        obs, _ = env.reset(seed=seed * 100_000 + episode)
        done = False
        total = 0.0
        key = jax.random.PRNGKey(seed * 1_000_003 + episode)
        last_info = {}
        while not done:
            key, action_key = jax.random.split(key)
            action, _ = refiner.act(state, np.asarray(obs), action_key, p=p)
            obs, reward, terminated, truncated, info = env.step(np.asarray(action))
            total += float(reward)
            done = bool(terminated or truncated)
            last_info = info
        returns.append(total)
        if "success" in last_info:
            successes.append(float(last_info["success"]))
        elif "successes" in last_info:
            successes.append(float(np.asarray(last_info["successes"]).mean()))
        env.close()
    return {
        "return_mean": float(np.mean(returns)),
        "return_std_episode": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "success_mean": float(np.mean(successes)) if successes else None,
        "episodes": int(episodes),
    }
