"""Environment evaluation for a fitted BACI critic."""
from __future__ import annotations
import numpy as np
import jax


def evaluate_policy(env_factory, refiner, state, seed: int, episodes: int, p: float | None = None, *, benchmark: str | None = None, mode: str = "fitted", record_episodes: bool = False):
    returns = []
    successes = []
    normalized = []
    episode_rows = []
    for episode in range(episodes):
        env = env_factory()
        reset_seed = seed * 100_000 + episode
        obs, _ = env.reset(seed=reset_seed)
        done = False
        total = 0.0
        key = jax.random.PRNGKey(seed * 1_000_003 + episode)
        last_info = {}
        while not done:
            key, action_key = jax.random.split(key)
            obs_array = np.asarray(obs)
            if mode in ("actor", "flow"):
                actor_key, flow_key, _ = jax.random.split(action_key, 3)
                action = (refiner.adapter.actor_action(obs_array, actor_key) if mode == "actor"
                          else refiner.adapter.flow_action(obs_array, flow_key))
            else:
                # In Q-select the caller passes the initial, unfitted target-critic copy.
                action, _ = refiner.act(state, obs_array, action_key, p=p)
            obs, reward, terminated, truncated, info = env.step(np.asarray(action))
            total += float(reward)
            done = bool(terminated or truncated)
            last_info = info
        returns.append(total)
        success = None
        if "success" in last_info:
            success = float(last_info["success"])
        elif "successes" in last_info:
            success = float(np.asarray(last_info["successes"]).mean())
        if success is not None:
            successes.append(success)
        if benchmark == "d4rl":
            normalization = getattr(env, "get_normalized_score", None) or getattr(getattr(env, "unwrapped", env), "get_normalized_score", None)
            if normalization is None:
                env.close()
                raise ValueError("D4RL runs require the benchmark's get_normalized_score method")
            normalized.append(100.0 * float(normalization(total)))
        if record_episodes:
            episode_rows.append({"episode": episode, "reset_seed": reset_seed, "success": success, "return": total,
                                 **({"d4rl_normalized_return": normalized[-1]} if benchmark == "d4rl" else {})})
        env.close()
    if benchmark == "ogbench" and (len(successes) != episodes or any(x not in (0.0, 1.0) for x in successes)):
        raise ValueError("OGBench requires a binary episode success flag for every episode")
    return {
        "d4rl_normalized_return": float(np.mean(normalized)) if normalized else None,
        "ogbench_success_pct": 100.0 * float(np.mean(successes)) if benchmark == "ogbench" else None,
        "return_mean": float(np.mean(returns)),
        "return_std_episode": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "success_mean": float(np.mean(successes)) if successes else None,
        "episodes": int(episodes),
        **({"episode_outcomes": episode_rows} if record_episodes else {}),
    }
