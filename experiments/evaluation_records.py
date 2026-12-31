"""Validate evaluation summaries against redundant fields and optional rollouts."""
from __future__ import annotations

import math


def _number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid evaluation {field}: expected a finite number")
    return value


def _agree(a, b, fields):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(f"Contradictory evaluation metrics: {fields}")


def evaluation_score(record, *, require_metric=True):
    """Return the canonical score; never substitute a conflicting alias.

    Older D4RL episode logs omit normalized returns, so only compare that
    mean if every recorded episode supplies one. Raw returns are not a
    substitute for the environment's normalization.
    """
    benchmark = record.get("benchmark")
    if benchmark not in ("ogbench", "d4rl"):
        raise ValueError("Unknown evaluation benchmark")
    metric = "ogbench_success_pct" if benchmark == "ogbench" else "d4rl_normalized_return"
    episodes = record.get("episodes")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("Invalid evaluation episode count")
    score = _number(record[metric], metric) if metric in record else None
    if require_metric and score is None:
        raise ValueError(f"Missing evaluation {metric}")
    if "score" in record:
        alias = _number(record["score"], "score")
        if score is not None:
            _agree(alias, score, f"score vs {metric}")
        else:
            score = alias
    if benchmark == "ogbench":
        if score is not None:
            if not 0 <= score <= 100:
                raise ValueError("Invalid OGBench success percentage")
            successes = score * episodes / 100
            _agree(successes, round(successes), "OGBench score vs integer episode successes")
        if "success_mean" in record:
            success_mean = _number(record["success_mean"], "success_mean")
            if not 0 <= success_mean <= 1:
                raise ValueError("Invalid evaluation success_mean")
            if score is not None:
                _agree(success_mean * 100, score, "success_mean vs OGBench score")
    # Check any recorded outcomes, without imposing them on existing runs.
    if "episode_outcomes" in record:
        rows = record["episode_outcomes"]
        seed = record.get("evaluation_seed")
        if not isinstance(rows, list) or len(rows) != episodes or type(seed) is not int or seed < 0:
            raise ValueError("Missing or inconsistent episode/reset IDs")
        seen = set()
        successes = []
        normalized = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Invalid evaluation episode outcome")
            index, reset = row.get("episode"), row.get("reset_seed")
            if (type(index) is not int or not 0 <= index < episodes or index in seen
                    or type(reset) is not int or reset != seed * 100_000 + index):
                raise ValueError("Missing or inconsistent episode/reset IDs")
            seen.add(index)
            if benchmark == "ogbench":
                value = _number(row.get("success"), "episode success")
                if value not in (0, 1):
                    raise ValueError("Expected binary episode success")
                successes.append(value)
            elif "d4rl_normalized_return" in row:
                normalized.append(_number(row["d4rl_normalized_return"], "episode normalized return"))
        if benchmark == "ogbench":
            reconstructed = 100 * sum(successes) / episodes
            if score is not None:
                _agree(reconstructed, score, "episode successes vs OGBench score")
            if "success_mean" in record:
                _agree(reconstructed, record["success_mean"] * 100, "episode successes vs success_mean")
        elif normalized:
            if len(normalized) != episodes:
                raise ValueError("Incomplete D4RL episode normalized returns")
            if score is not None:
                _agree(math.fsum(normalized) / episodes, score, "episode normalized returns vs D4RL score")
    return score
