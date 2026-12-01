import jax
import jax.numpy as jnp
from baci.operator import candidate_statistics, menu_value, select_action


def test_distance_and_cost():
    actor = jnp.array([[0.0, 0.0]])
    flow = jnp.array([[1.0, -1.0]])
    cost, eligible, distance = candidate_statistics(actor, flow, 0.10, 0.25, 0.15)
    assert jnp.allclose(distance, jnp.array([0.25]))
    assert bool(eligible[0]) is False
    assert jnp.allclose(cost, jnp.array([0.1625]))


def test_t_zero_is_actor_evaluation():
    qa = jnp.array([2.0])
    qf = jnp.array([10.0])
    value = menu_value(qa, qf, jnp.array([0.1]), jnp.array([True]), 0.0)
    assert jnp.allclose(value, qa)


def test_t_one_uses_positive_cost_adjusted_gain():
    qa = jnp.array([2.0])
    qf = jnp.array([3.0])
    value = menu_value(qa, qf, jnp.array([0.25]), jnp.array([True]), 1.0)
    assert jnp.allclose(value, jnp.array([2.75]))


def test_p_zero_exact_actor_fallback():
    actor = jnp.array([[0.1, -0.2]])
    flow = jnp.array([[0.4, 0.3]])
    out, executed, accepted = select_action(
        actor, flow, jnp.array([0.0]), jnp.array([2.0]), jnp.array([0.1]),
        jnp.array([True]), 0.0, jax.random.PRNGKey(0)
    )
    assert bool(accepted[0]) is True
    assert bool(executed[0]) is False
    assert jnp.array_equal(out, actor)
