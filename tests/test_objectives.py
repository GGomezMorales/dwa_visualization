import numpy as np
import pytest

from dwa.core.objectives import (heading_cost, normalize_over_mask,
                                 obstacle_cost, velocity_cost)


def test_heading_cost_zero_when_pointing_at_goal():
    c = heading_cost(np.array(0.0), np.array(0.0), np.array(0.0),
                     goal=np.array([1.0, 0.0]))
    assert c == pytest.approx(0.0)


def test_heading_cost_pi_when_goal_behind():
    c = heading_cost(np.array(0.0), np.array(0.0), np.array(0.0),
                     goal=np.array([-1.0, 0.0]))
    assert c == pytest.approx(np.pi)


def test_heading_cost_wraps_angle_difference():
    # End heading 3π/4, goal direction −3π/4: raw difference is 3π/2 but the
    # wrapped misalignment is π/2.
    c = heading_cost(np.array(0.0), np.array(0.0), np.array(3 * np.pi / 4),
                     goal=np.array([-1.0, -1.0]))
    assert c == pytest.approx(np.pi / 2)


def test_obstacle_cost_decreases_with_distance_and_is_capped():
    dists = np.array([0.0, 0.5, 1.0, 2.0])
    c = obstacle_cost(dists, robot_radius=0.45)
    assert np.all(np.diff(c) <= 0)                    # monotonically repels less
    assert c[0] == pytest.approx(1.0 / (0.45 + 1e-3))  # capped near the radius


def test_velocity_cost_zero_at_max_speed():
    v = np.array([0.0, 0.75, 1.5])
    c = velocity_cost(v, max_speed=1.5)
    np.testing.assert_allclose(c, [1.5, 0.75, 0.0])


def test_normalize_maps_masked_range_to_unit_interval():
    a = np.array([[0.0, 2.0], [4.0, 100.0]])
    mask = np.array([[True, True], [True, False]])
    out = normalize_over_mask(a, mask)
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(0.5)
    assert out[1, 0] == pytest.approx(1.0)


def test_normalize_empty_mask_returns_zeros():
    a = np.ones((2, 2))
    out = normalize_over_mask(a, np.zeros((2, 2), dtype=bool))
    np.testing.assert_allclose(out, np.zeros((2, 2)))


def test_normalize_constant_values_returns_ones_on_mask():
    a = np.full((2, 2), 3.0)
    mask = np.array([[True, False], [False, True]])
    out = normalize_over_mask(a, mask)
    np.testing.assert_allclose(out, [[1.0, 0.0], [0.0, 1.0]])
