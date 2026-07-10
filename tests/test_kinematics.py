import numpy as np
import pytest

from dwa.core import kinematics
from dwa.core.types import RobotState, VelocityCommand


def test_step_straight_line():
    state = RobotState(x=0.0, y=0.0, theta=0.0)
    new = kinematics.step(state, VelocityCommand(v=1.0, omega=0.0), dt=0.1)
    assert new.x == pytest.approx(0.1)
    assert new.y == pytest.approx(0.0)
    assert new.theta == pytest.approx(0.0)
    assert new.v == 1.0 and new.omega == 0.0


def test_step_updates_heading_before_position():
    # The discrete model rotates first, then translates along the NEW heading.
    state = RobotState(x=0.0, y=0.0, theta=0.0)
    new = kinematics.step(state, VelocityCommand(v=1.0, omega=1.0), dt=0.1)
    assert new.theta == pytest.approx(0.1)
    assert new.x == pytest.approx(np.cos(0.1) * 0.1)
    assert new.y == pytest.approx(np.sin(0.1) * 0.1)


def test_step_pure_rotation_keeps_position():
    state = RobotState(x=1.0, y=2.0, theta=0.3)
    new = kinematics.step(state, VelocityCommand(v=0.0, omega=0.5), dt=0.1)
    assert new.x == 1.0 and new.y == 2.0
    assert new.theta == pytest.approx(0.35)


def test_rollout_straight_row_is_a_line():
    v_grid = np.array([[1.0]])
    w_grid = np.array([[0.0]])
    theta0 = 0.7
    px, py, theta_end = kinematics.rollout_arcs(0.5, -0.2, theta0, v_grid,
                                                w_grid, predict_time=2.0,
                                                n_steps=21)
    t = np.linspace(0.0, 2.0, 21)
    np.testing.assert_allclose(px[0, 0], 0.5 + np.cos(theta0) * t)
    np.testing.assert_allclose(py[0, 0], -0.2 + np.sin(theta0) * t)
    assert theta_end[0, 0] == pytest.approx(theta0)


def test_rollout_arc_lies_on_circle_of_radius_v_over_w():
    x0, y0, theta0, v, w = 0.3, -0.2, 0.7, 1.2, 0.9
    px, py, theta_end = kinematics.rollout_arcs(
        x0, y0, theta0, np.array([[v]]), np.array([[w]]),
        predict_time=2.0, n_steps=21)
    # Closed form (Eq. 7, 9): the arc is a circle of radius r = v/ω centered
    # at (x0 − r·sin θ0, y0 + r·cos θ0).
    r = v / w
    cx, cy = x0 - r * np.sin(theta0), y0 + r * np.cos(theta0)
    radii = np.hypot(px[0, 0] - cx, py[0, 0] - cy)
    np.testing.assert_allclose(radii, np.full(21, abs(r)), atol=1e-12)
    assert theta_end[0, 0] == pytest.approx(theta0 + w * 2.0)


def test_rollout_treats_tiny_omega_as_straight():
    px, py, _ = kinematics.rollout_arcs(
        0.0, 0.0, 0.0, np.array([[1.0]]), np.array([[1e-8]]),
        predict_time=2.0, n_steps=21)
    np.testing.assert_allclose(py[0, 0], np.zeros(21))
    assert px[0, 0][-1] == pytest.approx(2.0)
