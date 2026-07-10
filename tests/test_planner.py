import numpy as np
import pytest

from dwa.core.config import DWAConfig, RobotLimits
from dwa.core.planner import DWAPlanner
from dwa.core.types import RobotState

LIMITS = RobotLimits()
CONFIG = DWAConfig()
NO_OBSTACLES = np.empty((0, 2))


def make_planner(limits=LIMITS, config=CONFIG):
    return DWAPlanner(limits, config)


def test_dynamic_window_centered_on_current_velocity():
    planner = make_planner()
    w = planner.dynamic_window(RobotState(0, 0, 0, v=0.5, omega=0.1))
    assert w.v_min == pytest.approx(0.5 - LIMITS.max_accel * CONFIG.dt)
    assert w.v_max == pytest.approx(0.5 + LIMITS.max_accel * CONFIG.dt)
    assert w.w_min == pytest.approx(0.1 - LIMITS.max_delta_yaw_rate * CONFIG.dt)
    assert w.w_max == pytest.approx(0.1 + LIMITS.max_delta_yaw_rate * CONFIG.dt)


def test_dynamic_window_clipped_by_mechanical_limits():
    planner = make_planner()
    w = planner.dynamic_window(RobotState(0, 0, 0, v=LIMITS.max_speed,
                                          omega=LIMITS.max_yaw_rate))
    assert w.v_max == LIMITS.max_speed
    assert w.w_max == LIMITS.max_yaw_rate
    w0 = planner.dynamic_window(RobotState(0, 0, 0, v=0.0, omega=0.0))
    assert w0.v_min == LIMITS.min_speed


def test_free_space_accelerates_toward_goal():
    planner = make_planner()
    result = planner.compute_command(RobotState(0, 0, 0), np.array([5.0, 0.0]),
                                     NO_OBSTACLES)
    assert not result.recovery
    # From rest, the best reachable v is the largest grid sample inside V_d
    assert result.command.v == pytest.approx(planner.v_axis[1])
    assert result.debug.admissible.all()          # nothing to collide with
    assert not np.isnan(result.debug.goodness).any()


def test_colliding_arcs_are_not_admissible():
    planner = make_planner()
    # Obstacle 1 m straight ahead: a fast straight arc drives through it,
    # a slow one stops well before (admissible per Eq. 14).
    result = planner.compute_command(RobotState(0, 0, 0), np.array([5.0, 0.0]),
                                     np.array([[1.0, 0.0]]))
    j_straight = int(np.argmin(np.abs(planner.w_axis)))   # ω = 0 column
    i_fast = int(np.argmin(np.abs(planner.v_axis - 1.0125)))
    i_slow = 1
    assert not result.debug.admissible[i_fast, j_straight]
    assert result.debug.admissible[i_slow, j_straight]
    assert not result.recovery


def test_recovery_rotates_toward_goal_side_when_nothing_is_valid():
    planner = make_planner()
    # Obstacle on top of the robot: every arc collides => rotate away (§5.3)
    result = planner.compute_command(RobotState(0, 0, 0), np.array([0.0, 5.0]),
                                     np.array([[0.0, 0.0]]))
    assert result.recovery
    assert result.command.v == 0.0
    # Goal is to the left (+y): turn counterclockwise, clipped to the window
    expected_w = min(LIMITS.max_yaw_rate, LIMITS.max_delta_yaw_rate * CONFIG.dt)
    assert result.command.omega == pytest.approx(expected_w)
    assert result.debug.best_idx is None


def test_minimum_progress_rule_forces_translation():
    # With gains that make "stay put" the raw optimum (only clearance matters),
    # the progress rule must still pick a translating admissible velocity
    # because the goal is far (§5.3 anti-deadlock).
    config = DWAConfig(heading_gain=0.0, clearance_gain=1.0, velocity_gain=0.0)
    planner = make_planner(config=config)
    result = planner.compute_command(RobotState(0, 0, 0), np.array([5.0, 0.0]),
                                     np.array([[0.53, 0.0]]))
    assert not result.recovery
    assert result.command.v >= config.min_translate
