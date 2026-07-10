"""Cost terms of the DWA objective function (Eq. 13).

Maximizing  G(v,ω) = α·heading + β·dist + γ·vel  is equivalent to MINIMIZING
a cost with three terms that penalize the opposite of each desire:

    cost(v,ω) = α·c_head + β·c_obst + γ·c_vel ,   with
        c_head = |Δθ|              (0 when pointing straight at the goal)
        c_obst = 1 / dist(v,ω)     (grows when approaching an obstacle)
        c_vel  = v_max − v         (0 at maximum speed)

The unnormalized form is used because its gradient stays consistent even when
the dynamic window is tiny (e.g. starting from rest): the velocity term always
rewards accelerating. None of the three terms is dispensable: clearance +
velocity alone wander without reaching the goal; heading alone gets stuck at
the first obstacle. Their combination yields robust navigation.
"""
from __future__ import annotations

import numpy as np


def heading_cost(x_end: np.ndarray, y_end: np.ndarray, theta_end: np.ndarray,
                 goal: np.ndarray) -> np.ndarray:
    """Misalignment |Δθ| with the goal, measured at the PREDICTED arc end.

    Δθ is wrapped to [-π, π]; 0 means the robot would point straight at the
    goal after executing the arc.
    """
    angle_to_goal = np.arctan2(goal[1] - y_end, goal[0] - x_end)
    ang_err = np.arctan2(np.sin(angle_to_goal - theta_end),
                         np.cos(angle_to_goal - theta_end))
    return np.abs(ang_err)


def obstacle_cost(min_dist: np.ndarray, robot_radius: float) -> np.ndarray:
    """1/dist: far away => ~0 (indifferent), close => large (repels)."""
    safe_dist = np.maximum(min_dist, robot_radius + 1e-3)
    return 1.0 / safe_dist


def velocity_cost(v_grid: np.ndarray, max_speed: float) -> np.ndarray:
    """Penalizes going slow (rewards accelerating toward v_max)."""
    return max_speed - v_grid


def normalize_over_mask(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalize `values` to [0, 1] using only the cells where mask=True.

    Monotonic transformation used for the visualization heatmap: the displayed
    maximum coincides exactly with the selected velocity.
    """
    vals = values[mask]
    if vals.size == 0:
        return np.zeros_like(values)
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-9:
        return np.where(mask, 1.0, 0.0)
    return (values - lo) / (hi - lo)
