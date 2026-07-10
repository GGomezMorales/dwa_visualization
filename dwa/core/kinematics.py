"""Unicycle kinematics: one-step integration and vectorized arc rollout.

The robot state is q = (x, y, θ) and the command is u = (v, ω). The
non-holonomic constraint "linear velocity always points along θ" gives the
motion equations (Eq. 1-2 of Fox, Burgard & Thrun, 1997):

    ẋ = v·cos θ ,     ẏ = v·sin θ ,     θ̇ = ω .

Under the paper's central assumption — constant velocities over a short
interval — the trajectory is a CIRCULAR ARC of radius r = v/ω with closed
form (Eq. 7 and 9), for ω ≠ 0:

    x(t) = x₀ + (v/ω)·[ sin(θ₀ + ω·t) − sin θ₀ ]
    y(t) = y₀ − (v/ω)·[ cos(θ₀ + ω·t) − cos θ₀ ]

and a straight line when ω = 0. These arcs are the geometric basis on which
commands are searched: the whole local-planning problem reduces to choosing
one (v, ω) pair, i.e. one curvature.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .types import RobotState, VelocityCommand


def step(state: RobotState, command: VelocityCommand, dt: float) -> RobotState:
    """Advance the state one Δt under the command u = (v, ω).

    Discrete form of Eq. 1-2 (heading updated first, then position), storing
    the commanded velocities as the current ones for the next dynamic window:
        θ  <- θ + ω·Δt
        x  <- x + v·cos θ·Δt
        y  <- y + v·sin θ·Δt
    """
    theta = state.theta + command.omega * dt
    x = state.x + command.v * np.cos(theta) * dt
    y = state.y + command.v * np.sin(theta) * dt
    return RobotState(x=x, y=y, theta=theta, v=command.v, omega=command.omega)


def rollout_arcs(x0: float, y0: float, theta0: float,
                 v_grid: np.ndarray, w_grid: np.ndarray,
                 predict_time: float, n_steps: int
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict the arc of EVERY (v, ω) pair of the grid using the closed form.

    v_grid, w_grid: (n_v, n_w) velocity meshgrids. Returns px, py of shape
    (n_v, n_w, n_steps) with the robot positions along the horizon, and
    theta_end of shape (n_v, n_w) with the final orientation. Vectorized with
    NumPy: thousands of trajectories without Python loops.
    """
    t = np.linspace(0.0, predict_time, n_steps)          # (n_steps,)

    V3 = v_grid[:, :, None]     # (n_v, n_w, 1)  broadcast against the time axis
    W3 = w_grid[:, :, None]
    theta = theta0 + W3 * t     # (n_v, n_w, n_steps) orientation along the arc

    eps = 1e-6
    straight = np.abs(W3) < eps                  # "straight line" mask (ω ≈ 0)
    w_safe = np.where(straight, 1.0, W3)         # avoids division by zero

    # Arc (ω ≠ 0) — closed form (Eq. 7 and 9)
    px_arc = x0 + (V3 / w_safe) * (np.sin(theta) - np.sin(theta0))
    py_arc = y0 - (V3 / w_safe) * (np.cos(theta) - np.cos(theta0))
    # Straight line (ω ≈ 0)
    px_line = x0 + V3 * np.cos(theta0) * t
    py_line = y0 + V3 * np.sin(theta0) * t

    px = np.where(straight, px_line, px_arc)     # (n_v, n_w, n_steps)
    py = np.where(straight, py_line, py_arc)
    theta_end = theta[:, :, -1]                  # (n_v, n_w)
    return px, py, theta_end
