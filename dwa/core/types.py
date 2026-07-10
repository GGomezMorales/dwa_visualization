"""Value objects exchanged between the planning components.

These small frozen dataclasses form the framework-agnostic vocabulary of the
package: a ROS 2 node converts its messages (odometry, laser scan, cmd_vel)
to/from these types at the boundary and the planning core never changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class RobotState:
    """Robot state q = (x, y, θ) plus the current command velocities (v, ω).

    The velocities are part of the state because the dynamic window V_d is
    centered on them (Eq. 15): only velocities reachable from the current
    ones within one Δt are considered.
    """

    x: float
    y: float
    theta: float
    v: float = 0.0
    omega: float = 0.0

    @property
    def position(self) -> np.ndarray:
        """Position (x, y) as an array, for geometric computations."""
        return np.array([self.x, self.y])

    def to_array(self) -> np.ndarray:
        """Flat [x, y, θ, v, ω] array (interop with array-based pipelines)."""
        return np.array([self.x, self.y, self.theta, self.v, self.omega])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "RobotState":
        """Build a state from a flat [x, y, θ, v, ω] array."""
        x, y, theta, v, omega = (float(a) for a in arr)
        return cls(x=x, y=y, theta=theta, v=v, omega=omega)


@dataclass(frozen=True)
class VelocityCommand:
    """Velocity command u = (v, ω): the sole output of a local planner."""

    v: float
    omega: float


@dataclass(frozen=True)
class DynamicWindow:
    """Rectangle of reachable velocities V_s ∩ V_d (Eq. 15).

    Centered on the current velocity and clipped by the mechanical limits;
    this is where the algorithm "respects inertia".
    """

    v_min: float
    v_max: float
    w_min: float
    w_max: float


@dataclass(frozen=True)
class DWADebug:
    """Introspection data of one DWA evaluation cycle, for visualization.

    Consumers that only need the command (e.g. a ROS 2 controller) can ignore
    this entirely; the matplotlib view renders the arcs, the masks and the
    objective heatmap from it.
    """

    px: np.ndarray            # (n_v, n_w, n_pred) predicted arc x-positions
    py: np.ndarray            # (n_v, n_w, n_pred) predicted arc y-positions
    goodness: np.ndarray      # (n_v, n_w) normalized -cost; NaN where not admissible
    admissible: np.ndarray    # (n_v, n_w) bool mask of V_a (Eq. 14)
    in_window: np.ndarray     # (n_v, n_w) bool mask of V_d (Eq. 15)
    window: DynamicWindow     # the V_s ∩ V_d rectangle
    best_idx: Optional[Tuple[int, int]]  # grid index of the optimum (None in recovery)


@dataclass(frozen=True)
class DWAResult:
    """Outcome of one DWA cycle: the chosen command plus introspection data."""

    command: VelocityCommand
    recovery: bool            # True if the rotate-away recovery was triggered
    debug: DWADebug
