"""Configuration objects for the robot and the DWA planner.

Two frozen dataclasses separate what belongs to the *robot* (mechanical and
dynamic limits, which define the velocity spaces V_s, V_a and V_d of Fox,
Burgard & Thrun, 1997) from what belongs to the *planner* (search grid,
horizon and objective gains). Both are pure data with no derived state, so
they map one-to-one onto ROS 2 parameters or any other configuration source.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotLimits:
    """Kinematic and dynamic limits of the robot platform.

    Velocity limits define the space of possible velocities V_s; acceleration
    limits define the dynamic window V_d (Eq. 15); braking decelerations define
    the admissible velocities V_a (Eq. 14).
    """

    max_speed: float = 1.5                 # v_max  [m/s]
    min_speed: float = 0.0                 # v_min  [m/s]  (0 => no reverse)
    max_yaw_rate: float = np.deg2rad(60.0)  # ω_max  [rad/s]

    max_accel: float = 0.6                 # v̇      [m/s^2]
    max_delta_yaw_rate: float = np.deg2rad(140.0)  # ω̇  [rad/s^2]

    brake_accel: float = 0.6               # v̇_b    [m/s^2]
    brake_delta_yaw_rate: float = np.deg2rad(140.0)  # ω̇_b [rad/s^2]

    robot_radius: float = 0.45             # safety radius of the robot  [m]


@dataclass(frozen=True)
class DWAConfig:
    """Tuning of the DWA search: discretization, horizon and objective gains.

    Note on the gains: the three cost terms are NOT normalized and live on
    different scales (heading ∈ [0, π] rad, obstacle = 1/clearance ∈ (0, ~2],
    velocity ∈ [0, v_max]). For the robot to advance decisively instead of
    crawling in front of an obstacle, heading is a GENTLE pull while velocity
    and clearance dominate — the same philosophy as reference DWA
    implementations: reward speed strongly, repel from obstacles, and steer
    softly toward the goal.
    """

    # Discretization of the velocity space (search grid)
    v_samples: int = 41                    # number of samples in v
    w_samples: int = 61                    # number of samples in ω

    # Timing
    dt: float = 0.1                        # control period Δt (width of V_d) [s]
    predict_time: float = 2.0              # arc prediction horizon  [s]

    # Objective gains (Eq. 13): α heading, β clearance, γ velocity
    heading_gain: float = 0.2              # α — alignment with the goal (gentle)
    clearance_gain: float = 0.9            # β — clearance from obstacles
    velocity_gain: float = 1.5             # γ — forward speed (rewards accelerating)

    # Minimum-progress rule (anti-deadlock, cf. paper §5.3)
    min_translate: float = 0.02            # minimum v that counts as "moving" [m/s]
    # Distance to the (local) goal beyond which the minimum-progress rule
    # applies; within it, stopping is a legitimate optimum. [m]
    min_progress_goal_dist: float = 1.2
