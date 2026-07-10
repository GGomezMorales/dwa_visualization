"""DWA core: evaluates the velocity space and picks the optimal command.

Instead of searching in position space, DWA searches directly in the 2-D
velocity space (v, ω), pruned in three steps (Fox, Burgard & Thrun, 1997):

  (a) V_s — velocities the robot can ever reach (mechanical limits):
            v ∈ [v_min, v_max],  ω ∈ [−ω_max, ω_max].

  (b) V_a — ADMISSIBLE velocities (Eq. 14): (v, ω) is admissible if the robot
            can STOP before hitting the closest obstacle on that curvature,
            given the braking decelerations v̇_b, ω̇_b:

               V_a = { (v,ω) :  v ≤ √(2·dist(v,ω)·v̇_b)  ∧
                                |ω| ≤ √(2·dist(v,ω)·ω̇_b) }

  (c) V_d — DYNAMIC WINDOW (Eq. 15): only velocities reachable from the
            current ones within one Δt, given the maximum accelerations:

               V_d = { (v,ω) :  v ∈ [v_a − v̇·Δt , v_a + v̇·Δt]  ∧
                                ω ∈ [ω_a − ω̇·Δt , ω_a + ω̇·Δt] }

The search space is the intersection V_r = V_s ∩ V_a ∩ V_d (Eq. 16), over
which the objective of Eq. 13 is optimized (see `objectives`).
"""
from __future__ import annotations

import numpy as np

from .clearance import min_arc_clearance
from .config import DWAConfig, RobotLimits
from .kinematics import rollout_arcs
from .objectives import (heading_cost, normalize_over_mask, obstacle_cost,
                         velocity_cost)
from .types import DWADebug, DWAResult, DynamicWindow, RobotState, VelocityCommand


class DWAPlanner:
    """Local planner implementing the Dynamic Window Approach.

    Stateless with respect to the world: each call to `compute_command` takes
    the current state, the (local) goal and the obstacle set, so it can be
    driven identically by a simulator or by a ROS 2 control loop. The search
    grid is precomputed once at construction.
    """

    def __init__(self, limits: RobotLimits, config: DWAConfig):
        self._limits = limits
        self._config = config
        self._v_axis = np.linspace(limits.min_speed, limits.max_speed,
                                   config.v_samples)
        self._w_axis = np.linspace(-limits.max_yaw_rate, limits.max_yaw_rate,
                                   config.w_samples)
        self._n_pred = int(config.predict_time / config.dt) + 1
        # Velocity meshgrids: V[i,j] = v_axis[i] ; W[i,j] = w_axis[j]
        self._V, self._W = np.meshgrid(self._v_axis, self._w_axis, indexing="ij")

    @property
    def v_axis(self) -> np.ndarray:
        return self._v_axis

    @property
    def w_axis(self) -> np.ndarray:
        return self._w_axis

    def dynamic_window(self, state: RobotState) -> DynamicWindow:
        """V_s ∩ V_d: velocities reachable in the next Δt (Eq. 15), clipped
        by the mechanical limits. A rectangle CENTERED on the current
        velocity — this is where the algorithm "respects inertia"."""
        lim, dt = self._limits, self._config.dt
        return DynamicWindow(
            v_min=max(lim.min_speed, state.v - lim.max_accel * dt),
            v_max=min(lim.max_speed, state.v + lim.max_accel * dt),
            w_min=max(-lim.max_yaw_rate, state.omega - lim.max_delta_yaw_rate * dt),
            w_max=min(lim.max_yaw_rate, state.omega + lim.max_delta_yaw_rate * dt),
        )

    def compute_command(self, state: RobotState, goal: np.ndarray,
                        obstacles: np.ndarray) -> DWAResult:
        """One full DWA cycle.

        Steps: (1) predict the arcs of the whole grid, (2) compute dist(v,ω),
        (3) build V_a (admissible, Eq. 14) and V_d (window, Eq. 15),
        (4) evaluate the cost over the grid, (5) pick the minimum over V_r.
        """
        cfg, lim = self._config, self._limits

        # (1) Arcs of every candidate curvature
        px, py, theta_end = rollout_arcs(state.x, state.y, state.theta,
                                         self._V, self._W,
                                         cfg.predict_time, self._n_pred)
        x_end, y_end = px[:, :, -1], py[:, :, -1]

        # (2) Distance to the closest obstacle and actual free clearance
        min_dist = min_arc_clearance(px, py, obstacles)
        collision = min_dist <= lim.robot_radius          # the arc collides
        clearance = np.maximum(min_dist - lim.robot_radius, 0.0)

        # (3a) V_a — admissibility: able to brake before the obstacle (Eq. 14)
        v_stop_ok = self._V <= np.sqrt(2.0 * clearance * lim.brake_accel)
        w_stop_ok = np.abs(self._W) <= np.sqrt(
            2.0 * clearance * lim.brake_delta_yaw_rate)
        admissible = v_stop_ok & w_stop_ok & (~collision)

        # (3b) V_d — dynamic window (rectangle of reachable velocities)
        window = self.dynamic_window(state)
        in_window = ((self._V >= window.v_min) & (self._V <= window.v_max) &
                     (self._W >= window.w_min) & (self._W <= window.w_max))

        # (4) cost = α·c_head + β·c_obst + γ·c_vel  (minimized over V_r)
        cost = (cfg.heading_gain * heading_cost(x_end, y_end, theta_end, goal)
                + cfg.clearance_gain * obstacle_cost(min_dist, lim.robot_radius)
                + cfg.velocity_gain * velocity_cost(self._V, lim.max_speed))

        # (5) Choice: minimum cost within V_r = admissible ∩ window
        valid = admissible & in_window
        dist_goal = float(np.hypot(goal[0] - state.x, goal[1] - state.y))
        far_from_goal = dist_goal > cfg.min_progress_goal_dist
        recovery = False
        best_idx = None
        best_v, best_w = 0.0, 0.0

        if valid.any():
            cost_valid = np.where(valid, cost, np.inf)
            i, j = np.unravel_index(int(np.argmin(cost_valid)), cost_valid.shape)
            best_v, best_w = self._v_axis[i], self._w_axis[j]
            best_idx = (i, j)

            # MINIMUM-PROGRESS rule (avoids the frontal local minimum, §5.3):
            # if the optimum says STOP (v*≈0) but the goal is still far, do not
            # idle facing the obstacle — pick the best admissible velocity that
            # actually translates (goes around). Only if none exists, rotate in
            # place ("rotate away").
            if best_v < cfg.min_translate and far_from_goal:
                can_move = valid & (self._V >= cfg.min_translate)
                if can_move.any():
                    cost_move = np.where(can_move, cost, np.inf)
                    i, j = np.unravel_index(int(np.argmin(cost_move)),
                                            cost_move.shape)
                    best_v, best_w = self._v_axis[i], self._w_axis[j]
                    best_idx = (i, j)
                else:
                    recovery = True
        else:
            recovery = True

        if recovery:
            # Recovery ("rotate away", §5.3): turn in place toward the goal
            # side until a translating trajectory becomes available again.
            ang_now = np.arctan2(goal[1] - state.y, goal[0] - state.x)
            err_now = np.arctan2(np.sin(ang_now - state.theta),
                                 np.cos(ang_now - state.theta))
            turn_dir = np.sign(err_now) if abs(err_now) > 1e-2 else 1.0
            best_v = 0.0
            best_w = float(np.clip(turn_dir * lim.max_yaw_rate,
                                   window.w_min, window.w_max))
            best_idx = None

        # "Goodness" map for visualization: -cost normalized to [0,1] over the
        # admissible cells (monotonic => preserves the optimum); NaN elsewhere.
        goodness = normalize_over_mask(-cost, admissible)
        goodness_map = np.where(admissible, goodness, np.nan)

        debug = DWADebug(px=px, py=py, goodness=goodness_map,
                         admissible=admissible, in_window=in_window,
                         window=window, best_idx=best_idx)
        return DWAResult(command=VelocityCommand(v=float(best_v), omega=float(best_w)),
                         recovery=recovery, debug=debug)
