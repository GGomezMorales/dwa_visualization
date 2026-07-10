"""Two-panel animated visualization of the DWA simulation (matplotlib adapter).

Left panel (map): robot trajectory in the Cartesian plane, avoiding obstacles,
    with the fan of candidate arcs and the selected optimal arc.
Right panel (velocity space): the (v, ω) space in real time, with the
    admissible space V_a, the dynamic window V_d and the objective-function
    map whose maximum is the selected velocity.

This module is the only place (besides the CLI) that imports matplotlib: it
consumes `FrameSnapshot`s from the headless simulation and just draws them.
"""
from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from ..core.config import DWAConfig, RobotLimits
from ..simulation.simulator import FrameSnapshot, Simulation
from . import theme


class DWAAnimation:
    """Renders a `Simulation` as a live animation or a GIF."""

    def __init__(self, simulation: Simulation, limits: RobotLimits,
                 config: DWAConfig):
        self.sim = simulation
        self.limits = limits
        self.config = config
        self.goal = simulation.navigator.goal
        self.global_path = simulation.navigator.global_path
        self.obstacles = simulation.obstacles

        self._build_figure()
        self._init_artists()

    # ---------------------------------------------------------------- figure --
    def _build_figure(self):
        self.fig, (self.ax_map, self.ax_vel) = plt.subplots(
            1, 2, figsize=(13, 6.3), gridspec_kw={"width_ratios": [1.05, 1.0]})
        self.fig.patch.set_facecolor(theme.FIGURE_BG)

        # --- Cartesian panel ---
        m = 1.0
        state = self.sim.state
        xs = np.r_[self.obstacles[:, 0], self.goal[0], state.x]
        ys = np.r_[self.obstacles[:, 1], self.goal[1], state.y]
        self.ax_map.set_xlim(xs.min() - m, xs.max() + m)
        self.ax_map.set_ylim(ys.min() - m, ys.max() + m)
        self.ax_map.set_aspect("equal")
        self._style_axis(self.ax_map,
                         "Cartesian plane — trajectory and avoidance",
                         "x  [m]", "y  [m]")

        # --- Velocity-space panel ---
        self.ax_vel.set_xlim(-self.limits.max_yaw_rate, self.limits.max_yaw_rate)
        self.ax_vel.set_ylim(self.limits.min_speed, self.limits.max_speed)
        self._style_axis(self.ax_vel,
                         "Velocity space (v, ω) — DWA evaluation",
                         "Angular velocity  ω  [rad/s]",
                         "Linear velocity  v  [m/s]")
        self.ax_vel.set_facecolor(theme.VEL_PANEL_BG)

    @staticmethod
    def _style_axis(ax, title, xlabel, ylabel):
        ax.set_facecolor(theme.PANEL_BG)
        ax.set_title(title, color=theme.TEXT, fontsize=12, pad=10)
        ax.set_xlabel(xlabel, color=theme.TEXT_MUTED)
        ax.set_ylabel(ylabel, color=theme.TEXT_MUTED)
        ax.tick_params(colors=theme.TICKS)
        for s in ax.spines.values():
            s.set_color(theme.SPINES)
        ax.grid(True, color=theme.GRID, linewidth=0.6)

    # -------------------------------------------------------------- artists --
    def _init_artists(self):
        limits, cfg = self.limits, self.config

        # ===== Cartesian panel =====
        # Obstacles (circles with the robot's safety radius)
        for ox, oy in self.obstacles:
            self.ax_map.add_patch(Circle((ox, oy), limits.robot_radius,
                                         color=theme.OBSTACLE, alpha=0.35, zorder=2))
            self.ax_map.plot(ox, oy, "o", color=theme.OBSTACLE, ms=4, zorder=3)

        # Goal
        self.ax_map.plot(*self.goal, "*", color=theme.GOAL, ms=22,
                         markeredgecolor="white", zorder=4, label="Goal")

        # Global route (A*) used as guide, and carrot (moving local goal)
        self.ax_map.plot(self.global_path[:, 0], self.global_path[:, 1],
                         "--", color=theme.GLOBAL_PATH, lw=1.4, alpha=0.9, zorder=2,
                         label="Global path (A*)")
        (self.carrot_pt,) = self.ax_map.plot([], [], "o", color=theme.CARROT, ms=9,
                                             markeredgecolor="white", zorder=6,
                                             label="Carrot (local goal)")

        # Fan of candidate arcs (inside the dynamic window)
        self.candidate_lc = LineCollection([], colors=theme.CANDIDATE_ARCS,
                                           linewidths=0.5, alpha=0.18, zorder=3)
        self.ax_map.add_collection(self.candidate_lc)

        # Selected optimal arc
        (self.best_line,) = self.ax_map.plot([], [], "-", color=theme.BEST_ARC,
                                             lw=2.6, zorder=6, label="Optimal arc")
        # Traveled trajectory
        (self.path_line,) = self.ax_map.plot([], [], "-", color=theme.TRAJECTORY,
                                             lw=1.8, zorder=5, label="Trajectory")
        # Robot (body + heading arrow)
        state = self.sim.state
        self.robot_body = Circle((state.x, state.y), limits.robot_radius,
                                 fill=False, ec=theme.ROBOT, lw=2.0, zorder=7)
        self.ax_map.add_patch(self.robot_body)
        (self.heading_line,) = self.ax_map.plot([], [], "-", color=theme.ROBOT,
                                                lw=2.0, zorder=8)
        self.ax_map.legend(loc="upper left", framealpha=0.15, labelcolor=theme.TEXT,
                           facecolor=theme.LEGEND_BG, edgecolor=theme.SPINES,
                           fontsize=9)

        # ===== Velocity-space panel =====
        extent = [-limits.max_yaw_rate, limits.max_yaw_rate,
                  limits.min_speed, limits.max_speed]
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad(theme.VEL_PANEL_BG)   # non-admissible cells => dark background
        self.heat = self.ax_vel.imshow(
            np.full((cfg.v_samples, cfg.w_samples), np.nan),
            origin="lower", extent=extent, aspect="auto", cmap=cmap,
            vmin=0.0, vmax=1.0, zorder=1)
        cbar = self.fig.colorbar(
            self.heat, ax=self.ax_vel, fraction=0.046, pad=0.02)
        cbar.set_label("Goodness  −cost(v, ω)  (normalized)", color=theme.TEXT_MUTED)
        cbar.ax.yaxis.set_tick_params(color=theme.TICKS)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=theme.TEXT_MUTED)

        # Dynamic window V_d (rectangle)
        self.window_rect = Rectangle((0, 0), 0, 0, fill=False,
                                     ec=theme.DYNAMIC_WINDOW, lw=2.2, ls="--",
                                     zorder=4, label="Dynamic window $V_d$")
        self.ax_vel.add_patch(self.window_rect)

        # Current velocity (window center) and selected optimum
        (self.cur_vel_pt,) = self.ax_vel.plot([], [], "o", color=theme.CURRENT_VEL,
                                              ms=9, markeredgecolor="white",
                                              zorder=5, label="Current velocity")
        (self.opt_vel_pt,) = self.ax_vel.plot([], [], "*", color=theme.OPTIMUM,
                                              ms=20, markeredgecolor="white",
                                              zorder=6,
                                              label="Optimum $(v^*,\\,\\omega^*)$")
        self.ax_vel.legend(loc="upper right", framealpha=0.2, labelcolor=theme.TEXT,
                           facecolor=theme.LEGEND_BG, edgecolor=theme.SPINES,
                           fontsize=9)

        # Status annotation (velocities / recovery)
        self.status = self.ax_vel.text(
            0.02, 0.03, "", transform=self.ax_vel.transAxes, color=theme.TEXT,
            fontsize=9, va="bottom", family="monospace",
            bbox=dict(boxstyle="round", fc=theme.LEGEND_BG, ec=theme.SPINES,
                      alpha=0.85))

    # ------------------------------------------------------------- one frame -
    def update(self, frame: int):
        snapshot = self.sim.step()
        self._draw(snapshot)
        return []

    def _draw(self, snapshot: FrameSnapshot):
        state = snapshot.state
        result = snapshot.decision.result
        debug = result.debug

        # ===== Cartesian panel =====
        # Candidate fan (window subsampled to avoid clutter)
        ii, jj = np.where(debug.in_window)
        if len(ii):
            stride = max(1, len(ii) // 90)
            segs = [np.column_stack([debug.px[i, j], debug.py[i, j]])
                    for i, j in zip(ii[::stride], jj[::stride])]
            self.candidate_lc.set_segments(segs)

        # Optimal arc
        if debug.best_idx is not None:
            i, j = debug.best_idx
            self.best_line.set_data(debug.px[i, j], debug.py[i, j])
        else:
            self.best_line.set_data([], [])

        # Robot + heading + trajectory
        self.robot_body.center = (state.x, state.y)
        hx = state.x + 1.4 * self.limits.robot_radius * np.cos(state.theta)
        hy = state.y + 1.4 * self.limits.robot_radius * np.sin(state.theta)
        self.heading_line.set_data([state.x, hx], [state.y, hy])
        self.path_line.set_data(snapshot.path_history[:, 0],
                                snapshot.path_history[:, 1])
        carrot = snapshot.decision.local_goal
        self.carrot_pt.set_data([carrot[0]], [carrot[1]])

        # ===== Velocity-space panel =====
        self.heat.set_data(np.ma.masked_invalid(debug.goodness))
        window = debug.window
        self.window_rect.set_xy((window.w_min, window.v_min))
        self.window_rect.set_width(window.w_max - window.w_min)
        self.window_rect.set_height(window.v_max - window.v_min)
        self.cur_vel_pt.set_data([state.omega], [state.v])
        self.opt_vel_pt.set_data([result.command.omega], [result.command.v])

        tag = "  [RECOVERY: rotating]" if result.recovery else ""
        goal_tag = "  ✔ GOAL REACHED" if snapshot.decision.goal_reached else ""
        self.status.set_text(
            f"v = {state.v:+.2f} m/s   ω = {state.omega:+.2f} rad/s"
            f"{tag}{goal_tag}")

    # -------------------------------------------------------------------- run -
    def run(self, frames: int, save_path: str | None = None, fps: int = 20,
            dpi: int = 80):
        anim = FuncAnimation(self.fig, self.update, frames=frames,
                             interval=1000 / fps, blit=False, repeat=False)
        self.fig.tight_layout()
        if save_path:
            print(f"Rendering {frames} frames to '{save_path}' ...")
            anim.save(save_path, writer=PillowWriter(fps=fps), dpi=dpi)
            print("Done.")
        else:
            plt.show()
        return anim
