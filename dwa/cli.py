"""Command-line entry point and composition root.

This is the ONLY module that wires concrete implementations together
(`DWAPlanner`, `AStarPlanner`, `CarrotFollower`, `Navigator`, `Simulation`)
and hands them to the matplotlib front end. Everything below this layer is
framework-agnostic; to integrate with ROS 2, write a node that performs this
same wiring and feeds `Navigator.decide()` from its subscriptions.
"""
from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np

from .core.config import DWAConfig, RobotLimits
from .core.planner import DWAPlanner
from .global_planning import AStarPlanner, CarrotFollower, OccupancyGrid2D
from .navigator import Navigator
from .scenarios import Scenario, s_walls_scenario
from .simulation import Simulation

# Application-level navigation parameters (demo defaults)
GOAL_TOLERANCE = 0.4       # distance at which the goal counts as reached [m]
CARROT_LOOKAHEAD = 1.6     # carrot distance along the global route [m]
GRID_RESOLUTION = 0.2      # occupancy-grid cell size [m]
GRID_INFLATION_MARGIN = 0.2  # extra inflation beyond the robot radius [m]
MAP_MARGIN = 1.5           # workspace margin around obstacles/start/goal [m]


def _workspace_bounds(scenario: Scenario,
                      margin: float) -> Tuple[float, float, float, float]:
    xs = np.r_[scenario.obstacles[:, 0], scenario.goal[0], scenario.start.x]
    ys = np.r_[scenario.obstacles[:, 1], scenario.goal[1], scenario.start.y]
    return (xs.min() - margin, xs.max() + margin,
            ys.min() - margin, ys.max() + margin)


def build_simulation(scenario: Scenario, limits: RobotLimits,
                     config: DWAConfig) -> Simulation:
    """Composition root: inject the concrete planners into the navigator."""
    local_planner = DWAPlanner(limits, config)
    grid = OccupancyGrid2D(
        scenario.obstacles,
        bounds=_workspace_bounds(scenario, MAP_MARGIN),
        resolution=GRID_RESOLUTION,
        inflation_radius=limits.robot_radius + GRID_INFLATION_MARGIN)
    global_planner = AStarPlanner(grid)
    carrot = CarrotFollower(lookahead=CARROT_LOOKAHEAD)
    navigator = Navigator(local_planner, global_planner, carrot,
                          start=scenario.start.position, goal=scenario.goal,
                          goal_tolerance=GOAL_TOLERANCE)
    return Simulation(navigator, scenario.start, scenario.obstacles,
                      dt=config.dt)


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic Window Approach — animated local-navigation demo.")
    parser.add_argument("--save", metavar="PATH", default=None,
                        help="Save the animation as a GIF at the given path.")
    parser.add_argument("--frames", type=int, default=450,
                        help="Maximum number of simulation frames.")
    parser.add_argument("--fps", type=int, default=60,
                        help="Frames per second.")
    parser.add_argument("--dpi", type=int, default=120,
                        help="Resolution (dpi) when saving the GIF.")
    args = parser.parse_args()

    # Headless mode (file rendering). matplotlib is imported lazily so the
    # planning stack stays importable without any GUI/plotting dependency.
    import matplotlib.pyplot as plt
    if args.save:
        plt.switch_backend("Agg")
    from .visualization import DWAAnimation

    limits = RobotLimits()
    config = DWAConfig()
    simulation = build_simulation(s_walls_scenario(), limits, config)
    animation = DWAAnimation(simulation, limits, config)
    animation.run(frames=args.frames, save_path=args.save,
                  fps=args.fps, dpi=args.dpi)
