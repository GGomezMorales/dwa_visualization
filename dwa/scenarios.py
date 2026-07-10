"""Demo scenarios for the simulation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.types import RobotState


@dataclass(frozen=True)
class Scenario:
    """A simulation setup: initial state, goal position and obstacle set."""

    start: RobotState
    goal: np.ndarray        # (2,)
    obstacles: np.ndarray   # (M, 2)


def s_walls_scenario() -> Scenario:
    """Two staggered WALLS with offset openings: the robot must trace an 'S'
    through the gaps to reach the goal.

    A purely reactive method would get trapped in front of the first wall (the
    goal sits right behind it); the global A* layer finds the route through the
    openings and DWA follows it with its dynamics, reactively avoiding the
    obstacles.
    """
    start = RobotState(x=0.0, y=0.0, theta=np.deg2rad(45.0))
    goal = np.array([11.0, 11.0])

    def wall(x, ys):                       # column of overlapping obstacles
        return [[x, y] for y in ys]

    obstacles = []
    # Wall 1 at x≈4, opening around y≈6.2
    obstacles += wall(4.0, np.arange(0.6, 4.9, 0.6))     # lower stretch
    obstacles += wall(4.0, np.arange(7.6, 9.9, 0.6))     # upper stretch
    # Wall 2 at x≈7.5, opening around y≈8.6 (offset from wall 1)
    obstacles += wall(7.5, np.arange(3.2, 7.3, 0.6))     # lower stretch
    obstacles += wall(7.5, np.arange(10.0, 11.6, 0.6))   # upper stretch
    return Scenario(start=start, goal=goal,
                    obstacles=np.array(obstacles, dtype=float))
