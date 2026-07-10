"""Abstract interfaces (Protocols) between the navigation components.

Structural typing (`typing.Protocol`) keeps the coupling minimal: any object
with the right method signature satisfies the interface without inheriting
from anything. This is the dependency-inversion seam of the package — the
`Navigator` use case depends on these Protocols, and concrete implementations
(`DWAPlanner`, `AStarPlanner`, `CarrotFollower`, or ROS 2-backed adapters)
are injected at the composition root.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .core.types import DWAResult, RobotState


class LocalPlanner(Protocol):
    """Reactive planner: picks a velocity command for the current cycle."""

    def compute_command(self, state: RobotState, goal: np.ndarray,
                        obstacles: np.ndarray) -> DWAResult:
        """Return the command (plus introspection data) toward a nearby goal."""
        ...


class GlobalPathPlanner(Protocol):
    """Deliberative planner: computes a collision-free route start -> goal."""

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Return the route as an (N, 2) polyline in world coordinates."""
        ...


class LocalGoalStrategy(Protocol):
    """Turns a global route into the nearby goal the local planner chases."""

    def local_goal(self, path: np.ndarray, position: np.ndarray) -> np.ndarray:
        """Return the (2,) local goal for a robot at `position` on `path`."""
        ...
