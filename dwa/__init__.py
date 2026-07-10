"""Dynamic Window Approach (DWA) local navigation.

Layered, framework-agnostic implementation of Fox, Burgard & Thrun (1997),
"The Dynamic Window Approach to Collision Avoidance". See README.md for the
theory and the architecture overview.

Importing this package pulls in NumPy only; the matplotlib front end lives in
`dwa.visualization` and is imported explicitly by consumers that want it.
"""
from .core import (DWAConfig, DWADebug, DWAPlanner, DWAResult, DynamicWindow,
                   RobotLimits, RobotState, VelocityCommand)
from .global_planning import AStarPlanner, CarrotFollower, OccupancyGrid2D
from .navigator import NavigationDecision, Navigator
from .scenarios import Scenario, s_walls_scenario
from .simulation import FrameSnapshot, Simulation

__all__ = [
    "DWAConfig",
    "DWADebug",
    "DWAPlanner",
    "DWAResult",
    "DynamicWindow",
    "RobotLimits",
    "RobotState",
    "VelocityCommand",
    "AStarPlanner",
    "CarrotFollower",
    "OccupancyGrid2D",
    "NavigationDecision",
    "Navigator",
    "Scenario",
    "s_walls_scenario",
    "FrameSnapshot",
    "Simulation",
]
