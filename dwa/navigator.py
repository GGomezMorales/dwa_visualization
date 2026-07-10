"""Navigator use case: global route + local goal + reactive local planning.

Composes the three Protocols of `dwa.interfaces` into one per-cycle decision:
the global route is planned once at construction, and each `decide()` call
slides the local goal along it and asks the local planner for a command.
This class is the natural body of a ROS 2 control-loop callback: feed it the
latest state (odometry) and obstacles (scan), publish `decision.command`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.types import DWAResult, RobotState, VelocityCommand
from .interfaces import GlobalPathPlanner, LocalGoalStrategy, LocalPlanner


@dataclass(frozen=True)
class NavigationDecision:
    """Outcome of one navigation cycle."""

    command: VelocityCommand   # command to execute (zero once the goal is reached)
    local_goal: np.ndarray     # the (2,) goal the local planner chased
    result: DWAResult          # full local-planner output (incl. debug data)
    goal_reached: bool


class Navigator:
    """Follows a global route with a reactive local planner."""

    def __init__(self, local_planner: LocalPlanner,
                 global_planner: GlobalPathPlanner,
                 local_goal_strategy: LocalGoalStrategy,
                 start: np.ndarray, goal: np.ndarray,
                 goal_tolerance: float):
        self.goal = np.asarray(goal, dtype=float)
        self.goal_tolerance = goal_tolerance
        self.global_path = global_planner.plan(np.asarray(start, dtype=float),
                                               self.goal)
        self._local_planner = local_planner
        self._local_goal_strategy = local_goal_strategy
        self._reached = False

    def decide(self, state: RobotState, obstacles: np.ndarray) -> NavigationDecision:
        """One navigation cycle: local goal -> local planner -> command.

        Once the goal is within tolerance the command is zero forever
        (latched), but the local planner is still evaluated so consumers can
        keep introspecting the velocity space.
        """
        position = state.position
        if np.hypot(*(self.goal - position)) <= self.goal_tolerance:
            self._reached = True

        local_goal = self._local_goal_strategy.local_goal(self.global_path,
                                                          position)
        result = self._local_planner.compute_command(state, local_goal, obstacles)
        command = VelocityCommand(0.0, 0.0) if self._reached else result.command
        return NavigationDecision(command=command, local_goal=local_goal,
                                  result=result, goal_reached=self._reached)
