"""Navigator tests using fake collaborators — demonstrates that the Protocols
of `dwa.interfaces` make the use case independent of the concrete planners."""
import numpy as np

from dwa.core.types import (DWADebug, DWAResult, DynamicWindow, RobotState,
                            VelocityCommand)
from dwa.navigator import Navigator


class FakeLocalPlanner:
    def __init__(self, command=VelocityCommand(1.0, 0.2)):
        self.command = command
        self.calls = []

    def compute_command(self, state, goal, obstacles):
        self.calls.append((state, np.array(goal), obstacles))
        debug = DWADebug(px=np.zeros((1, 1, 1)), py=np.zeros((1, 1, 1)),
                         goodness=np.zeros((1, 1)),
                         admissible=np.ones((1, 1), dtype=bool),
                         in_window=np.ones((1, 1), dtype=bool),
                         window=DynamicWindow(0, 0, 0, 0), best_idx=(0, 0))
        return DWAResult(command=self.command, recovery=False, debug=debug)


class FakeGlobalPlanner:
    def plan(self, start, goal):
        return np.vstack([start, goal])


class FakeGoalStrategy:
    def local_goal(self, path, position):
        return path[-1]


def make_navigator(local_planner, goal=(10.0, 0.0)):
    return Navigator(local_planner, FakeGlobalPlanner(), FakeGoalStrategy(),
                     start=np.array([0.0, 0.0]), goal=np.array(goal),
                     goal_tolerance=0.4)


def test_plans_global_route_on_construction():
    nav = make_navigator(FakeLocalPlanner())
    np.testing.assert_allclose(nav.global_path, [[0.0, 0.0], [10.0, 0.0]])


def test_forwards_local_planner_command_while_en_route():
    planner = FakeLocalPlanner()
    nav = make_navigator(planner)
    decision = nav.decide(RobotState(0, 0, 0), np.empty((0, 2)))
    assert not decision.goal_reached
    assert decision.command == VelocityCommand(1.0, 0.2)
    np.testing.assert_allclose(decision.local_goal, [10.0, 0.0])
    assert len(planner.calls) == 1


def test_zero_command_latched_once_goal_reached():
    nav = make_navigator(FakeLocalPlanner())
    at_goal = RobotState(10.0, 0.0, 0.0)
    decision = nav.decide(at_goal, np.empty((0, 2)))
    assert decision.goal_reached
    assert decision.command == VelocityCommand(0.0, 0.0)
    # Latched: stays reached on subsequent cycles even at the same position
    assert nav.decide(at_goal, np.empty((0, 2))).goal_reached
    # The local planner is still evaluated for introspection consumers
    assert decision.result.command == VelocityCommand(1.0, 0.2)
