"""Simulation control loop: integrates the kinematics under the navigator.

Pure logic — no drawing. Each `step()` produces a `FrameSnapshot` that any
front end (the matplotlib animation, a headless test, a log writer) can
consume. This is the seam that keeps the visualization replaceable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..core import kinematics
from ..core.types import RobotState
from ..navigator import NavigationDecision, Navigator


@dataclass(frozen=True)
class FrameSnapshot:
    """Everything a front end needs to render one simulation frame."""

    state: RobotState              # state AFTER applying this cycle's command
    decision: NavigationDecision   # decision computed from the previous state
    path_history: np.ndarray       # (N, 2) positions visited so far


class Simulation:
    """Steps the closed loop: navigator decision -> kinematic integration."""

    def __init__(self, navigator: Navigator, initial_state: RobotState,
                 obstacles: np.ndarray, dt: float):
        self.navigator = navigator
        self.state = initial_state
        self.obstacles = np.asarray(obstacles, dtype=float)
        self.dt = dt
        self._history: List[np.ndarray] = [initial_state.position]

    def step(self) -> FrameSnapshot:
        """Run one control cycle; the robot stays frozen once the goal is reached."""
        decision = self.navigator.decide(self.state, self.obstacles)
        if not decision.goal_reached:
            self.state = kinematics.step(self.state, decision.command, self.dt)
            self._history.append(self.state.position)
        return FrameSnapshot(state=self.state, decision=decision,
                             path_history=np.asarray(self._history))
