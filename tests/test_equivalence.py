"""Regression test: the refactored pipeline must reproduce, step by step, the
trajectory of the original single-file implementation (recorded in
fixtures/reference_trajectory.npz before the refactor)."""
from pathlib import Path

import numpy as np

from dwa.cli import build_simulation
from dwa.core.config import DWAConfig, RobotLimits
from dwa.scenarios import s_walls_scenario

FIXTURE = Path(__file__).parent / "fixtures" / "reference_trajectory.npz"


def test_reproduces_original_trajectory():
    data = np.load(FIXTURE)
    sim = build_simulation(s_walls_scenario(), RobotLimits(), DWAConfig())

    np.testing.assert_allclose(sim.navigator.global_path, data["global_path"],
                               rtol=0, atol=0)

    states = [sim.state.to_array()]
    carrots = []
    reached_at = -1
    for frame in range(int(data["frames"])):
        snapshot = sim.step()
        states.append(snapshot.state.to_array())
        carrots.append(snapshot.decision.local_goal)
        if snapshot.decision.goal_reached and reached_at < 0:
            reached_at = frame

    np.testing.assert_allclose(np.array(states), data["states"],
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.array(carrots), data["carrots"],
                               rtol=0, atol=1e-9)
    assert reached_at == int(data["reached_at"])
