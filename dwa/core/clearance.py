"""Distance to obstacles dist(v, ω) along every predicted arc.

dist(v, ω) is the free distance to the closest obstacle on the arc of a
given curvature. It feeds both the admissibility test V_a (Eq. 14) and the
clearance term of the objective function (Eq. 13).
"""
from __future__ import annotations

import numpy as np


def min_arc_clearance(px: np.ndarray, py: np.ndarray,
                      obstacles: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each arc to its nearest obstacle.

    px, py: (n_v, n_w, n_pred). obstacles: (M, 2). Returns (n_v, n_w).
    Iterates over the obstacle list (few of them) keeping a running minimum,
    which keeps memory usage low. No obstacles => +inf everywhere.
    """
    min_dist = np.full(px.shape[:2], np.inf)
    for ox, oy in obstacles:
        # (n_v, n_w): closest point of the arc to this obstacle
        d = np.hypot(px - ox, py - oy).min(axis=2)
        np.minimum(min_dist, d, out=min_dist)
    return min_dist
