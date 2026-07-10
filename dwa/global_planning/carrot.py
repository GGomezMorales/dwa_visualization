"""Carrot-on-path local-goal strategy.

The "carrot" is the LOCAL goal chased by DWA's heading term: the robot is
projected onto the route polyline and the carrot is placed a fixed lookahead
arc-length ahead of that projection. Because the projection slides
continuously, the carrot always stays ahead of the robot.
"""
from __future__ import annotations

import numpy as np


def carrot_on_path(path: np.ndarray, position: np.ndarray,
                   lookahead: float) -> np.ndarray:
    """Project `position` onto the polyline and advance `lookahead` meters.

    Returns the final waypoint when the projection is near the end of the path.
    """
    if len(path) == 1:
        return path[0]
    # 1) Projection of the robot onto the closest segment of the polyline
    best_d2, best_seg, best_t = np.inf, 0, 0.0
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 == 0 else float(np.clip((position - a) @ ab / L2, 0.0, 1.0))
        proj = a + t * ab
        d2 = float((position - proj) @ (position - proj))
        if d2 < best_d2:
            best_d2, best_seg, best_t = d2, i, t
    # 2) Advance `lookahead` arc-length from the projection
    i = best_seg
    proj = path[i] + best_t * (path[i + 1] - path[i])
    remaining = lookahead
    cur = proj
    while i < len(path) - 1:
        seg_end = path[i + 1]
        L = float(np.hypot(*(seg_end - cur)))
        if L >= remaining:
            return cur + (remaining / L) * (seg_end - cur)
        remaining -= L
        cur = seg_end
        i += 1
    return path[-1]                          # near the end: the actual goal


class CarrotFollower:
    """`LocalGoalStrategy` implementation wrapping `carrot_on_path`."""

    def __init__(self, lookahead: float):
        self.lookahead = lookahead

    def local_goal(self, path: np.ndarray, position: np.ndarray) -> np.ndarray:
        return carrot_on_path(path, position, self.lookahead)
