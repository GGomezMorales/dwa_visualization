"""A* global planner over an 8-connected occupancy grid.

DWA is a LOCAL planner: its heading term chases a NEARBY goal. On a real
robot that local goal is a sub-goal taken from a global plan. A* over the
inflated occupancy grid computes a collision-free route, which DWA then
follows — DWA keeps its full role (dynamics + fine reactive avoidance) while
the global plan avoids the local minima of a distant goal behind an obstacle.
"""
from __future__ import annotations

import heapq

import numpy as np

from .occupancy import OccupancyGrid2D

# 8-connected neighborhood with step costs
_NEIGHBORS = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
              (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]


class AStarPlanner:
    """Grid A* with string-pulling smoothing of the resulting path."""

    def __init__(self, grid: OccupancyGrid2D):
        self.grid = grid

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """A* from start to goal. Returns the route as an (N, 2) world array.

        Falls back to the direct straight segment if no route exists.
        """
        grid = self.grid
        s = grid.nearest_free(grid.to_cell(start))
        g = grid.nearest_free(grid.to_cell(goal))

        def h(c):  # heuristic: Euclidean distance to the goal cell
            return np.hypot(c[0] - g[0], c[1] - g[1])

        open_heap = [(h(s), 0.0, s)]
        came, gscore = {s: None}, {s: 0.0}
        found = False
        while open_heap:
            _, gc, cur = heapq.heappop(open_heap)
            if cur == g:
                found = True
                break
            if gc > gscore.get(cur, np.inf):
                continue
            for dx, dy, w in _NEIGHBORS:
                nc = (cur[0] + dx, cur[1] + dy)
                if not grid.in_bounds(nc):
                    continue
                if grid.occupied[nc]:
                    continue
                ng = gc + w
                if ng < gscore.get(nc, np.inf):
                    gscore[nc] = ng
                    came[nc] = cur
                    heapq.heappush(open_heap, (ng + h(nc), ng, nc))

        if not found:                       # no route: direct line as fallback
            return np.vstack([start, goal])

        # Reconstruct and convert to world coordinates
        cells, c = [], g
        while c is not None:
            cells.append(c)
            c = came[c]
        cells.reverse()
        path = np.array([grid.to_world(c) for c in cells])
        path[0], path[-1] = np.asarray(start), np.asarray(goal)
        return self._shortcut(path)

    def _shortcut(self, path: np.ndarray) -> np.ndarray:
        """Smooth the route by 'string pulling': skip nodes with line of sight."""
        if len(path) <= 2:
            return path
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.grid.line_free(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return np.array(out)
