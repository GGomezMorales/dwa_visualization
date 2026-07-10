"""2-D occupancy grid with obstacle inflation.

Discretizes the workspace into cells and marks as occupied every cell within
the inflation radius of an obstacle (obstacle radius + safety margin), so a
path through free cells is collision-free for the robot's footprint.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

Cell = Tuple[int, int]


class OccupancyGrid2D:
    """Boolean occupancy grid over a rectangular world region."""

    def __init__(self, obstacles: np.ndarray,
                 bounds: Tuple[float, float, float, float],
                 resolution: float = 0.2, inflation_radius: float = 0.65):
        self.resolution = resolution
        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        self.nx = int((self.xmax - self.xmin) / resolution) + 1
        self.ny = int((self.ymax - self.ymin) / resolution) + 1
        self.inflation_radius = inflation_radius

        # A cell is blocked if it lies within the inflation radius of any obstacle
        gx = self.xmin + resolution * np.arange(self.nx)
        gy = self.ymin + resolution * np.arange(self.ny)
        GX, GY = np.meshgrid(gx, gy, indexing="ij")          # (nx, ny)
        self.occupied = np.zeros((self.nx, self.ny), dtype=bool)
        for ox, oy in obstacles:
            self.occupied |= (np.hypot(GX - ox, GY - oy) <= inflation_radius)

    # --- world <-> grid conversion ---
    def to_cell(self, p: np.ndarray) -> Cell:
        return (int(round((p[0] - self.xmin) / self.resolution)),
                int(round((p[1] - self.ymin) / self.resolution)))

    def to_world(self, c: Cell) -> np.ndarray:
        return np.array([self.xmin + c[0] * self.resolution,
                         self.ymin + c[1] * self.resolution])

    def in_bounds(self, c: Cell) -> bool:
        return 0 <= c[0] < self.nx and 0 <= c[1] < self.ny

    def is_free(self, c: Cell) -> bool:
        return self.in_bounds(c) and not self.occupied[c]

    def nearest_free(self, c: Cell) -> Cell:
        """Closest free cell to c (in case it falls on an obstacle)."""
        if not self.occupied[c]:
            return c
        for r in range(1, max(self.nx, self.ny)):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    cc = (c[0] + dx, c[1] + dy)
                    if self.in_bounds(cc) and not self.occupied[cc]:
                        return cc
        return c

    def line_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Is the straight segment a-b free of obstacles (per the inflated grid)?"""
        n = int(np.hypot(*(b - a)) / (self.resolution * 0.5)) + 1
        for t in np.linspace(0, 1, n):
            c = self.to_cell(a + t * (b - a))
            if not self.in_bounds(c) or self.occupied[c]:
                return False
        return True
