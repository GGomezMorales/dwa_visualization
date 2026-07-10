import numpy as np

from dwa.global_planning import AStarPlanner, OccupancyGrid2D


def _wall(x, y_from, y_to, step=0.3):
    return np.array([[x, y] for y in np.arange(y_from, y_to, step)])


def test_routes_around_a_wall():
    # Wall at x=2 with a gap at the top; direct line start->goal is blocked.
    obstacles = _wall(2.0, -1.0, 2.0)
    grid = OccupancyGrid2D(obstacles, bounds=(0.0, 4.0, -2.0, 4.0),
                           resolution=0.2, inflation_radius=0.5)
    start, goal = np.array([0.5, 0.0]), np.array([3.5, 0.0])
    path = AStarPlanner(grid).plan(start, goal)

    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1], goal)
    assert len(path) > 2                       # not the straight-line fallback
    # Every smoothed segment must be collision-free per the inflated grid
    for a, b in zip(path[:-1], path[1:]):
        assert grid.line_free(a, b)


def test_falls_back_to_straight_line_when_no_route_exists():
    # Wall spanning the full grid height: start and goal are disconnected.
    obstacles = _wall(2.0, -2.5, 2.5)
    grid = OccupancyGrid2D(obstacles, bounds=(0.0, 4.0, -2.0, 2.0),
                           resolution=0.2, inflation_radius=0.5)
    start, goal = np.array([0.5, 0.0]), np.array([3.5, 0.0])
    path = AStarPlanner(grid).plan(start, goal)
    np.testing.assert_allclose(path, np.vstack([start, goal]))


def test_no_obstacles_gives_direct_shortcut():
    grid = OccupancyGrid2D(np.empty((0, 2)), bounds=(0.0, 4.0, -2.0, 2.0),
                           resolution=0.2, inflation_radius=0.5)
    start, goal = np.array([0.5, -1.0]), np.array([3.5, 1.0])
    path = AStarPlanner(grid).plan(start, goal)
    # String pulling collapses the grid path to its two endpoints
    assert len(path) == 2
    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1], goal)
