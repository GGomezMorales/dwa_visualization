import numpy as np

from dwa.core.clearance import min_arc_clearance


def _straight_arc(n=51, length=1.0):
    """Arc along the x-axis from (0,0) to (length,0), shape (1,1,n)."""
    t = np.linspace(0.0, length, n)
    return t.reshape(1, 1, -1), np.zeros((1, 1, n))


def test_distance_to_single_obstacle():
    px, py = _straight_arc()
    obstacles = np.array([[0.5, 0.3]])
    d = min_arc_clearance(px, py, obstacles)
    assert d.shape == (1, 1)
    np.testing.assert_allclose(d[0, 0], 0.3, atol=1e-9)


def test_keeps_minimum_over_obstacles():
    px, py = _straight_arc()
    obstacles = np.array([[0.5, 0.3], [0.9, 0.1], [2.0, 2.0]])
    d = min_arc_clearance(px, py, obstacles)
    np.testing.assert_allclose(d[0, 0], 0.1, atol=1e-9)


def test_no_obstacles_gives_infinity():
    px, py = _straight_arc()
    d = min_arc_clearance(px, py, np.empty((0, 2)))
    assert np.isinf(d).all()
