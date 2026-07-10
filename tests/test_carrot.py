import numpy as np

from dwa.global_planning import CarrotFollower, carrot_on_path


def test_carrot_is_lookahead_ahead_of_projection():
    path = np.array([[0.0, 0.0], [10.0, 0.0]])
    carrot = carrot_on_path(path, np.array([2.0, 0.5]), lookahead=1.6)
    np.testing.assert_allclose(carrot, [3.6, 0.0])


def test_carrot_turns_corners_by_arc_length():
    path = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]])
    carrot = carrot_on_path(path, np.array([4.5, 0.0]), lookahead=1.0)
    # 0.5 m remain on the first segment; the other 0.5 m go up the second
    np.testing.assert_allclose(carrot, [5.0, 0.5])


def test_carrot_saturates_at_the_final_goal():
    path = np.array([[0.0, 0.0], [10.0, 0.0]])
    carrot = carrot_on_path(path, np.array([9.5, 0.0]), lookahead=1.6)
    np.testing.assert_allclose(carrot, [10.0, 0.0])


def test_single_point_path_returns_that_point():
    path = np.array([[3.0, 4.0]])
    carrot = carrot_on_path(path, np.array([0.0, 0.0]), lookahead=1.6)
    np.testing.assert_allclose(carrot, [3.0, 4.0])


def test_follower_wraps_the_function():
    follower = CarrotFollower(lookahead=1.6)
    path = np.array([[0.0, 0.0], [10.0, 0.0]])
    np.testing.assert_allclose(follower.local_goal(path, np.array([2.0, 0.5])),
                               [3.6, 0.0])
