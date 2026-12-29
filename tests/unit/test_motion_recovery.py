import numpy as np

from scripts.holistic.motion_recovery import costs
from scripts.holistic.motion_stereo import motion
from scripts.holistic.recovery_score import midpoint_bridge, select


def test_paths_reverse_and_reproduce_first():
    frames = [np.array([[10.0 + i, 5.0], [10.0 - i, 5.2]]) for i in range(-2, 3)]
    v, q = motion(frames, 4, paths=3)
    first, quality = motion(frames, 4)
    rv, rq = motion(frames[::-1], 4, paths=3)
    np.testing.assert_allclose(v[:, 0], first)
    np.testing.assert_allclose(q[:, 0], quality)
    np.testing.assert_allclose(v, -rv)
    np.testing.assert_allclose(q, rq)


def test_one_use():
    ids = np.array([[1, 2, 3, -1], [1, 3, -1, 4], [2, 1, 0, -1], [0, 0, 4, -1]])
    np.testing.assert_array_equal(select(ids, [0.2, 0.1, 0.3, np.inf]), [1, 2])


def test_symmetric_midpoint():
    x = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    a = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    b = np.array([[-0.2, 0.0, 0.0]])
    score, ends = midpoint_bridge(x, a, b)
    other, reverse = midpoint_bridge(x, b, a)
    np.testing.assert_array_equal(score, [0, np.inf])
    np.testing.assert_array_equal(ends[0], [1, 0])
    np.testing.assert_array_equal(ends, reverse[:, ::-1])
    np.testing.assert_array_equal(score, other)


def test_cross_view_alternative():
    rng = np.random.default_rng(15)
    j = rng.normal(size=(1, 3, 2, 3))
    v = rng.normal(size=(1, 3, 3, 2))
    velocity = np.array([0.1, 0.2, 0.3])
    v[0, :, 1] = j[0] @ velocity
    fit, penalty, world = costs(j, v, np.zeros((1, 3, 3)))
    assert fit.argmin() == 13 and fit.min() < 1e-25
    np.testing.assert_allclose(world[0, 13], velocity)
