import numpy as np
import pytest

from scripts.holistic.motion_multiview import bounded, midpoint, shortlist


def test_midpoint_symmetry():
    x = np.array([[0.0, 0.0, 0.0]])
    y = np.array([[1.0, 1.0, 2.0]])
    d = np.array([[1.0, 0.0, 0.0]])
    g = np.array([[0.0, -1.0, 0.0]])
    np.testing.assert_allclose(midpoint(x, d, y, g), [[1, 0, 1]])
    np.testing.assert_allclose(midpoint(y, g, x, d), [[1, 0, 1]])
    with pytest.raises(ValueError):
        midpoint(x, d, y, d)


def test_exact_bound_sparse_and_ties():
    i = np.array([2, 0, 0, 2, 2])
    j = np.array([1, 3, 1, 2, 5])
    base = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
    penalty = np.array([4.0, 0.0, 0.0, 0.0, 0.0])
    grid = shortlist(i, j, base, 3, 4)
    pick, count = bounded(grid, base, lambda k: penalty[k])
    np.testing.assert_array_equal(pick, [2, -1, 3])
    np.testing.assert_array_equal(count, [1, 0, 2])


def test_random_bound_matches_exhaustive():
    rng = np.random.default_rng(471)
    i = rng.integers(0, 50, 500)
    price = rng.random(len(i))
    extra = rng.random(len(i))
    grid = shortlist(i, np.arange(len(i)), price, 50, 500)
    win, count = bounded(grid, price, lambda k: extra[k])
    brute = np.r_[price + extra, np.inf][grid].argmin(1)
    np.testing.assert_array_equal(win, grid[np.arange(50), brute])
    assert count.sum() < len(i)
