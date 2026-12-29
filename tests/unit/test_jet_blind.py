import numpy as np

from scripts.holistic.jet_blind import paths


def test_symmetry_and_stationary_detection():
    a = [np.array([[5.0, 9.0], [100.0 + k * 2, 200.0 - k * 6]]) for k in [-2, -1, 1, 2]]
    expected = [[5.0, 9.0], [100.0, 200.0]]
    np.testing.assert_allclose(paths(a), expected)
    np.testing.assert_allclose(paths(a[::-1]), expected)


def test_no_path_when_outer_observation_is_inconsistent():
    a = [np.array([[5.0, 9.0]]) for _ in range(4)]
    a[3][0, 0] += 3.0
    assert paths(a).shape == (0, 2)
