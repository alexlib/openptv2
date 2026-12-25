import numpy as np
import pytest

from scripts.overlap_recovery.flow_prior import velocities


@pytest.mark.parametrize("backward", [True, False])
def test_only_one_side_of_gap(backward):
    xyz = {t: np.array([[t, y, 0.0] for y in range(5)]) for t in range(1, 6)}
    edges = {(t, i, t + 1, i) for t in range(1, 5) for i in range(5)}
    # Simulate a missing interior position for row zero.
    edges.remove((2, 0, 3, 0))
    edges.remove((3, 0, 4, 0))
    xyz[3][:] = 1e6
    keys = [(2 if backward else 4, 0)]
    np.testing.assert_allclose(velocities(xyz, edges, keys, backward), [[1, 0, 0]])
    # A noisy endpoint displacement is shrunk toward the other displacements.
    xyz[1 if backward else 5][0, 0] += 2
    predicted = velocities(xyz, edges, keys, backward)[0, 0]
    assert predicted == pytest.approx(0 if backward else 2)


def test_sparse_nonconsecutive():
    xyz = {t: np.array([[0.0, 0.0, 2 * t]]) for t in [1, 4]}
    edges = {(1, 0, 4, 0)}
    v = velocities(xyz, edges, [(4, 0), (1, 0)], True)
    np.testing.assert_array_equal(v[0], [0, 0, 2])
    assert np.isnan(v[1]).all()
    assert velocities(xyz, edges, [], False).shape == (0, 3)
