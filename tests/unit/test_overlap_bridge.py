import numpy as np
import pytest

from scripts.overlap_recovery.bridge import propose


def line(*xs):
    return np.array([[x, 0.0, 0.0] for x in xs])


def test_missing_frames_and_bidirectional_gate():
    xyz = {1: line(0), 2: line(1), 5: line(4, 4.1), 6: line(3, 5.1)}
    edges = {(1, 0, 2, 0), (5, 0, 6, 0), (5, 1, 6, 1)}
    assert not propose(xyz, edges, max_gap=1)
    # The closer candidate moves in the wrong direction.
    result = propose(xyz, edges, max_gap=2)
    assert [x[1:] for x in result] == [(2, 0, 5, 1)]
    scaled = {k: 100 * v for k, v in xyz.items()}
    assert propose(scaled, edges)[0][0] == pytest.approx(result[0][0])


def test_conflicts_and_appearance():
    xyz = {t: line(t, t) for t in range(1, 5)}
    edges = {(t, i, t + 1, i) for t in [1, 3] for i in range(2)}
    result = propose(xyz, edges, max_gap=0)
    assert not propose(xyz, edges, min_gap=1)
    assert [x[1:] for x in result] == [(2, 0, 3, 0), (2, 1, 3, 1)]

    def appearance(t, i, u, j):
        return np.nan if i == j else 0.1

    reranked = propose(xyz, edges, appearance=appearance, weight=1)
    assert [x[1:] for x in reranked] == [(2, 0, 3, 1), (2, 1, 3, 0)]
    assert propose(xyz, edges, appearance=appearance) == result


def test_robust_velocity_and_invalid_observations():
    xyz = {t: line(t) for t in range(1, 10)}
    xyz[1] = line(-100)
    xyz[9] = line(np.nan)
    edges = {(t, 0, t + 1, 0) for t in [1, 2, 3, 6, 7, 8]}
    assert [x[1:] for x in propose(xyz, edges)] == [(4, 0, 6, 0)]
    assert not propose(xyz, set())
    with pytest.raises(ValueError, match="one-to-one"):
        propose(xyz, edges | {(1, 0, 3, 0)})
