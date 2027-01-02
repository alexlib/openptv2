import numpy as np
import pytest

from scripts.holistic.bridge27 import check_reverse, propose, repair


def segment(t, y=0):
    x = np.arange(t, t + 5)
    return np.column_stack([x * 0, x, x, x * 0 + y, x * 0])


def test_repair_multiple_gaps():
    g = [segment(0), segment(7), segment(13)]
    pairs = propose(g, 0.1)
    check_reverse(g, pairs, 0.1)
    (out,) = repair(g, [(i, j) for i, j, _ in pairs])
    np.testing.assert_array_equal(out[:, 2], np.arange(18))
    np.testing.assert_array_equal(np.flatnonzero(out[:, 5]), [5, 6, 12])
    np.testing.assert_array_equal(out[out[:, 5] == 0, :5], np.vstack(g))


def test_tied_partners_and_conflicts():
    g = [segment(0), segment(7, 1), segment(7, -1)]
    assert not propose(g, 1)
    with pytest.raises(ValueError):
        repair(g, [(0, 1), (0, 2)])
    with pytest.raises(ValueError):
        repair(g, [(2, 0)])


def test_reverse_prediction_can_veto():
    g = [segment(0), segment(7)]
    g[1][2, 2] += 2
    assert not propose(g, 0.1)
