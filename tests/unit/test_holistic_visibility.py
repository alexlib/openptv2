import numpy as np

from scripts.holistic.render_check import render
from scripts.holistic.visibility_audit import classify, visibility


def test_render_competition():
    peak, summed, mask = render(np.array([[1.0, 1.0], [1.0, 1.0]]), (5, 5))
    assert peak[1, 1] == 125 and summed[1, 1] == 250 and mask[1, 1]
    assert not mask[-1, -1]


def test_visibility_and_status():
    gap = visibility(
        np.array([[[0, 0]], [[2, 0]], [[1, 0]]]), np.array([[True], [True], [False]])
    )
    np.testing.assert_equal(gap[:, 0], [2, 2, 0])
    np.testing.assert_equal(classify(np.array([[1, 1, -1], [1, 2, 1]])), [[2, 1, 0]])
