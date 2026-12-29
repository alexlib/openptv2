import numpy as np
import pytest

from scripts.holistic.reassign import choose, owner
from scripts.holistic.reassign_audit import patch
from scripts.holistic.reassign_pixels import peak


def test_prior_owner():
    ids = np.array([[0, 2, 4, -1], [1, 3, -1, 7]])
    cand = np.array([[0, 2, 1, -1], [1, 2, -1, 8], [-1, 0, 2, 3], [2, 3, 5, -1]])
    np.testing.assert_array_equal(owner(ids, cand), [0, -2, -1, 1])


def test_exclusive_claims():
    ids = np.array(
        [[0, 1, 2, -1], [0, -1, 3, 3], [2, 2, 6, -1], [4, 4, 4, -1], [6, 6, 6, -1]]
    )
    own = np.array([0, 1, 0, 2, 3])
    links = np.array([[1, 2], [2, 3], [3, 4], [1, 5], [2, 6]])
    np.testing.assert_array_equal(choose(ids, own, links, np.arange(5)), [0, 4])


def test_undo_and_reject_stale_patch():
    x = np.zeros((2, 3))
    ids = np.array([[0, 0, 0, -1], [1, 1, 1, -1]])
    d = dict(
        rows=np.array([0]),
        old=x[:1],
        old_ids=ids[:1],
        new=np.ones((1, 3)),
        new_ids=np.array([[0, 0, 2, 3]]),
    )
    y, k = patch(x, ids, d)
    a, b = patch(y, k, d, True)
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(ids, b)
    with pytest.raises(AssertionError):
        patch(y, k, d)


def test_peak_controls():
    img = np.full((21, 21), 50)
    img[10, 10] = 100
    assert peak(img, 10, 10) == 50
    assert peak(img, 12, 10) == 0
    assert np.isnan(peak(img, 3, 2))
