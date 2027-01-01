import numpy as np

from scripts.holistic.skip_audit import bridges, votes
from scripts.holistic.skip_swap import cost, screen


def test_exchange_reversal():
    q = np.zeros((2, 4, 3))
    q[:, :, 0] = np.arange(4) * 0.1
    q[1, :, 1] = 0.3
    assert not screen(q)[3].any()
    q[:, 2:] = q[::-1, 2:].copy()
    assert screen(q)[3].all()
    assert screen(q[:, ::-1])[3].all()
    np.testing.assert_allclose(cost(q, q), 0.3)


def test_omitted_frame():
    x = [np.array([[t * 0.05, 0.0, 0.0]]) for t in range(9)]
    before = bridges(x, 0.3)
    x[3] = np.array([[150.0, 0.0, 0.0]])
    after = bridges(x, 0.3)
    assert before[3] == after[3] == [(0, 0)]
    assert before[1::2] == after[1::2]


def test_exclusive_camera_votes():
    p = np.zeros((2, 4, 2))
    p[1] = 0.1
    ids = votes(p, [np.zeros((1, 2))] * 4)
    assert (ids[0] == 0).all() and (ids[1] == -1).all()


def test_window_requires_both_anchors():
    import pytest

    from scripts.holistic.skip_track import track

    with pytest.raises(ValueError):
        track([None] * 4, [None] * 4, [], None, 1)
