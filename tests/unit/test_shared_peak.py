import numpy as np

from scripts.holistic import shared_peak as sp


def test_shift_requires_direction_and_distance():
    p = np.tile([0.8, 0.0], (5, 1))
    owner = np.zeros_like(p)
    peak = np.array([[0.4, 0.0], [0.0, 0.0], [-0.15, 0.0], [0.35, 0.4], [1.0, 0.0]])
    np.testing.assert_array_equal(
        sp.supports(p, owner, peak), [True, False, False, False, False]
    )
    np.testing.assert_array_equal(sp.supports(owner, owner, peak), np.zeros(5, bool))


def test_ray_keeps_predicted_depth():
    p = np.array([[1.0, 2.0, 3.0]])
    a = np.array([[0.2, 0.3, -1.0]])
    np.testing.assert_allclose(
        sp.along_ray(p, a, np.array([[0.0, 0.0, 1.0]])), [[0.2, 0.3, 3.0]]
    )


def test_active_owner_and_unique_query_required(monkeypatch):
    monkeypatch.setattr(
        sp, "project", lambda p, *_: np.repeat(p[:, None, :2], 2, axis=1)
    )
    x = np.array([[5.0, 0.0, 0.0]])
    ids = np.array([[0, -1]])
    data = [np.zeros((1, 2)) for _ in range(2)]
    p = np.zeros((1, 3))
    assert sp.frame(p, x, ids, np.array([False]), data, None, None, 0.4) is None
    assert (
        sp.frame(np.vstack([p, p]), x, ids, np.array([True]), data, None, None, 0.4)
        is None
    )
    monkeypatch.setattr(
        sp, "observation_rays", lambda *args: (p, np.array([[0.0, 0.0, 1.0]]))
    )
    monkeypatch.setattr(sp, "intersect", lambda *args: p)
    before = ids.copy()
    result = sp.frame(p, x, ids, np.array([True]), data, [None, None], None, 0.4)
    np.testing.assert_array_equal(ids, before)
    np.testing.assert_array_equal(result[2], [[True, False]])
    assert not result[3].any()


def test_reversed_gap_positions():
    x = [np.array([[float(t), 0.0, 0.0]]) for t in range(5)]
    _, f = sp.probes(x, [], {((0, 0), (4, 0))})
    _, b = sp.probes(x[::-1], [], {((0, 0), (4, 0))})
    for t in (1, 2, 3):
        np.testing.assert_array_equal(f[t][0][1], b[4 - t][0][1])
