import numpy as np

from scripts.holistic import motion_window
from scripts.holistic.motion_jet_pairs import signed
from scripts.holistic.motion_stereo import motion, velocity


def test_motion_reverses_and_ignores_order():
    u = np.array([[5.0, 6.0], [28.0, 34.0]])
    v = np.array([[1.0, -0.2], [0.2, 0.0]])
    f = [u + t * v for t in range(-2, 3)]
    a, q = motion(f, 4)
    b, r = motion([x[::-1] for x in f[::-1]], 4)
    np.testing.assert_allclose(a, v)
    np.testing.assert_allclose(a, -b[::-1])
    np.testing.assert_allclose(q, r[::-1], atol=1e-12)


def test_missing_evidence():
    f = [np.array([[5.0, 5.0]]) for _ in range(5)]
    f[1] = np.empty((0, 2))
    a, q = motion(f, 4)
    assert np.isinf(q).all() and not a.any()


def test_stacked_velocity():
    j = np.random.default_rng(9).normal(size=(1, 4, 2, 3))
    v = np.array([1.0, 2.0, 3.0])
    obs = j @ v
    obs[:, 3] = np.nan
    z, e = velocity(j, obs, np.array([[True, True, True, False]]))
    np.testing.assert_allclose(z[0], v)
    assert e[0] < 1e-12


def test_ray_miss():
    a = (np.zeros((1, 3)), np.array([[1, 0, 0]]))
    b = (np.array([[0, 0, 2]]), np.array([[0, 1, 0]]))
    np.testing.assert_allclose(signed(a, b), [-2])


def test_quadratic_window(monkeypatch):
    j = np.random.default_rng(21).normal(size=(4, 2, 3))
    monkeypatch.setattr(motion_window, "jacobian", lambda x, *_: j[None])
    monkeypatch.setattr(motion_window, "project", lambda x, *_: (j @ x[0])[None])
    ref = np.array([[1.0, 2.0, 3.0], [0.3, 0.1, 0.25], [0.01, 0.02, 0.03]])
    obs = np.array([j @ (ref[0] + t * ref[1] + t * t * ref[2]) for t in range(-2, 3)])[
        None
    ]
    valid = np.ones((1, 5, 4), bool)
    for sign in [1, -1]:
        a, ok = motion_window.solve(
            np.zeros((1, 3)), obs[:, ::sign], valid, None, None, 2
        )
        assert ok.all()
        np.testing.assert_allclose(a[0], ref * np.array([1, sign, 1])[:, None])
    a, ok = motion_window.solve(np.zeros((1, 3)), obs, ~valid, None, None, 2)
    assert not ok.any() and not a.any()
