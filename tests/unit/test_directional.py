import numpy as np
import pytest

from scripts.holistic import directional


def test_covariance_against_explicit_inverse():
    rng = np.random.default_rng(21)
    j = rng.normal(size=(150, 6, 3)) * 12
    d = rng.normal(size=(150, 3)) * 0.018
    info = j.transpose(0, 2, 1) @ j
    cov = 0.02**2 * np.eye(3) + 0.35**2 * np.linalg.inv(info)
    expected = np.einsum("ni,nij,nj->n", d, np.linalg.inv(cov), d) < 1
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(
        directional.test_displacement(d, j, 0.02, "covariance"), expected
    )


@pytest.mark.parametrize(
    "mode,expected", [("covariance", [True, False]), ("guard", [False, True])]
)
def test_weak_direction(mode, expected):
    j = np.repeat(np.diag([5.0, 100.0, 100.0])[None], 2, axis=0)
    d = np.eye(3)[:2] * 0.025
    np.testing.assert_array_equal(
        directional.test_displacement(d, j, 0.02, mode), expected
    )


def test_confirmation_excludes_competition_and_edges(monkeypatch):
    from scripts.holistic import motion_stereo

    monkeypatch.setattr(
        motion_stereo, "project", lambda x, *_: np.repeat(x[:, None, :2], 2, axis=1)
    )
    fit = np.zeros((3, 3))
    step = np.array([1, 1, -1])
    uv = [[np.zeros((1, 2)) for _ in range(2)] for _ in range(3)]
    for t, expected in [(0, [False, False, False]), (1, [False, False, True])]:
        np.testing.assert_array_equal(
            directional.confirm(fit, fit, step, t, uv, None, None, 2), expected
        )
