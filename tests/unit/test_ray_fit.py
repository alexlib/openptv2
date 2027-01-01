import numpy as np
import pytest

from scripts.holistic.delay_physics import quadratic
from scripts.holistic.ray_fit import adaptive_fit, fit, uncertainty
from scripts.holistic.ray_trial import baseline


def data():
    t = np.arange(-4.0, 5.0)
    path = np.stack([t * t, 2 * t, -t * t / 2], axis=-1)[None]
    j = np.repeat(
        np.array(
            [
                [
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                ]
            ]
        ),
        9,
        axis=0,
    )[None]
    valid = np.ones((1, 9, 3), bool)
    valid[:, 4, 0] = False
    j[~valid] = 0
    res = np.zeros((*valid.shape, 2))
    return path, j, res, valid


@pytest.mark.parametrize("mode", ["bounded", "fast"])
def test_exact_quadratic(mode):
    paths, j, res, valid = data()
    predicted, acc = adaptive_fit(paths, j, res, valid, 0.1, mode)
    np.testing.assert_allclose(predicted, paths, atol=1e-10)
    np.testing.assert_allclose(acc, [[[2, 0, -1]] * 3], atol=1e-10)


def test_cubic_changes_acceleration():
    paths, j, res, valid = data()
    paths[0, :, 0] += np.arange(-4.0, 5.0) ** 3
    pred, acc = fit(paths, j, res, valid, 0.05, degree=3)
    np.testing.assert_allclose(acc, np.diff(paths[:, 2:7], n=2, axis=1), atol=1e-9)
    np.testing.assert_allclose(pred, paths, atol=1e-9)


def test_order():
    paths, j, res, valid = data()
    res[0, 2, 1] = [0.6, -0.3]
    expected = adaptive_fit(paths, j, res, valid, 0.1, "fast")
    for step, order in [(1, [2, 0, 1]), (-1, [0, 1, 2])]:
        result = adaptive_fit(
            paths[:, ::step],
            j[:, ::step, order],
            res[:, ::step, order],
            valid[:, ::step, order],
            0.1,
            "fast",
        )
        for a, b in zip(expected, result, strict=True):
            np.testing.assert_allclose(a, b[:, ::step], atol=1e-10)


def test_precision_and_reprojection():
    _, j, res, valid = data()
    cov = uncertainty(j, res, valid, 0.1)
    assert cov[0, 4, 0, 0] > cov[0, 3, 0, 0]
    res[0, 2, 1] = 1
    assert uncertainty(j, res, valid, 0.1)[0, 2, 1, 1] > cov[0, 2, 1, 1]


def test_baseline():
    p = np.random.default_rng(3).normal(size=(30, 9, 3))
    np.testing.assert_allclose(baseline(p)[1], quadratic(p, 5), atol=1e-10)
