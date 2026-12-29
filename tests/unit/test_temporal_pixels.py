import numpy as np

from scripts.holistic.temporal_alignment import fit
from scripts.holistic.temporal_pixels import evidence, paths


def test_rule_and_missing_support():
    assert evidence(np.array([20, 20, 20, 20, 0]))["passed"]
    assert not evidence(np.array([20, 20, 19, 20, 20]))["passed"]
    assert not evidence(np.array([20, 0, 20, 20, 0]))["passed"]
    assert not evidence(np.array([20, 20, 20, np.nan, 20]))["complete"]


def test_time_reversal_and_offsets():
    rng = np.random.default_rng(55)
    new, old = rng.normal(size=(2, 5, 2))
    p = paths(new, old)
    q = paths(new[::-1], old[::-1])
    for key in p:
        np.testing.assert_allclose(p[key], q[key][::-1])
        if key.startswith("ring"):
            np.testing.assert_allclose(np.linalg.norm(p[key] - new, axis=1), 8)
    np.testing.assert_equal(p["reverse"][2], new[2])
    np.testing.assert_equal(p["stationary"][0], new[2])


def test_offset_fit_with_distractors():
    rng = np.random.default_rng(17)
    uv = rng.uniform(0, 1500, (120, 2))
    a = np.array([[0.001, -0.0004], [0.0001, 0.001], [-44, -28]])
    delta = np.c_[uv, np.ones(len(uv))] @ a
    delta[80:] += rng.uniform(40, 1000, (40, 2))
    shift, coef, n = fit(uv, delta)
    assert n == 80
    np.testing.assert_allclose(coef, a, atol=1e-9)
