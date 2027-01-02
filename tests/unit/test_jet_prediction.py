import numpy as np
import pytest

from scripts.holistic.jet_forecast import adaptive
from scripts.holistic.offset_trial import corrections
from scripts.holistic.rotating_refine import pool, refine


@pytest.mark.parametrize("omit", range(4))
def test_held_camera_is_blind_and_symmetric(omit):
    rng = np.random.default_rng(33)
    jac = rng.normal(size=(7, 5, 4, 2, 3))
    r = rng.normal(size=(7, 5, 4, 2))
    r[:2, :2, 1] = np.nan
    pooled = pool(jac, r, omit, 4000)
    instant = refine(jac[:, 0], r[:, 0], omit, 4000)
    assert np.any(pooled)
    r[:, :, omit] = 10000
    np.testing.assert_array_equal(pooled, pool(jac, r, omit, 4000))
    np.testing.assert_array_equal(instant, refine(jac[:, 0], r[:, 0], omit, 4000))
    np.testing.assert_allclose(
        pooled, pool(jac[:, ::-1], r[:, ::-1], omit, 4000)[:, ::-1], atol=1e-12
    )


def test_single_view_cannot_shift():
    j = np.ones((1, 3, 4, 2, 3))
    r = np.full((1, 3, 4, 2), np.nan)
    r[:, :, 2] = 0.1
    assert not pool(j, r, 1, 4000).any()


def test_variable_history_linear():
    tail = [np.arange(1 - n, 1)[:, None] * np.array([[2, -3, 4]]) for n in (5, 7, 13)]
    np.testing.assert_allclose(adaptive(tail, 3, 7, 0), [[6, -9, 12]] * 3)


def test_missing_flank():
    r = np.full((2, 10, 4, 2), np.nan)
    r[:, 0] = 0.1
    assert all(not d.any() for d in corrections(r, 5).values())
