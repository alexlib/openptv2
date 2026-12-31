import numpy as np
import pytest

from scripts.holistic.joint_center import B, fit


@pytest.mark.parametrize("relative", [False, True])
def test_acceleration_and_reversal(relative):
    rng = np.random.default_rng(91)
    beta = rng.normal(size=(8, 3, 3))
    x = B @ beta
    initial = x + rng.normal(scale=0.01, size=x.shape)
    jac = rng.normal(size=(8, 5, 4, 2, 3))
    residual = (jac @ (x - initial)[:, :, None, :, None])[..., 0][:, :, :, None, :]
    np.testing.assert_allclose(
        fit(initial, jac, residual, 0.08, relative), beta, atol=1e-10
    )
    residual[:, 1, 0] += 10
    f = fit(initial, jac, residual, 0.08, relative)
    r = fit(initial[:, ::-1], jac[:, ::-1], residual[:, ::-1], 0.08, relative)
    np.testing.assert_allclose(f, r * np.array([1, -1, 1])[None, :, None], atol=1e-10)
    assert np.max(np.abs(f - beta)) < 0.01
    np.testing.assert_allclose(
        f, fit(initial, jac, np.repeat(residual, 2, axis=3), 0.08, relative)
    )
