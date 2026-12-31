import numpy as np

from scripts.holistic.localize import locate, temporal


def test_log_peak_pixel_convention():
    y, x = np.indices((25, 25))
    image = 125 * np.exp(-0.65 * ((x - 11.27) ** 2 + (y - 10.69) ** 2))
    v = locate(image, np.array([[11.5, 11.5]]), True)
    np.testing.assert_allclose(v["log3"], [[11.77, 11.19]], atol=1e-7)
    np.testing.assert_allclose(v["radial"], [[11.77, 11.19]], atol=0.1)


def test_flat_fallback():
    uv = np.array([[0.1, 0.2], [12.3, 13.1]])
    for z in locate(np.ones((20, 20)), uv).values():
        np.testing.assert_array_equal(z, uv)


def test_reversal_and_multiple_pairs():
    x = np.array([[-0.1, 0, 0], [0.004, 0, 0], [0.1, 0, 0]])
    times = np.arange(3)
    trusted = np.array([True, False, True])
    y = temporal(x, times, trusted)
    np.testing.assert_allclose(y[1], [0.002, 0, 0])
    np.testing.assert_array_equal(y, temporal(x, -times, trusted))
    ix = [0, 1, 2, 2]
    np.testing.assert_array_equal(x[ix], temporal(x[ix], times[ix], trusted[ix]))
