import numpy as np

from scripts.holistic.challenge import observe


def test_shared_centroid_noise_and_flux():
    uv = np.zeros((2, 3, 4, 2))
    uv[1, :, :, 0] = [1.0, 1.5, 2.0, 3.0]
    merged, shared = observe(uv, [1.0, 3.0], 0, np.random.default_rng(0))
    assert np.all(shared.sum(axis=1) == 2)
    np.testing.assert_allclose(
        merged[:, :, :2, 0], np.broadcast_to([0.75, 1.125], (2, 3, 2))
    )
    np.testing.assert_equal(merged[:, :, 2:], uv[:, :, 2:])
    noisy, _ = observe(uv, [1.0, 3.0], 0.1, np.random.default_rng(0))
    np.testing.assert_equal(noisy[0, shared], noisy[1, shared])
