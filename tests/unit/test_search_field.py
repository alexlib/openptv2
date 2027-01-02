import numpy as np

from scripts.holistic.search_field import apply, fit


def test_estimate_with_incomplete_views():
    x = np.random.default_rng(31).uniform(-1, 1, (100, 3))
    y = np.column_stack([x[:, 0] * x[:, 2], x[:, 1] * 0.3])
    train = y.copy()
    train[:20] = np.nan
    model = fit(x, train)
    np.testing.assert_allclose(apply(model, x[:20]), y[:20], atol=1e-12)
    assert np.linalg.norm(apply(model, 100 * x), axis=1).max() <= 1.500001
