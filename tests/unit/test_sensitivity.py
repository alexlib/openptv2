"""benchmarking.sensitivity: Sobol indices against the analytic values of an additive function."""

import numpy as np
import pytest

from openptv2.benchmarking.sensitivity import saltelli_sample, sobol_indices

pytestmark = pytest.mark.unit


def test_sobol_indices_match_the_analytic_linear_function():
    """y = x1 + 2 x2, independent uniform [0, 1]: S1 = ST = [0.2, 0.8] (no interaction)."""
    result = sobol_indices(lambda x: x[:, 0] + 2.0 * x[:, 1], [(0.0, 1.0), (0.0, 1.0)], n_base=4096, seed=0)
    assert result["S1"] == pytest.approx([0.2, 0.8], abs=0.02)
    assert result["ST"] == pytest.approx([0.2, 0.8], abs=0.02)


def test_an_interaction_shows_in_the_total_order_index_only():
    """y = x1 * x2 on [-1, 1]: no first-order effect, all of it is interaction (S1 = 0, ST = 1 for both)."""
    result = sobol_indices(lambda x: x[:, 0] * x[:, 1], [(-1.0, 1.0), (-1.0, 1.0)], n_base=4096, seed=0)
    assert result["S1"] == pytest.approx([0.0, 0.0], abs=0.05)
    assert result["ST"] == pytest.approx([1.0, 1.0], abs=0.08)


def test_saltelli_sample_shapes_and_bounds():
    a, b, ab = saltelli_sample([(0.0, 1.0), (10.0, 20.0), (-5.0, 5.0)], n_base=16, seed=1)
    assert a.shape == b.shape == (16, 3) and len(ab) == 3
    assert a[:, 1].min() >= 10.0 and a[:, 1].max() <= 20.0
    for i, m in enumerate(ab):  # AB_i is A with column i taken from B
        assert np.array_equal(m[:, i], b[:, i])
        assert np.array_equal(np.delete(m, i, axis=1), np.delete(a, i, axis=1))
