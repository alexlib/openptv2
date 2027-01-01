import numpy as np

from scripts.holistic.faint_audit import contrast
from scripts.holistic.visibility import match, support


def test_common_footprint_and_shift():
    image = np.full((32, 32), 40, np.uint8)
    image[15:18, 15:18] += 6
    a = contrast(image, np.array([[16.5, 16.5], [10.5, 12]]))
    np.testing.assert_array_equal(a[0], [6, 0, 0, 0, 0])
    assert np.isnan(a[1]).all()


def test_no_leakage_from_omitted_camera_hits():
    old = np.zeros((7, 16))
    old[:, 1] = np.arange(7)
    old[:, 6:8] = 200
    old[:, 8:11] = 300
    new = old[1:6].copy()
    new[:, 0] = 1
    new[:, 2] = 1
    new[:, 11] = 3.5
    new[:3, 15] = 0
    new[3:, 15] = 4

    def result():
        return next(match(np.vstack([old, new]))).iloc[0]

    row = result()
    assert row.flux and row.geo and row.zero and row.wide and row.relaxed_three
    assert row.flux_three and row.interior
    old[:, 11] = 4
    assert result().flux and result().flux_zero
    old[:, 8:11] = 1
    assert not result().flux and result().geo


def test_distinguish_claims_and_missing_peaks():
    a = np.zeros((1, 5, 16))
    a[0, :, 11] = [1, 1, 1, 2, 2]
    s = support(a)
    assert s["reserved"][0] and s["three"][0] and not s["zero"][0]
    assert not s["interior"][0]
