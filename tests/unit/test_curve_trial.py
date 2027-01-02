import numpy as np

from scripts.holistic import curve_trial as curve


def test_polynomial_gap_and_time_reversal():
    t = np.arange(-4, 11, dtype=float)
    xyz = np.column_stack([t * t, 2 * t, 1 - t])[None]
    left, right = xyz[:, :5], xyz[:, -5:]
    guess = curve.predict(left, right, 6, 2, 5)
    np.testing.assert_allclose(guess, xyz[:, 5:-5], atol=1e-12)
    np.testing.assert_array_equal(
        guess, curve.predict(right[:, ::-1], left[:, ::-1], 6, 2, 5)[:, ::-1]
    )


def test_offset_ignores_missing_or_isolated_matches(monkeypatch):
    flank = np.zeros((1, 5, 3))
    monkeypatch.setattr(curve, "project", lambda *args: np.zeros((1, 4, 2)))
    hit = np.array([[0.4, -0.3]])
    targets = [
        [hit, hit if t < 3 else hit[:0], hit[:0], hit if t % 2 else hit * 10]
        for t in range(10)
    ]
    actual = curve.offsets(flank, flank, None, None, targets)
    np.testing.assert_allclose(actual, [[[0.4, -0.3], [0, 0], [0, 0], [0.4, -0.3]]])
