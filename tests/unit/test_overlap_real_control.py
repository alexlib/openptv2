"""Controls for disjoint prediction inputs and paired reciprocal selection."""

import numpy as np
import pytest

from scripts.overlap_recovery.real_control import centroids, matches, scores, traces


@pytest.mark.parametrize("half", [1, 2, 4])
def test_linear_motion_has_zero_error_and_no_interior_leakage(half):
    t = np.arange(-6, 7, dtype=float)
    chains = np.stack([2 * t, t], axis=1)[:, None, :]
    # Only the midpoint is scored. Other interior and unused slope samples are hidden.
    chains[(t != 0) & (abs(t) != half) & (abs(t) != half + 2)] = np.nan
    np.testing.assert_allclose(scores(chains, half), [[np.sqrt(5), 0, 0]])
    chains[6, 0] = [3, 4]
    np.testing.assert_allclose(scores(chains, half), [[np.sqrt(5), 5, 5]])


def test_exterior_secants_change_only_cubic():
    chain = np.zeros((13, 1, 2))
    chain[2, 0] = [-2, 0]
    chain[10, 0] = [-2, 0]
    chain[6, 0] = [1, 0]
    np.testing.assert_allclose(scores(chain, 2), [[0, 1, 0]])


def test_reciprocal_margin_distance_and_empty_frames():
    a = np.array([[0, 0], [2, 0], [10, 0], [20, 0], [30, 0]])
    b = np.array([[1, 0], [9, 0], [11, 0], [24, 0], [31, 0]])
    np.testing.assert_array_equal(matches(a, b), [-1, -1, -1, -1, 4])
    path = traces([a, a[:0], a, b, b])
    assert np.isnan(path[:2]).all()
    assert np.isnan(path[3:, :4]).all()
    np.testing.assert_equal(path[4, 4], [31, 0])


def test_weighted_pixel_centre_and_splitter_seam():
    bg = np.full((64, 64), 30, np.uint8)
    raw = bg.copy()
    raw[12, 12:14] = [80, 180]
    raw[16, 31:33] += 120
    np.testing.assert_allclose(centroids(raw, bg), [[13.25, 12.5]])


def test_robust_slopes_independent_of_gap_and_longer_survival():
    from scripts.overlap_recovery.real_control import long_prediction

    chains = np.full((47, 3, 2), np.nan)
    for step in range(6):
        chains[20 - step, 0] = chains[26 + step, 0] = [-step, 0]
    chains[15, 0] = [100, 0]
    chains[19:21, 1] = chains[26:28, 1] = 0
    chains[20:27, 2] = 0
    keep, pred = long_prediction(chains, 3)
    np.testing.assert_equal(keep, [True, True, False])
    np.testing.assert_allclose(pred[0, :, 0], [0, 0.75, 1.5])
    np.testing.assert_equal(pred[1], np.zeros((3, 2)))
    chains[21:26] = 100
    np.testing.assert_equal(long_prediction(chains, 3)[1], pred)


def test_contrast_rejects_quadrant_crossing():
    from scripts.overlap_recovery.real_control import contrast

    frame = np.full((64, 64), 50, np.uint8)
    frame[10, 10] = 100
    frame[10, 45] = 200
    coords = np.array([[[10.5, 10.5], [12.5, 10.5], [45.5, 10.5]]])
    np.testing.assert_equal(contrast(frame, coords), [[0.5, 0, 0]])


def test_adaptive_controls_exclude_earlier_scoring_windows():
    from scripts.overlap_recovery.adaptive_control import CENTRES

    for m in CENTRES:
        assert all(abs(m - t) > 29 for t in range(200, 4800, 230))
        assert all(abs(m - t) > 46 for t in range(315, 4800, 460))
    assert np.all(np.diff(CENTRES) > 46)


def test_chord_weight_and_paired_window_wins():
    from scripts.overlap_recovery.adaptive_control import blend, collect

    d = np.array([[0, 0], [0, 6], [12, 0]])
    np.testing.assert_allclose(
        blend(np.zeros_like(d), np.full_like(d, 10), d), [[0, 0], [5, 5], [8, 8]]
    )
    a = collect({1: np.array([[1, 1, 0], [1, 1, 0]]), 2: np.array([[0, 1, 0]])})
    assert a["pooled"]["wins"] == [2, 3]
    assert a["pooled"]["losses"] == [0, 0]
    assert a["median_window_wins"] == [1, 2, 1]
    assert a["p90_window_wins"] == [1, 2, 1]


def test_no_fast_tracks_is_not_a_loss_or_win():
    from scripts.overlap_recovery.adaptive_control import collect

    a = collect({1: np.empty((0, 3))})
    assert a["eligible_windows"] == 0
    assert a["median_window_wins"] == [0, 0, 0]
    assert a["pooled"]["median"] is None
