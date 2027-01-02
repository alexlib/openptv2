import numpy as np

from scripts.holistic.jet_audit26 import edges, extrapolate, votes


def test_boundary_predictions_and_edges():
    t = np.arange(53, 98)
    g = np.column_stack([t * 0, t, t * 2, -t, t * 0])
    np.testing.assert_array_equal(extrapolate(g), [104, -52, 0])
    np.testing.assert_array_equal(extrapolate(g[::-1]), [196, -98, 0])
    np.testing.assert_array_equal(edges([g[:5], g[5:10]]), [0, 1, 2, 3, 5, 6, 7, 8])


def test_one_peak_cannot_support_two_particles():
    pred = np.array([[[1.0, 2.0]], [[1.3, 2.0]]])
    np.testing.assert_array_equal(
        votes(pred, [np.array([[1.0, 2.0]])]), [[True], [False]]
    )


def test_raw_contrast_needs_three_views():
    from scripts.holistic.jet_audit26 import bright

    im = np.zeros((4, 20, 20), np.uint8)
    im[:2, 10, 10] = 15
    px = np.full((1, 4, 2), 10.5)
    assert not bright(px, im)[0]
    im[2, 10, 10] = 15
    assert bright(px, im)[0]
    assert not bright(px + 8, im)[0]


def test_fragmentation_of_same_path():
    from scripts.holistic.jet_audit26 import shared_lengths

    t = np.arange(53, 73)
    g = np.column_stack([t * 0, t, t, t, t])
    result = shared_lengths([g[:10], g[10:]], [g])
    assert result["long_ref_only"] == sum(result.values()) == 18
