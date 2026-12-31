import numpy as np

from scripts.holistic.stream_peaks import TARGET
from scripts.holistic.stream_replay import segments
from scripts.holistic.stream_stereo import exclusive, targets


def test_nearest_unique():
    a = np.array([[0.0, 0], [0.1, 0], [4, 5], [8, 8]])
    b = np.array([[0.09, 0], [4, 5]])
    np.testing.assert_array_equal(exclusive(a, b, 1), [[1, 0], [2, 1]])
    assert exclusive(a, b[:0], 1).shape == (0, 2)
    assert exclusive(a + 20, b, 1).shape == (0, 2)


def test_centroid():
    a = np.array([(256, 512, 128, -128, 180, 20, 9, 4)], dtype=TARGET)
    pt = targets(a)[0]
    assert (pt.x, pt.y) == (1.5, 1.5)
    assert targets(a, False)[0].x == 1


def test_gap():
    links = [(i, 0, i + 1, 0) for i in range(4)] + [(4, 0, 6, 0), (6, 0, 7, 0)]
    assert segments(links) == [[(i, 0) for i in range(5)]]
