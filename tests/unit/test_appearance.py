import numpy as np

from scripts.holistic.appearance_pairs import costs
from scripts.holistic.appearance_trial import agreement, history
from scripts.holistic.compact_signal import signal
from scripts.holistic.stream_peaks import TARGET


def test_pair_symmetry():
    x = np.array([10.0, 25.0])
    y = np.array([12.0, 50.0])
    assert costs(x + y, x, y) == 0
    assert costs(x + y, x, y[::-1]) > 0
    assert costs(x + y, x, y) == costs(x + y, y, x)
    assert costs(x + y, x, y) == costs((x + y)[::-1], x[::-1], y[::-1])


def test_scale_and_tie():
    assert agreement(20, 10, 10) > 0 and agreement(10, 10, 10) < 0
    np.testing.assert_allclose(agreement(15, 10, 10), agreement(150, 100, 100))


def test_history_ignores_current_missing_and_direction():
    nxt = {(i, 0): (i + 1, 0) for i in range(4)}
    adj = (nxt, {v: k for k, v in nxt.items()})
    owners = [np.array([[i]]) for i in [0, -1, 0, 0, 0]]
    rec = [[np.array([[v]])] for v in [2.0, 100.0, 100.0, 3.0, 4.0]]
    for directions in [adj, adj[::-1]]:
        assert history((2, 0), 0, directions, owners, rec)[0] == 3.0
    assert history((2, 0), 0, ({}, {}), owners, rec) is None


def test_background_subtraction_and_edges():
    data = np.zeros(2, dtype=TARGET)
    data["u"] = [0, 8 * 256]
    data["v"] = [0, 8 * 256]
    image = np.full((9, 9), 40, np.uint8)
    image[4, 4] = 200
    f = signal(image, data)
    assert f.dtype == np.uint16
    np.testing.assert_array_equal(f, [160, 160])
