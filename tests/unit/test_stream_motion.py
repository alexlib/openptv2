import numpy as np

from scripts.holistic.stream_motion import promote, select, windows
from scripts.holistic.stream_peaks import TARGET


def peaks(*xs):
    a = np.zeros(len(xs), dtype=TARGET)
    a["u"] = np.array(xs) * 256
    a["v"] = 2560
    a["peak"] = np.arange(len(xs)) + 60
    return a


def test_time_reversal_and_budget():
    a, b, c = peaks(2), peaks(4, 12, 30), peaks(6)
    b["flags"][2] = 4
    np.testing.assert_array_equal(promote(a, b, c), [0])
    np.testing.assert_array_equal(promote(c, b, a), [0])
    np.testing.assert_array_equal(select(a, b, c, "motion")["flags"], [4, 0, 4])
    np.testing.assert_array_equal(select(a, b, c, "bright")["flags"], [0, 4, 4])
    np.testing.assert_array_equal(b["flags"], [0, 0, 4])
    assert not len(promote(peaks(), b, c))


def test_symmetric_edges():
    for n in range(6):
        data = list(range(n))
        w = list(windows(data))
        assert [v[1] for v in w] == data
        assert w == [v[::-1] for v in reversed(list(windows(reversed(data))))]


def test_reject_noncoherent():
    assert not len(promote(peaks(1), peaks(5), peaks(20)))
    assert not len(promote(peaks(1), peaks(30), peaks(59)))


def test_temporal_rank_budget_and_reversal():
    a = peaks(*range(601))
    a["peak"] = 70
    b = a.copy()
    c = a.copy()
    b["peak"][0] = 89
    a["peak"][0] = c["peak"][0] = 55
    f = select(a, b, c, "stable", radius=0.5)
    rev = select(c, b, a, "stable", radius=0.5)
    np.testing.assert_array_equal(f, rev)
    assert np.count_nonzero(f["flags"]) == 600
    assert select(a, b, c, "top")["flags"][0] == 4
    assert select(None, b, c, "stable")["flags"].sum() == 0


def test_band_selection_reverses_and_fills_budget():
    b = peaks(*range(900))
    b["peak"] = 70
    a = peaks(680)
    c = peaks(684)
    f = select(a, b, c, "band")
    np.testing.assert_array_equal(f, select(c, b, a, "band"))
    flags = f["flags"] & 4
    assert flags[682] and np.count_nonzero(flags) == 600
    assert np.all(flags[:450]) and not flags[750:].any()
    for n in (0, 30, 500, 620):
        assert np.count_nonzero(select(a, b[:n], c, "band")["flags"]) == min(n, 600)
