import numpy as np
import pytest

from scripts.overlap_recovery import masked, residual, search


def toy():
    x = {
        t: np.array([[t * 0.04, 0.0, 0.0], [5 + t * 0.04, 0.0, 0.0]])
        for t in range(1, 21)
    }
    p = {
        t: np.tile(np.array([[8.5, 9.5], [19.5, 21.5]])[:, None, :], (1, 4, 1))
        for t in x
    }
    img = np.zeros((4, 32, 32), np.uint8)
    img[:, 9, 8] = img[:, 21, 19] = 240
    e = {(t, i, t + 1, i) for t in range(1, 20) for i in range(2)}
    return x, p, img, e


def test_masked_leakage_and_no_supplied_partners():
    x, p, img, e = toy()
    used = []

    def read(t):
        used.append(t)
        return img

    a, b, i, j, ranks = masked.predict(x, e, p, 6, 12, read)
    assert used == [7, 8, 10, 11]
    assert len(i) == 4
    for t in range(7, 12):
        del p[t], x[t]
    other = masked.predict(x, {r for r in e if r[0] >= 12 or r[2] <= 6}, p, 6, 12, read)
    for method, rank in ranks.items():
        assert np.array_equal(rank, other[-1][method])
        np.testing.assert_array_equal(i[rank], j[rank])
    np.testing.assert_allclose(a[2], b[2], atol=1e-14, rtol=0)


@pytest.mark.parametrize("left", [5, 6])
def test_unspecified_gap_both_parities(left):
    x, p, img, e = toy()
    original = {r for r in e if r[0] >= left + 4 or r[2] <= left}
    sampled = []

    def read(t):
        sampled.append(t)
        return img

    stock, groups, n = residual.discover(x, original, p, read)
    assert stock == [] and n == 2
    assert sampled and all(t % 2 for t in sampled)
    for rows in groups.values():
        assert {e[1:] for e in rows} == {(left, i, left + 4, i) for i in [0, 1]}


def test_interpolation_and_camera_contrast():
    a = np.zeros((3, 2))
    d = np.array([[0.0, 0.0], [6.0, 0.0], [60.0, 0.0]])
    y = search.adaptive(a, np.ones_like(a), d)
    np.testing.assert_allclose(y[:, 0], [0, 0.5, 100 / 101])
    _, p, img, _ = toy()
    xy = p[1] - 0.5
    xy[1, 1] = np.nan
    light = search.contrast(img, xy)
    assert np.isnan(light[1, 1])
    np.testing.assert_allclose(search.average(light), 1.0)


def test_unique_and_deterministic():
    ii = np.array([0, 0, 1, 1])
    jj = np.array([0, 1, 0, 1])
    cost = np.array([2.0, 1.0, 1.0, 3.0])
    np.testing.assert_array_equal(search.select(ii, jj, cost), [1, 2])
    costs = search.margin(ii, jj, cost)
    assert np.isfinite(costs).all()
    np.testing.assert_array_equal(search.select(ii, jj, costs), [1, 2])


def test_stock_three_missing_observations():
    from scripts.overlap_recovery.equal_span import extension

    x, p, img, e = toy()
    broken = {r for r in e if r[0] >= 10 or r[2] <= 6}
    added = extension(x, broken, [])
    assert sorted(added) == [(6, 0, 10, 0), (6, 1, 10, 1)]
