import numpy as np
import pytest

from scripts.overlap_recovery.bridge import propose
from scripts.overlap_recovery.natural import real_score, sample_support, synthetic_score


def test_replacement_velocity_both_directions():
    xyz = {t: np.array([[x, 0.0, 0.0]]) for t, x in [(1, 0), (2, 1), (4, 6), (5, 7)]}
    edges = {(1, 0, 2, 0), (4, 0, 5, 0)}
    observed = {}

    def provider(xyz, edges, keys, backward):
        observed[backward] = keys
        return np.tile([2.5, 0.0, 0.0], (len(keys), 1))

    assert not propose(xyz, edges)
    assert [r[1:] for r in propose(xyz, edges, velocity_provider=provider)] == [
        (2, 0, 4, 0)
    ]
    assert observed == {True: [(2, 0), (5, 0)], False: [(1, 0), (4, 0)]}


def test_missing_views_do_not_lower_contrast():
    views = np.zeros((4, 16, 16), dtype=np.uint8)
    views[0, 7, 7] = 100
    pixels = {
        t: np.array([[[x, 7.5], [x, 7.5], [np.nan, np.nan], [1, 1]]])
        for t, x in [(1, 6.5), (3, 8.5)]
    }
    edge = (1, 0, 3, 0)
    samples = sample_support(edge, pixels, lambda t: views)
    assert samples == (1.0, 0.0)
    out = real_score([edge], lambda e: samples)
    assert out["mean"] == pytest.approx(0.5)
    assert (out["samples"], out["possible"]) == (2, 4)
    assert real_score([edge], lambda e: ())["mean"] is None


def test_unknown_ids_never_scored_as_same():
    ids = {1: [-1, 2, 4], 3: [-1, 2, 5]}
    assert synthetic_score([(1, i, 3, i) for i in range(3)], ids) == dict(
        joins=3, same=1, switch=1, unknown=1
    )
