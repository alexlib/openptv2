import numpy as np
import pytest

from scripts.holistic import skip_track
from scripts.holistic.ghost_compete import allocate
from scripts.holistic.symmetric_trial import catalogue


@pytest.mark.parametrize("n", [2, 5, 6, 12])
def test_anchor_conflict_and_equal_score_reversal(n):
    pts = np.column_stack((np.arange(n) * 5, np.zeros(n)))
    pred = np.repeat(pts[:, None, :], 4, axis=1)
    uv = [pts] * 4
    anchors = np.column_stack((np.zeros(n, int), np.arange(n)))
    ids = allocate(pred, uv, anchors=anchors)
    rev = allocate(pred[::-1], uv, anchors=anchors[::-1, ::-1])
    np.testing.assert_array_equal(ids, rev[::-1])
    assert sum((ids >= 0).sum(1) >= 3) == 1


def test_ambiguous_midpoints_abstain():
    ids = allocate(
        np.zeros((2, 4, 2)), [np.zeros((1, 2))] * 4, anchors=np.array([[0, 1], [1, 0]])
    )
    assert (ids == -1).all()


def test_symmetric_union_uses_camera_evidence(monkeypatch):
    class Proposal:
        def __init__(self, cfg):
            assert not cfg.bidirectional

        def track_frames(self, x):
            return [(0, 0, 1, 0)] if len(x[0]) == 1 else [(0, 1, 1, 0)]

    monkeypatch.setattr(skip_track, "TwoPhaseTracker", Proposal)
    monkeypatch.setattr(
        skip_track, "project", lambda p, *args: np.repeat(p[:, None, :2], 4, axis=1)
    )
    monkeypatch.setattr(
        skip_track, "intersect", lambda ids, *args: np.zeros((len(ids), 3))
    )
    pos = [np.zeros((1, 3)), None, np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])]
    uv = [None, [np.zeros((1, 2))] * 4, None]
    for step in (1, -1):
        x = pos[::step]
        links, seen = skip_track.track(x, uv, [], None, 1.3, allocate, symmetric=True)
        raw, _, _ = catalogue(x, links, seen, step)
        assert list(raw) == [(0, 0, 1)]


def test_exclusivity_with_random_conflicts():
    rng = np.random.default_rng(113)
    for _ in range(20):
        uv = [rng.uniform(0, 4, (12, 2)) for _ in range(4)]
        p = rng.uniform(0, 4, (18, 4, 2))
        a = rng.integers(0, 11, (18, 2))
        ids = allocate(p, uv, anchors=a)
        accepted = (ids >= 0).sum(1) >= 3
        for col in np.column_stack((a, ids))[accepted].T:
            assert len(set(col[col >= 0])) == sum(col >= 0)
        np.testing.assert_array_equal(
            ids, allocate(p[::-1], uv, anchors=a[::-1, ::-1])[::-1]
        )
