import numpy as np
import pandas as pd

from scripts.holistic import skip_track
from scripts.holistic.ghost_compete import allocate
from scripts.holistic.ghost_sources import source_ids
from scripts.holistic.skip_audit import votes


def conflict():
    uv = [np.array([[0.0, 0.0]])] + [np.array([[0.0, 0.0], [5.0, 0.0]])] * 3
    pred = np.zeros((2, 4, 2))
    pred[1, :, 0] = [0.3, 5, 5, 12]
    return pred, uv


def test_donate_fourth_view():
    p, u = conflict()
    assert ((votes(p, u) >= 0).sum(1) == [4, 2]).all()
    out = allocate(p, u)
    assert ((out >= 0).sum(1) == [3, 3]).all()
    np.testing.assert_array_equal(allocate(p[::-1], u)[::-1], out)
    for col in out.T:
        assert len(set(col[col >= 0])) == sum(col >= 0)


def test_reject_entire_conflict():
    p, u = conflict()
    np.testing.assert_array_equal(
        allocate(p, u, check=lambda ids, uv: np.zeros(len(ids), bool)), votes(p, u)
    )


def test_drop_impossible_claim():
    p, u = conflict()
    p[0, 1:] = 30
    assert (allocate(p, u, joint=False)[1] >= 0).sum() == 3


def test_empty_camera():
    p, u = conflict()
    u[0] = np.empty((0, 2))
    assert (allocate(p, u)[:, 0] == -1).all()


def test_peak_parent_ambiguity():
    g = pd.DataFrame(
        dict(
            cam1_rendered=[1, 1, 1],
            cam1_u=[0, 0.7, 4],
            cam1_v=[0, 0, 0],
            track_id=[1, 2, 3],
        )
    )
    np.testing.assert_array_equal(
        source_ids([[0.5, 0.5], [4.5, 0.5], [10, 0.5]], g, 0), [-1, 3, -1]
    )


def test_only_disagreeing_rays_are_blended(monkeypatch):
    monkeypatch.setattr(skip_track, "project", lambda *args: np.zeros((2, 1, 2)))
    xyz = np.zeros((2, 3))
    result = skip_track.refine(
        xyz,
        np.ones((2, 3)),
        np.array([[0], [1]]),
        [np.array([[0.5, 0], [0.51, 0]])],
        [None],
        None,
        0.5,
        True,
    )
    np.testing.assert_array_equal(result, [[0] * 3, [0.5] * 3])
    assert not xyz.any()
