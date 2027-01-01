import numpy as np
import pytest

from scripts.holistic import gap_measure, release


def example(monkeypatch):
    x = [np.array([[0.0, 0.0, 0.0]]) for _ in range(3)]
    x[1] = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    uv = [[np.array([[0.0, 0.0], [2.0, 0.0]]) for _ in range(3)] for _ in x]
    own = [np.full((len(v), 3), -1, int) for v in x]
    own[1][0] = [0, 0, -1]
    own[1][1] = [1, 1, 1]
    uv[1][2] = np.array([[3.0, 0.0], [2.0, 0.0]])
    monkeypatch.setattr(
        gap_measure, "project", lambda p, *_: np.repeat(p[:, None, :2], 3, axis=1)
    )
    monkeypatch.setattr(
        gap_measure, "intersect", lambda ids, *_: np.zeros((len(ids), 3))
    )
    return x, uv, own, {((0, 0), (2, 0))}


@pytest.mark.parametrize("mode", ["free", "retain", "replace"])
def test_commit_only_on_complete_bridge(monkeypatch, mode):
    x, uv, own, edges = example(monkeypatch)
    saved = [v.copy() for v in own]
    z, g, o, done, removed, refit, _ = release.release(
        x, [], uv, own, None, None, 0.4, edges, mode
    )
    for a, b in zip(saved, own, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not refit
    if mode == "replace":
        assert done == edges and removed == [(1, 0)] and len(g) == 2
        np.testing.assert_array_equal(o[1], [[1, 1, 1], [0, 0, -1]])
        assert z[1][0, 0] == 2
    else:
        assert not done and not removed and not g
        np.testing.assert_array_equal(o[1], own[1])


def test_active_claim_protected(monkeypatch):
    x, uv, own, edges = example(monkeypatch)
    x[0] = np.vstack([x[0], [1.0, 0.0, 0.0]])
    own[0] = np.vstack([own[0], [1, 1, 1]])
    links = [(0, 1, 1, 0)]
    _, g, _, done, removed, _, _ = release.release(
        x, links, uv, own, None, None, 0.4, edges, "replace"
    )
    assert g == links and not done and not removed


def test_remap_active_index(monkeypatch):
    x, uv, own, edges = example(monkeypatch)
    x[0] = np.vstack([x[0], [2.0, 0.0, 0.0]])
    own[0] = np.vstack([own[0], [1, 1, 1]])
    _, g, o, _, _, _, _ = release.release(
        x, [(0, 1, 1, 1)], uv, own, None, None, 0.4, edges, "replace"
    )
    assert g[0] == (0, 1, 1, 0)
    np.testing.assert_array_equal(o[1][0], own[1][1])


def test_refit_or_rollback(monkeypatch):
    x, uv, own, edges = example(monkeypatch)
    own[1][0] = [0, 0, 0]
    uv[1][1][0] = [1.0, 0.0]
    uv[1][2][0] = [1.0, 0.0]
    uv[1][1] = np.vstack([uv[1][1], [0.0, 0.0]])
    monkeypatch.setattr(release, "project", gap_measure.project)
    for offset in (0.0, 0.05):
        monkeypatch.setattr(
            release, "intersect", lambda *_: np.array([[1.0 + offset, 0.0, 0.0]])
        )
        _, _, o, done, removed, refit, _ = release.release(
            x, [], uv, own, None, None, 0.4, edges, "retain"
        )
        assert not removed
        if offset:
            assert not done and not refit
        else:
            assert done and refit == [(1, 0)]
            np.testing.assert_array_equal(o[1][0], [-1, 0, 0])
