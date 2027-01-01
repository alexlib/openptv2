import numpy as np
import pytest

from scripts.holistic import tracklet_extension as ext
from scripts.holistic.link_ledger import classify


def scene(monkeypatch):
    monkeypatch.setattr(
        ext, "project", lambda x, *_: np.repeat(x[:, None, :2], 2, axis=1)
    )
    monkeypatch.setattr(
        ext,
        "intersect",
        lambda ids, uv, *_: np.column_stack([uv[0][ids[:, 0]], np.zeros(len(ids))]),
    )
    x = [
        np.array([[0.1 * t, 0.0, 0.0]]) if 1 <= t <= 3 else np.empty((0, 3))
        for t in range(6)
    ]
    links = [(1, 0, 2, 0), (2, 0, 3, 0)]
    uv = [[np.array([[0.1 * t, 0.005]]) for _ in range(2)] for t in range(6)]
    ids = [np.zeros((len(v), 2), int) for v in x]
    return x, links, uv, ids


def test_rounds_and_reversal(monkeypatch):
    x, links, uv, ids = scene(monkeypatch)
    y, out, _, added = ext.extend(x, links, uv, ids, None, None, 0.4)
    assert sorted(added) == [(0, 0, 0), (4, 0, 0), (5, 0, 1)]
    assert y[4][0, 1] == 0.005 and not len(x[4])
    rev = [(5 - u, j, 5 - t, i) for t, i, u, j in links]
    z, back, _, _ = ext.extend(x[::-1], rev, uv[::-1], ids[::-1], None, None, 0.4)
    np.testing.assert_array_equal(y, z[::-1])
    assert set(out) == {(5 - u, j, 5 - t, i) for t, i, u, j in back}


@pytest.mark.parametrize("mode", ["owned", "absent", "conflict", "near"])
def test_abstain(monkeypatch, mode):
    x, links, uv, ids = scene(monkeypatch)
    if mode in ("owned", "near"):
        x[4] = np.array([[0.4 if mode == "near" else 5.0, 0.0, 0.0]])
        ids[4] = np.array([[0 if mode == "owned" else -1, -1]])
    if mode == "absent":
        uv[4][0] = np.empty((0, 2))
    if mode == "conflict":
        for t in range(1, 4):
            x[t] = np.vstack([x[t], x[t] + 0.01])
            ids[t] = np.vstack([ids[t], [-1, -1]])
        links.extend([(1, 1, 2, 1), (2, 1, 3, 1)])
    assert all(t < 4 for t, _, _ in ext.extend(x, links, uv, ids, None, None, 0.4)[3])


def test_ledger_precedence():
    a = np.arange(7)
    status = classify(
        a == 0,
        a < 2,
        a != 5,
        a < 3,
        np.array([2, 2, 2, 1, 1, 2, 2]),
        np.where(a == 3, 1, 2),
    )
    assert status.tolist() == [
        "correct",
        "short",
        "unlinked",
        "sparse",
        "contested",
        "anchor_missing",
        "center_missing",
    ]
