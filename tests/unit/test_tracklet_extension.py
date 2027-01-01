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


@pytest.mark.parametrize(
    "views,residual,expected", [(2, 0, False), (3, 0, True), (3, 0.5, False)]
)
def test_wider_gate_requires_consistent_third_view(
    monkeypatch, views, residual, expected
):
    x, links, uv, ids = scene(monkeypatch)
    monkeypatch.setattr(
        ext, "project", lambda x, *_: np.repeat(x[:, None, :2], views, axis=1)
    )
    ids = [np.zeros((len(a), views), int) for a in x]
    for t, data in enumerate(uv):
        if views == 3:
            data.append(data[0].copy())
        if t in (0, 4):
            for v in data:
                v[0, 1] = 0.03
            data[-1][0, 1] += residual
    for d in (1, -1):
        edges = links if d == 1 else [(5 - u, j, 5 - t, i) for t, i, u, j in links]
        _, _, _, added = ext.extend(
            x[::d], edges, uv[::d], ids[::d], None, None, 0.4, rounds=1, rescue_px=0.35
        )
        assert len(added) == 2 * expected


def test_mask_removes_future_positions(monkeypatch):
    from scripts.holistic import masked_motion

    x = [np.ones((1, 3)) for _ in range(7)]
    links = [(t, 0, t + 1, 0) for t in range(6)]

    def inspect(pos, seeds, uv, owners, *args, **kwargs):
        assert seeds == links[:2]
        assert all(not len(a) for a in pos[3:] + owners[3:])
        return pos, seeds, None, None

    monkeypatch.setattr(masked_motion, "extend", inspect)
    masked_motion.mask(x, links, None, x, None, None, 0.4, 0.05)


def test_identity_switch_cannot_reenter():
    from scripts.holistic.masked_motion import paths

    p = np.tile(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), (3, 1, 1))
    out = paths(p, [(0, 0, 1, 1), (1, 1, 2, 0)], p)
    assert np.isnan(out[1:]).all()
