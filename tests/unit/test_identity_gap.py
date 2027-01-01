import numpy as np
import pytest

from scripts.holistic import gap_measure
from scripts.holistic.identity import proposals, resolve
from scripts.holistic.identity_gap import gaps, select


def test_planted_swap_and_reverse():
    x = [np.array([[0.02 * t, 0.0, 0.0], [0.02 * t, 0.08, 0.0]]) for t in range(4)]
    true = {(t, i, t + 1, i) for i in range(2) for t in range(3)}
    bad = [(t, i, u, 1 - j if t == 1 else j) for t, i, u, j in true]
    for d in [1, -1]:
        out, stats = resolve(bad, proposals(x[::d], bad, 0.4), 0.05)
        assert set(out) == true and stats["swap"] == 1


def test_reject_ambiguous_neighbors():
    options = [("join", 0, (), ((1, 0, 2, j),)) for j in [0, 1]]
    assert not resolve([], options, 0.1)[0]


def test_match_global_and_tie():
    costs = {(0, 2): 0.1, (0, 3): 0.2, (1, 2): 0.25, (1, 3): 0.9}
    assert select(costs)[0] == {(0, 3), (1, 2)}
    assert select({k: 0.1 for k in costs})[0] == set()
    assert select({(1, 2): 0.9})[0] == set()
    assert select({(i, 0): 0.1 for i in range(24)})[0] == set()


@pytest.mark.parametrize("missing", [1, 2, 3, 4])
def test_identity_without_imputed_points(missing):
    n = 6 + missing
    x = [np.array([[0.01 * t, 0.0, 0.0]]) for t in range(n)]
    graph = [(t, 0, t + 1, 0) for t in [0, 1, n - 3, n - 2]]
    for _, edges, _ in gaps(x, graph, 0.4):
        assert edges == {((2, 0), (n - 3, 0))}
    assert len(graph) == 4


@pytest.mark.parametrize("mode", ["free", "claimed", "missing", "isolated", "offset"])
def test_measure_requires_observations(monkeypatch, mode):
    monkeypatch.setattr(
        gap_measure, "project", lambda x, *_: np.repeat(x[:, None, :2], 2, axis=1)
    )
    monkeypatch.setattr(
        gap_measure, "intersect", lambda ids, uv, *_: np.array([[0.011, 0.001, 0.0]])
    )
    x = [np.array([[0.01 * t, 0.0, 0.0]]) for t in range(3)]
    x[1] = (
        np.array([[0.011, 0.0, 0.0]])
        if mode == "isolated"
        else np.array([[0.2, 0.0, 0.0]])
    )
    uv = [[np.array([[0.01, 0.0]]) for _ in range(2)] for t in range(3)]
    own = [np.full((1, 2), -1, int) for t in range(3)]
    if mode == "claimed":
        own[1][0, 1] = 0
    if mode == "missing":
        uv[1][1] = np.empty((0, 2))
    if mode == "offset":
        uv[1][1] += 2.0
    z, out, done, _ = gap_measure.measured(
        x, [], uv, own, None, None, 0.4, {((0, 0), (2, 0))}
    )
    assert bool(done) == (mode in ("free", "isolated"))
    assert len(out) == 2 * len(done)
    assert len(z[1]) == 1 + (mode == "free")
    if mode == "free":
        assert z[1][1, 1] == 0.001
