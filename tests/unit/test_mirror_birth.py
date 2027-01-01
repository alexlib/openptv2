import numpy as np
import pytest

from scripts.holistic import mirror_birth as mb
from scripts.holistic.natural import score


def test_shared_flux_and_reversal():
    shape = (1, 2, 2, 1)
    ids = np.array([0, 0, 1, 2]).reshape(shape)
    signal = np.array([30, 30, 10, 20]).reshape(shape)
    a = np.array([10, 20, 10, 20]).reshape(shape)
    b = np.array([10, 20, 20, 10]).reshape(shape)
    d = np.zeros(shape)
    n, shared, solo, joint, delta = score(d, ids, signal, a, b)
    assert n[0] == 1 and shared[0]
    assert joint[0, 0] == 0 < solo[0, 0]
    assert delta[0, 0] == 0 < delta[0, 1]
    np.testing.assert_allclose(score(d, ids, signal, b, a)[3], joint)
    d[0, 1, 0, 0] = 2
    assert score(d, ids, signal, a, b)[0][0] == 0


def test_discard_conflicting_claims():
    row = {1: (None, [1, -1])}
    assert not mb.unique([(2, 0, row), (2, 1, row)])


@pytest.mark.parametrize("reverse", [True, False])
def test_birth_requires_free_outer_views(monkeypatch, reverse):
    monkeypatch.setattr(
        mb, "project", lambda p, cs, cp: np.repeat(p[:, None, :2], 2, axis=1)
    )
    monkeypatch.setattr(
        mb,
        "intersect",
        lambda ids, uv, cs, cp: np.column_stack((uv[0][ids[:, 0]], np.zeros(len(ids)))),
    )
    frames = list(range(-2, 3))
    if reverse:
        frames.reverse()
    uv = [[np.array([[float(t), 0.0]]) for c in range(2)] for t in frames]
    x = [np.empty((0, 3)) for t in frames]
    x[2] = np.zeros((1, 3))
    own = [np.zeros((len(p), 2), int) for p in x]

    def run():
        return mb.births(x, [], uv, own, [0, 1], None, 3, 0.5)

    candidates = run()
    assert len(candidates) == 1
    y, g = mb.append(x, [], candidates)
    assert len(g) == 4 and len(x[0]) == 0
    np.testing.assert_equal([p[0, 0] for p in y], frames)
    x[0] = np.ones((1, 3)) * 10
    own[0] = np.array([[-1, 0]])
    assert not run()
