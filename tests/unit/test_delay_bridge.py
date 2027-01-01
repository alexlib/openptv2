import numpy as np
import pytest

from scripts.holistic import delay_bridge as db
from scripts.holistic.delay_physics import quadratic


def sample(span):
    x = [np.array([[t * 0.1, 0.0, 0.0]]) for t in range(span + 5)]
    links = [(i, 0, i + 1, 0) for i in [0, 1, span + 2, span + 3]]
    return x, links


@pytest.mark.parametrize("span", [2, 4])
def test_exact_motion_bridge(span):
    x, links = sample(span)
    t, a, b, pred = next(db.proposals(x, links, 0.4, span))
    assert t == 2
    np.testing.assert_allclose(pred[0], np.vstack(x[3 : span + 2]))
    fitted, out = db.append_gaps(x, links, [((t, a[0], b[0]), pred[0], None)])
    assert len(out) == span + 4
    assert len({(u, j) for _, _, u, j in out}) == len(out)
    assert len(fitted[t + 1]) == 2 and len(x[t + 1]) == 1
    reverse = [(span + 4 - u, j, span + 4 - v, i) for v, i, u, j in links]
    rev = next(db.proposals(x[::-1], reverse, 0.4, span))
    np.testing.assert_allclose(pred[0], rev[-1][0, ::-1])


def test_abstain_ambiguous_or_inconsistent():
    x, links = sample(4)
    x[8][0, 0] += 1
    assert not list(db.proposals(x, links, 0.4))
    x, links = sample(4)
    for t in range(6, 9):
        x[t] = np.repeat(x[t], 2, axis=0)
    assert not list(db.proposals(x, links + [(6, 1, 7, 1), (7, 1, 8, 1)], 0.4))


def test_do_not_borrow_claimed_peaks(monkeypatch):
    x, links = sample(4)
    monkeypatch.setattr(
        db, "project", lambda p, *args: np.repeat(p[:, None, :2], 3, axis=1)
    )
    monkeypatch.setattr(
        db,
        "intersect",
        lambda ids, uv, *args: np.column_stack((uv[0], np.zeros(len(ids)))),
    )
    uv = [[a[:, :2]] * 3 for a in x]
    used = [np.array([[-1, -1, 0]]) for a in x]
    assert len(db.recover(x, links, uv, used, [], None, 0.4)[0]) == 1
    assert not db.recover(x, links, uv, used, [], None, 0.4, min_views=3)[0]
    used[4][0, 1] = 0
    assert not db.recover(x, links, uv, used, [], None, 0.4)[0]


def test_derivative_on_constant_acceleration():
    t = np.arange(-4, 5)
    path = np.stack([t * t, t, -t * t], axis=1)[None]
    for p in (path, path[:, ::-1]):
        np.testing.assert_allclose(quadratic(p, 5), [[[2, 0, -2]] * 3], atol=1e-12)
