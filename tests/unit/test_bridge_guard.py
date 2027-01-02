import numpy as np

from scripts.holistic import bridge_local
from scripts.holistic.bridge_guard import labels, measure, paths, risk


def line(start):
    t = np.arange(start, start + 5)
    return np.column_stack([0 * t, t, t, 0 * t, 0 * t])


def test_risk_symmetric():
    x = line(0)[None, :, 2:]
    y = line(7)[None, :, 2:]
    np.testing.assert_allclose(risk(x, y, 3), 0, atol=1e-12)
    y[0, 2, 0] += 1
    assert risk(x, y, 3)[0] > 0.03
    np.testing.assert_allclose(risk(x, y, 3), risk(y[:, ::-1], x[:, ::-1], 3))


def test_rejected_bridge_does_not_own_truth():
    gs = [line(0), line(6), line(0), line(6)]
    pairs = [(0, 1, 0), (2, 3, 0)]
    rows = paths(gs, pairs)
    t = np.arange(11)
    truth = dict(
        frame=t + 1, particle_id=t * 0, pos_mm=np.column_stack([t, t * 0, t * 0])
    )
    base = labels(gs[:2], truth)
    assert measure(pairs, rows, base, np.array([True, False])) == (2, 2, 0, 0)


def test_local_evidence_exclusive(monkeypatch):
    gs = [line(0), line(6)] * 2
    pairs = [(0, 1, 0), (2, 3, 0)]
    monkeypatch.setattr(bridge_local, "project", lambda x, *a: np.zeros((len(x), 2, 2)))
    r = [np.ones((5, 2, 2))] * 4
    free = {5: [np.ones((1, 2))] * 2}
    assert not bridge_local.accept(gs, pairs, None, [0, 1], r, free, False, 0.75)
    assert len(bridge_local.accept(gs, pairs, None, [0, 1], r, free, True, 0.75)) == 1
