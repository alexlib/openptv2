import numpy as np

from scripts.holistic import predict_center
from scripts.holistic.predictive import assign, match, parabolic


def test_second_choice_and_reversal():
    peaks = np.array([[0.0, 0.0], [1.0, 0.0]])
    pred = np.array([[0.1, 0.0], [0.4, 0.0]])
    for step in [-1, 1]:
        v = match(pred[::step], peaks, np.ones(2))
        np.testing.assert_array_equal(v[::step], [0, 1])
    np.testing.assert_array_equal(match(pred, peaks[::-1], np.ones(2)), [1, 0])


def test_abstain_tie_and_far():
    pred = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, 0.0]])
    np.testing.assert_array_equal(match(pred, pred[:1], np.ones(3)), [-1, -1, -1])


def test_hidden_middle_does_not_leak(monkeypatch):
    def projection(x, cs, cp):
        return np.stack((x[:, :2], x[:, 1:]), 1)

    def linear(x, cs, cp):
        return np.broadcast_to(
            np.stack((np.eye(3)[:2], np.eye(3)[1:])), (len(x), 2, 2, 3)
        ).copy()

    from scripts.holistic import ray_fit

    monkeypatch.setattr(ray_fit, "jacobian", linear)
    monkeypatch.setattr(ray_fit, "project", projection)
    monkeypatch.setattr(predict_center, "project", projection)
    paths = np.arange(27, dtype=float).reshape(1, 9, 3)
    peaks = projection(paths[0], None, None)[None]
    initial = predict_center.hidden_fit(paths, peaks, None, None, 0.05)
    paths[:, 4] = 100
    peaks[:, 4] = -80
    for a, b in zip(
        initial, predict_center.hidden_fit(paths, peaks, None, None, 0.05), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_parabola_without_interior_points():
    t = np.arange(9) - 4
    x = [np.array([[0.001 * v * v, 0.0, 0.0]]) for v in t]
    true = np.vstack(x[3:6])
    x[3:6] = [None] * 3
    links = [(k, 0, k + 1, 0) for k in (0, 1, 6, 7)]
    keys, p, _ = parabolic(x, links, 0.4, 0.05)
    assert keys == [(2, 0, 0)]
    np.testing.assert_allclose(p[0], true, atol=1e-12)


def test_no_target_reuse(monkeypatch):
    from scripts.holistic import predictive

    monkeypatch.setattr(predictive, "project", lambda *a: np.zeros((3, 3, 2)))
    monkeypatch.setattr(predictive, "intersect", lambda *a: np.zeros((1, 3)))
    model = ([(0, 0, 0)], np.zeros((1, 3, 3)), np.ones((1, 3)))
    uv = [[np.zeros((1, 2)) for _ in range(3)] for t in range(5)]
    used = [np.array([[0, -1, -1]]) for t in range(5)]
    gaps = assign(model, uv, used, None, None, 0.4)
    assert len(gaps) == 1 and (gaps[0][2][:, 0] == -1).all()
    used[2][0, 1] = 0
    assert not assign(model, uv, used, None, None, 0.4)


def test_retry_freezes_previous_ownership(monkeypatch):
    from scripts.holistic import predictive

    ids = np.array([[2, 3], [0, 1], [6, 4]])
    base = [((0, 8, 9), np.zeros((3, 3)), ids)]
    used = [np.array([[10, 7]]) for _ in range(5)]

    def fake_predict(*args):
        assert args[-1] == {(0, 8, 9)}
        return [], None, None

    def fake_assign(model, uv, reserved, *args):
        for t in range(1, 4):
            np.testing.assert_array_equal(reserved[t], np.vstack((used[t], ids[t - 1])))
        return []

    monkeypatch.setattr(predictive, "predict", fake_predict)
    monkeypatch.setattr(predictive, "assign", fake_assign)
    result = predictive.retry(base, [], [], [], used, [], None, 0.4, 0.05)
    assert result == base and all(len(v) == 1 for v in used)
