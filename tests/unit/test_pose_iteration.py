import numpy as np

from scripts.holistic import pose_iteration
from scripts.holistic.pose_observations import centroid
from scripts.holistic.pose_offsets import disjoint_bias


class Camera:
    def __init__(self):
        self.p = np.zeros(3)
        self.r = np.zeros(3)

    def get_pos(self):
        return self.p

    def get_angles(self):
        return self.r

    def set_pos(self, p):
        self.p = p

    def set_angles(self, r):
        self.r = r


def test_fit_keeps_source(monkeypatch):
    def project(x, c, cp):
        return x[:, :2] + np.c_[x @ c.r * 1000, x @ c.p]

    monkeypatch.setattr(pose_iteration, "project_pixels", project)
    x = np.random.default_rng(12).normal(size=(60, 3)) * 10
    original = Camera()
    target = Camera()
    target.p = np.array([1.0, -0.5, 0.2])
    target.r = np.array([0.005, 0.003, -0.002])
    y = project(x, target, None)
    fit = pose_iteration.pose(original, None, x, y, False)
    np.testing.assert_allclose(fit.p, target.p, atol=0.001)
    np.testing.assert_allclose(fit.r, target.r, atol=1e-5)
    np.testing.assert_array_equal(original.p, np.zeros(3))
    np.testing.assert_array_equal(original.r, np.zeros(3))


def test_saturated_and_border():
    im = np.zeros((50, 50), np.uint8)
    im[26, 25] = 100
    np.testing.assert_allclose(centroid(im, 25, 25), [25.5, 26.5])
    assert centroid(im, 2, 3) is None
    im[30, 28] = 255
    assert centroid(im, 25, 25) is None


def test_no_window_overlap():
    t = np.array([0, 1, 4, 5, 6, 11])
    d = np.array([[2, 1], [2, 1], [30, 40], [40, 50], [30, 40], [2, 1]])
    assert disjoint_bias(5, t[:5], d[:5]) is None
    np.testing.assert_array_equal(disjoint_bias(5, t, d), [2, 1])
    np.testing.assert_array_equal(disjoint_bias(-5, -t, d), [2, 1])
