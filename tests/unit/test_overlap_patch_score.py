import numpy as np
import pytest
from scipy.optimize import nnls

from scripts.overlap_recovery import benchmark
from scripts.overlap_recovery.patch_score import amplitudes, shifted
from scripts.overlap_recovery.swap import compare, evidence, explained


class Dot:
    def kernel(self, cam, dx, dy):
        k = np.zeros((7, 7))
        k[3, 3] = 1
        return k


def test_no_reusing_neighbour_light():
    k = Dot().kernel(0, 0, 0)
    patch = 100 * k + 5
    assert amplitudes(patch, k, k) == (100, 100, 0)
    b = shifted(Dot(), 0, 2, 1)
    assert b[4, 5] == 1
    assert amplitudes(patch + 50 * b, k, b) == (100, 100, 100)
    assert np.isnan(amplitudes(255 * k, k)[1])


def test_two_source_fit_against_scipy():
    rng = np.random.default_rng(17)
    for _ in range(50):
        a, b = rng.uniform(size=(2, 49))
        y = rng.normal(size=49)
        for other in (b, a, np.zeros(49)):
            _, err = nnls(np.column_stack((a, other)), y)
            assert explained(y, a, other) == pytest.approx(y @ y - err**2, abs=1e-9)


def test_swap_symmetry():
    xy = np.array([[6, 7], [12, 7]], float)
    coords = np.vstack([xy, [[9, 7], [9, 7]]])
    img = np.zeros((20, 20), np.uint8)
    img[7, [6, 12]] = 100
    score = evidence(img, coords, Dot(), 0)
    np.testing.assert_allclose(score, [[1, 0], [1, 0]])
    xyz = np.column_stack((xy, [0, 0]))
    zeros = xyz * 0
    pix = np.tile(xy[:, None, :], (1, 4, 1))

    def cost(q, b):
        return compare(xyz, q, zeros, zeros, pix, b, lambda _: [img] * 4, Dot(), 2, 1)

    np.testing.assert_allclose(cost(xyz, pix), cost(xyz[::-1], pix[::-1])[:, ::-1])
    assert (cost(xyz, pix)[:, 0] < cost(xyz, pix)[:, 1]).all()


def test_visibility_uses_renderer_pixel_centres(monkeypatch, tmp_path):
    raw = np.zeros((1024, 1024), np.uint8)
    raw[5, 5] = 150
    monkeypatch.setattr(
        benchmark.cv2,
        "imread",
        lambda path, flag: raw if "syn_" in path else np.zeros_like(raw),
    )
    # The same single particle projects to array pixel [5,5] even though
    # the truth coordinate rounds to [6,6] without the half-pixel correction.
    xy = np.full((400, 8), np.nan)
    xy[:, :2] = 5.8
    truth = dict(
        frame=np.arange(1, 401), pixel_xy_per_cam=xy, particle_id=np.zeros(400, int)
    )
    merged, clean = benchmark.visibility(tmp_path, truth)
    assert not merged.any() and (clean[1:, 0] == 1).all()


def test_hermite_endpoints_and_swap_invariance():
    from scripts.overlap_recovery.swap import curve

    a, b = np.array([0.0, 2.0]), np.array([2.0, 1.0])
    v, w = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    np.testing.assert_allclose(curve(a, b, v, w, 6, 0), a)
    np.testing.assert_allclose(curve(a, b, v, w, 6, 1), b)
    np.testing.assert_allclose(curve(a, b, v, w, 6, 0.3), curve(b, a, -w, -v, 6, 0.7))
    np.testing.assert_allclose(curve(a, b, v, w * np.nan, 6, 0.3), a + 0.3 * (b - a))
    eps = 1e-6
    np.testing.assert_allclose(
        (curve(a, b, v, w, 6, eps) - a) / (6 * eps), v, atol=1e-5
    )
