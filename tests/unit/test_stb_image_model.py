"""S1 of docs/plans/2026-12-10-shake-the-box.md: the particle image model."""

import numpy as np
import pytest

from openptv2.stb import image_model as im

pytestmark = pytest.mark.unit


def test_a_spot_is_centred_where_openptv2_puts_the_point():
    """openptv2's pixel convention: a pixel's centre is at its index + 0.5, so the brightness-weighted centre of a
    rendered spot is the point itself."""
    px = np.array([[20.3, 11.8]])
    img = im.render((30, 40), px, np.array([100.0]), sigma=1.0, radius=4)
    rows, cols = np.mgrid[0:30, 0:40]
    cx = (img * (cols + 0.5)).sum() / img.sum()
    cy = (img * (rows + 0.5)).sum() / img.sum()
    assert (cx, cy) == pytest.approx((20.3, 11.8), abs=0.01)
    assert img.max() == pytest.approx(100.0 * np.exp(-(0.2**2 + 0.3**2) / 2), rel=1e-9)


def test_overlapping_spots_add_up_or_take_the_brightest():
    px = np.array([[10.5, 10.5], [10.5, 10.5]])
    amp = np.array([60.0, 80.0])
    summed = im.render((20, 20), px, amp, sigma=1.0, radius=3, compose="sum")
    brightest = im.render((20, 20), px, amp, sigma=1.0, radius=3, compose="max")
    assert summed[10, 10] == pytest.approx(140.0)
    assert brightest[10, 10] == pytest.approx(80.0)


@pytest.mark.parametrize("density", [0.005, 0.04])
def test_the_width_is_measured_from_blobs_one_spot_fits(density):
    """At 0.04 particles per pixel many blobs with no neighbour are two merged particles; the misfit rule keeps the
    width right."""
    from scipy.ndimage import maximum_filter

    rng = np.random.default_rng(1)
    shape = (400, 400)
    n = int(density * shape[0] * shape[1])
    px = rng.uniform(5, 395, (n, 2))
    img = im.render(shape, px, rng.uniform(120, 220, n), sigma=1.2, radius=5) + rng.normal(0, 2.0, shape)
    peaks = (img == maximum_filter(img, size=3)) & (img > 40)
    centres = np.array([[c + 0.5, r + 0.5] for r, c in zip(*np.nonzero(peaks))])
    sigma, peak = im.fit_width(img, centres)
    assert sigma == pytest.approx(1.2, rel=0.03)
    assert 120 < peak < 220
