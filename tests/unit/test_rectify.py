"""Mapping one camera onto another through a depth plane, and offsets along and across the epipolar line."""

import contextlib
import io

import numpy as np
import pytest

from openptv2 import rectify
from openptv2.loco import project_pixels
from openptv2.synthetic_rig import cavity_rig

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def rig():
    with contextlib.redirect_stdout(io.StringIO()):
        return cavity_rig(imx=320, imy=256)


def test_a_point_on_the_plane_maps_to_its_own_pixel(rig):
    cpar, (a, b) = rig.cpar, rig.cals[:2]
    pts = np.column_stack([np.random.default_rng(0).uniform(-10, 10, (20, 2)), np.full(20, 5.0)])
    pa, pb = project_pixels(pts, a, cpar), project_pixels(pts, b, cpar)
    back = rectify.on_plane(pa, a, cpar, 5.0)
    assert np.abs(back - pts).max() < 1e-3
    coords = rectify.plane_map(a, b, cpar, 5.0)
    from scipy.ndimage import map_coordinates

    inside = (pa[:, 0] > 2) & (pa[:, 0] < cpar.imx - 2) & (pa[:, 1] > 2) & (pa[:, 1] < cpar.imy - 2)
    assert inside.sum() >= 5
    for k in range(2):  # the map at the blobs of camera a gives the blobs of camera b
        got = map_coordinates(coords[k], [pa[inside, 1] - 0.5, pa[inside, 0] - 0.5], order=1)
        assert np.abs(got - (pb[inside, 1 - k] - 0.5)).max() < 0.05


def render(px, shape, sigma=1.0):
    r, c = np.mgrid[0 : shape[0], 0 : shape[1]]
    im = np.zeros(shape)
    for x, y in px:
        im += np.exp(-((c + 0.5 - x) ** 2 + (r + 0.5 - y) ** 2) / (2 * sigma**2))
    return im


def test_particles_at_the_plane_coincide_in_the_overlay_and_others_do_not(rig):
    cpar, (a, b) = rig.cpar, rig.cals[:2]
    shape = (int(cpar.imy), int(cpar.imx))
    at = np.array([[2.0, 3.0, 0.0]])
    off = np.array([[2.0, 3.0, 8.0]])
    for pts, coincide in ((at, True), (off, False)):
        img_b = render(project_pixels(pts, b, cpar), shape)
        mapped = rectify.mapped_image(img_b, a, b, cpar, 0.0)
        peak = np.unravel_index(np.argmax(mapped), shape)
        pa = project_pixels(pts, a, cpar)[0]
        distance = np.hypot(peak[1] + 0.5 - pa[0], peak[0] + 0.5 - pa[1])
        assert (distance < 1.0) == coincide, distance


def test_offsets_along_and_across_the_epipolar_line(rig):
    cpar, (a, b) = rig.cpar, rig.cals[:2]
    rng = np.random.default_rng(1)
    pts = rng.uniform(-10, 10, (50, 3))
    pa, pb = project_pixels(pts, a, cpar), project_pixels(pts, b, cpar)
    across, signed, along, unit = rectify.epipolar_offsets(pa, pb, a, b, cpar, (-15.0, 15.0))
    assert np.abs(signed).max() < 0.01 and np.all((along > 0) & (along < 1))
    assert np.corrcoef(along, pts[:, 2])[0, 1] ** 2 > 0.9  # position along the line is the depth
    normal = np.column_stack([-unit[:, 1], unit[:, 0]])
    moved = pa + 0.5 * normal  # a camera error of 0.5 px across the line
    _, signed2, along2, _ = rectify.epipolar_offsets(moved, pb, a, b, cpar, (-15.0, 15.0))
    assert np.allclose(signed2, 0.5, atol=0.01) and np.allclose(along2, along, atol=1e-3)


def test_each_particle_moved_at_its_own_depth_lands_on_its_blob(rig):
    """Particles at many depths: the depth plane lines up only some, the transfer lines up all of them."""
    cpar, cals = rig.cpar, rig.cals
    shape = (int(cpar.imy), int(cpar.imx))
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(-8, 8, (40, 2)), rng.uniform(-12, 12, 40)])
    obs = np.stack([project_pixels(pts, c, cpar) for c in cals], axis=1)
    inside = ((obs > 4) & (obs < np.array([cpar.imx, cpar.imy]) - 4)).all(axis=(1, 2))
    obs, pts = obs[inside], pts[inside]
    from scipy.spatial import cKDTree

    apart = np.ones(len(obs), bool)  # spots that do not overlap in either camera
    for c in (0, 1):
        apart &= cKDTree(obs[:, c]).query(obs[:, c], k=2)[0][:, 1] > 10
    obs, pts = obs[apart], pts[apart]
    assert len(obs) >= 8
    predicted = rectify.predict(obs, cals, cpar, rig.vpar, leave_out=0)
    assert np.abs(predicted - obs[:, 0]).max() < 0.01
    moved = rectify.transfer(render(obs[:, 1], shape), obs[:, 1], predicted, shape)
    plane = rectify.mapped_image(render(obs[:, 1], shape), cals[0], cals[1], cpar, 0.0)

    def centre_near(image, x, y, half=3):
        r0, c0 = int(round(y - 0.5)), int(round(x - 0.5))
        rr, cc = np.mgrid[r0 - half : r0 + half + 1, c0 - half : c0 + half + 1]
        w = image[rr, cc]
        return np.array([np.sum(w * (cc + 0.5)), np.sum(w * (rr + 0.5))]) / max(w.sum(), 1e-12), w.sum()

    moved_err = [np.linalg.norm(centre_near(moved, *p)[0] - p) for p in obs[:, 0]]
    assert max(moved_err) < 0.15  # every moved blob is centred on its blob in camera a
    plane_hit = [centre_near(plane, *p)[1] > 0.5 * centre_near(moved, *p)[1] and
                 np.linalg.norm(centre_near(plane, *p)[0] - p) < 0.5 for p in obs[:, 0]]
    assert np.mean(plane_hit) < 0.5  # one depth plane lines up only the particles near it


def test_a_point_given_to_the_wrong_blob_stands_out(rig):
    """As a calibration dot with the wrong number: the cross-check puts it a dot spacing away; the right ones agree."""
    cpar, cals = rig.cpar, rig.cals
    xs, ys = np.meshgrid(np.linspace(-10, 10, 5), np.linspace(-10, 10, 5))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(25)])
    obs = np.stack([project_pixels(p[None], c, cpar)[0] for p in pts for c in cals]).reshape(25, len(cals), 2)
    swapped = obs.copy()
    swapped[[3, 4], 1] = obs[[4, 3], 1]  # camera 2 gives dots 3 and 4 each other's blob
    miss = rectify.crosscheck(swapped, cals, cpar, rig.vpar)
    assert np.nanmax(np.delete(miss[:, 1], [3, 4])) < 0.5 and np.all(miss[[3, 4], 1] > 5)
