"""S2 of docs/plans/2026-12-10-shake-the-box.md: peaks, shaking and IPR on rendered images of the cavity rig."""

import contextlib
import copy
import io

import numpy as np
import pytest
from scipy.spatial import cKDTree

from openptv2.stb import image_model as im
from openptv2.stb import ipr
from openptv2.stb.peaks import find_peaks
from openptv2.stb.shake import (
    brightness_score,
    pixel_size_mm,
    search_directions,
    shake,
    visible,
)

pytestmark = pytest.mark.unit

SHAPE = (256, 320)


@pytest.fixture(scope="module")
def scene():
    from openptv2.synthetic_rig import cavity_rig

    with contextlib.redirect_stdout(io.StringIO()):
        rig = cavity_rig(imx=SHAPE[1], imy=SHAPE[0])
    rng = np.random.default_rng(3)
    pts = rng.uniform([-12, -10, -6], [12, 10, 6], (300, 3))
    model = im.ParticleImage([1.0] * 4, [150.0] * 4, radius=3, compose="sum")
    images = [im.render(SHAPE, rig.project_cam(c, pts), np.full(len(pts), 150.0), 1.0, 4) + rng.normal(0, 1.0, SHAPE)
              for c in range(4)]
    seen = np.stack([np.isfinite(rig.project_cam(c, pts)).all(1) for c in range(4)], 1)
    for c in range(4):
        p = rig.project_cam(c, pts)
        seen[:, c] &= (p[:, 0] > 4) & (p[:, 0] < SHAPE[1] - 4) & (p[:, 1] > 4) & (p[:, 1] < SHAPE[0] - 4)
    return rig, pts, images, model, seen


def test_peaks_separate_touching_particles_the_blob_detector_merges():
    from openptv2.algorithms.parameters import TargetPar
    from openptv2.segmentation import target_recognition
    from openptv2.synthetic_rig import cavity_rig

    with contextlib.redirect_stdout(io.StringIO()):
        cpar = cavity_rig(imx=60, imy=40).cpar
    px = np.array([[20.3, 20.6], [23.1, 20.2]])  # 2.8 px apart
    img = im.render((40, 60), px, np.array([150.0, 150.0]), 1.0, 4)
    tpar = TargetPar(gvthres=[30] * 4, discont=40, nnmin=2, nnmax=100, nxmin=1, nxmax=20, nymin=1, nymax=20,
                     sumg_min=60, cr_sz=2)
    with contextlib.redirect_stdout(io.StringIO()):
        blobs = target_recognition(img.astype(np.uint8), tpar, 0, cpar)
    peaks = find_peaks(img, 30.0)
    assert len(blobs) == 1 and len(peaks) == 2
    found = np.array(sorted([[p.x, p.y] for p in peaks]))
    assert np.abs(found - px).max() < 0.3  # each other's light pulls the peaks (shaking takes it out later)


def test_shaking_brings_particles_back_onto_their_images(scene):
    rig, pts, images, model, seen = scene
    rng = np.random.default_rng(4)
    start = pts + rng.normal(0, 0.5, pts.shape) * pixel_size_mm(pts, rig.cals, rig.cpar)[:, None] / np.sqrt(3)
    sh = shake(images, start, model, rig.cals, rig.cpar, rounds=4)
    ok = seen.sum(1) >= 3
    before = np.linalg.norm(start - pts, axis=1)[ok]
    after = np.linalg.norm(sh.points - pts, axis=1)[ok]
    assert np.median(after) < np.median(before) / 5
    assert np.median(brightness_score(sh, model)[ok]) == pytest.approx(1.0, abs=0.05)


def test_shaking_fixes_a_depth_error_the_cameras_hardly_see(scene):
    """The cavity rig's cameras look along z from two sides, close together: 0.1 mm in depth moves the images about
    0.2 px, 0.1 mm sideways about 1 px. The shake searches along each particle's own directions with steps that move
    the images equally, so a 0.3 mm depth error (well beyond a fixed sideways step) is undone."""
    rig, pts, images, model, seen = scene
    ok = seen.sum(1) >= 3
    dirs, rate = search_directions(pts[ok], rig.cals, rig.cpar, visible(np.stack(
        [rig.project_cam(c, pts[ok]) for c in range(4)], 1), SHAPE, model.radius + 1))
    assert np.median(rate[:, 2] / rate[:, 0]) > 3  # sharpest direction against the weakest (eigh: ascending)
    assert np.median(np.abs(dirs[:, 0, 2])) > 0.9  # the weakest is about z, the depth
    start = pts + [0.0, 0.0, 0.3]
    sh = shake(images, start, model, rig.cals, rig.cpar, rounds=4)
    assert np.median(np.abs(sh.points[ok, 2] - pts[ok, 2])) < 0.03


def test_ipr_finds_the_particles_seen_by_three_cameras_and_few_ghosts(scene):
    rig, pts, images, model, seen = scene
    vpar = copy.deepcopy(rig.vpar)
    vpar.eps0 = 0.5 * float(rig.cpar.pix_x)
    from openptv2.algorithms.parameters import TargetPar

    tpar = TargetPar(gvthres=[30] * 4, discont=40, nnmin=2, nnmax=100, nxmin=1, nxmax=20, nymin=1, nymax=20,
                     sumg_min=60, cr_sz=2)
    res = ipr.reconstruct(images, model, rig.cals, rig.cpar, vpar, tpar, detector="peaks")
    tol = 0.5 * pixel_size_mm(pts, rig.cals, rig.cpar)
    d, _ = cKDTree(res.points).query(pts)
    dg, ig = cKDTree(pts).query(res.points)
    assert np.mean(d[seen.sum(1) >= 3] < tol[seen.sum(1) >= 3]) > 0.85
    assert np.mean(dg >= tol[ig]) < 0.1
