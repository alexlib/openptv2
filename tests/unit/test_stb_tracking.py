"""S3 of docs/plans/2026-12-10-shake-the-box.md: Shake-The-Box over time."""

import contextlib
import copy
import io

import numpy as np
import pytest
from scipy.spatial import cKDTree

from openptv2.stb import image_model as im
from openptv2.stb.shake import pixel_size_mm
from openptv2.stb.tracking import ShakeTheBox, Track, displacement_field, link, predict

pytestmark = pytest.mark.unit


def test_prediction_extrapolates_smooth_paths():
    t = np.arange(6.0)
    path = np.column_stack([t, 0.5 * t**2, np.zeros(6)])
    tracks = [Track(list(path[:k])) for k in (1, 2, 3, 5)]
    p = predict(tracks)
    assert np.allclose(p[0], path[0])
    assert np.allclose(p[1], [2.0, 1.0, 0.0])          # linear from two points
    assert np.allclose(p[2], path[3])                    # a parabola is exact from three
    assert np.allclose(p[3], path[5])                    # and from the least-squares fit of the last four


def test_link_takes_the_nearest_pairs_and_each_target_once():
    starts = np.array([[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0]])
    targets = np.array([[0.1, 0, 0], [0.95, 0, 0]])
    assert link(starts, targets, np.full(3, 0.5)).tolist() == [0, 1, -1]


def test_the_displacement_field_finds_the_local_shift_among_many_candidates():
    rng = np.random.default_rng(0)
    p0 = rng.uniform(0, 10, (2000, 3))
    shift = np.where(p0[:, :1] < 5, [0.3, 0.0, 0.0], [0.0, -0.3, 0.0])
    p1 = p0 + shift + rng.normal(0, 0.01, p0.shape)
    d = displacement_field(p0, p1, max_disp=0.8, radius=1.5)
    away = np.abs(p0[:, 0] - 5) > 1.5
    assert np.median(np.linalg.norm(d[away] - shift[away], axis=1)) < 0.03


def test_a_rendered_sequence_comes_out_as_long_clean_tracks():
    from openptv2.algorithms.parameters import TargetPar
    from openptv2.synthetic_rig import cavity_rig

    shape = (256, 320)
    with contextlib.redirect_stdout(io.StringIO()):
        rig = cavity_rig(imx=shape[1], imy=shape[0])
    rng = np.random.default_rng(5)
    p0 = rng.uniform([-10, -8, -5], [10, 8, 5], (200, 3))
    # a smooth flow: drift along x plus a slow rotation about z (up to about 1 px per frame)
    vel = np.column_stack([0.15 - 0.01 * p0[:, 1], 0.01 * p0[:, 0], np.zeros(200)])
    model = im.ParticleImage([1.0] * 4, [150.0] * 4, radius=3, compose="sum")
    vpar = copy.deepcopy(rig.vpar)
    vpar.eps0 = 0.5 * float(rig.cpar.pix_x)
    tpar = TargetPar(gvthres=[30] * 4, discont=40, nnmin=2, nnmax=100, nxmin=1, nxmax=20, nymin=1, nymax=20,
                     sumg_min=60, cr_sz=2)
    stb = ShakeTheBox(model, rig.cals, rig.cpar, vpar, tpar, max_disp=0.5)
    truth = {}
    for f in range(12):
        pts = p0 + f * vel  # straight steps along the starting velocity: smooth enough for the predictor
        truth[f] = pts
        images = [im.render(shape, rig.project_cam(c, pts), np.full(200, 150.0), 1.0, 4) + rng.normal(0, 1.0, shape)
                  for c in range(4)]
        stb.process(f, images)
    tracks = stb.tracks()
    tol = 0.5 * pixel_size_mm(p0, rig.cals, rig.cpar).max()
    clean = 0
    for pos, frames in tracks:
        ids = {int(cKDTree(truth[int(f)]).query(p)[1]) if cKDTree(truth[int(f)]).query(p)[0] < tol else -1
               for p, f in zip(pos, frames, strict=True)}
        clean += len(ids) == 1 and -1 not in ids and len(pos) >= 10
    inside = np.ones(200, bool)  # in at least three cameras' images in every frame
    for f in truth:
        n_in = np.zeros(200, int)
        for c in range(4):
            q = rig.project_cam(c, truth[f])
            n_in += np.isfinite(q).all(1) & (q[:, 0] > 4) & (q[:, 0] < shape[1] - 4) & (q[:, 1] > 4) & (q[:, 1] < shape[0] - 4)
        inside &= n_in >= 3
    assert clean >= 0.8 * inside.sum()
