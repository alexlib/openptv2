"""Characterisation tests for the five bundle-adjustment drivers, written
before the unification refactor (see
docs/plans/archive/2026-12-11-unified-bundle-adjustment.md).

The pitfall these lock: a Jacobian-sparsity pattern that misses a real
dependency gives wrong gradients *silently* (the solver still converges,
to a wrong answer), and a pattern with the wrong shape either raises or
misaligns rows. For the two drivers with exposed sparsity builders
(dumbbell, plate free-pose), the pattern is checked entry-by-entry against
a finite-difference Jacobian. The other three drivers' builders are
internal; their existing end-to-end tests (test_joint_plate_ba,
test_tracer_selfcal, test_selfcal) are the regression net there, plus the
held-camera check added to test_selfcal.py.
"""

import numpy as np
import pytest

from openptv2.algorithms.parameters import MmNp
from openptv2.calibration_seed import seed_from_lookat
from openptv2.imgcoord import image_coordinates
from openptv2.pipeline.calibration import (
    dumbbell_ba_jac_sparsity,
    dumbbell_ba_residuals,
)
from openptv2.plate_bundle import (
    PlateObservations,
    _jac_sparsity,
    _pack,
    project,
)

pytestmark = pytest.mark.unit


def _numeric_jac_support(fn, x, step_scale=1e-6, tol=1e-7):
    """Support (boolean mask) of the Jacobian of ``fn`` at ``x`` by central differences."""
    x = np.asarray(x, float)
    f0 = fn(x)
    jac = np.zeros((len(f0), len(x)))
    for j in range(len(x)):
        h = step_scale * (abs(x[j]) + 1.0)
        xp = x.copy()
        xp[j] += h
        xm = x.copy()
        xm[j] -= h
        jac[:, j] = (fn(xp) - fn(xm)) / (2 * h)
    return np.abs(jac) > tol


def _assert_support_matches(pattern, numeric_support):
    pattern = np.asarray(pattern.todense() if hasattr(pattern, "todense") else pattern) != 0
    if pattern.shape != numeric_support.shape:
        raise AssertionError(
            f"sparsity shape {pattern.shape} != residual/jacobian shape {numeric_support.shape}"
        )
    # Only the missing direction is asserted: a pattern may legitimately be a
    # superset (e.g. plate_bundle marks both u/v rows with all camera columns,
    # though u cannot depend on t_y). Extra entries only cost finite-difference
    # grouping efficiency; missing entries silently corrupt gradients.
    missing = np.argwhere(numeric_support & ~pattern)
    assert len(missing) == 0, f"pattern misses {len(missing)} true dependencies, e.g. {missing[:5].tolist()}"


class _MmCpar:
    """Minimal cpar stand-in: dumbbell residuals only ask for multimedia params."""

    def get_multimedia_params(self):
        return MmNp(n1=1.0, n2=[1.0], d=[0.0], n3=1.0)


def _dumbbell_scene(rng, n_frames=4, n_cams=3):
    cals = [
        seed_from_lookat(
            position=np.array(pos, float), target=np.zeros(3), focal_mm=50.0
        )
        for pos in ((150.0, 60.0, -420.0), (-160.0, 40.0, -430.0), (0.0, -180.0, -450.0))
    ][:n_cams]
    mm = _MmCpar().get_multimedia_params()
    endpoints = rng.uniform(-30, 30, size=(n_frames, 2, 3))
    targets = np.zeros((n_cams, n_frames, 2, 2))
    for c in range(n_cams):
        for f in range(n_frames):
            targets[c, f] = image_coordinates(endpoints[f], cals[c], mm)
    active = np.array([True, False, True])[:n_cams]
    return cals, targets, endpoints, active


@pytest.mark.parametrize("db_weight", [1.0, 0.0])
def test_dumbbell_sparsity_matches_numeric_jacobian(db_weight):
    rng = np.random.default_rng(7)
    cals, targets, endpoints, active = _dumbbell_scene(rng)
    cpar = _MmCpar()
    db_length = float(np.linalg.norm(endpoints[0, 0] - endpoints[0, 1]))
    # pack like calib_dumbbell: active cams (pos, angles), then endpoints
    x0 = np.concatenate(
        [
            np.concatenate(
                [np.concatenate([cals[c].get_pos(), cals[c].get_angles()]) for c in range(3) if active[c]]
            ),
            endpoints.ravel(),
        ]
    )

    def resid(x):
        return dumbbell_ba_residuals(x, targets, cpar, cals, active, db_length, db_weight)

    pattern = dumbbell_ba_jac_sparsity(targets, active, db_weight)
    numeric = _numeric_jac_support(resid, x0)
    assert pattern.shape == (len(resid(x0)), len(x0))
    _assert_support_matches(pattern, numeric)


def test_plate_bundle_sparsity_matches_numeric_jacobian():
    rng = np.random.default_rng(11)
    ncam, nframe = 2, 3
    cam_rvec = rng.normal(scale=0.4, size=(ncam, 3))
    cam_tvec = rng.normal(scale=50.0, size=(ncam, 3))
    cam_tvec[:, 2] += 400.0
    plate_rvec = rng.normal(scale=0.3, size=(nframe, 3))
    plate_tvec = rng.uniform(-20, 20, size=(nframe, 3))
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    # observations incl. reference-frame dots (frame=-1: no plate-pose columns)
    cam = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    frame = np.array([-1, 0, 0, 1, 2, -1, 2, 0])
    obj = rng.uniform(-40, 40, size=(len(cam), 3))
    obs = PlateObservations(cam=cam, frame=frame, obj=obj, pix=np.zeros((len(cam), 2)))
    p = _pack(cam_rvec, cam_tvec, plate_rvec, plate_tvec)

    def resid(pp):
        return (project(pp, obs, K, ncam, nframe) - obs.pix).ravel()

    sel = np.ones(len(cam), bool)
    pattern = _jac_sparsity(obs, sel, ncam, nframe, 0, 0)
    numeric = _numeric_jac_support(resid, p, step_scale=1e-7)
    assert pattern.shape == (len(resid(p)), len(p))
    _assert_support_matches(pattern, numeric)


def test_plate_bundle_sparsity_vertical_rows_shape_and_columns():
    rng = np.random.default_rng(5)
    ncam, nframe = 2, 3
    cam = np.array([0, 1])
    frame = np.array([0, 1])
    obs = PlateObservations(
        cam=cam, frame=frame, obj=rng.normal(size=(2, 3)), pix=np.zeros((2, 2))
    )
    sel = np.ones(2, bool)
    pattern = _jac_sparsity(obs, sel, ncam, nframe, 0, 2 * nframe)
    assert pattern.shape == (2 * len(cam) + 2 * nframe, 6 * (ncam + nframe))
    dense = np.asarray(pattern.todense()) != 0
    vertical = dense[2 * len(cam):]
    for f in range(nframe):
        expected = {6 * ncam + 6 * f, 6 * ncam + 6 * f + 1, 6 * ncam + 6 * f + 2}
        for r in (2 * f, 2 * f + 1):
            assert set(np.flatnonzero(vertical[r]).tolist()) == expected
