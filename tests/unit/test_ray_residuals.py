"""Ray-distance residuals (loco.ray_residuals) and selfcal ray mode.

Step 1 of docs/plans/archive/2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan.md:
residuals measured as point-to-ray distance (exact back-traced rays) instead of
forward reprojection, so calibration fits need neither an iterative forward
solve nor a possibly stale MmLut.
"""

import copy

import numpy as np
import pytest

from openptv2.algorithms.multimed import init_mmlut
from openptv2.algorithms.ray_tracing import ray_tracing_batch
from openptv2.loco import (
    observation_rays,
    pixels_to_flat,
    project_pixels,
    ray_residuals,
)
from openptv2.selfcal import joint_self_calibrate, triangulate_pixels
from openptv2.synthetic_rig import cavity_rig

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def rig():
    return cavity_rig()


@pytest.fixture(scope="module")
def sample(rig):
    rng = np.random.default_rng(0)
    pts = rng.uniform(-30, 30, (800, 3))
    px = rig.project(pts)
    ok = np.isfinite(px[:, :, 0]).all(1)
    return pts[ok], px[ok]


def test_observation_rays_matches_loop_path(rig, sample):
    pts, px = sample
    cal, cpar = rig.cals[0], rig.model_cpar()
    origins, dirs = observation_rays(px[:, 0], cal, cpar)
    pos_ref, dir_ref = ray_tracing_batch(pixels_to_flat(px[:, 0], cal, cpar), cal, cpar.mm)
    # batch undistortion vs the per-point loop: same solver, different damping
    np.testing.assert_allclose(origins, pos_ref, atol=1e-4)
    np.testing.assert_allclose(dirs, dir_ref, atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.norm(dirs, axis=1), np.ones(len(dirs)), atol=1e-12
    )


def test_ray_residual_zero_on_ray(rig, sample):
    pts, px = sample
    res = ray_residuals(pts, px, rig.cals, rig.model_cpar())
    assert np.isfinite(res).all()
    assert float(np.abs(res).max()) < 0.01  # truth generator vs radial model agree far below centroid noise


def test_ray_residual_matches_reprojection_for_small_offsets(rig, sample):
    pts, px = sample
    cpar = rig.model_cpar()
    moved = pts.copy()
    moved[:, 0] += 0.05  # 50 um perpendicular-ish displacement
    rr = ray_residuals(moved, px, rig.cals, cpar)
    for c in range(len(rig.cals)):
        proj_err = np.linalg.norm(project_pixels(moved, rig.cals[c], cpar) - px[:, c], axis=1)
        ray_mag = np.linalg.norm(rr[:, c], axis=1)
        assert float(np.corrcoef(ray_mag, proj_err)[0, 1]) > 0.98
        assert 0.8 < float(np.median(ray_mag / proj_err)) < 1.2


def test_ray_residuals_nan_where_unused(rig, sample):
    pts, px = sample
    obs = px.copy()
    obs[:100, 2] = np.nan
    res = ray_residuals(pts, obs, rig.cals, rig.model_cpar())
    assert np.isnan(res[:100, 2]).all()
    assert np.isfinite(res[100:, 2]).all()
    assert np.isfinite(res[:, 0]).all()


def test_ray_residual_components_are_continuous_across_the_image_diagonal(rig):
    # Pixels along the image diagonal have rays whose x/y direction components
    # cross in size; a per-ray basis-axis choice would swap residual components
    # there.  With the per-camera fixed axis the components vary smoothly.
    cal, cpar = rig.cals[0], rig.model_cpar()
    k = np.arange(-240, 241, 20, dtype=float)
    px = np.column_stack([cpar.imx / 2 + k, cpar.imy / 2 + k])
    origins, dirs = observation_rays(px, cal, cpar)
    pts = origins + 600.0 * dirs + np.array([0.03, 0.04, 0.0])
    res = ray_residuals(pts, px.reshape(-1, 1, 2), [cal], cpar)[:, 0]
    assert np.isfinite(res).all()
    adjacent = np.linalg.norm(np.diff(res, axis=0), axis=1)
    magnitude = np.linalg.norm(res, axis=1)
    assert float(adjacent.max()) < 0.25 * float(np.median(magnitude))


def _drifted(cals, seed=3, scale=1.0):
    rng = np.random.default_rng(seed)
    out = [copy.deepcopy(c) for c in cals]
    for c in out:
        c.set_pos(c.get_pos() + rng.normal(0, 0.15 * scale, 3))
        c.set_angles(c.get_angles() + rng.normal(0, 2e-4 * scale, 3))
        c.int_par.xh += rng.normal(0, 0.003 * scale)
        c.int_par.yh += rng.normal(0, 0.003 * scale)
    return out


def _pos_err_mm(fitted, truth):
    return max(
        float(np.linalg.norm(np.asarray(f.get_pos()) - np.asarray(t.get_pos())))
        for f, t in zip(fitted, truth)
    )


def test_selfcal_ray_mode_recovers_synthetic_truth(rig, sample):
    pts, px = sample
    pts, px = pts[:250], px[:250]
    cpar = rig.model_cpar()
    drifted = _drifted(rig.cals)
    x0 = triangulate_pixels(px, drifted, cpar, rig.vpar)

    res_reproj = joint_self_calibrate(px, x0, drifted, cpar, residual_mode="reprojection")
    res_ray = joint_self_calibrate(px, x0, drifted, cpar, residual_mode="ray")

    # Absolute camera positions keep the held camera's drift (the gauge floor),
    # so judge by the *relative* geometry: Kabsch-align the fitted centres
    # onto the truth centres (rigid, no scale) and measure the residual.
    from openptv2.plate_multiplane import rigid_fit

    def aligned_centre_err(fitted):
        fc = np.array([f.get_pos() for f in fitted], float)
        tc = np.array([t.get_pos() for t in rig.cals], float)
        moved = rigid_fit(fc, tc)
        return float(np.abs(moved - tc).max())

    for res in (res_reproj, res_ray):
        # ~0.14 mm is the prior-limited optimum (priors are centred on the
        # drifted start), identical in both modes; see the agreement assert.
        assert aligned_centre_err(res.cals) < 0.2
        assert res.rms_after_px < 0.05
    # both modes land on the same optimum (different residual path only)
    assert _pos_err_mm(res_ray.cals, res_reproj.cals) < 0.05


def test_selfcal_hybrid_mode_polishes_in_image_pixels(rig, sample):
    pts, px = sample
    pts, px = pts[:250], px[:250]
    cpar = rig.model_cpar()
    drifted = _drifted(rig.cals)
    for cal in drifted:
        init_mmlut(rig.vpar, cpar, cal)
    x0 = triangulate_pixels(px, drifted, cpar, rig.vpar)

    res_reproj = joint_self_calibrate(px, x0, drifted, cpar, residual_mode="reprojection")
    res_hybrid = joint_self_calibrate(px, x0, drifted, cpar, residual_mode="ray_then_reprojection")

    from openptv2.plate_multiplane import rigid_fit

    tc = np.array([t.get_pos() for t in rig.cals], float)
    fc = np.array([f.get_pos() for f in res_hybrid.cals], float)
    assert float(np.abs(rigid_fit(fc, tc) - tc).max()) < 0.2
    # the polish finishes in image pixels: the reported RMS is the plain
    # photo-dot RMS, and it improved on the start
    assert res_hybrid.rms_after_px < 0.05
    assert res_hybrid.rms_after_px < res_hybrid.rms_before_px
    # landed on the same optimum as the pure reprojection fit
    assert _pos_err_mm(res_hybrid.cals, res_reproj.cals) < 0.05
    for cal in res_hybrid.cals:
        assert cal.mmlut.data is None


def test_selfcal_drops_input_lut(rig, sample):
    pts, px = sample
    pts, px = pts[:120], px[:120]
    cpar = rig.model_cpar()
    drifted = _drifted(rig.cals)
    for cal in drifted:
        init_mmlut(rig.vpar, cpar, cal)
        assert cal.mmlut.is_initialized
    x0 = triangulate_pixels(px, drifted, cpar, rig.vpar)
    res = joint_self_calibrate(px, x0, drifted, cpar, anneal=(1.0,), max_nfev=5)
    for cal in res.cals:
        assert cal.mmlut.data is None


def test_selfcal_invalid_residual_mode():
    cals, _vpar, cpar = [], None, None
    with pytest.raises(ValueError, match="residual_mode"):
        joint_self_calibrate(np.zeros((0, 4, 2)), np.zeros((0, 3)), cals, cpar, residual_mode="bogus")
