"""Adaptive MmLut spacing, validity handling and stale-table guards.

Covers the behaviour added around init_mmlut/prepare_mmluts:

- rw is chosen from the rig geometry and validated against the iterative
  solve (never worse than tol_px on the validation sample): coarser grids
  for weak refraction, finer grids for strong refraction.
- Explicit rw is respected (historical fixed-spacing path).
- Lookup misses / NaN (invalid) cells are reported as 0.0 so callers fall
  back to the iterative solve; a legitimate factor of exactly 1.0 is a hit.
- Batch (n-layer) fallback outside the table agrees with the single-point
  path.
- prepare_mmluts validates store-cached tables against the current
  calibration and rebuilds stale ones.
- joint_self_calibrate drops any input LUT (it is baked for the starting
  parameters, which the fit then changes).
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from openptv2.algorithms.calibration import Calibration
from openptv2.algorithms.imgcoord import img_coord, img_coord_batch
from openptv2.algorithms.multimed import (
    MMLUT_DEFAULT_TOL_PX,
    _mmlut_validation_points,
    _validate_mmlut,
    get_mmf_from_mmlut,
    get_mmf_from_mmlut_batch,
    init_mmlut,
    prepare_mmluts,
)
from openptv2.algorithms.parameters import ControlPar, MmNp, VolumePar

REPO_ROOT = Path(__file__).resolve().parents[2]
CAVITY = REPO_ROOT / "test_data" / "test_cavity"


def _cavity(n_cams=1):
    cals = [
        Calibration.from_file(
            str(CAVITY / f"cal/cam{i + 1}.tif.ori"),
            str(CAVITY / f"cal/cam{i + 1}.tif.addpar"),
        )
        for i in range(n_cams)
    ]
    vpar = VolumePar.from_yaml(str(CAVITY / "parameters_Run1.yaml"))
    cpar = ControlPar.from_yaml(str(CAVITY / "parameters_Run1.yaml"))
    cpar.num_cams = n_cams
    return cals, vpar, cpar


def _with_mm(cpar, mm):
    cpar2 = copy.copy(cpar)
    cpar2.mm = mm
    return cpar2


def _max_proj_err(cal, cpar, pts):
    """Max |LUT - iterative| projection error [px] on pts (img_coord units are mm)."""
    xy_lut = img_coord_batch(pts, cal, cpar.mm)
    saved = cal.mmlut.data
    cal.mmlut.data = None
    try:
        xy_ref = img_coord_batch(pts, cal, cpar.mm)
    finally:
        cal.mmlut.data = saved
    return float(
        np.max(
            np.maximum(
                np.abs(xy_lut[:, 0] - xy_ref[:, 0]) / cpar.pix_x,
                np.abs(xy_lut[:, 1] - xy_ref[:, 1]) / cpar.pix_y,
            )
        )
    )


def test_adaptive_rw_coarsens_for_weak_refraction():
    cals, vpar, cpar = _cavity()
    cal = cals[0]
    weak = _with_mm(cpar, MmNp(nlay=1, n1=1.0, n2=[1.02], d=[1.0], n3=1.05))
    init_mmlut(vpar, weak, cal)
    assert cal.mmlut.is_initialized
    assert cal.mmlut.rw > 2.0  # coarser than the historical fixed spacing
    assert cal.mmlut.max_err_px <= MMLUT_DEFAULT_TOL_PX
    pts = _mmlut_validation_points(vpar, (), n_random=400)
    assert _max_proj_err(cal, weak, pts) <= MMLUT_DEFAULT_TOL_PX


def test_adaptive_rw_not_worse_than_fixed_rw2_on_cavity():
    cals, vpar, cpar = _cavity()
    pts = _mmlut_validation_points(vpar, (), n_random=600)

    cal_fixed = copy.deepcopy(cals[0])
    init_mmlut(vpar, cpar, cal_fixed, rw=2.0)
    err_fixed = _validate_mmlut(cal_fixed, cpar, pts)

    cal_adapt = copy.deepcopy(cals[0])
    init_mmlut(vpar, cpar, cal_adapt)
    err_adapt = _validate_mmlut(cal_adapt, cpar, pts)

    assert cal_adapt.mmlut.max_err_px <= MMLUT_DEFAULT_TOL_PX
    # Adaptive choice must not be worse than the fixed-2mm table it replaces.
    assert err_adapt <= err_fixed * 1.05 + 1e-12


def test_adaptive_rw_refines_for_strong_geometry():
    # test_data/parameters.yaml rig: at rw=2 its validation error is ~0.012 px
    # (see probe in the PR), far above tol, so adaptive must refine below 2.
    cal0 = Calibration.from_file(
        str(REPO_ROOT / "test_data/calibration/cam2.tif.ori"),
        str(REPO_ROOT / "test_data/calibration/cam2.tif.addpar"),
    )
    vpar = VolumePar.from_yaml(str(REPO_ROOT / "test_data/parameters.yaml"))
    cpar = ControlPar.from_yaml(str(REPO_ROOT / "test_data/parameters.yaml"))
    cpar.num_cams = 1
    pts = _mmlut_validation_points(vpar, (), n_random=600)

    cal_fixed = copy.deepcopy(cal0)
    init_mmlut(vpar, cpar, cal_fixed, rw=2.0)
    err_fixed = _validate_mmlut(cal_fixed, cpar, pts)

    cal_adapt = copy.deepcopy(cal0)
    init_mmlut(vpar, cpar, cal_adapt)
    err_adapt = _validate_mmlut(cal_adapt, cpar, pts)

    assert cal_adapt.mmlut.rw < 2.0
    assert err_adapt < err_fixed
    assert cal_adapt.mmlut.nr * cal_adapt.mmlut.nz <= 300_000


def test_explicit_rw_respected():
    cals, vpar, cpar = _cavity()
    cal = cals[0]
    init_mmlut(vpar, cpar, cal, rw=3.0)
    assert cal.mmlut.rw == 3.0
    assert np.isfinite(cal.mmlut.max_err_px) and cal.mmlut.max_err_px >= 0


def test_lookup_outside_and_nan_cell_are_misses():
    # 5x5 table, spacing 2 mm, origin at 0; centre cell invalid (NaN).
    data = np.ones(25)
    data[2 * 5 + 2] = np.nan
    origin = np.zeros(3)
    # exact grid point of the NaN cell -> miss (0.0), not a NaN factor
    assert get_mmf_from_mmlut(np.array([4.0, 0.0, 4.0]), origin, 5, 5, 2.0, data) == 0.0
    # far outside the table -> miss
    assert get_mmf_from_mmlut(np.array([100.0, 0.0, 100.0]), origin, 5, 5, 2.0, data) == 0.0
    # ordinary in-table point -> hit (cell (0,0), clear of the NaN cell)
    assert get_mmf_from_mmlut(np.array([0.0, 0.0, 0.0]), origin, 5, 5, 2.0, data) > 0.0

    pts = np.array([[4.0, 0.0, 4.0], [100.0, 0.0, 100.0], [0.0, 0.0, 0.0]])
    batch = get_mmf_from_mmlut_batch(pts, origin, 5, 5, 2.0, data)
    scalar = np.array([get_mmf_from_mmlut(p, origin, 5, 5, 2.0, data) for p in pts])
    np.testing.assert_array_equal(batch, scalar)


def test_img_coord_outside_lut_matches_iterative():
    cals, vpar, cpar = _cavity()
    cal = cals[0]
    init_mmlut(vpar, cpar, cal)
    assert cal.mmlut.is_initialized
    pts = np.array([[500.0, -300.0, 400.0], [-450.0, 250.0, -350.0]])
    xy_lut = img_coord_batch(pts, cal, cpar.mm)
    saved = cal.mmlut.data
    cal.mmlut.data = None
    try:
        xy_ref = img_coord_batch(pts, cal, cpar.mm)
    finally:
        cal.mmlut.data = saved
    np.testing.assert_allclose(xy_lut, xy_ref, atol=1e-9)


def test_nlay_fallback_outside_lut_matches_single_point():
    cals, vpar, _cpar = _cavity()
    cal = cals[0]
    mm2 = MmNp(nlay=2, n1=1.0, n2=[1.46, 1.37], d=[5.0, 2.0], n3=1.33)
    cpar2 = _with_mm(_cpar, mm2)
    init_mmlut(vpar, cpar2, cal, rw=2.0)
    assert cal.mmlut.is_initialized

    # well outside the table (beyond the volume in +z world)
    pt = np.array([120.0, -80.0, 500.0])
    xy_batch = img_coord_batch(pt[None, :], cal, mm2)[0]
    xy_single = np.asarray(img_coord(pt, cal, mm2), dtype=np.float64)
    np.testing.assert_allclose(xy_batch, xy_single, atol=1e-9)


def test_nonconverged_build_cells_are_nan():
    from openptv2.algorithms.track_kernels_batch import (
        _init_mmlut_slice_1layer,
        _init_mmlut_slice_nlay,
    )

    # n1/n3 = 1.33 with n3 = 1.0 drives many cells past total internal
    # reflection: the iteration must mark them invalid (NaN), not store 1.0.
    data = np.empty(16 * 16)
    _init_mmlut_slice_nlay(
        data, 0, 16, 16, 10.0, 0.0, 0.0, 100.0, 0.0,
        1.33, 1.0, np.array([1.0]), np.array([5.0]), 1,
    )
    assert np.isnan(data).any()

    data1 = np.empty(16 * 16)
    _init_mmlut_slice_1layer(
        data1, 0, 16, 16, 10.0, 0.0, 0.0, 100.0, 0.0,
        1.33, 1.0, 1.0, 5.0,
    )
    assert np.isnan(data1).any()


def test_prepare_mmluts_rejects_stale_store_table(tmp_path):
    from openptv2.storage.run_store import RunStore

    cals, vpar, cpar = _cavity()
    store = RunStore.open(tmp_path, mode="w")
    prepare_mmluts(vpar, cpar, cals, store=store)
    assert store.has_mmlut(0)
    stale_data = store.read_mmlut(0)[4]

    # Same store, different medium: the cached table no longer matches the
    # calibration and must be rejected + rebuilt, not silently reused.
    cal_b = copy.deepcopy(cals[0])
    cal_b.mmlut.data = None
    cal_b.mmlut.max_err_px = -1.0
    cpar_b = _with_mm(cpar, MmNp(nlay=1, n1=1.0, n2=[1.10], d=[2.0], n3=1.33))
    prepare_mmluts(vpar, cpar_b, [cal_b], store=store)

    assert cal_b.mmlut.is_initialized
    assert cal_b.mmlut.max_err_px <= MMLUT_DEFAULT_TOL_PX
    assert not (
        cal_b.mmlut.data.shape == stale_data.shape
        and np.array_equal(cal_b.mmlut.data, stale_data)
    )
    pts = _mmlut_validation_points(vpar, (), n_random=400)
    assert _max_proj_err(cal_b, cpar_b, pts) <= MMLUT_DEFAULT_TOL_PX


def test_selfcal_drops_input_lut(tmp_path):
    from openptv2.loco import project_pixels
    from openptv2.selfcal import joint_self_calibrate

    cals, vpar, cpar = _cavity(n_cams=4)
    for cal in cals:
        init_mmlut(vpar, cpar, cal, rw=2.0)
        assert cal.mmlut.is_initialized

    rng = np.random.default_rng(7)
    n = 60
    x0 = np.column_stack(
        [
            rng.uniform(-30, 30, n),
            rng.uniform(-30, 30, n),
            rng.uniform(float(np.min(vpar.Zmin_lay)), float(np.max(vpar.Zmax_lay)), n),
        ]
    )
    obs = np.stack([project_pixels(x0, c, cpar) for c in cals], axis=1)
    obs = np.asarray(obs, dtype=np.float64)  # (N, C, 2) pixels

    result = joint_self_calibrate(
        obs, x0, cals, cpar, anneal=(1.0,), max_nfev=5
    )
    for cal in result.cals:
        assert cal.mmlut.data is None
        assert cal.mmlut.max_err_px == -1.0
    assert np.isfinite(result.rms_after_px)
    assert result.rms_after_px <= result.rms_before_px + 1e-9
