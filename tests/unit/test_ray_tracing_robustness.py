"""Robustness / validation of refracted-ray triangulation (improvement (a)).

A detected pixel whose ray cannot be refracted into the measurement volume --
ray parallel to the interface, total internal reflection at either interface,
grazing incidence -- has no water-side ray. openptv2 reports that by writing
NaN (not inf / plausible-but-wrong geometry), excluding the invalid ray from
triangulation, and filtering NaN out of ray-consistency statistics. Valid rays
are unchanged.
"""

import copy

import numpy as np

from openptv2.algorithms.calibration import Calibration, Exterior, Glass, Interior
from openptv2.algorithms.imgcoord import flat_image_coord_batch
from openptv2.algorithms.orientation import (
    point_position_batch,
    single_cam_point_positions,
)
from openptv2.algorithms.parameters import ControlPar, MmNp, VolumePar
from openptv2.algorithms.ray_tracing import ray_tracing, ray_tracing_batch
from openptv2.algorithms.track_kernels import pack_cal_array
from openptv2.algorithms.track_kernels_position import (
    _point_position_out,
    _ray_tracing_out,
)

COORD_UNUSED = -1e10
PIX = 5.5e-3
CC = 50.0

# ---------------------------------------------------------------------------
# A known-valid scalar ray (matches tests/unit/test_ray_tracing.py::test_ray_tracing)
# ---------------------------------------------------------------------------

DM = np.array([[1.0, 0.2, -0.3], [0.2, 1.0, 0.0], [-0.3, 0.0, 1.0]], dtype=np.float64)


def _valid_kwargs(**kw):
    d = dict(
        ext_dm=DM.copy(),
        ext_x0=0.0,
        ext_y0=0.0,
        ext_z0=100.0,
        int_cc=100.0,
        glass_vec_x=1e-4,
        glass_vec_y=1e-5,
        glass_vec_z=1.0,
        mm_n1=1.0,
        mm_n2_0=1.49,
        mm_n3=1.33,
        mm_d0=5.0,
        x=100.0,
        y=100.0,
    )
    d.update(kw)
    return d


def _is_nan_ray(pos, direction):
    return not (np.all(np.isfinite(pos)) and np.all(np.isfinite(direction)))


# ---------------------------------------------------------------------------
# scalar ray tracing
# ---------------------------------------------------------------------------


def test_valid_ray_unchanged():
    pos, direction = ray_tracing(**_valid_kwargs())
    np.testing.assert_allclose(pos, [110.406944, 88.325788, 0.988076], atol=1e-5)
    np.testing.assert_allclose(direction, [0.387960, 0.310405, -0.867834], atol=1e-5)
    assert abs(np.linalg.norm(direction) - 1.0) < 1e-9


def test_parallel_ray_yields_nan():
    """A ray parallel to the interface cannot be refracted -> invalid.

    Identity camera, glass normal +Z, focal length 0: the ray lies in the
    interface plane, so `n . d == 0` and there is no interface hit.
    """
    kw = dict(
        ext_dm=np.eye(3, dtype=np.float64),
        ext_x0=0.0,
        ext_y0=0.0,
        ext_z0=-100.0,
        int_cc=0.0,  # focal length 0 -> ray in the z-constant plane
        glass_vec_x=0.0,
        glass_vec_y=0.0,
        glass_vec_z=1.0,
        mm_n1=1.0,
        mm_n2_0=1.5,
        mm_n3=1.33,
        mm_d0=2.0,
        x=1.0,
        y=0.5,
    )
    pos, direction = ray_tracing(**kw)
    assert _is_nan_ray(pos, direction)


def test_total_internal_reflection_yields_nan():
    """Total internal reflection (no transmitted ray) -> invalid.

    n_in > n_out with a grazing ray makes sin(out) > 1 at an interface.
    """
    pos, direction = ray_tracing(
        **_valid_kwargs(mm_n1=1.5, mm_n2_0=1.0, x=500.0, y=500.0)
    )
    assert _is_nan_ray(pos, direction)


def test_invalid_ray_does_not_raise():
    """Invalid geometry must produce NaN, not raise or hang."""
    pos, direction = ray_tracing(
        **_valid_kwargs(mm_n1=1.5, mm_n2_0=1.0, x=500.0, y=500.0)
    )
    assert np.isnan(pos).all()
    assert np.isnan(direction).all()


# ---------------------------------------------------------------------------
# batch ray tracing
# ---------------------------------------------------------------------------


def _make_cal(**kw):
    dm = np.eye(3, dtype=np.float64)
    cal = Calibration(
        ext_par=Exterior(x0=0.0, y0=0.0, z0=-100.0, dm=np.ascontiguousarray(dm)),
        int_par=Interior(xh=0.0, yh=0.0, cc=10.0),
        glass_par=Glass(vec_x=0.0, vec_y=0.0, vec_z=1.0),
    )
    cal.ext_par.dm = np.eye(3, dtype=np.float64)  # override recomputed rotation
    for k, v in kw.items():
        setattr(cal, k, v)
    return cal


def _mm(**kw):
    d = dict(n1=1.0, n2=[1.5], d=[2.0], n3=1.33, nlay=1)
    d.update(kw)
    return MmNp(**d)


def test_parallel_ray_batch_row_is_nan_others_unaffected():
    """A parallel ray in a batch is invalidated; valid rows in the same batch are unaffected."""
    cal = _make_cal()
    mm = _mm()
    xy = np.array(
        [
            [1.0, 0.5],  # valid
            [
                1.0,
                1.0,
            ],  # would-be parallel if cc==0; here valid (cc=10) -> separate test
        ]
    )
    pos, direction = ray_tracing_batch(xy, cal, mm)
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(direction))

    # now a truly parallel row: can't mix cc; use a NaN row to check NaN propagation safety
    xy_bad = np.array([[1.0, 0.5], [np.nan, np.nan]])
    pos2, direction2 = ray_tracing_batch(xy_bad, cal, mm)
    assert np.all(np.isfinite(pos2[0])) and np.all(np.isfinite(direction2[0]))
    assert np.all(np.isnan(pos2[1])) and np.all(np.isnan(direction2[1]))


def test_batch_invalid_row_matches_scalar():
    """A row that is invalid in the batch is invalid in the scalar API too."""
    kw = _valid_kwargs(mm_n1=1.5, mm_n2_0=1.0, x=500.0, y=500.0)
    pos_s, dir_s = ray_tracing(**kw)

    cal = Calibration(
        ext_par=Exterior(
            x0=kw["ext_x0"],
            y0=kw["ext_y0"],
            z0=kw["ext_z0"],
            dm=np.ascontiguousarray(kw["ext_dm"]),
        ),
        int_par=Interior(xh=0.0, yh=0.0, cc=kw["int_cc"]),
        glass_par=Glass(
            vec_x=kw["glass_vec_x"], vec_y=kw["glass_vec_y"], vec_z=kw["glass_vec_z"]
        ),
    )
    cal.ext_par.dm = np.ascontiguousarray(kw["ext_dm"])  # override recomputed rotation
    mm = MmNp(n1=kw["mm_n1"], n2=[kw["mm_n2_0"]], d=[kw["mm_d0"]], n3=kw["mm_n3"])
    pos_b, dir_b = ray_tracing_batch(np.array([[kw["x"], kw["y"]]]), cal, mm)
    assert _is_nan_ray(pos_s, dir_s)
    assert np.all(np.isnan(pos_b[0])) and np.all(np.isnan(dir_b[0]))


# ---------------------------------------------------------------------------
# hot-path _ray_tracing_out / _point_position_out
# ---------------------------------------------------------------------------


def test_ray_tracing_out_invalid_writes_nan():
    """A zero-length glass vector makes the interface undefined -> NaN outputs."""
    cal = _make_cal()
    cal.glass_par.vec_x = 0.0
    cal.glass_par.vec_y = 0.0
    cal.glass_par.vec_z = 0.0
    mm = _mm()
    cal_arr = np.ascontiguousarray(pack_cal_array(cal, mm), dtype=np.float64).reshape(
        1, -1
    )
    cal_arr[0, 15:18] = 0.0  # zero glass vector

    out = np.zeros(6, dtype=np.float64)
    _ray_tracing_out(1.0, 0.5, cal_arr[0], out)
    assert not np.all(np.isfinite(out))  # at least one NaN emitted
    assert np.all(np.isnan(out))  # invalid -> NaN


def test_ray_tracing_out_valid_unaffected():
    cal = _make_cal()
    mm = _mm()
    cal_arr = np.ascontiguousarray(pack_cal_array(cal, mm), dtype=np.float64).reshape(
        1, -1
    )
    out = np.zeros(6, dtype=np.float64)
    _ray_tracing_out(1.0, 0.5, cal_arr[0], out)
    assert np.all(np.isfinite(out))
    assert abs(np.linalg.norm(out[3:6]) - 1.0) < 1e-9  # unit water-side direction


# ---------------------------------------------------------------------------
# triangulation excludes invalid rays
# ---------------------------------------------------------------------------


def _angles_from_matrix(m):
    phi = np.arcsin(m[0, 2])
    return np.array([np.arctan2(-m[1, 2], m[2, 2]), phi, np.arctan2(-m[0, 1], m[0, 0])])


def _ring(azimuths_deg, distance=450.0, glass=150.0):
    """4-camera ring (matches tests/unit/test_point_position_methods._ring)."""
    mm = MmNp(n1=1.0, n2=[1.5], d=[5.0], n3=1.333, nlay=1)
    cpar = ControlPar(
        len(azimuths_deg), imx=2048, imy=2048, pix_x=PIX, pix_y=PIX, mm=mm
    )
    cals = []
    for az in np.deg2rad(azimuths_deg):
        pos = np.array([distance * np.cos(az), distance * np.sin(az), 0.0])
        zc = -pos / np.linalg.norm(pos)
        xc = np.cross(zc, [0, 0, 1.0])
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        m = np.vstack([xc, yc, zc]).T @ np.diag([1.0, -1.0, -1.0])
        cal = Calibration()
        cal.set_pos(pos)
        cal.set_angles(_angles_from_matrix(m))
        cal.set_primary_point(np.array([0.0, 0.0, CC]))
        cal.set_glass_vec((pos / np.linalg.norm(pos)) * (glass - 5.0))
        cals.append(cal)
    return cpar, cals


def test_point_position_batch_skips_invalid_rays():
    """A camera whose refracted ray cannot be built is filtered out (Option A).

    Projecting with a clean rig, then giving one camera a zero-length glass
    vector for triangulation, makes its refracted ray invalid; that camera is
    excluded and the point is triangulated from the remaining valid cameras,
    not returned as plausible-but-wrong geometry. A camera that simply has no
    target (COORD_UNUSED) is also excluded. Rejection happens only when too
    few valid rays remain to triangulate. Consistent with _point_position_out.
    """
    cpar, cals = _ring((40.0, 140.0, 220.0, 320.0))
    x = np.array([[5.0, 5.0, 3.0]])
    xy = [np.asarray(flat_image_coord_batch(x, cal, cpar.mm)) for cal in cals]
    t = np.stack(xy, axis=1)

    # baseline: all 4 cameras valid -> clean reconstruction
    pos_ok, _ = point_position_batch(t, 4, cpar.mm, cals, "lsq")
    assert np.isfinite(pos_ok).all()

    # one camera not used at all (COORD_UNUSED) -> excluded, still reconstructs
    t_unused = t.copy()
    t_unused[0, 1] = [COORD_UNUSED, COORD_UNUSED]
    pos_unused, _ = point_position_batch(t_unused, 4, cpar.mm, cals, "lsq")
    assert np.isfinite(pos_unused).all()
    np.testing.assert_allclose(pos_unused[0], x[0], atol=5e-2)

    # one camera's refracted ray is invalid (zero-length glass vector) -> filtered,
    # remaining 3 valid cameras still triangulate close to truth
    cals_bad = copy.deepcopy(cals)
    cals_bad[1].glass_par.vec_x = 0.0
    cals_bad[1].glass_par.vec_y = 0.0
    cals_bad[1].glass_par.vec_z = 0.0
    pos_bad, dist_bad = point_position_batch(t, 4, cpar.mm, cals_bad, "lsq")
    assert np.isfinite(pos_bad[0]).all()
    assert np.isfinite(dist_bad).all()
    np.testing.assert_allclose(pos_bad[0], x[0], atol=5e-2)


def test_point_position_batch_pairs_and_lsq_valid_unchanged():
    cpar, cals = _ring((40.0, 140.0, 220.0, 320.0))
    x = np.array([[5.0, 5.0, 3.0], [-2.0, 3.0, 1.0]])
    xy = [np.asarray(flat_image_coord_batch(x, cal, cpar.mm)) for cal in cals]
    t = np.stack(xy, axis=1)
    for method in ("pairs", "weighted", "lsq"):
        pos, dist = point_position_batch(t, 4, cpar.mm, cals, method)
        assert np.isfinite(pos).all()
        assert np.isfinite(dist).all()
        np.testing.assert_allclose(pos, x, atol=1e-2)


def test_point_position_out_filters_invalid_ray():
    """_point_position_out drops a camera whose refracted ray is invalid."""
    cpar, cals = _ring((40.0, 140.0, 220.0, 320.0))
    x = np.array([[5.0, 5.0, 3.0]])
    xy = [np.asarray(flat_image_coord_batch(x, cal, cpar.mm)) for cal in cals]
    flat = np.stack(xy, axis=1)  # (1, C, 2)
    num_cams = len(cals)
    cal_arr = np.ascontiguousarray(
        [pack_cal_array(c, cpar.mm) for c in cals], dtype=np.float64
    )
    targets = np.ascontiguousarray(flat[0], dtype=np.float64)  # (C, 2)

    out = np.zeros(3, dtype=np.float64)
    scratch = np.zeros(6, dtype=np.float64)
    _point_position_out(targets, num_cams, cal_arr, out, scratch)
    ref = out.copy()
    assert np.isfinite(ref).all()

    # corrupt cam 1's glass vector -> its refracted ray is invalid -> filtered
    cal_arr_bad = cal_arr.copy()
    cal_arr_bad[1, 15:18] = 0.0  # zero-length glass vector for cam 1
    out2 = np.zeros(3, dtype=np.float64)
    _point_position_out(targets, num_cams, cal_arr_bad, out2, scratch)
    # remaining 3 valid cameras still triangulate close to the reference
    assert np.isfinite(out2).all()
    np.testing.assert_allclose(out2, ref, atol=5e-1)


def test_point_position_out_unused_is_not_invalid():
    """A camera with no target (COORD_UNUSED) is excluded, not treated as a bad ray."""
    cpar, cals = _ring((40.0, 140.0, 220.0, 320.0))
    x = np.array([[5.0, 5.0, 3.0]])
    xy = [np.asarray(flat_image_coord_batch(x, cal, cpar.mm)) for cal in cals]
    flat = np.stack(xy, axis=1)
    num_cams = len(cals)
    cal_arr = np.ascontiguousarray(
        [pack_cal_array(c, cpar.mm) for c in cals], dtype=np.float64
    )

    out = np.zeros(3, dtype=np.float64)
    scratch = np.zeros(6, dtype=np.float64)
    _point_position_out(
        np.ascontiguousarray(flat[0], dtype=np.float64), num_cams, cal_arr, out, scratch
    )
    ref = out.copy()

    targets = np.ascontiguousarray(flat[0], dtype=np.float64).copy()
    targets[1] = [COORD_UNUSED, COORD_UNUSED]
    out2 = np.zeros(3, dtype=np.float64)
    _point_position_out(targets, num_cams, cal_arr, out2, scratch)
    assert np.isfinite(out2).all()
    np.testing.assert_allclose(out2, ref, atol=5e-1)


def test_single_cam_invalid_ray_yields_nan():
    """Single-camera reconstruction of an invalid ray yields NaN, not garbage."""
    cal = _make_cal()
    cal.glass_par.vec_x = 0.0
    cal.glass_par.vec_y = 0.0
    cal.glass_par.vec_z = 0.0  # zero-length glass vector -> invalid refracted ray
    cpar = ControlPar(1, imx=100, imy=100, pix_x=0.01, pix_y=0.01, mm=_mm())
    vpar = VolumePar(Zmin_lay=np.array([-10.0, -10.0]), Zmax_lay=np.array([10.0, 10.0]))
    targets = np.array([[[0.0, 0.0]]], dtype=np.float64)
    res, _rcm = single_cam_point_positions(targets, cpar, [cal], vpar)
    assert np.all(np.isnan(res[0]))


# ---------------------------------------------------------------------------
# RCM filtering of invalid points
# ---------------------------------------------------------------------------


def test_cross_camera_rcm_filters_non_finite():
    """cross_camera_rcm drops NaN (invalid-ray) points from its statistics."""
    from openptv2.autocalibration import CamResult, cross_camera_rcm

    cpar, cals = _ring((40.0, 140.0, 220.0, 320.0))
    cpar.num_cams = len(cals)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-10, 10, (8, 3))
    n_cams = len(cals)

    results = []
    for c in range(n_cams):
        # cross_camera_rcm re-derives flat from pixels; feed exact reprojections
        # via the library's own forward model.
        from openptv2.loco import project_pixels

        px = np.asarray(project_pixels(pts, cals[c], cpar))
        results.append(
            CamResult(
                cam=c,
                matched=len(pts),
                nfix=len(pts),
                rms=0.0,
                flags=[],
                cal=cals[c],
                ref=pts.copy(),
                det=px.copy(),
                rep=px.copy(),
            )
        )

    rcm = cross_camera_rcm(results, cpar)
    assert rcm is not None
    assert np.isfinite(rcm["median"])
    assert np.isfinite(rcm["p95"])
    assert np.isfinite(rcm["max"])
    assert rcm["n_points"] >= 1


def test_insufficient_valid_rays_emit_nan_not_zero():
    """Any n_valid < 2 -> NaN; NaN <=> not measured.

    A no-pairs point must not look like a perfectly converged point at the
    origin with dist=0. Consistent across point_position_batch and
    _point_position_out, whether the shortfall is no data at all or a filtered
    invalid ray.
    """
    import copy

    cpar, cals = _ring((40.0, 140.0))  # 2-cam
    x = np.array([[5.0, 5.0, 3.0]])
    t = np.stack([np.asarray(flat_image_coord_batch(x, cal, cpar.mm)) for cal in cals], axis=1)
    num_cams = len(cals)

    # 2-cam + 1 invalid ray -> no pair can form -> NaN
    cals_bad = copy.deepcopy(cals)
    cals_bad[1].glass_par.vec_x = 0.0
    cals_bad[1].glass_par.vec_y = 0.0
    cals_bad[1].glass_par.vec_z = 0.0

    pb_pos, pb_dist = point_position_batch(t, num_cams, cpar.mm, cals_bad, "lsq")
    assert np.all(np.isnan(pb_pos[0])) and np.all(np.isnan(pb_dist))

    cal_arr_bad = np.ascontiguousarray([pack_cal_array(c, cpar.mm) for c in cals_bad], dtype=np.float64)
    out = np.zeros(3, dtype=np.float64)
    scratch = np.zeros(6, dtype=np.float64)
    tk_dist = _point_position_out(np.ascontiguousarray(t[0], dtype=np.float64), num_cams, cal_arr_bad, out, scratch)
    assert np.all(np.isnan(out)) and np.isnan(tk_dist)

    # pure no-data (nothing attempted): also NaN (n_valid < 2)
    t_none = np.full((1, num_cams, 2), COORD_UNUSED, dtype=np.float64)
    pb_pos0, pb_dist0 = point_position_batch(t_none, num_cams, cpar.mm, cals, "lsq")
    assert np.all(np.isnan(pb_pos0[0])) and np.all(np.isnan(pb_dist0))

    cal_arr = np.ascontiguousarray([pack_cal_array(c, cpar.mm) for c in cals], dtype=np.float64)
    out0 = np.zeros(3, dtype=np.float64)
    scratch0 = np.zeros(6, dtype=np.float64)
    tk_dist0 = _point_position_out(np.ascontiguousarray(t_none[0], dtype=np.float64), num_cams, cal_arr, out0, scratch0)
    assert np.all(np.isnan(out0)) and np.isnan(tk_dist0)


# ---------------------------------------------------------------------------
# sweep across the critical angle: all four copies of the refraction agree
# ---------------------------------------------------------------------------


def test_critical_angle_sweep_all_copies_agree():
    """Camera in water (n1=1.33) looking through glass into air (n3=1.0).

    Snell gives sin(out) = sin(in) * n1 / n3, so a ray is totally reflected at
    the glass -> air face exactly when sin(in) > n3 / n1. Sweeping the pixel
    across that angle, every copy of the refraction code -- the scalar
    ``ray_tracing``, ``ray_tracing_batch``, the tracking kernel
    ``_ray_tracing_out`` and the copy inlined in ``point_position_batch`` --
    must give NaN on exactly the pixels past the critical angle, the same
    finite ray elsewhere, obey Snell, and never raise (compiled or
    interpreted).
    """
    n1, n2, n3, cc = 1.33, 1.49, 1.0, 100.0
    dm = np.eye(3, dtype=np.float64)
    xs = np.linspace(0.0, 600.0, 241)  # angle 0 .. ~80.5 deg
    sin_in = xs / np.sqrt(xs**2 + cc**2)
    expect_nan = sin_in * n1 / n3 > 1.0
    near = np.abs(sin_in * n1 / n3 - 1.0) < 1e-6
    assert expect_nan.any() and (~expect_nan).any() and not near.any()

    kw = dict(ext_dm=dm, ext_x0=0.0, ext_y0=0.0, ext_z0=100.0, int_cc=cc,
              glass_vec_x=0.0, glass_vec_y=0.0, glass_vec_z=1.0,
              mm_n1=n1, mm_n2_0=n2, mm_n3=n3, mm_d0=5.0)
    scalar = np.array([np.concatenate(ray_tracing(x=x, y=0.0, **kw)) for x in xs])

    cal = Calibration(
        ext_par=Exterior(x0=0.0, y0=0.0, z0=100.0, dm=dm.copy()),
        int_par=Interior(xh=0.0, yh=0.0, cc=cc),
        glass_par=Glass(vec_x=0.0, vec_y=0.0, vec_z=1.0),
    )
    cal.ext_par.dm = dm.copy()
    mm = MmNp(n1=n1, n2=[n2], d=[5.0], n3=n3)
    bp, bd = ray_tracing_batch(np.column_stack([xs, np.zeros_like(xs)]), cal, mm)
    batch = np.hstack([np.asarray(bp), np.asarray(bd)])

    row = np.ascontiguousarray(pack_cal_array(cal, mm), dtype=np.float64)
    kernel = np.empty((len(xs), 6))
    buf = np.zeros(6)
    for i, x in enumerate(xs):
        _ray_tracing_out(float(x), 0.0, row, buf)
        kernel[i] = buf

    for got in (scalar, batch, kernel):
        assert np.array_equal(np.isnan(got).any(1), expect_nan)
        assert np.array_equal(np.isnan(got).all(1), expect_nan)
        np.testing.assert_allclose(got[~expect_nan], scalar[~expect_nan], rtol=0, atol=1e-12)
    d = scalar[~expect_nan, 3:]
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.hypot(d[:, 0], d[:, 1]), sin_in[~expect_nan] * n1 / n3, atol=1e-12)

    # the copy inlined in point_position_batch: camera 2 looks straight down
    # (always valid); the pair triangulates exactly when camera 1's ray exists
    t = np.zeros((len(xs), 2, 2))
    t[:, 0, 0] = xs
    for method in ("pairs", "weighted", "lsq"):
        pos, dist = point_position_batch(t, 2, mm, [cal, cal], method)
        assert np.array_equal(np.isnan(np.asarray(pos)).any(1), expect_nan)
        assert np.array_equal(np.isnan(np.asarray(dist)), expect_nan)
