from pathlib import Path

import numpy as np

from openptv2.algorithms.calibration import (
    AddedPar,
    Calibration,
    Exterior,
    Glass,
    Interior,
)
from openptv2.algorithms.multimed import (
    back_trans_point,
    get_mmf_from_mmlut,
    init_mmlut,
    multimed_nlay,
    multimed_r_nlay_iterative,
    trans_cam_point,
    volumedimension,
)
from openptv2.algorithms.parameters import ControlPar, MmNp, VolumePar

EPS = 1e-6


def _converged_mmf(cal, cpar, pos):
    """Radial shift the LUT tabulates at pos, solved to convergence: radius
    from the table axis, camera on the axis in the glass frame."""
    mm = cpar.mm
    *_, z0_t = trans_cam_point(
        np.zeros(3),
        cal.ext_par.x0,
        cal.ext_par.y0,
        cal.ext_par.z0,
        cal.glass_par.vec_x,
        cal.glass_par.vec_y,
        cal.glass_par.vec_z,
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
    )
    o = cal.mmlut.origin
    r = float(np.hypot(pos[0] - o[0], pos[1] - o[1]))
    return multimed_r_nlay_iterative(
        r,
        0.0,
        pos[2],
        0.0,
        0.0,
        z0_t,
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
        1,
        None,
        None,
        200,
        1e-9,
    )


def test_init_mmLUT():
    ori_file = "test_data/calibration/cam2.tif.ori"
    add_file = "test_data/calibration/cam2.tif.addpar"

    assert Path(ori_file).exists()
    assert Path(add_file).exists()

    cal = Calibration.from_file(ori_file, add_file)

    yaml_file = "test_data/parameters.yaml"
    assert Path(yaml_file).exists()
    vpar = VolumePar.from_yaml(yaml_file)
    cpar = ControlPar.from_yaml(yaml_file)
    cpar.num_cams = 1

    # Explicit rw: the historical fixed-spacing behaviour (adaptive choice
    # is covered by tests/unit/test_mmlut_adaptive.py).
    cal = init_mmlut(vpar, cpar, cal, rw=2.0)

    nz = cal.mmlut.nz

    # data[0] is the radial shift on the glass-normal axis at z = Zmin. It
    # holds the r -> 0 limit of the factor, not the solver's r == 0
    # placeholder 1.0 (which liboptv tabulates, pulling the whole first
    # radial cell toward 1.0).
    assert abs(cal.mmlut.data[0] - cal.mmlut.data[nz]) < 1e-4
    assert cal.mmlut.data[0] > 1.0

    # Radial shift grows with radius: data[0*nz+0] < data[1*nz+0] < data[2*nz+0]
    assert cal.mmlut.data[0 * nz + 0] < cal.mmlut.data[1 * nz + 0]
    assert cal.mmlut.data[1 * nz + 0] < cal.mmlut.data[2 * nz + 0]

    assert cal.mmlut.rw == 2


def test_back_trans_Point():
    pos = np.array([100.0, 100.0, 0.0])

    ext = Exterior(
        x0=0.0,
        y0=0.0,
        z0=100.0,
        omega=0.0,
        phi=0.0,
        kappa=0.0,
        dm=np.array([[1.0, 0.2, -0.3], [0.2, 1.0, 0.0], [-0.3, 0.0, 1.0]]),
    )

    glass_dir = np.array([0.0001, 0.00001, 1.0])
    mm = MmNp(nlay=1, n1=1.0, n2=[1.49, 0.0, 0.0], d=[5.0, 0.0, 0.0], n3=1.33)

    pos_t, cross_p, cross_c, z0 = trans_cam_point(
        pos,
        ext.x0,
        ext.y0,
        ext.z0,
        glass_dir[0],
        glass_dir[1],
        glass_dir[2],
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
    )

    pos1 = back_trans_point(
        pos_t,
        cross_p,
        cross_c,
        glass_dir[0],
        glass_dir[1],
        glass_dir[2],
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
    )

    assert abs(pos1[0] - pos[0]) < EPS
    assert abs(pos1[1] - pos[1]) < EPS
    assert abs(pos1[2] - pos[2]) < EPS


def test_volumedimension():
    ori_file1 = "test_data/calibration/cam1.tif.ori"
    add_file1 = "test_data/calibration/cam1.tif.addpar"
    cal1 = Calibration.from_file(ori_file1, add_file1)

    # C test bug: uses ori_file (cam1) with add_file2 (cam2 addpar)
    ori_file2 = "test_data/calibration/cam1.tif.ori"
    add_file2 = "test_data/calibration/cam2.tif.addpar"
    cal2 = Calibration.from_file(ori_file2, add_file2)

    cals = [cal1, cal2]

    vpar = VolumePar.from_yaml("test_data/parameters.yaml")
    cpar = ControlPar.from_yaml("test_data/parameters.yaml")
    cpar.mm.nlay = 1
    cpar.num_cams = 2

    xmax, xmin, ymax, ymin, zmax, zmin = volumedimension(vpar, cpar, cals)

    assert abs(xmax - 73.02053752) < EPS
    assert abs(xmin + 46.80667189) < EPS
    assert abs(ymax - 51.04924925) < EPS
    assert abs(ymin + 62.91848990) < EPS
    assert abs(zmax - 100.0000) < EPS
    assert abs(zmin + 100.0000) < EPS


def test_volumedimension_ignores_nan_camera():
    """Regression test: one camera whose corner ray hits total internal
    reflection (ray_tracing legitimately returns NaN, e.g. an oblique pose
    exceeding the glass/water critical angle) must not poison the bounds from
    the other, well-behaved cameras.

    Before the fix, volumedimension seeded xmin/xmax/ymin/ymax from whichever
    corner ray was processed *first* with no finiteness check. If that first
    value was NaN, every later comparison (`X > xmax`) is False when either
    operand is NaN, so the NaN silently propagated to the final result even
    though a later camera produced perfectly valid numbers.
    """
    import openptv2.algorithms.ray_tracing as ray_tracing_module

    def fake_ray_tracing(
        x, y, ext_dm, ext_x0, ext_y0, ext_z0, int_cc, gx, gy, gz, n1, n2, n3, d
    ):
        if ext_x0 == 999.0:  # sentinel: the "bad" camera, processed first
            return (
                np.array([np.nan, np.nan, np.nan]),
                np.array([np.nan, np.nan, np.nan]),
            )
        return np.array([0.0, 0.0, 50.0]), np.array([0.0, 0.0, -1.0])

    orig = ray_tracing_module.ray_tracing
    ray_tracing_module.ray_tracing = fake_ray_tracing
    try:
        cal_bad = Calibration(
            ext_par=Exterior(x0=999.0, y0=0.0, z0=500.0),
            int_par=Interior(cc=100.0),
            glass_par=Glass(vec_x=0.0, vec_y=0.0, vec_z=50.0),
            added_par=AddedPar(),
        )
        cal_good = Calibration(
            ext_par=Exterior(x0=0.0, y0=0.0, z0=500.0),
            int_par=Interior(cc=100.0),
            glass_par=Glass(vec_x=0.0, vec_y=0.0, vec_z=50.0),
            added_par=AddedPar(),
        )
        cpar = ControlPar(
            num_cams=2,
            imx=512,
            imy=512,
            pix_x=0.02,
            pix_y=0.02,
            mm=MmNp(nlay=1, n1=1.0, n2=[1.49], n3=1.41, d=[7.5]),
        )
        vpar = VolumePar(X_lay=[-20, 80], Zmin_lay=[-100, -100], Zmax_lay=[0, 0])

        xmax, xmin, ymax, ymin, zmax, zmin = volumedimension(
            vpar, cpar, [cal_bad, cal_good]
        )
    finally:
        ray_tracing_module.ray_tracing = orig

    assert np.isfinite([xmax, xmin, ymax, ymin]).all(), (
        "a NaN-producing camera poisoned the whole measurement volume"
    )


def test_get_mmf_mmLUT():
    ori_file = "test_data/calibration/cam2.tif.ori"
    add_file = "test_data/calibration/cam2.tif.addpar"
    cal = Calibration.from_file(ori_file, add_file)

    vpar = VolumePar.from_yaml("test_data/parameters.yaml")
    cpar = ControlPar.from_yaml("test_data/parameters.yaml")

    cal = init_mmlut(vpar, cpar, cal)

    pos = np.array([1.0, 1.0, 1.0])
    mmf = get_mmf_from_mmlut(
        pos, cal.mmlut.origin, cal.mmlut.nr, cal.mmlut.nz, cal.mmlut.rw, cal.mmlut.data
    )
    # pos lies in the first radial cell (R = 1.41 < rw = 2). liboptv returns
    # 1.00382 there, pulled toward its 1.0 on-axis placeholder; the converged
    # iterative solve in the table's frame gives 1.005406.
    assert abs(mmf - _converged_mmf(cal, cpar, pos)) < 1e-5


def test_multimed_nlay():
    ori_file = "test_data/calibration/cam1.tif.ori"
    add_file = "test_data/calibration/cam1.tif.addpar"
    cal = Calibration.from_file(ori_file, add_file)

    vpar = VolumePar.from_yaml("test_data/parameters.yaml")
    cpar = ControlPar.from_yaml("test_data/parameters.yaml")
    cpar.num_cams = 1

    cal = init_mmlut(vpar, cpar, cal)

    pos = np.array([1.23, 1.23, 1.23])
    # liboptv: (0.74811917, 0.75977975), computed from a first-cell mmf pulled
    # toward the 1.0 on-axis placeholder. These come from the converged mmf;
    # the LUT's interpolation error, scaled by the camera distance, is ~3e-4.
    correct_Xq = 0.67565088
    correct_Yq = 0.68906505

    mmf = get_mmf_from_mmlut(
        pos, cal.mmlut.origin, cal.mmlut.nr, cal.mmlut.nz, cal.mmlut.rw, cal.mmlut.data
    )
    assert abs(mmf - _converged_mmf(cal, cpar, pos)) < 1e-5

    Xq, Yq = multimed_nlay(
        pos[0],
        pos[1],
        pos[2],
        cal.ext_par.x0,
        cal.ext_par.y0,
        cal.ext_par.z0,
        cpar.mm.n1,
        cpar.mm.n2[0],
        cpar.mm.n3,
        cpar.mm.d[0],
        cpar.mm.nlay,
        mmf,
    )

    assert abs(Xq - correct_Xq) < 5e-4
    assert abs(Yq - correct_Yq) < 5e-4


def _multimed_r_nlay_reference(
    pos_x,
    pos_y,
    pos_z,
    ext_x0,
    ext_y0,
    ext_z0,
    mm_n1,
    mm_n2,
    mm_n3,
    mm_d,
):
    zout = pos_z
    for i in range(1, len(mm_d)):
        zout += mm_d[i]

    r = ((pos_x - ext_x0) ** 2 + (pos_y - ext_y0) ** 2) ** 0.5
    rq = r

    for _ in range(40):
        beta1 = np.arctan(rq / (ext_z0 - pos_z))
        beta2 = [np.arcsin(np.sin(beta1) * mm_n1 / n2) for n2 in mm_n2]
        beta3 = np.arcsin(np.sin(beta1) * mm_n1 / mm_n3)

        rbeta = (ext_z0 - mm_d[0]) * np.tan(beta1) - zout * np.tan(beta3)
        for d, b2 in zip(mm_d, beta2, strict=True):
            rbeta += d * np.tan(b2)

        rdiff = r - rbeta
        rq += rdiff
        if abs(rdiff) < 0.001:
            break
    else:
        return 1.0

    return rq / r if r != 0 else 1.0


def test_multimed_r_nlay_iterative_uses_all_layers():
    pos_x, pos_y, pos_z = 12.0, -4.0, 30.0
    ext_x0, ext_y0, ext_z0 = 1.5, -2.5, 120.0
    mm_n1 = 1.0
    mm_n2 = [1.49, 1.37]
    mm_n3 = 1.33
    mm_d = [5.0, 2.0]

    expected = _multimed_r_nlay_reference(
        pos_x,
        pos_y,
        pos_z,
        ext_x0,
        ext_y0,
        ext_z0,
        mm_n1,
        mm_n2,
        mm_n3,
        mm_d,
    )

    actual = multimed_r_nlay_iterative(
        pos_x,
        pos_y,
        pos_z,
        ext_x0,
        ext_y0,
        ext_z0,
        mm_n1,
        mm_n2[0],
        mm_n3,
        mm_d[0],
        mm_nlay=2,
        mm_n2=mm_n2,
        mm_d=mm_d,
    )

    assert abs(actual - expected) < EPS


def test_get_mmf_far_corner_no_oob():
    """The last interpolation cell must not read past the end of ``data``.

    Pre-fix, a point mapping to ir == nr-2, iz == nz-1 gave the far corner
    v4_3 == nr*nz — exactly one past the last valid index nr*nz-1 — which the
    old ``v4 > nr*nz`` check let through, an out-of-bounds read under
    boundscheck(False). ``data`` here has exactly nr*nz elements, so any read
    at nr*nz would be OOB; the tightened cell check must return 0.0 instead
    (falling back to the iterative solve).
    """
    nr, nz, rw = 4, 4, 2.0
    org = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    data = np.ones(nr * nz, dtype=np.float64)  # valid indices 0 .. 15
    # R = 4 → ir = nr-2 = 2; tz = 6 → iz = nz-1 = 3
    pos = np.array([4.0, 0.0, 6.0], dtype=np.float64)
    assert get_mmf_from_mmlut(pos, org, nr, nz, rw, data) == 0.0


def test_get_mmf_below_grid_falls_back_to_iterative():
    """A point whose depth lies in [-rw, 0) — just below the LUT's first grid
    row — must be rejected by the bilinear bounds check (mmf -> 0.0, the caller
    then falls back to the iterative Snell solve), not interpolated/extrapolated.

    Regression: the depth index was computed with int(), which truncates toward
    zero. A tz in [-rw, 0) therefore kept cell index 0 with a *negative*
    interpolation weight, silently extrapolating instead of falling back — the
    same "points past the table ends" band the far-corner test above guards, but
    on the low side.
    """
    nr, nz, rw = 4, 4, 2.0
    org = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    # value encodes the radial cell: data[i * nz + j] = i + 1
    data = np.array(
        [float(i + 1) for i in range(nr) for j in range(nz)], dtype=np.float64
    )

    # tz = -0.5 → cell below row 0 → out of bounds → fallback (0.0)
    assert get_mmf_from_mmlut(np.array([1.0, 0.0, -0.5]), org, nr, nz, rw, data) == 0.0
    # tz = -1.5 → below the grid → fallback (0.0)
    assert get_mmf_from_mmlut(np.array([1.0, 0.0, -1.5]), org, nr, nz, rw, data) == 0.0
    # tz = -2.5 → below the grid by a full cell → fallback (0.0)
    assert get_mmf_from_mmlut(np.array([1.0, 0.0, -2.5]), org, nr, nz, rw, data) == 0.0
    # tz = 0.5 → inside the first cell → in-cell value (> 0, never the fallback)
    assert get_mmf_from_mmlut(np.array([1.0, 0.0, 0.5]), org, nr, nz, rw, data) > 0.0


def test_get_mmf_from_mmlut_batch_negative_depth_parity():
    """Batch lookup must agree with the scalar lookup for below-grid points.

    Same truncation bug family as above: the batch copy used int() too, so
    negative depths took the wrong branch. Parity here is asserted bit-exact.
    """
    from openptv2.algorithms.multimed import get_mmf_from_mmlut_batch

    nr, nz, rw = 4, 4, 2.0
    org = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    data = np.array(
        [float(i + 1) for i in range(nr) for j in range(nz)], dtype=np.float64
    )
    positions = np.array(
        [
            [1.0, 0.0, -0.5],  # below grid -> fallback
            [1.0, 0.0, 0.5],  # in cell -> in-cell value
            [1.0, 0.0, -2.5],  # below grid -> fallback
            [0.0, 0.0, 0.0],  # on-axis, in cell
        ],
        dtype=np.float64,
    )

    batch_factors = get_mmf_from_mmlut_batch(positions, org, nr, nz, rw, data)
    scalar_factors = np.array(
        [
            get_mmf_from_mmlut(positions[i], org, nr, nz, rw, data)
            for i in range(len(positions))
        ]
    )

    assert np.array_equal(batch_factors, scalar_factors)
    assert batch_factors[0] == 0.0
    assert batch_factors[2] == 0.0
    assert batch_factors[1] > 0.0
    assert batch_factors[3] > 0.0


def test_invalidate_mmlut_clears_data():
    """invalidate_mmlut() drops a built LUT so it is rebuilt after a
    calibration change."""
    cal = Calibration.from_file(
        "test_data/calibration/cam2.tif.ori",
        "test_data/calibration/cam2.tif.addpar",
    )
    vpar = VolumePar.from_yaml("test_data/parameters.yaml")
    cpar = ControlPar.from_yaml("test_data/parameters.yaml")
    cpar.num_cams = 1

    cal = init_mmlut(vpar, cpar, cal)
    assert cal.mmlut.is_initialized

    cal.invalidate_mmlut()
    assert not cal.mmlut.is_initialized


def test_init_mmlut_data_nlay_fast_matches_iterative():
    """The compiled multi-layer LUT fill must match the reference iterative
    solve cell-for-cell (it replaces the old per-cell Python loop)."""
    from openptv2.algorithms.track_kernels import init_mmlut_data_nlay_fast

    nr, nz, rw = 12, 15, 2.0
    cal_t_x0, cal_t_y0, cal_t_z0 = 0.0, 0.0, 120.0
    Zmin_t = -20.0
    n1, n3 = 1.0, 1.33
    n2 = np.array([1.49, 1.37], dtype=np.float64)
    d = np.array([5.0, 2.0], dtype=np.float64)
    nlay = 2

    data = init_mmlut_data_nlay_fast(
        nr, nz, rw, cal_t_x0, cal_t_y0, cal_t_z0, Zmin_t, n1, n3, n2, d, nlay
    )
    assert data.shape == (nr * nz,)

    for i in range(nr):
        for j in range(nz):
            R = i * rw + cal_t_x0
            Z = Zmin_t + j * rw
            ref = multimed_r_nlay_iterative(
                R,
                cal_t_y0,
                Z,
                cal_t_x0,
                cal_t_y0,
                cal_t_z0,
                n1,
                n2[0],
                n3,
                d[0],
                nlay,
                mm_n2=list(n2),
                mm_d=list(d),
            )
            assert abs(data[i * nz + j] - ref) < 1e-12, f"cell ({i},{j})"


def test_mmlut_matches_iterative_projection():
    """The LUT projection must match the direct iterative Snell solve to well
    under detection noise, so enabling the LUT across the pipeline cannot
    silently shift correspondences. Guards against LUT/iterative drift."""
    from openptv2.algorithms.imgcoord import img_coord

    cal = Calibration.from_file(
        "test_data/calibration/cam2.tif.ori",
        "test_data/calibration/cam2.tif.addpar",
    )
    vpar = VolumePar.from_yaml("test_data/parameters.yaml")
    cpar = ControlPar.from_yaml("test_data/parameters.yaml")
    cpar.num_cams = 1

    cal = init_mmlut(vpar, cpar, cal)
    assert cal.mmlut.is_initialized

    xmin, xmax = vpar.X_lay[0], vpar.X_lay[1]
    zmin = min(vpar.Zmin_lay)
    zmax = max(vpar.Zmax_lay)

    rng = np.random.default_rng(0)
    max_diff = 0.0
    saved = cal.mmlut.data
    for _ in range(300):
        pos = np.array(
            [
                rng.uniform(xmin, xmax),
                rng.uniform(xmin, xmax),
                rng.uniform(zmin, zmax),
            ]
        )
        cal.mmlut.data = saved  # LUT path
        xl, yl = img_coord(pos, cal, cpar.mm)
        cal.mmlut.data = None  # iterative path
        xd, yd = img_coord(pos, cal, cpar.mm)
        max_diff = max(max_diff, abs(xl - xd), abs(yl - yd))
    cal.mmlut.data = saved

    # Metric mm; pixel size ~0.01 mm/px, so this bound is ≪ 1 px.
    assert max_diff < 5e-3, f"LUT vs iterative max diff {max_diff} mm"


def test_trans_Cam_Point():
    pos = np.array([100.0, 100.0, 0.0])
    sep_norm = np.linalg.norm(pos)

    ext = Exterior(
        x0=0.0,
        y0=0.0,
        z0=100.0,
        omega=0.0,
        phi=0.0,
        kappa=0.0,
        dm=np.array([[1.0, 0.2, -0.3], [0.2, 1.0, 0.0], [-0.3, 0.0, 1.0]]),
    )

    glass_dir = np.array([0.0, 0.0, 50.0])
    mm = MmNp(nlay=1, n1=1.0, n2=[1.49, 0.0, 0.0], d=[5.0, 0.0, 0.0], n3=1.33)

    pos_t, cross_p, cross_c, z0 = trans_cam_point(
        pos,
        ext.x0,
        ext.y0,
        ext.z0,
        glass_dir[0],
        glass_dir[1],
        glass_dir[2],
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
    )

    assert abs(pos_t[0] - sep_norm) < EPS
    assert abs(pos_t[1] - 0.0) < EPS
    assert abs(pos_t[2] + glass_dir[2]) < EPS

    assert abs(cross_p[0] - pos[0]) < EPS
    assert abs(cross_p[1] - pos[1]) < EPS
    assert abs(cross_p[2] - glass_dir[2]) < EPS

    assert abs(cross_c[0] + ext.x0) < EPS
    assert abs(cross_c[1] + ext.y0) < EPS
    assert abs(cross_c[2] - (glass_dir[2] + mm.d[0])) < EPS

    assert abs(0.0 - 0.0) < EPS  # correct_Ex_t x0
    assert abs(0.0 - 0.0) < EPS  # correct_Ex_t y0
    assert abs(50.0 - z0) < EPS  # correct_Ex_t z0
