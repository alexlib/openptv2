"""Tests for openptv2.calibration_import."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openptv2.algorithms.calibration import Calibration
from openptv2.calibration_import import (
    calibration_from_opencv,
    calibration_from_pycalib,
    myptv_extended_zolof_project,
    myptv_tsai_project,
    opencv_from_calibration,
    points_from_myptv_tsai,
    points_from_proptv_soloff,
    points_from_pycalib_calib,
    points_from_pyopenlpt,
    pycalib_camera_dicts,
    pycalib_project,
    pyopenlpt_project,
    read_myptv_extended_zolof,
    read_myptv_tsai,
    read_opencv_flat15,
    read_proptv_soloff,
    read_pycalib_calib,
    read_pyopenlpt_camera,
    similarity_from_correspondences,
    soloff_project,
)


@pytest.mark.unit
def test_calibration_from_opencv_roundtrip():
    """Verify calibration_from_opencv and opencv_from_calibration roundtrip."""
    fx, fy = 7000.0, 7000.0
    cx, cy = 1280.0, 1024.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    dist = np.array([1e-4, -2e-8, 0.0, 0.0, 0.0])

    rvec = np.array([0.1, -0.2, 0.3])
    tvec = np.array([100.0, -200.0, 3000.0])

    imx, imy = 2560, 2048
    pix_x = 0.005

    cal, pix_y = calibration_from_opencv(
        K, dist, rvec, tvec, imx=imx, imy=imy, pix_x=pix_x
    )
    assert isinstance(cal, Calibration)
    assert cal.int_par.cc == pytest.approx(fx * pix_x)

    # Check roundtrip
    K_rec, dist_rec, rvec_rec, tvec_rec = opencv_from_calibration(
        cal, imx=imx, imy=imy, pix_x=pix_x, pix_y=pix_y
    )
    assert np.allclose(K, K_rec, atol=1e-6)
    assert np.allclose(rvec, rvec_rec, atol=1e-6)
    assert np.allclose(tvec, tvec_rec, atol=1e-6)


@pytest.mark.unit
def test_similarity_from_correspondences():
    """Verify Kabsch alignment recovers rotation and translation."""
    rng = np.random.default_rng(123)
    pts_src = rng.uniform(-100, 100, (20, 3))

    R_true = Rotation.from_euler("xyz", [15, -20, 35], degrees=True).as_matrix()
    t_true = np.array([50.0, -30.0, 120.0])

    pts_dst = (R_true @ pts_src.T).T + t_true

    A_est, b_est, s_est = similarity_from_correspondences(pts_src, pts_dst)

    assert np.allclose(R_true, A_est, atol=1e-8)
    assert np.allclose(t_true, b_est, atol=1e-8)
    assert s_est == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Door C: proPTV Soloff
# ---------------------------------------------------------------------------

# proPTV F() exponent per coefficient index (soloff.py), the format spec.
_SOLOFF_SPEC = [
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0),
    (1, 1, 0), (1, 0, 1), (0, 1, 1), (3, 0, 0), (0, 3, 0), (2, 1, 0),
    (1, 2, 0), (1, 1, 1), (2, 0, 1), (0, 2, 1), (0, 0, 2), (1, 0, 2),
    (0, 1, 2), (0, 0, 3),
]


def _soloff_spec(xyz, a):
    X, Y, Z = xyz
    return sum(
        a[i] * X**e[0] * Y**e[1] * Z**e[2] for i, e in enumerate(_SOLOFF_SPEC)
    )


@pytest.mark.unit
def test_proptv_soloff_19_coefficients_padded_and_projected(tmp_path):
    rng = np.random.default_rng(3)
    ax = rng.normal(size=19)
    ay = rng.normal(size=19)
    def fmt(vals):
        return "\n".join(f"{float(v):.17g}" for v in vals) + "\n"
    (tmp_path / "soloff_c0x.txt").write_text(fmt(ax))
    (tmp_path / "soloff_c0y.txt").write_text(fmt(ay))

    sol = read_proptv_soloff(tmp_path / "soloff_c0x.txt")
    assert sol["n_coeff"] == 19
    assert sol["ax"].shape == (20,)
    assert sol["ax"][19] == 0.0  # trailing pad keeps indices aligned

    pt = np.array([1.5, -2.0, 0.5])
    uv = soloff_project(pt, sol["ax"], sol["ay"])
    assert uv == pytest.approx(
        [_soloff_spec(pt, sol["ax"]), _soloff_spec(pt, sol["ay"])]
    )


@pytest.mark.unit
def test_proptv_soloff_bad_count_raises(tmp_path):
    (tmp_path / "soloff_c0x.txt").write_text("\n".join(["1.0"] * 18))
    (tmp_path / "soloff_c0y.txt").write_text("\n".join(["1.0"] * 18))
    with pytest.raises(ValueError, match="19"):
        read_proptv_soloff(tmp_path / "soloff_c0x.txt")


# ---------------------------------------------------------------------------
# Door C: MyPTV Tsai
# ---------------------------------------------------------------------------

_TSAI_FIXTURE = """\
Tsai model camera
cam1
1280 1024
10.0 20.0 300.0
0.0 0.0 0.0
6000.0
5.0 -7.0
0.01 0.0 0.0 0.0 0.0
0.0 0.0 0.0 0.0 0.0
0.0 0.0 0.0 0.0 0.0
"""


@pytest.mark.unit
def test_myptv_tsai_parse_and_project(tmp_path):
    f = tmp_path / "cam1"
    f.write_text(_TSAI_FIXTURE)
    cam = read_myptv_tsai(f)
    assert cam["resolution"] == (1280, 1024)
    assert np.allclose(cam["O"], [10.0, 20.0, 300.0])
    assert cam["f"] == 6000.0
    assert cam["E"].shape == (3, 5)

    # Point O + (30,-40,600), R=I: uncorrected eta_=945, zeta_=105 px.
    # E[0,0]=0.01 alone: correction solve gives eta = 945/1.01, zeta = 105
    # (hand-derived from MyPTV's eta_zeta_from_bRinv algebra).
    uv = myptv_tsai_project(np.array([40.0, -20.0, 900.0]), cam)
    assert uv == pytest.approx([945.0 / 1.01, 105.0])


@pytest.mark.unit
def test_myptv_tsai_legacy_file_has_no_resolution(tmp_path):
    f = tmp_path / "cam1"
    f.write_text(
        "cam1\n10.0 20.0 300.0\n0.0 0.0 0.0\n6000.0\n5.0 -7.0\n"
        + "0.0 0.0 0.0 0.0 0.0\n" * 3
    )
    cam = read_myptv_tsai(f)
    assert cam["resolution"] is None
    with pytest.raises(ValueError, match="resolution"):
        myptv_tsai_project(np.zeros(3), cam)
    # ... unless the caller supplies the sensor size (--imx/--imy on the CLI)
    ref, img = points_from_myptv_tsai(
        cam, (10, 25, 20, 35, 600, 900), (3, 3, 3), imx=1280, imy=1024
    )
    assert ref.shape[0] == img.shape[0] >= 6


@pytest.mark.unit
def test_myptv_tsai_nontrivial_rotation(tmp_path):
    """Pin R = Rx @ Ry @ Rz and v = (P - O) @ R.T with all angles nonzero.

    Expected values are computed from test-local rotation matrices, not the
    implementation's helper, so a transposed R or a different composition
    order fails here.
    """
    theta = np.array([0.3, -0.2, 0.1])
    tx, ty, tz = theta
    rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
    ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]])
    rz = np.array([[np.cos(tz), -np.sin(tz), 0], [np.sin(tz), np.cos(tz), 0], [0, 0, 1]])
    R = rx @ ry @ rz

    f = tmp_path / "cam1"
    f.write_text(
        "Tsai model camera\ncam1\n1280 1024\n10.0 20.0 300.0\n"
        + " ".join(str(v) for v in theta)
        + "\n6000.0\n5.0 -7.0\n"
        + "0.0 0.0 0.0 0.0 0.0\n" * 3
    )
    cam = read_myptv_tsai(f)
    assert np.allclose(cam["R"], R)

    O = np.array([10.0, 20.0, 300.0])
    for P in (np.array([40.0, -20.0, 900.0]), np.array([-30.0, 55.0, 750.0])):
        v = (P - O) @ R.T
        a = v[2] / 6000.0
        expected = [v[0] / a + 640.0 + 5.0, v[1] / a + 512.0 - 7.0]
        assert myptv_tsai_project(P, cam) == pytest.approx(expected)


@pytest.mark.unit
def test_myptv_tsai_nine_column_cubic_correction(tmp_path):
    """9-column E: a single eta^3 term for row 0, hand-derived.

    With E[0,5]=c and everything else zero, MyPTV's linearized solve gives
    eta = eta_ - c*eta_**3 / (1 + 3*c*eta_**2), zeta = zeta_.
    """
    c = 1e-3
    E = np.zeros((3, 9))
    E[0, 5] = c
    rows = "\n".join(" ".join(str(v) for v in row) for row in E) + "\n"
    f = tmp_path / "cam1"
    f.write_text(
        "Tsai model camera\ncam1\n1280 1024\n10.0 20.0 300.0\n0.0 0.0 0.0\n"
        "6000.0\n5.0 -7.0\n" + rows
    )
    cam = read_myptv_tsai(f)
    assert cam["E"].shape == (3, 9)
    eta_, zeta_ = 945.0, 105.0  # point O + (30,-40,600), as in the 5-col test
    expected_eta = eta_ - c * eta_**3 / (1 + 3 * c * eta_**2)
    uv = myptv_tsai_project(np.array([40.0, -20.0, 900.0]), cam)
    assert uv == pytest.approx([expected_eta, zeta_])


# ---------------------------------------------------------------------------
# Door C: MyPTV extended Zolof
# ---------------------------------------------------------------------------

# Canonical 3D basis filtered by per-axis order (3,3,2) -> 19 terms.
_XCOL3D_CANONICAL = [
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0),
    (0, 0, 2), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1), (1, 2, 0),
    (1, 0, 2), (2, 1, 0), (0, 1, 2), (2, 0, 1), (0, 2, 1), (3, 0, 0),
    (0, 3, 0), (0, 0, 3),
]
# note: (0,0,3) is excluded by the oz=2 filter in the helper below


def _write_extzolof(path, a_order_line=True):
    exps = [
        t for t in _XCOL3D_CANONICAL
        if t[0] <= 3 and t[1] <= 3 and t[2] <= 2 and sum(t) <= 3
    ]
    assert len(exps) == 19
    A = np.zeros((19, 2))
    A[exps.index((0, 0, 0))] = [100.0, 200.0]
    A[exps.index((1, 0, 0)), 0] = 2.0
    A[exps.index((0, 2, 0)), 0] = -0.01
    A[exps.index((1, 1, 1)), 0] = 0.001
    A[exps.index((0, 0, 1)), 1] = -3.0
    A[exps.index((1, 1, 0)), 1] = 0.02
    lines = ["extendedZolof model camera", "camX", "variable_origin False "]
    if a_order_line:
        lines.append("A_order 3 3 2 ")
    for i in range(3):
        lines.append(f"O {i} \t {[10.0, 20.0, 30.0][i]} ")
    for i in range(19):
        for j in range(2):
            lines.append(f"A {i} {j} \t {float(A[i, j]):.17g} ")
    path.write_text("\n".join(lines) + "\n")
    return A


@pytest.mark.unit
def test_myptv_extended_zolof_parse_and_project(tmp_path):
    for with_order in (True, False):  # absent A_order -> inferred (3,3,2) from 19
        f = tmp_path / ("camX" if with_order else "camY")
        A = _write_extzolof(f, a_order_line=with_order)
        cam = read_myptv_extended_zolof(f)
        assert cam["A_order"] == (3, 3, 2)
        assert np.allclose(cam["A"], A)
        X, Y, Z = 10.0, -20.0, 5.0
        uv = myptv_extended_zolof_project(np.array([X, Y, Z]), cam)
        assert uv == pytest.approx(
            [100 + 2 * X - 0.01 * Y**2 + 0.001 * X * Y * Z,
             200 - 3 * Z + 0.02 * X * Y]
        )


# ---------------------------------------------------------------------------
# Door C: pyOpenLPT
# ---------------------------------------------------------------------------

_PYOPENLPT_PINHOLE = """\
# Camera Model: (PINHOLE/POLYNOMIAL)
PINHOLE
# Camera Calibration Error:
None
# Pose Calibration Error:
None
# Image Size: (n_row,n_col)
1024,1280
# Camera Matrix:
6000.0,0.0,640.0
0.0,-6000.0,512.0
0.0,0.0,1.0
# Distortion Coefficients:
0.1,0.0,0.0,0.0,0.0
# Rotation Vector:
0.0,0.0,0.0
# Rotation Matrix:
1.0,0.0,0.0
0.0,1.0,0.0
0.0,0.0,1.0
# Inverse of Rotation Matrix:
1.0,0.0,0.0
0.0,1.0,0.0
0.0,0.0,1.0
# Translation Vector:
0.0,0.0,500.0
# Inverse of Translation Vector:
0.0,0.0,-500.0
"""


@pytest.mark.unit
def test_pyopenlpt_pinhole_negative_fy_parse_and_project(tmp_path):
    f = tmp_path / "cam1.txt"
    f.write_text(_PYOPENLPT_PINHOLE)
    cam = read_pyopenlpt_camera(f)
    assert cam["model"] == "PINHOLE"
    assert (cam["imy"], cam["imx"]) == (1024, 1280)  # (n_row, n_col) order
    assert cam["K"][1, 1] == -6000.0  # preserved verbatim

    # norm=(0.06,-0.08), r2=0.01, k1=0.1 -> xd=0.06006, yd=-0.08008
    uv = pyopenlpt_project(np.array([30.0, -40.0, 0.0]), cam)
    assert uv == pytest.approx([0.06006 * 6000 + 640, -0.08008 * -6000 + 512])


@pytest.mark.unit
def test_pyopenlpt_polynomial_project(tmp_path):
    f = tmp_path / "cam1_poly.txt"
    f.write_text(
        "# Camera Model: (PINHOLE/POLYNOMIAL)\nPOLYNOMIAL\n"
        "# Calibration Error:\nNone\n"
        "# Image Size: (n_row,n_col)\n1024,1024\n"
        "# Reference Plane: (REF_X/REF_Y/REF_Z,coordinate,coordinate)\nREF_Z,1,5\n"
        "# Number of Coefficients:\n3\n"
        "# U_Coeff,X_Power,Y_Power,Z_Power\n10.0,0,0,0\n2.0,2,1,0\n-1.0,0,0,1\n"
        "# V_Coeff,X_Power,Y_Power,Z_Power\n20.0,0,0,0\n0.5,1,0,0\n3.0,0,1,1\n"
    )
    cam = read_pyopenlpt_camera(f)
    assert cam["model"] == "POLYNOMIAL"
    X, Y, Z = 2.0, 3.0, 4.0
    uv = pyopenlpt_project(np.array([X, Y, Z]), cam)
    assert uv == pytest.approx(
        [10 + 2 * X**2 * Y - Z, 20 + 0.5 * X + 3 * Y * Z]
    )


@pytest.mark.unit
def test_pyopenlpt_pinplate_matches_vector_snell_oracle(tmp_path):
    """PINPLATE projection vs an independent entry-point solve + vector Snell trace."""
    from scipy.optimize import least_squares

    f = tmp_path / "cam6_refract.txt"
    f.write_text(
        "# Camera Model: (PINHOLE/POLYNOMIAL)\nPINPLATE\n"
        "# Camera Calibration Error:\nNone\n# Pose Calibration Error:\nNone\n"
        "# Image Size: (n_row,n_col)\n1952,2048\n"
        "# Camera Matrix:\n9000.0,0.0,1023.5\n0.0,9000.0,975.5\n0.0,0.0,1.0\n"
        "# Distortion Coefficients:\n0.0,0.0,0.0,0.0,0.0\n"
        "# Rotation Vector:\n0.0,0.0,1.5707964\n"
        "# Rotation Matrix:\n0.0,-1.0,0.0\n1.0,0.0,0.0\n0.0,0.0,1.0\n"
        "# Inverse of Rotation Matrix:\n0.0,1.0,0.0\n-1.0,0.0,0.0\n0.0,0.0,1.0\n"
        "# Translation Vector:\n0.0,0.0,200.0\n"
        "# Inverse of Translation Vector:\n0.0,0.0,-200.0\n"
        "# Reference Point of Refractive Plate:\n0.0,0.0,-50.0\n"
        "# Normal Vector of Refractive Plate:\n0.0,0.0,1.0\n"
        "# Refractive Index Array:\n1.33,1.49,1.0\n"
        "# Width of the Refractive Plate: (mm)\n12.7\n"
        "# Projection Tolerance:\n1e-8\n"
        "# Maximum Number of Iterations for Projection:\n1000\n"
        "# Optimization Rate:\n0.3\n"
    )
    cam = read_pyopenlpt_camera(f)
    assert cam["model"] == "PINPLATE"
    assert cam["imx"] == 2048 and cam["imy"] == 1952

    # On-axis point projects to the principal point, refraction or not.
    assert pyopenlpt_project(np.zeros(3), cam) == pytest.approx([1023.5, 975.5])

    # Independent oracle: solve for the entry point on the far plane whose
    # vector-Snell-traced ray passes through the camera centre, then
    # pinhole-project the exit point.
    R, t, K = cam["R"], cam["tvec"], cam["K"]
    C = -R.T @ t
    n = cam["plane_n"]
    pt0 = cam["plane_pt"]

    def _refract(d, ratio):
        N = n if d @ n < 0 else -n
        cosi = -(d @ N)
        k = 1 - ratio**2 * (1 - cosi**2)
        return ratio * d + (ratio * cosi - np.sqrt(k)) * N

    def _oracle_uv(P):
        planes = [pt0, pt0 - n * cam["width_array"][0]]
        refr = cam["refract_array"]

        def _trace(entry):
            cur, d = P.copy(), entry - P
            d = d / np.linalg.norm(d)
            for i, pl in enumerate(planes):
                s = ((pl - cur) @ n) / (d @ n)
                cur = cur + s * d
                d = _refract(d, refr[i] / refr[i + 1])
            return cur, d

        def _resid(st):
            entry = pt0 + st[0] * np.array([1.0, 0, 0]) + st[1] * np.array([0, 1.0, 0])
            _, d = _trace(entry)
            exit_pt, _ = _trace(entry)
            v = C - exit_pt
            return v - d * (v @ d)

        sol = least_squares(_resid, x0=P[:2])
        entry = pt0 + sol.x[0] * np.array([1.0, 0, 0]) + sol.x[1] * np.array([0, 1.0, 0])
        exit_pt, _ = _trace(entry)
        Xc = R @ exit_pt + t
        return np.array([K[0, 0] * Xc[0] / Xc[2] + K[0, 2],
                         K[1, 1] * Xc[1] / Xc[2] + K[1, 2]])

    for P in (np.array([10.0, 10.0, -20.0]), np.array([25.0, -15.0, 20.0])):
        got = pyopenlpt_project(P, cam)
        assert got == pytest.approx(_oracle_uv(P), abs=1e-6)
        # refraction actually applied (differs from the air projection)
        Xc = R @ P + t
        air = np.array([K[0, 0] * Xc[0] / Xc[2] + K[0, 2],
                        K[1, 1] * Xc[1] / Xc[2] + K[1, 2]])
        assert np.abs(got - air).max() > 1.0


@pytest.mark.unit
def test_resample_filters_outside_image_and_raises_when_empty(tmp_path):
    f = tmp_path / "cam1.txt"
    f.write_text(_PYOPENLPT_PINHOLE)
    cam = read_pyopenlpt_camera(f)
    ref, img = points_from_pyopenlpt(
        cam, (-60, 60, -60, 60, -100, 100), (4, 4, 4), imx=1280, imy=1024
    )
    assert ref.shape[0] == img.shape[0] >= 6
    assert np.all((img[:, 0] >= 0) & (img[:, 0] <= 1280))
    with pytest.raises(ValueError, match="inside the image"):
        points_from_pyopenlpt(cam, (5000, 5100, 5000, 5100, 0, 100), (3, 3, 3))


@pytest.mark.unit
def test_behind_camera_points_are_nan_and_dropped(tmp_path):
    """Points behind the camera mirror into the image; they must not survive."""
    f = tmp_path / "cam1.txt"
    f.write_text(_PYOPENLPT_PINHOLE)
    cam = read_pyopenlpt_camera(f)
    # camera centre at -R.T @ tvec = (0, 0, -500); Xc z = z + 500
    assert np.isnan(pyopenlpt_project(np.array([-30.0, 40.0, -1000.0]), cam)).all()
    assert np.all(np.isfinite(pyopenlpt_project(np.array([30.0, -40.0, 0.0]), cam)))

    tf = tmp_path / "cam1"
    tf.write_text(_TSAI_FIXTURE.replace("0.01 0.0 0.0 0.0 0.0", "0.0 0.0 0.0 0.0 0.0"))
    tcam = read_myptv_tsai(tf)
    # Tsai: O=(10,20,300), R=I -> point at z=0 is behind (a = (0-300)/f < 0)
    assert np.isnan(myptv_tsai_project(np.array([40.0, -20.0, 0.0]), tcam)).all()
    assert np.all(np.isfinite(myptv_tsai_project(np.array([40.0, -20.0, 900.0]), tcam)))

    # A volume straddling the pyOpenLPT camera plane keeps only front points.
    ref, _img = points_from_pyopenlpt(
        cam, (-60, 60, -60, 60, -600, 100), (5, 5, 5), imx=1280, imy=1024
    )
    assert np.all(ref[:, 2] > -500.0)


# ---------------------------------------------------------------------------
# Door C end to end: Soloff fitted to a known camera, resampled, refit.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_proptv_soloff_resampled_refit_recovers_camera():
    from openptv2.autocalibration import calibrate_from_source
    from openptv2.calibration_registry import CalibrationPointSet
    from openptv2.calibration_seed import seed_from_dlt, seed_from_lookat
    from tests.unit.test_synthetic_calibration import make_control_par, make_targets

    cpar = make_control_par()  # 1280x1024, pix 0.012
    truth = seed_from_lookat(
        position=np.array([80.0, 30.0, -500.0]),
        target=np.zeros(3),
        focal_mm=60.0,
    )
    bounds = (-45, 45, -35, 35, -40, 40)
    from openptv2.calibration_import import volume_grid

    sample = volume_grid(bounds, (6, 6, 6))
    targets = make_targets(sample, truth, cpar)
    uv_true = np.array([[t.x, t.y] for t in targets])
    keep = (
        (uv_true[:, 0] > 20) & (uv_true[:, 0] < 1260)
        & (uv_true[:, 1] > 20) & (uv_true[:, 1] < 1004)
    )
    basis = np.prod(sample[:, None, :] ** np.array(_SOLOFF_SPEC)[None], axis=2)
    ax, *_rest = np.linalg.lstsq(basis[keep], uv_true[keep, 0], rcond=None)
    ay, *_rest = np.linalg.lstsq(basis[keep], uv_true[keep, 1], rcond=None)

    ref, img = points_from_proptv_soloff(
        ax, ay, bounds, (5, 5, 5), imx=1280, imy=1024
    )
    seed = seed_from_dlt(ref, img, cpar)
    ps = CalibrationPointSet(ref_pts=ref, img_pts=img, seed=seed)
    res = calibrate_from_source("proptv_soloff", 0, cpar, ps, presorted=True)
    assert res.rms < 1.0
    centre_err = np.linalg.norm(res.cal.get_pos() - truth.get_pos())
    assert centre_err < 10.0, f"centre error {centre_err:.2f} mm"


# ---------------------------------------------------------------------------
# import_calibration.py CLI helpers (points-finder names per package, auto)
# ---------------------------------------------------------------------------


def _load_import_script():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "import_calibration_script",
        Path(__file__).resolve().parents[2] / "scripts" / "import_calibration.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_cli_points_finder_knows_package_names(tmp_path):
    mod = _load_import_script()
    (tmp_path / "markers_c0.txt").write_text("512 512 0 0 0\n")
    (tmp_path / "markers_c1.txt").write_text("512 512 0 0 0\n")
    found = mod._find_points_files(tmp_path, 2)
    assert [f.name for f in found] == ["markers_c0.txt", "markers_c1.txt"]

    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / "markerlist_c0.txt").write_text("512 512 0 0 0\n")
    (demo / "markerlist_c1.txt").write_text("512 512 0 0 0\n")
    found = mod._find_points_files(demo, 2)
    assert [f.name for f in found] == ["markerlist_c0.txt", "markerlist_c1.txt"]

    my = tmp_path / "my"
    my.mkdir()
    (my / "cam1_cal_points").write_text("512 512 0 0 0\n")
    (my / "cam2_cal_points").write_text("512 512 0 0 0\n")
    found = mod._find_points_files(my, 2)
    assert [f.name for f in found] == ["cam1_cal_points", "cam2_cal_points"]


@pytest.mark.unit
def test_cli_proptv_finder_and_volume_parsing(tmp_path):
    mod = _load_import_script()
    for n in (0, 1):
        d = tmp_path / f"c{n}"
        d.mkdir()
        (d / f"soloff_c{n}x.txt").write_text("1.0\n" * 20)
        (d / f"soloff_c{n}y.txt").write_text("1.0\n" * 20)
    pairs = mod._find_proptv_soloff_files(tmp_path, 2)
    assert pairs[0][0] == tmp_path / "c0" / "soloff_c0x.txt"

    with pytest.raises(ValueError, match="--volume"):
        mod._parse_volume(None)
    assert mod._parse_volume("-1,1,-2,2,-3,3") == (-1.0, 1.0, -2.0, 2.0, -3.0, 3.0)
    with pytest.raises(ValueError, match="--grid"):
        mod._parse_grid("5,5")


@pytest.mark.unit
def test_cli_points_source_imports_xyxyz_with_dlt_seed(tmp_path):
    """--source points: MyPTV-style cam1_cal_points -> .ori, no --volume needed."""
    from types import SimpleNamespace

    from openptv2.calibration_import import volume_grid
    from openptv2.calibration_seed import seed_from_lookat
    from tests.unit.test_synthetic_calibration import make_control_par, make_targets

    mod = _load_import_script()
    cpar = make_control_par()
    truth = seed_from_lookat(
        position=np.array([80.0, 30.0, -500.0]), target=np.zeros(3), focal_mm=60.0
    )
    sample = volume_grid((-45, 45, -35, 35, -40, 40), (6, 6, 6))
    targets = make_targets(sample, truth, cpar)
    lines = [
        f"{t.x:.6f} {t.y:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}"
        for p, t in zip(sample, targets)
        if 0 <= t.x <= 1280 and 0 <= t.y <= 1024
    ]
    (tmp_path / "cam1_cal_points").write_text("\n".join(lines) + "\n")
    out = tmp_path / "cal_refined"
    args = SimpleNamespace(
        volume=None, grid=None, mmp=None, model_dir=None, points_dir=tmp_path,
        num_cams=1, pix=0.012, pix_y=None, out=out, imx=1280, imy=1024,
        eps=15, no_refine=False, json_path=None,
    )
    assert mod._run_package_import(args, "points") == 0
    assert (out / "cam1.ori").exists()
    assert (out / "cam1.addpar").exists()


@pytest.mark.unit
def test_cli_resolve_source_auto(tmp_path):
    mod = _load_import_script()
    (tmp_path / "cam1.txt").write_text("# Camera Model: (PINHOLE/POLYNOMIAL)\nPINHOLE\n")
    assert mod._resolve_source("auto", tmp_path) == "pyopenlpt"
    assert mod._resolve_source("pyopenlpt", tmp_path) == "pyopenlpt"

    pro = tmp_path / "pro"
    (pro / "c0").mkdir(parents=True)
    (pro / "c0" / "soloff_c0x.txt").write_text("1.0\n" * 20)
    assert mod._resolve_source("auto", pro) == "proptv"


@pytest.mark.unit
def test_cli_finders_use_one_indexing_scheme_per_directory(tmp_path):
    """1-indexed layouts must not duplicate the first camera's file."""
    mod = _load_import_script()

    # 1-indexed proPTV markers
    d = tmp_path / "markers1"
    d.mkdir()
    for n in (1, 2, 3, 4):
        (d / f"markers_c{n}.txt").write_text("512 512 0 0 0\n")
    found = mod._find_points_files(d, 4)
    assert [f.name for f in found] == [f"markers_c{n}.txt" for n in (1, 2, 3, 4)]

    # 1-indexed proPTV Soloff pairs
    d = tmp_path / "soloff1"
    d.mkdir()
    for n in (1, 2, 3, 4):
        sub = d / f"c{n}"
        sub.mkdir()
        (sub / f"soloff_c{n}x.txt").write_text("1.0\n" * 20)
        (sub / f"soloff_c{n}y.txt").write_text("1.0\n" * 20)
    pairs = mod._find_proptv_soloff_files(d, 4)
    assert [str(p[0].relative_to(d)) for p in pairs] == [
        f"c{n}/soloff_c{n}x.txt" for n in (1, 2, 3, 4)
    ]

    # 0-indexed numbered camera files
    d = tmp_path / "cam0"
    d.mkdir()
    for n in (0, 1, 2, 3):
        (d / f"cam{n}.txt").write_text("x\n")
    found = mod._find_numbered_cam_files(d, 4)
    assert [f.name for f in found] == [f"cam{n}.txt" for n in (0, 1, 2, 3)]

    # a missing middle file raises instead of reusing a neighbour
    d = tmp_path / "gap"
    d.mkdir()
    for n in (1, 2, 4):
        (d / f"markers_c{n}.txt").write_text("512 512 0 0 0\n")
    with pytest.raises(FileNotFoundError, match="no points file"):
        mod._find_points_files(d, 4)
# ---------------------------------------------------------------------------
# pycalib door (save_calib YAML/JSON)
# ---------------------------------------------------------------------------


def _pycalib_dict(K, d, R, t):
    return {
        "K": np.asarray(K, float).tolist(),
        "d": np.asarray(d, float).tolist(),
        "R": np.asarray(R, float).tolist(),
        "t": np.asarray(t, float).reshape(-1, 3, 1).tolist()
        if np.asarray(R).ndim == 3
        else np.asarray(t, float).tolist(),
    }


@pytest.mark.unit
def test_read_pycalib_batched_json_yaml_and_gz(tmp_path):
    import gzip
    import json

    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    R = np.eye(3)
    d = np.zeros(8)
    data = {
        "K": [K.tolist(), K.tolist()],
        "d": [d.tolist(), d.tolist()],
        "R": [R.tolist(), R.tolist()],
        "t": [[[0.0], [0.0], [500.0]], [[1.0], [2.0], [500.0]]],
        "reproj": 0.5,
    }
    fj = tmp_path / "ba.json"
    fj.write_text(json.dumps(data))
    parsed = read_pycalib_calib(fj)
    assert parsed["n_cameras"] == 2
    assert parsed["K"].shape == (2, 3, 3)
    assert parsed["d"].shape == (2, 8)
    assert parsed["t"].shape == (2, 3, 1)
    assert parsed["reproj"] == 0.5

    fz = tmp_path / "ba.json.gz"
    with gzip.open(fz, "wt") as fh:
        fh.write(json.dumps(data))
    assert read_pycalib_calib(fz)["n_cameras"] == 2

    fy = tmp_path / "cam1.yaml"
    fy.write_text(
        "K:\n- [600.0, 0.0, 320.0]\n- [0.0, 600.0, 240.0]\n- [0.0, 0.0, 1.0]\n"
        "R:\n- [1.0, 0.0, 0.0]\n- [0.0, 1.0, 0.0]\n- [0.0, 0.0, 1.0]\n"
        "t: [0.0, 0.0, 500.0]\n"
    )
    parsed_y = read_pycalib_calib(fy)
    assert parsed_y["n_cameras"] == 1
    assert parsed_y["d"].shape == (1, 8)  # absent d -> zeros


@pytest.mark.unit
def test_read_pycalib_intrinsics_only_and_broadcast(tmp_path):
    import json

    K = np.eye(3)
    f = tmp_path / "in.json"
    f.write_text(json.dumps({"K": [K.tolist()], "d": [np.zeros(8).tolist()]}))
    parsed = read_pycalib_calib(f)
    assert parsed["R"] is None
    with pytest.raises(ValueError, match="no R/t"):
        pycalib_camera_dicts(parsed)

    fb = tmp_path / "moving.json"
    fb.write_text(json.dumps({
        "K": [K.tolist()], "d": [np.zeros(8).tolist()],
        "R": [np.eye(3).tolist()] * 3,
        "t": [[[0.0], [0.0], [1.0]]] * 3,
    }))
    parsed_b = read_pycalib_calib(fb)
    assert parsed_b["n_cameras"] == 3  # shared K broadcast over 3 poses
    assert parsed_b["K"].shape == (3, 3, 3)


@pytest.mark.unit
def test_pycalib_project_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    rvec = np.array([0.2, -0.3, 0.1])
    R = cv2.Rodrigues(rvec)[0]
    t = np.array([[0.5], [-0.2], [3.0]])
    K = np.array([[600.0, 0, 320], [0, 590.0, 240], [0, 0, 1]])
    # rational 8-coeff with nonzero tangential terms: guards the formula
    dist = np.array([0.1, -0.02, 0.001, -0.002, 0.01, 0.001, 0.0005, 0.0])
    X = rng.normal(scale=0.5, size=(200, 3))
    X[:, 2] = np.abs(X[:, 2]) + 0.5
    uv_cv, _ = cv2.projectPoints(X, rvec, t, K, dist)
    cam = {"K": K, "d": dist, "R": R, "t": t}
    uv = pycalib_project(X, cam)
    np.testing.assert_allclose(uv, uv_cv.reshape(-1, 2), atol=1e-8)


@pytest.mark.unit
def test_pycalib_conversion_roundtrip(tmp_path):
    from openptv2.calibration_seed import seed_from_lookat

    truth = seed_from_lookat(
        position=np.array([80.0, 30.0, -500.0]), target=np.zeros(3), focal_mm=60.0
    )
    K, dist, rvec, tvec = opencv_from_calibration(
        truth, imx=1280, imy=1024, pix_x=0.012, pix_y=0.012
    )
    R = Rotation.from_rotvec(rvec).as_matrix()
    data = {
        "K": [K.tolist()],
        "d": [np.pad(dist, (0, 3)).tolist()],
        "R": [R.tolist()],
        "t": [np.asarray(tvec, float).reshape(3, 1).tolist()],
    }
    f = tmp_path / "ba.json"
    f.write_text(__import__("json").dumps(data))
    cam = pycalib_camera_dicts(read_pycalib_calib(f))[0]
    cal, _pix_y = calibration_from_pycalib(
        cam["K"], cam["d"], cam["R"], cam["t"], imx=1280, imy=1024, pix_x=0.012
    )
    np.testing.assert_allclose(cal.get_pos(), truth.get_pos(), atol=1e-6)
    assert cal.int_par.cc == pytest.approx(truth.int_par.cc, rel=1e-9)


@pytest.mark.unit
def test_pycalib_rational_resample_refine_recovers():
    from openptv2.autocalibration import calibrate_from_source
    from openptv2.calibration_registry import CalibrationPointSet
    from openptv2.calibration_seed import seed_from_dlt, seed_from_lookat
    from tests.unit.test_synthetic_calibration import make_control_par

    cpar = make_control_par()
    truth = seed_from_lookat(
        position=np.array([80.0, 30.0, -500.0]), target=np.zeros(3), focal_mm=60.0
    )
    K, _dist, rvec, tvec = opencv_from_calibration(
        truth, imx=1280, imy=1024, pix_x=0.012, pix_y=0.012
    )
    R = Rotation.from_rotvec(rvec).as_matrix()
    # rational distortion the algebraic converter rejects (nonzero k4)
    dist8 = np.array([0.05, -0.01, 0.001, -0.001, 0.0, 0.02, 0.0, 0.0])
    cam = {"K": K, "d": dist8, "R": R, "t": np.asarray(tvec, float).reshape(3, 1)}
    bounds = (-45, 45, -35, 35, -40, 40)
    ref, img = points_from_pycalib_calib(cam, bounds, (5, 5, 5), imx=1280, imy=1024)
    seed = seed_from_dlt(ref, img, cpar)
    ps = CalibrationPointSet(ref_pts=ref, img_pts=img, seed=seed)
    res = calibrate_from_source("pycalib", 0, cpar, ps, presorted=True)
    assert res.rms < 1.0
    centre_err = np.linalg.norm(res.cal.get_pos() - truth.get_pos())
    assert centre_err < 10.0, f"centre error {centre_err:.2f} mm"


@pytest.mark.unit
def test_cli_pycalib_import_direct_and_batched(tmp_path):
    import json
    from types import SimpleNamespace

    from openptv2.calibration_seed import seed_from_lookat

    mod = _load_import_script()
    truth = seed_from_lookat(
        position=np.array([80.0, 30.0, -500.0]), target=np.zeros(3), focal_mm=60.0
    )
    K, dist, rvec, tvec = opencv_from_calibration(
        truth, imx=1280, imy=1024, pix_x=0.012, pix_y=0.012
    )
    R = Rotation.from_rotvec(rvec).as_matrix()
    (tmp_path / "ba.json").write_text(json.dumps({
        "K": [K.tolist()], "d": [np.pad(dist, (0, 3)).tolist()],
        "R": [R.tolist()], "t": [np.asarray(tvec, float).reshape(3, 1).tolist()],
    }))
    out = tmp_path / "out"
    args = SimpleNamespace(
        volume=None, grid=None, mmp=None, scale=1.0, model_dir=tmp_path,
        points_dir=None, num_cams=1, pix=0.012, pix_y=None, out=out,
        imx=1280, imy=1024, eps=15, no_refine=True, json_path=None,
        glass_vec=[0, 0, 1], pixel_origin="corner", source="pycalib",
    )
    assert mod._run_pycalib_import(args) == 0
    cal = Calibration.from_file(str(out / "cam1.ori"), str(out / "cam1.addpar"))
    np.testing.assert_allclose(cal.get_pos(), truth.get_pos(), atol=1e-4)


@pytest.mark.unit
def test_cli_pycalib_percam_zero_indexed_layout(tmp_path):
    """0-indexed per-camera pycalib files must not duplicate cam1."""
    import json

    mod = _load_import_script()
    for n, cx in ((0, 320.0), (1, 321.0)):
        (tmp_path / f"cam{n}.json").write_text(json.dumps({
            "K": [[600.0, 0, cx], [0, 600.0, 240], [0, 0, 1]],
            "R": np.eye(3).tolist(),
            "t": [0.0, 0.0, 500.0],
        }))
    cams, eff = mod._load_pycalib_cameras(tmp_path, 2)
    assert eff == 2
    assert [c["K"][0, 2] for c in cams] == [320.0, 321.0]

