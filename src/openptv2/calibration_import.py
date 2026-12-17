"""Foreign-calibration import — OpenCV / points-file / package-model doors.

No ``cv2`` here.  ``scipy.spatial.transform.Rotation`` is allowed (SciPy is
already a core dependency).  Primitives ``angles_from_dm`` /
``exterior_from_rotation`` are imported from ``calibration_seed`` — that module
is the canonical owner (hub plan Part 2 S1.1).

Verified facts live in ``docs/plans/2026-08-30-calibration-hub-multi-source.md``
and ``…-plate-rig-dots-plate-pipeline.md`` — do not re-derive.

The package-model door (proPTV Soloff, MyPTV Tsai/extended-Zolof, pyOpenLPT
pinhole/polynomial/refractive-pinhole, pycalib YAML/JSON) follows the hub plan's governing idea:
land on measurements, then let openptv2 fit its own model.  Those foreign
models have no exterior orientation in openptv2's terms (the polynomial ones
have none at all), so they are *evaluated* on a grid over the measurement
volume the user supplies — regenerating ordinary ``(XYZ, uv)`` point pairs —
which then go through the usual DLT seed + presorted bundle adjustment.
Resampled points are only valid inside the volume the foreign model was
fitted on; the caller must supply that volume.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from openptv2.algorithms.calibration import (
    AddedPar,
    Calibration,
    Glass,
    Interior,
    MmLut,
)
from openptv2.calibration_seed import exterior_from_rotation

# ---------------------------------------------------------------------------
# B door: OpenCV → openPTV
# ---------------------------------------------------------------------------


def calibration_from_opencv(
    K: Any,
    dist: Any,
    rvec: Any,
    tvec: Any,
    *,
    imx: int,
    imy: int,
    pix_x: float,
    pix_y: float | None = None,
    glass_vec: tuple[float, float, float] = (0.0, 0.0, 1.0),
    pixel_origin: str = "corner",
    n1: float = 1.0,
    n2: float = 1.0,
    n3: float = 1.0,
    d: float = 1.0,
) -> tuple[Calibration, float]:
    """Convert an OpenCV calibration to openPTV's ``.ori``/``.addpar`` model.

    ``K`` is 3×3, ``dist`` is OpenCV order ``(k1,k2,p1,p2[,k3[,k4..]])`` of
    length 4, 5, 8, 12 or 14 (first five used; raise naming ``k4`` etc. when
    unsupported terms are non-zero).  ``rvec`` / ``tvec`` are 3-vectors (world
    → camera as OpenCV ``[R|t]``).  Returns ``(Calibration, pix_y_used)``.

    ``pixel_origin``: ``"corner"`` (no shift, COLMAP/Metashape/openPTV) or
    ``"centre"`` (+0.5 px on ``cx, cy`` — OpenCV/Kalibr integer-at-centre
    convention).  The 0.5 px question appears as a constant bias in the
    residual field (hub Step 7).

    Glass defaults to air ``1/1/1/1`` with a unit vector along ``+Z``; inert
    while ``n1==n2==n3`` but must be non-zero unless you want the pinhole
    short-circuit at ``imgcoord.py:196``.
    """
    K_a = np.asarray(K, float)
    if K_a.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K_a.shape}")
    fx = float(K_a[0, 0])
    fy = float(K_a[1, 1])
    cx = float(K_a[0, 2])
    cy = float(K_a[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError(f"fx/fy must be >0, got fx={fx} fy={fy}")
    if pixel_origin == "centre":
        cx = cx + 0.5
        cy = cy + 0.5
    elif pixel_origin != "corner":
        raise ValueError("pixel_origin must be 'corner' or 'centre'")

    dist_a = np.asarray(dist, float).ravel() if dist is not None else np.zeros(5)
    if dist_a.size not in (4, 5, 8, 12, 14):
        raise ValueError(f"dist length must be 4/5/8/12/14, got {dist_a.size}")
    # Pad to 5 for uniform indexing, but check trailing unsupported terms first
    names_extra = ["k4", "k5", "k6", "s1", "s2", "s3", "s4", "taux", "tauy"]
    # dist layout for OpenCV extended: k1,k2,p1,p2,k3,k4,k5,k6,s1..s4,taux,tauy
    # For len 8: k1,k2,p1,p2,k3,k4,k5,k6 ; len12 adds s1..s4 ; len14 adds taux/tauy
    full_extra = dist_a[5:] if dist_a.size > 5 else np.array([])
    # Check in order, naming the first non-zero
    for idx, val in enumerate(full_extra):
        if abs(float(val)) > 1e-12:
            # Map index to name
            if dist_a.size == 8:
                nm = ["k4", "k5", "k6"][idx] if idx < 3 else f"extra[{idx}]"
            elif dist_a.size == 12:
                if idx < 3:
                    nm = ["k4", "k5", "k6"][idx]
                else:
                    nm = ["s1", "s2", "s3", "s4"][idx - 3]
            elif dist_a.size == 14:
                if idx < 3:
                    nm = ["k4", "k5", "k6"][idx]
                elif idx < 7:
                    nm = ["s1", "s2", "s3", "s4"][idx - 3]
                else:
                    nm = ["taux", "tauy"][idx - 7]
            else:
                nm = names_extra[idx] if idx < len(names_extra) else f"extra[{idx}]"
            raise ValueError(
                f"dist {nm}={val} non-zero — openPTV has no representation; "
                "use door C (resample the foreign model on a grid)"
            )
    # First five (pad missing k3 as 0)
    k1_cv = float(dist_a[0]) if dist_a.size >= 1 else 0.0
    k2_cv = float(dist_a[1]) if dist_a.size >= 2 else 0.0
    p1_cv = float(dist_a[2]) if dist_a.size >= 3 else 0.0
    p2_cv = float(dist_a[3]) if dist_a.size >= 4 else 0.0
    k3_cv = float(dist_a[4]) if dist_a.size >= 5 else 0.0

    rvec_a = np.asarray(rvec, float).ravel()
    tvec_a = np.asarray(tvec, float).ravel()
    if rvec_a.size != 3 or tvec_a.size != 3:
        raise ValueError(
            f"rvec/tvec must be length-3, got {rvec_a.shape} / {tvec_a.shape}"
        )

    # Verified block (hub 108)
    S = np.diag([1.0, -1.0, -1.0])
    R_cv = Rotation.from_rotvec(rvec_a).as_matrix()  # world → camera
    C = -R_cv.T @ tvec_a  # camera centre → ext.x0,y0,z0 [mm]
    dm = R_cv.T @ S  # S on RIGHT

    if pix_x is None or float(pix_x) <= 0:
        raise ValueError(f"pix_x must be >0, got {pix_x}")
    pix_x_f = float(pix_x)
    cc = float(fx * pix_x_f)
    if pix_y is not None:
        pix_y_f = float(pix_y)
        # Consistency check: fx*pix_x ~ fy*pix_y up to cc tolerance
        if abs(cc - float(fy * pix_y_f)) > 1e-6 * max(abs(cc), 1.0):
            # Not an error — just use provided pix_y and keep cc from fx/pix_x;
            # fy will be slightly inconsistent (anisotropy not representable in scx)
            pass
    else:
        pix_y_f = cc / float(fy)

    xh = (cx - imx / 2.0) * pix_x_f
    yh = (imy / 2.0 - cy) * pix_y_f  # sign flip: openPTV y UP

    # Distortion scaling: OpenCV r is normalised, openPTV r is mm
    k1 = k1_cv / (cc**2) if cc != 0 else 0.0
    k2 = k2_cv / (cc**4) if cc != 0 else 0.0
    k3 = k3_cv / (cc**6) if cc != 0 else 0.0
    # p1/p2 swap + sign (hub 124)
    p1 = p2_cv / cc if cc != 0 else 0.0
    p2 = -p1_cv / cc if cc != 0 else 0.0
    scx, she = 1.0, 0.0

    ext = exterior_from_rotation(C, dm)
    int_par = Interior(xh=float(xh), yh=float(yh), cc=float(cc))
    # Glass
    gv = np.asarray(glass_vec, float).ravel()
    if gv.shape != (3,):
        raise ValueError(f"glass_vec must be length-3, got {gv.shape}")
    n = float(np.linalg.norm(gv))
    if n < 1e-12:
        raise ValueError("glass_vec must be non-zero")
    gv = gv / n
    glass = Glass(
        vec_x=float(gv[0]),
        vec_y=float(gv[1]),
        vec_z=float(gv[2]),
        n1=float(n1),
        n2=float(n2),
        n3=float(n3),
        d=float(d),
    )
    ap = AddedPar(
        k1=float(k1),
        k2=float(k2),
        k3=float(k3),
        p1=float(p1),
        p2=float(p2),
        scx=float(scx),
        she=float(she),
    )
    cal = Calibration(
        ext_par=ext, int_par=int_par, glass_par=glass, added_par=ap, mmlut=MmLut()
    )
    return cal, float(pix_y_f)


def opencv_from_calibration(
    cal: Calibration,
    *,
    imx: int,
    imy: int,
    pix_x: float,
    pix_y: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of :func:`calibration_from_opencv`. Returns (K, dist, rvec, tvec).

    Uses the same verified relations; round-trip must reproduce projections
    within 1e-9 px when xh=yh=0 and distortion is modest.
    """
    pix_x_f = float(pix_x)
    pix_y_f = float(pix_y)
    cc = float(cal.int_par.cc)
    xh = float(cal.int_par.xh)
    yh = float(cal.int_par.yh)
    # K
    fx = cc / pix_x_f
    fy = cc / pix_y_f
    cx = xh / pix_x_f + imx / 2.0
    cy = imy / 2.0 - yh / pix_y_f
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=float)
    # dist
    k1_cv = float(cal.added_par.k1) * (cc**2)
    k2_cv = float(cal.added_par.k2) * (cc**4)
    k3_cv = float(cal.added_par.k3) * (cc**6)
    # inverse of p swap: p1 = p2_cv/cc, p2 = -p1_cv/cc  →  p2_cv = p1*cc, p1_cv = -p2*cc
    p1_cv = -float(cal.added_par.p2) * cc
    p2_cv = float(cal.added_par.p1) * cc
    dist = np.array([k1_cv, k2_cv, p1_cv, p2_cv, k3_cv], dtype=float)
    # R/t from ext
    C = np.array([float(cal.ext_par.x0), float(cal.ext_par.y0), float(cal.ext_par.z0)])
    dm = np.array(cal.ext_par.dm, float)  # camera→world
    S = np.diag([1.0, -1.0, -1.0])
    # dm = R_cv.T @ S  →  R_cv.T = dm @ S  (S involutory)  →  R_cv = (dm @ S).T
    R_cv = (dm @ S).T
    tvec = -R_cv @ C
    rvec = Rotation.from_matrix(R_cv).as_rotvec()
    return K, dist, rvec, tvec


# ---------------------------------------------------------------------------
# A door: universal 5-column points file  →  (img_pts, ref_pts)
# ---------------------------------------------------------------------------


def read_xyXYZ(
    path: str | Path, *, delimiter: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Read the universal 5-column point file → (img_pts (n,2), ref_pts (n,3)).

    Covers proPTV ``markers_cN.txt``, MyPTV ``camN_cal_points``,
    ``Multiview-Calibration`` ``cN_xyXYZ.txt`` and DaVis plate exports — all
    the same ``x y X Y Z``, differing only in separator and header.

    Accepts whitespace **or** comma separation (retries with ``delimiter=","``),
    skips ``#`` comment lines, tolerates an optional 6th column (MyPTV PR#67
    view index).  Raises naming the file/line on ``<5`` columns.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"points file not found: {p}")
    # Try whitespace first, then comma
    for delim, label in [(None, "whitespace"), (",", "comma")]:
        try:
            arr = np.genfromtxt(str(p), comments="#", delimiter=delim, dtype=float)
        except Exception:
            continue
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] < 5:
            # Retry with other delimiter before giving up
            continue
        if arr.shape[1] >= 5:
            # valid — return 5-col slice (ignore 6th if present)
            img = arr[:, :2]
            ref = arr[:, 2:5]
            return np.asarray(img, float), np.asarray(ref, float)
    # Fallback: manual line parse to provide a nicer error naming the line
    with p.open() as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 5:
                raise ValueError(
                    f"{p}:{lineno}: need ≥5 columns x y X Y Z, got {len(parts)}: {line.strip()!r}"
                )
            break
    # If we got here with no 5-col success, raise with context
    raise ValueError(
        f"{p}: could not parse as 5-column x y X Y Z (tried whitespace and comma)"
    )


def read_opencv_flat15(path: str | Path) -> dict:
    """Read a ``calib_cN.txt``: 15 floats, one per line.

    Layout (from Multiview-Calibration's own extract_calibration.py):
        [0:3]  rvec  [3:6]  tvec  [6] fx [7] fy [8] cx [9] cy [10:15] dist=k1,k2,p1,p2,k3
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"opencv flat15 file not found: {p}")
    vals = []
    with p.open() as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            # allow lines with multiple numbers as well
            for tok in s.replace(",", " ").split():
                vals.append(float(tok))
    if len(vals) != 15:
        raise ValueError(f"{p}: expected 15 floats, got {len(vals)}")
    arr = np.asarray(vals, float)
    return {
        "rvec": arr[0:3],
        "tvec": arr[3:6],
        "fx": float(arr[6]),
        "fy": float(arr[7]),
        "cx": float(arr[8]),
        "cy": float(arr[9]),
        "dist": arr[10:15],  # k1,k2,p1,p2,k3
    }


# ---------------------------------------------------------------------------
# C door: foreign package models (proPTV / MyPTV / pyOpenLPT) -> resampled
# (XYZ, uv) point pairs.  Readers parse the on-disk formats those packages
# write; projectors reproduce each package's own forward projection
# (lab XYZ -> pixel uv) so the pairs fed to openptv2 are the pairs the
# foreign package itself would produce.  No algebraic conversion of the
# foreign model is attempted: polynomial models have no camera centre or
# rotation to convert, and the pinhole ones use conventions (negative fy,
# pixel-unit focal length, correction polynomials in absolute pixels) that
# resampling sidesteps entirely.
# ---------------------------------------------------------------------------


def _floats_from_text(text: str) -> list[float]:
    return [float(v) for v in re.split(r"[\s,]+", text.strip()) if v]


def _as_point_rows(xyz: Any) -> tuple[np.ndarray, bool]:
    """Return ``(rows (n,3), was_single)`` for a point or point set."""
    arr = np.asarray(xyz, float)
    if arr.shape == (3,):
        return arr[None, :], True
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr, False
    raise ValueError(f"expected point shape (3,) or (n,3), got {arr.shape}")


def _monomial_basis(rows: np.ndarray, exponents: Any) -> np.ndarray:
    """``(n,3)`` points x ``(m,3)`` exponent triples -> ``(n,m)`` monomials."""
    exps = np.asarray(exponents, float)
    return np.prod(rows[:, None, :] ** exps[None, :, :], axis=2)


def _finish_rows(uv_rows: np.ndarray, was_single: bool) -> np.ndarray:
    return uv_rows[0] if was_single else uv_rows


# --- proPTV Soloff -----------------------------------------------------------

# Exponent triple per coefficient index, in proPTV's ``F`` term order
# (``code/main/functions/soloff.py``): a[16] is Z^2 and a[19] is Z^3, which
# is why the Z terms are not in positional order in the expression.
_SOLOFF_EXPONENTS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),  # 0 const
    (1, 0, 0),  # 1 X
    (0, 1, 0),  # 2 Y
    (0, 0, 1),  # 3 Z
    (2, 0, 0),  # 4 X^2
    (0, 2, 0),  # 5 Y^2
    (1, 1, 0),  # 6 XY
    (1, 0, 1),  # 7 XZ
    (0, 1, 1),  # 8 YZ
    (3, 0, 0),  # 9 X^3
    (0, 3, 0),  # 10 Y^3
    (2, 1, 0),  # 11 X^2 Y
    (1, 2, 0),  # 12 X Y^2
    (1, 1, 1),  # 13 XYZ
    (2, 0, 1),  # 14 X^2 Z
    (0, 2, 1),  # 15 Y^2 Z
    (0, 0, 2),  # 16 Z^2
    (1, 0, 2),  # 17 X Z^2
    (0, 1, 2),  # 18 Y Z^2
    (0, 0, 3),  # 19 Z^3 (v1.1 only)
)


def _pad_soloff_coeffs(coeffs: Any, path: str | Path) -> np.ndarray:
    arr = np.asarray(coeffs, float).ravel()
    if arr.size == 19:
        # proPTV v1.0 files carry 19 coefficients (no Z^3 term); the missing
        # a[19] is last in file order, so a trailing zero pad keeps every
        # other index aligned (hub plan Step 8 trap: count before interpreting).
        return np.concatenate([arr, [0.0]])
    if arr.size == 20:
        return arr
    raise ValueError(
        f"{path}: expected 19 (proPTV v1.0) or 20 (v1.1) Soloff coefficients, "
        f"got {arr.size}"
    )


def read_proptv_soloff(
    x_path: str | Path, y_path: str | Path | None = None
) -> dict[str, Any]:
    """Read a proPTV Soloff pair ``soloff_c{N}x.txt`` / ``soloff_c{N}y.txt``.

    One float per line.  19-line (v1.0) files are zero-padded to the 20
    coefficients the current evaluator expects; any other count raises.
    Returns ``{"ax", "ay", "n_coeff"}`` with ``ax``/``ay`` always length 20.
    """
    xp = Path(x_path)
    if y_path is None:
        yp = xp.with_name(xp.name.replace("x.txt", "y.txt"))
        if yp.name == xp.name or not yp.exists():
            raise ValueError(
                f"{xp}: cannot derive the y file name; pass y_path explicitly"
            )
        y_path = yp
    if not xp.exists():
        raise FileNotFoundError(f"proPTV Soloff x file not found: {xp}")
    yp = Path(y_path)
    if not yp.exists():
        raise FileNotFoundError(f"proPTV Soloff y file not found: {yp}")
    ax_raw = _floats_from_text(xp.read_text())
    ay_raw = _floats_from_text(yp.read_text())
    if len(ax_raw) != len(ay_raw):
        raise ValueError(
            f"{xp} / {yp}: x/y coefficient counts differ "
            f"({len(ax_raw)} vs {len(ay_raw)})"
        )
    ax = _pad_soloff_coeffs(ax_raw, xp)
    ay = _pad_soloff_coeffs(ay_raw, yp)
    return {"ax": ax, "ay": ay, "n_coeff": len(ax_raw)}


def soloff_project(xyz: Any, ax: Any, ay: Any) -> np.ndarray:
    """proPTV Soloff forward projection ``F(XYZ, a)`` for x and y."""
    rows, single = _as_point_rows(xyz)
    ax20 = _pad_soloff_coeffs(ax, "<ax>")
    ay20 = _pad_soloff_coeffs(ay, "<ay>")
    basis = _monomial_basis(rows, _SOLOFF_EXPONENTS)
    return _finish_rows(np.column_stack([basis @ ax20, basis @ ay20]), single)


# --- MyPTV Tsai --------------------------------------------------------------


def myptv_tsai_rotation(theta: Any) -> np.ndarray:
    """MyPTV Tsai rotation ``R = Rx @ Ry @ Rz`` from its ``theta`` angles."""
    tx, ty, tz = (float(v) for v in np.asarray(theta, float).ravel())
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(tx), -np.sin(tx)], [0.0, np.sin(tx), np.cos(tx)]]
    )
    ry = np.array(
        [[np.cos(ty), 0.0, np.sin(ty)], [0.0, 1.0, 0.0], [-np.sin(ty), 0.0, np.cos(ty)]]
    )
    rz = np.array(
        [[np.cos(tz), -np.sin(tz), 0.0], [np.sin(tz), np.cos(tz), 0.0], [0.0, 0.0, 1.0]]
    )
    return np.asarray(rx @ ry @ rz, dtype=float)


def read_myptv_tsai(path: str | Path) -> dict[str, Any]:
    """Read a MyPTV Tsai camera file (``TsaiModel/camera.py:save`` format).

    Positional text: model tag, name, resolution ``(imx, imy)``, centre
    ``O``, angles ``theta``, focal length ``f`` (**pixels**), principal-point
    offsets ``xh yh`` (pixels), then the 3-row correction matrix ``E``
    (5 or 9 columns).  Pre-universal legacy files omit the tag/resolution
    lines and start at the name; those parse with ``resolution=None`` and
    can only be projected when the caller supplies a sensor size (see
    :func:`points_from_myptv_tsai`).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MyPTV Tsai camera file not found: {p}")
    lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]

    def _nums(idx: int, count: int) -> np.ndarray:
        if idx >= len(lines):
            raise ValueError(f"{p}: unexpected end of file at line {idx + 1}")
        vals = _floats_from_text(lines[idx])
        if len(vals) != count:
            raise ValueError(
                f"{p}:{idx + 1}: expected {count} numbers, got {vals!r}"
            )
        return np.asarray(vals, float)

    if lines and "tsai" in lines[0].lower():
        name = lines[1] if len(lines) > 1 else ""
        res = _nums(2, 2)
        resolution = (int(round(res[0])), int(round(res[1])))
        i = 3
    else:
        name = lines[0] if lines else ""
        resolution = None
        i = 1
    centre = _nums(i, 3)
    theta = _nums(i + 1, 3)
    fvals = _nums(i + 2, 1)
    xh_yh = _nums(i + 3, 2)
    e_rows = [_nums(i + 4 + r, len(_floats_from_text(lines[i + 4 + r])))
              if i + 4 + r < len(lines) else None for r in range(3)]
    if any(r is None for r in e_rows) or len(lines) != i + 7:
        raise ValueError(
            f"{p}: expected exactly 3 correction rows after the header fields"
        )
    E = np.vstack(e_rows)  # type: ignore[arg-type]
    if E.shape[1] not in (5, 9):
        raise ValueError(f"{p}: correction matrix E must have 5 or 9 columns, got {E.shape}")
    return {
        "name": name,
        "resolution": resolution,
        "O": centre,
        "theta": theta,
        "R": myptv_tsai_rotation(theta),
        "f": float(fvals[0]),
        "xh": float(xh_yh[0]),
        "yh": float(xh_yh[1]),
        "E": E,
    }


def myptv_tsai_project(xyz: Any, cam: dict[str, Any]) -> np.ndarray:
    """MyPTV Tsai forward projection, correction term included.

    Reproduces ``camera_Tsai.projection`` exactly, including its linearized
    correction solve in *absolute* pixel coordinates (the basis there is
    ``[eta_, zeta_, eta_^2, zeta_^2, eta_*zeta_]`` on the uncorrected
    absolute pixels, not on centred ones).  Points behind the camera
    (``a <= 0``) return NaN rows.
    """
    rows, single = _as_point_rows(xyz)
    resolution = cam.get("resolution")
    if resolution is None:
        raise ValueError(
            "MyPTV Tsai camera has no resolution (legacy file); "
            "projection needs the sensor size — pass --imx/--imy or "
            "re-save it with current MyPTV"
        )
    centre = np.asarray(cam["O"], float)
    R = np.asarray(cam.get("R", myptv_tsai_rotation(cam["theta"])), float)
    E = np.asarray(cam["E"], float)
    f = float(cam["f"])
    v = (rows - centre) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        a = v[:, 2] / f
        eta_ = v[:, 0] / a + resolution[0] / 2.0 + float(cam["xh"])
        zeta_ = v[:, 1] / a + resolution[1] / 2.0 + float(cam["yh"])
    if E.shape[1] == 5:
        Z = np.column_stack(
            [eta_, zeta_, eta_**2, zeta_**2, eta_ * zeta_]
        )
        e = Z @ E.T
        d_eta = np.column_stack(
            [E[r, 0] + 2 * E[r, 2] * eta_ + E[r, 4] * zeta_ for r in range(2)]
        )
        d_zeta = np.column_stack(
            [E[r, 1] + 2 * E[r, 3] * zeta_ + E[r, 4] * eta_ for r in range(2)]
        )
    elif E.shape[1] == 9:
        Z = np.column_stack(
            [
                eta_, zeta_, eta_**2, zeta_**2, eta_ * zeta_,
                eta_**3, eta_**2 * zeta_, eta_ * zeta_**2, zeta_**3,
            ]
        )
        e = Z @ E.T
        d_eta = np.column_stack(
            [
                E[r, 0] + 2 * E[r, 2] * eta_ + E[r, 4] * zeta_
                + 3 * E[r, 5] * eta_**2 + 2 * E[r, 6] * eta_ * zeta_
                + E[r, 7] * zeta_**2
                for r in range(2)
            ]
        )
        d_zeta = np.column_stack(
            [
                E[r, 1] + 2 * E[r, 3] * zeta_ + E[r, 4] * eta_
                + E[r, 6] * eta_**2 + 2 * E[r, 7] * eta_ * zeta_
                + 3 * E[r, 8] * zeta_**2
                for r in range(2)
            ]
        )
    else:
        raise ValueError(f"MyPTV Tsai E must have 5 or 9 columns, got {E.shape}")
    A11 = 1.0 + d_eta[:, 0]
    A12 = d_zeta[:, 0]
    A21 = d_eta[:, 1]
    A22 = 1.0 + d_zeta[:, 1]
    rhs1 = eta_ * A11 + zeta_ * A12 - e[:, 0]
    rhs2 = zeta_ * A22 + eta_ * A21 - e[:, 1]
    det = A11 * A22 - A12 * A21
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = (A22 * rhs1 - A12 * rhs2) / det
        zeta = (-A21 * rhs1 + A11 * rhs2) / det
    uv = np.column_stack([eta, zeta])
    # Points behind the camera (a <= 0) mirror to finite in-image pixels;
    # they are not observations. NaN so resampling drops them.
    uv[a <= 0] = np.nan
    return _finish_rows(uv, single)


# --- MyPTV extended Zolof ----------------------------------------------------

# Canonical 3D basis order (MyPTV ``_XCOL3D_CANONICAL``); a per-axis order
# triple selects a filter of this list, preserving relative order.
_MYPTV_XCOL3D_CANONICAL: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (0, 2, 0), (0, 0, 2),
    (1, 1, 0), (0, 1, 1), (1, 0, 1),
    (1, 1, 1),
    (1, 2, 0), (1, 0, 2), (2, 1, 0), (0, 1, 2), (2, 0, 1), (0, 2, 1),
    (3, 0, 0), (0, 3, 0),
    (0, 0, 3),
)


def _myptv_xcol3d_exponents(a_order: Any) -> list[tuple[int, int, int]]:
    ox, oy, oz = (int(v) for v in a_order)
    for v, nm in zip((ox, oy, oz), "XYZ"):
        if not 1 <= v <= 3:
            raise ValueError(f"MyPTV extended-Zolof order must be 1..3, got {nm}={v}")
    return [
        t for t in _MYPTV_XCOL3D_CANONICAL
        if t[0] <= ox and t[1] <= oy and t[2] <= oz and sum(t) <= 3
    ]


def _myptv_a_order_from_n_terms(n: int) -> tuple[int, int, int]:
    inferred = {17: (2, 2, 2), 19: (3, 3, 2), 20: (3, 3, 3)}
    if n not in inferred:
        raise ValueError(
            f"cannot infer MyPTV extended-Zolof [A] order from {n} terms; "
            "the camera file should record A_order"
        )
    return inferred[n]


def read_myptv_extended_zolof(path: str | Path) -> dict[str, Any]:
    """Read a MyPTV extended-Zolof camera file (keyed ``O/A/B i j`` lines).

    Only the forward polynomial ``A`` (and its basis order, from the
    ``A_order`` line when present, else inferred from the term count) is
    needed to resample the model; ``B``/``C``/origin blocks are parsed when
    present and carried through, but do not affect the forward projection.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MyPTV extended-Zolof camera file not found: {p}")
    token_lines = [
        ln.strip().split()
        for ln in p.read_text().splitlines()
        if ln.strip()
    ]
    if not token_lines or token_lines[0][0] != "extendedZolof":
        raise ValueError(f"{p}: not an extendedZolof camera file")
    name = " ".join(token_lines[1]) if len(token_lines) > 1 else ""

    def _keyed(tag: str) -> dict[tuple[int, ...], float]:
        out: dict[tuple[int, ...], float] = {}
        for toks in token_lines:
            if toks and toks[0] == tag:
                idx = tuple(int(t) for t in toks[1:-1])
                out[idx] = float(toks[-1])
        return out

    def _matrix(tag: str) -> np.ndarray | None:
        entries = _keyed(tag)
        if not entries:
            return None
        shape = tuple(max(k[d] for k in entries) + 1 for d in range(2))
        mat = np.zeros(shape)
        for (i, j), val in entries.items():
            mat[i, j] = val
        return mat

    O_entries = _keyed("O")
    if len(O_entries) != 3:
        raise ValueError(f"{p}: expected 3 O entries, got {len(O_entries)}")
    centre = np.array([O_entries[(i,)] for i in range(3)])
    A = _matrix("A")
    if A is None or A.shape[1] != 2:
        raise ValueError(f"{p}: expected an A matrix with 2 columns (u, v)")
    a_order_lines = [t for t in token_lines if t and t[0] == "A_order"]
    if a_order_lines:
        a_order = tuple(int(v) for v in a_order_lines[0][1:4])
    else:
        a_order = _myptv_a_order_from_n_terms(A.shape[0])
    n_expected = len(_myptv_xcol3d_exponents(a_order))
    if A.shape[0] != n_expected:
        raise ValueError(
            f"{p}: [A] has {A.shape[0]} terms but order {a_order} "
            f"defines {n_expected}"
        )
    vo_lines = [t for t in token_lines if t and t[0] == "variable_origin"]
    cam: dict[str, Any] = {
        "name": name,
        "O": centre,
        "A": A,
        "B": _matrix("B"),
        "A_order": a_order,
        "variable_origin": bool(vo_lines and vo_lines[0][-1] == "True"),
    }
    C = _matrix("C")
    if C is not None:
        cam["C"] = C
    return cam


def myptv_extended_zolof_project(xyz: Any, cam: dict[str, Any]) -> np.ndarray:
    """MyPTV extended-Zolof forward projection ``basis(XYZ) @ A``."""
    rows, single = _as_point_rows(xyz)
    A = np.asarray(cam["A"], float)
    exponents = _myptv_xcol3d_exponents(cam.get("A_order", _myptv_a_order_from_n_terms(A.shape[0])))
    if A.shape[0] != len(exponents):
        raise ValueError(
            f"[A] has {A.shape[0]} terms but the basis defines {len(exponents)}"
        )
    basis = _monomial_basis(rows, exponents)
    return _finish_rows(basis @ A, single)


# --- pyOpenLPT ----------------------------------------------------------------


def _pyopenlpt_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            current = line.lstrip("#").strip()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return sections


def read_pyopenlpt_camera(path: str | Path) -> dict[str, Any]:
    """Read a pyOpenLPT camera file (``PINHOLE`` / ``POLYNOMIAL`` / ``PINPLATE``).

    Sectioned text (``# Camera Matrix:`` …).  ``# Image Size:`` is
    ``(n_row, n_col)`` — i.e. ``(imy, imx)`` — unlike MyPTV Tsai's
    ``(imx, imy)`` resolution.  PINHOLE/PINPLATE carry OpenCV-style
    ``K``/distortion/``rvec``/``R``/``tvec`` (note: shipped files have a
    *negative* ``fy``; it is preserved verbatim and handled by resampling,
    not by algebraic conversion).  PINPLATE adds the refractive plane
    point/normal, index array (farthest→nearest) and plate widths.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"pyOpenLPT camera file not found: {p}")
    text = p.read_text()
    sections = _pyopenlpt_sections(text)

    def _find(pred: Callable[[str], bool]) -> list[str] | None:
        for header, vals in sections.items():
            if pred(header.lower()):
                return vals
        return None

    def _floats(vals: list[str] | None) -> np.ndarray:
        if not vals:
            return np.empty(0)
        out: list[float] = []
        for ln in vals:
            out.extend(_floats_from_text(ln))
        return np.asarray(out, float)

    def _matrix3(header_pred: Callable[[str], bool]) -> np.ndarray | None:
        vals = _find(header_pred)
        if not vals or len(vals) < 3:
            return None
        rows = []
        for ln in vals[:3]:
            row = _floats_from_text(ln)
            if len(row) != 3:
                return None
            rows.append(row)
        return np.asarray(rows, float)

    model_vals = _find(lambda h: "camera model" in h)
    model = model_vals[0].strip().upper() if model_vals else ""
    if model not in ("PINHOLE", "POLYNOMIAL", "PINPLATE"):
        if _find(lambda h: h.startswith("u_coeff")) is not None:
            model = "POLYNOMIAL"
        elif _find(lambda h: "refractive index array" in h) is not None:
            model = "PINPLATE"
        elif model_vals:
            raise ValueError(f"{p}: unknown pyOpenLPT camera model {model!r}")
        else:
            model = "PINHOLE"

    size_vals = _find(lambda h: h.startswith("image size"))
    if not size_vals:
        raise ValueError(f"{p}: missing '# Image Size:' section")
    size = _floats_from_text(size_vals[0])
    if len(size) != 2:
        raise ValueError(f"{p}: image size must be (n_row,n_col), got {size_vals[0]!r}")
    n_row, n_col = int(round(size[0])), int(round(size[1]))

    cam: dict[str, Any] = {"model": model, "imx": n_col, "imy": n_row,
                           "n_row": n_row, "n_col": n_col}

    if model in ("PINHOLE", "PINPLATE"):
        K = _matrix3(lambda h: h.startswith("camera matrix"))
        if K is None:
            raise ValueError(f"{p}: missing/invalid '# Camera Matrix:' section")
        R = _matrix3(lambda h: h.startswith("rotation matrix"))
        rvec_vals = _find(lambda h: h.startswith("rotation vector"))
        rvec = _floats(rvec_vals) if rvec_vals else np.empty(0)
        if R is None:
            if rvec.size != 3:
                raise ValueError(f"{p}: PINHOLE needs Rotation Matrix or Rotation Vector")
            R = Rotation.from_rotvec(rvec).as_matrix()
        t_vals = _find(lambda h: h.startswith("translation vector"))
        tvec = _floats(t_vals) if t_vals else np.empty(0)
        t_inv_vals = _find(lambda h: h.startswith("inverse of translation"))
        tvec_inv = _floats(t_inv_vals) if t_inv_vals else np.empty(0)
        if tvec.size != 3:
            if tvec_inv.size == 3:
                tvec = -R.T @ tvec_inv
            else:
                raise ValueError(f"{p}: PINHOLE needs a translation vector")
        cam.update(
            K=K,
            dist=_floats(_find(lambda h: h.startswith("distortion coefficients"))),
            rvec=rvec,
            R=R,
            tvec=np.asarray(tvec, float),
        )
        R_inv = _matrix3(lambda h: h.startswith("inverse of rotation"))
        if R_inv is not None:
            cam["R_inv"] = R_inv
        if tvec_inv.size == 3:
            cam["tvec_inv"] = tvec_inv

    if model == "PINPLATE":
        pt_vals = _find(
            lambda h: "reference point of refractive plate" in h
            or "refractive plane reference point" in h
        )
        n_vals = _find(
            lambda h: "normal vector of refractive plate" in h
            or "refractive plane normal" in h
        )
        plane_pt = _floats(pt_vals) if pt_vals else np.empty(0)
        plane_n = _floats(n_vals) if n_vals else np.empty(0)
        if plane_pt.size != 3 or plane_n.size != 3:
            # Fallback: the exporter may put the plane only in the
            # BEGIN_REFRACTION_META comment block (camera_io.py format).
            m_pt = re.search(r"#\s*PLANE_PT_EXPORT\s*=\s*\[([^\]]+)\]", text)
            m_n = re.search(r"#\s*PLANE_N\s*=\s*\[([^\]]+)\]", text)
            if m_pt:
                plane_pt = np.asarray(_floats_from_text(m_pt.group(1)), float)
            if m_n:
                plane_n = np.asarray(_floats_from_text(m_n.group(1)), float)
        if plane_pt.size != 3 or plane_n.size != 3:
            raise ValueError(f"{p}: PINPLATE needs refractive plane point and normal")
        nn = float(np.linalg.norm(plane_n))
        if nn < 1e-12:
            raise ValueError(f"{p}: refractive plane normal is near zero")
        refract = _floats(_find(lambda h: "refractive index array" in h))
        widths = _floats(_find(lambda h: h.startswith("width of the refractive plate")))
        if refract.size != widths.size + 2 or refract.size < 3:
            raise ValueError(
                f"{p}: refractive indices ({refract.size}) must be plate "
                f"widths ({widths.size}) + 2, farthest to nearest"
            )
        cam.update(
            plane_pt=np.asarray(plane_pt, float),
            plane_n=np.asarray(plane_n, float) / nn,
            refract_array=np.asarray(refract, float),
            width_array=np.asarray(widths, float),
        )

    if model == "POLYNOMIAL":
        ref_vals = _find(lambda h: h.startswith("reference plane"))
        if not ref_vals:
            raise ValueError(f"{p}: POLYNOMIAL needs a reference plane section")
        parts = [t.strip() for t in ref_vals[0].split(",")]
        if len(parts) != 3 or parts[0].upper() not in ("REF_X", "REF_Y", "REF_Z"):
            raise ValueError(f"{p}: bad reference plane line {ref_vals[0]!r}")
        u_vals = _find(lambda h: h.startswith("u_coeff"))
        v_vals = _find(lambda h: h.startswith("v_coeff"))
        if not u_vals or not v_vals:
            raise ValueError(f"{p}: POLYNOMIAL needs U_Coeff/V_Coeff sections")

        def _coeff_table(vals: list[str]) -> np.ndarray:
            rows = [_floats_from_text(ln) for ln in vals]
            if any(len(r) != 4 for r in rows):
                raise ValueError(f"{p}: coefficient rows must be (coeff,pX,pY,pZ)")
            return np.asarray(rows, float)

        u_coeffs = _coeff_table(u_vals)
        v_coeffs = _coeff_table(v_vals)
        if u_coeffs.shape != v_coeffs.shape:
            raise ValueError(f"{p}: U/V coefficient tables differ in shape")
        cam.update(
            ref_plane=parts[0].upper(),
            ref_planes=np.array([float(parts[1]), float(parts[2])]),
            u_coeffs=u_coeffs,
            v_coeffs=v_coeffs,
            n_coeff=int(u_coeffs.shape[0]),
        )
    return cam


def _pyopenlpt_distort(norm: np.ndarray, dist: Any) -> np.ndarray:
    """pyOpenLPT ``Camera::distort`` on normalised coordinates (OpenCV order)."""
    d = np.asarray(dist, float).ravel()
    x, y = norm[:, 0], norm[:, 1]
    if d.size == 0 or not np.any(d):
        return norm.copy()
    if d.size not in (4, 5, 8, 12):
        raise ValueError(
            f"pyOpenLPT distortion must have 4/5/8/12 coefficients, got {d.size}"
        )
    coeff = np.zeros(12)
    coeff[: d.size] = d
    r2 = x * x + y * y
    r4, r6 = r2 * r2, r2 * r2 * r2
    a1 = 2 * x * y
    a2 = r2 + 2 * x * x
    a3 = r2 + 2 * y * y
    cdist = 1 + coeff[0] * r2 + coeff[1] * r4
    if d.size > 4:
        cdist = cdist + coeff[4] * r6
    icdist2 = 1.0
    if d.size > 5:
        icdist2 = 1.0 / (1 + coeff[5] * r2 + coeff[6] * r4 + coeff[7] * r6)
    xd = x * cdist * icdist2 + coeff[2] * a1 + coeff[3] * a2
    yd = y * cdist * icdist2 + coeff[2] * a3 + coeff[3] * a1
    if d.size > 8:
        xd = xd + coeff[8] * r2 + coeff[9] * r4
        yd = yd + coeff[10] * r2 + coeff[11] * r4
    return np.column_stack([xd, yd])


def _pyopenlpt_refracted_exit_points(rows: np.ndarray, cam: dict[str, Any]) -> np.ndarray:
    """Scalar-Snell forward trace through a parallel-plate stack.

    Ports the 1-D Snell solver of pyOpenLPT's ``RefractionPinholeCamera``
    (``solveProjectionBySnell1D``): all interfaces are parallel, so the
    in-plane path lengths obey Snell's law segment by segment and a single
    scalar (the in-plane length in the object medium) determines the entry
    point whose refracted ray reaches the camera centre.  Bisection on
    that scalar.  Points that cannot reach the centre (total internal
    reflection / unreachable) come back as NaN rows.
    """
    R = np.asarray(cam["R"], float)
    t = np.asarray(cam["tvec"], float)
    centre = -R.T @ t
    n = np.asarray(cam["plane_n"], float)
    n = n / np.linalg.norm(n)
    pt0 = np.asarray(cam["plane_pt"], float)
    refract = np.asarray(cam["refract_array"], float)
    widths = np.asarray(cam["width_array"], float)
    thick = float(widths.sum())
    out = np.full_like(rows, np.nan)

    def _seg_len(L1: float, H1: float, Hk: float, nk: float) -> float:
        ratio = refract[0] / nk
        den = H1 * H1 + (1.0 - ratio * ratio) * L1 * L1
        return L1 / np.sqrt(den) * ratio * Hk if den > 0 else np.nan

    sC = float((centre - pt0) @ n)
    Hn = abs(sC) - thick
    if Hn <= 0:
        raise ValueError("pyOpenLPT PINPLATE: camera centre is inside the plate stack")
    Cp = centre - sC * n
    for i, P in enumerate(rows):
        sP = float((P - pt0) @ n)
        if sP == 0.0 or np.sign(sP) == np.sign(sC):
            continue  # object point not on the far side of the stack
        H1 = abs(sP)
        Pp = P - sP * n
        Ltot = float(np.linalg.norm(Cp - Pp))
        if Ltot == 0.0:
            out[i] = Pp - n * thick
            continue
        Hs = [H1, *widths.tolist(), Hn]

        def _total(L1: float) -> float:
            return L1 + sum(
                _seg_len(L1, H1, Hs[k], refract[k]) for k in range(1, len(refract))
            )

        hi = Ltot
        for k in range(1, len(refract)):
            ratio = refract[0] / refract[k]
            if ratio > 1.0:
                hi = min(hi, H1 / np.sqrt(ratio * ratio - 1.0) * (1 - 1e-9))
        if hi <= 0 or not np.isfinite(_total(hi)) or _total(hi) < Ltot:
            continue  # unreachable (TIR)
        lo = 0.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if _total(mid) < Ltot:
                lo = mid
            else:
                hi = mid
        L1 = 0.5 * (lo + hi)
        direction = (Cp - Pp) / Ltot
        L_last = _seg_len(L1, H1, Hn, refract[-1])
        out[i] = Cp - direction * L_last - n * thick
    return out


def pyopenlpt_project(xyz: Any, cam: dict[str, Any]) -> np.ndarray:
    """pyOpenLPT forward projection (PINHOLE / POLYNOMIAL / PINPLATE).

    Pinhole-family points behind the camera return NaN rows.
    """
    rows, single = _as_point_rows(xyz)
    model = str(cam.get("model", "")).upper()
    if model == "POLYNOMIAL":
        u_coeffs = np.asarray(cam["u_coeffs"], float)
        v_coeffs = np.asarray(cam["v_coeffs"], float)
        with np.errstate(invalid="ignore"):
            basis_u = _monomial_basis(rows, u_coeffs[:, 1:4])
            basis_v = _monomial_basis(rows, v_coeffs[:, 1:4])
        uv = np.column_stack([basis_u @ u_coeffs[:, 0], basis_v @ v_coeffs[:, 0]])
        return _finish_rows(uv, single)
    if model not in ("PINHOLE", "PINPLATE"):
        raise ValueError(f"unknown pyOpenLPT camera model {model!r}")
    pts = rows
    if model == "PINPLATE":
        pts = _pyopenlpt_refracted_exit_points(rows, cam)
    K = np.asarray(cam["K"], float)
    R = np.asarray(cam["R"], float)
    t = np.asarray(cam["tvec"], float)
    Xc = pts @ R.T + t
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = Xc[:, :2] / Xc[:, 2:3]
    dist = _pyopenlpt_distort(norm, cam.get("dist", np.empty(0)))
    uv = np.column_stack(
        [dist[:, 0] * K[0, 0] + K[0, 2], dist[:, 1] * K[1, 1] + K[1, 2]]
    )
    # Points behind the camera (Xc z <= 0) mirror to finite in-image
    # pixels; they are not observations. NaN so resampling drops them.
    uv[(Xc[:, 2] <= 0) & np.isfinite(Xc[:, 2])] = np.nan
    return _finish_rows(uv, single)


# --- pycalib (nbhr/pycalib util.save_calib YAML/JSON) ------------------------


def read_pycalib_calib(path: str | Path) -> dict[str, Any]:
    """Read a pycalib calibration file (``pycalib.util.save_calib`` format).

    JSON or YAML (optionally ``.gz``/``.bz2`` compressed) with keys ``K``
    (3×3 or batched N×3×3), ``d`` (distortion coefficients, OpenCV order),
    ``R`` (3×3 or N×3×3), ``t`` (3-vector or batched) and optional
    ``reproj``.  Intrinsics-only files (pycalib's step-1 output) parse with
    ``R``/``t`` as ``None``.  Returns batched arrays: ``K (N,3,3)``,
    ``d (N,8)`` (zero-padded; absent → zeros), ``R (N,3,3)`` or ``None``,
    ``t (N,3,1)`` or ``None``.  A single shared ``K``/``d`` is broadcast
    over all ``R`` entries (pycalib's moving-camera files).
    """
    import bz2
    import gzip
    import json

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"pycalib calibration file not found: {p}")
    name = p.name.lower()
    if name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            text = fh.read()
        stem = name[: -len(".gz")]
    elif name.endswith(".bz2"):
        with bz2.open(p, "rt", encoding="utf-8") as fh:
            text = fh.read()
        stem = name[: -len(".bz2")]
    else:
        text = p.read_text(encoding="utf-8")
        stem = name
    if stem.endswith((".yaml", ".yml")):
        import yaml

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict) or "K" not in data:
        raise ValueError(f"{p}: not a pycalib calibration file (no 'K' key)")

    def _batched_mat(value: Any, key: str) -> np.ndarray:
        arr = np.asarray(value, float)
        if arr.ndim == 2 and arr.shape == (3, 3):
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[1:] != (3, 3):
            raise ValueError(f"{p}: '{key}' must be (3,3) or (N,3,3), got {arr.shape}")
        return arr

    K = _batched_mat(data["K"], "K")
    n_cam = K.shape[0]

    d_raw = data.get("d")
    if d_raw is None:
        d = np.zeros((n_cam, 8))
    else:
        d_arr = np.asarray(d_raw, float)
        if d_arr.ndim == 1:
            d_arr = d_arr[None, :]
        if d_arr.ndim != 2 or d_arr.shape[1] > 8:
            raise ValueError(f"{p}: 'd' must be (8,) or (N,<=8), got {d_arr.shape}")
        d = np.zeros((d_arr.shape[0], 8))
        d[:, : d_arr.shape[1]] = d_arr

    R = _batched_mat(data["R"], "R") if data.get("R") is not None else None
    t = None
    if data.get("t") is not None:
        t_arr = np.asarray(data["t"], float)
        if t_arr.shape == (3,):
            t_arr = t_arr.reshape(1, 3, 1)
        elif t_arr.shape == (3, 1):
            t_arr = t_arr.reshape(1, 3, 1)
        elif t_arr.ndim == 2 and t_arr.shape[1] == 3:
            t_arr = t_arr.reshape(-1, 3, 1)
        if t_arr.ndim != 3 or t_arr.shape[1:] != (3, 1):
            raise ValueError(f"{p}: 't' must be (3,), (3,1) or (N,3,1), got {t_arr.shape}")
        t = t_arr

    n_pose = R.shape[0] if R is not None else n_cam
    if n_cam == 1 and n_pose > 1:
        K = np.tile(K, (n_pose, 1, 1))
        d = np.tile(d, (n_pose, 1)) if d.shape[0] == 1 else d
        n_cam = n_pose
    if R is not None and (R.shape[0] != n_cam or (t is not None and t.shape[0] != n_cam)):
        raise ValueError(
            f"{p}: camera counts disagree (K={K.shape[0]}, "
            f"R={0 if R is None else R.shape[0]}, t={0 if t is None else t.shape[0]})"
        )
    reproj = float(data["reproj"]) if "reproj" in data else -1.0
    return {"K": K, "d": d, "R": R, "t": t, "reproj": reproj, "n_cameras": int(n_cam)}


def pycalib_camera_dicts(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a batched :func:`read_pycalib_calib` result into per-camera dicts."""
    if parsed.get("R") is None or parsed.get("t") is None:
        raise ValueError(
            "pycalib file has no R/t (intrinsics only); run the extrinsic/BA "
            "stage in pycalib first, then import the result file"
        )
    return [
        {"K": parsed["K"][i], "d": parsed["d"][i], "R": parsed["R"][i], "t": parsed["t"][i]}
        for i in range(parsed["n_cameras"])
    ]


def pycalib_project(xyz: Any, cam: dict[str, Any]) -> np.ndarray:
    """pycalib/OpenCV forward projection for one camera dict.

    Uses the correct OpenCV rational-distortion formula.  Note pycalib's own
    ``ba.project`` instead uses `p1·(r²+2x²)` in the v equation where OpenCV
    requires `p1·(r²+2y²)` (verified against `cv2.projectPoints`: up to
    0.70 px difference when p1≠0) — the importer deliberately follows OpenCV,
    and the openptv2 refit absorbs any residual difference.
    """
    rows, single = _as_point_rows(xyz)
    K = np.asarray(cam["K"], float)
    R = np.asarray(cam["R"], float)
    t = np.asarray(cam["t"], float).ravel()
    Xc = rows @ R.T + t
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = Xc[:, :2] / Xc[:, 2:3]
    dist = _pyopenlpt_distort(norm, np.asarray(cam["d"], float).ravel())
    uv = np.column_stack(
        [dist[:, 0] * K[0, 0] + K[0, 2], dist[:, 1] * K[1, 1] + K[1, 2]]
    )
    return _finish_rows(uv, single)


def calibration_from_pycalib(
    K: Any,
    d: Any,
    R: Any,
    t: Any,
    *,
    imx: int,
    imy: int,
    pix_x: float,
    pix_y: float | None = None,
    scale: float = 1.0,
    glass_vec: tuple[float, float, float] = (0.0, 0.0, 1.0),
    pixel_origin: str = "corner",
    n1: float = 1.0,
    n2: float = 1.0,
    n3: float = 1.0,
    glass_d: float = 1.0,
) -> tuple[Calibration, float]:
    """Convert one pycalib camera (K, d, R, t) to an openptv2 ``Calibration``.

    Algebraically the OpenCV door (pycalib's files are OpenCV-convention
    `x ~ K(RX + t)`), with the world scaled by ``scale`` mm-per-unit applied
    to the translation (hence to the camera centre) before conversion.
    Raises like :func:`calibration_from_opencv` when the distortion uses
    unsupported rational terms — callers fall back to resampling then.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    rvec = Rotation.from_matrix(np.asarray(R, float)).as_rotvec()
    t_scaled = np.asarray(t, float).ravel() * float(scale)
    return calibration_from_opencv(
        K, d, rvec, t_scaled,
        imx=imx, imy=imy, pix_x=pix_x, pix_y=pix_y,
        glass_vec=glass_vec, pixel_origin=pixel_origin,
        n1=n1, n2=n2, n3=n3, d=glass_d,
    )


# --- resampling ---------------------------------------------------------------


def volume_grid(bounds: Any, grid: Any = (5, 5, 5)) -> np.ndarray:
    """Regular ``(n,3)`` grid over ``(xmin,xmax,ymin,ymax,zmin,zmax)``."""
    b = tuple(float(v) for v in np.asarray(bounds, float).ravel())
    if len(b) != 6:
        raise ValueError(
            f"volume bounds must be (xmin,xmax,ymin,ymax,zmin,zmax), got {bounds!r}"
        )
    counts = tuple(int(v) for v in np.asarray(grid).ravel())
    if len(counts) != 3 or any(c < 2 for c in counts):
        raise ValueError(f"grid must be 3 counts each >= 2, got {grid!r}")
    axes = []
    for lo, hi, c in ((b[0], b[1], counts[0]), (b[2], b[3], counts[1]), (b[4], b[5], counts[2])):
        if not hi > lo:
            raise ValueError(f"volume bounds must have max > min per axis, got {bounds!r}")
        axes.append(np.linspace(lo, hi, c))
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def resample_foreign_model(
    project: Any,
    bounds: Any,
    grid: Any = (5, 5, 5),
    *,
    imx: int | None = None,
    imy: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``project`` on a volume grid -> ``(ref_pts, img_pts)`` pairs.

    Points projecting to non-finite pixels, or outside
    ``[0, imx] x [0, imy]`` when a sensor size is given, are dropped.
    Raises when fewer than 6 pairs survive (a DLT seed needs at least 6
    non-coplanar points).
    """
    ref = volume_grid(bounds, grid)
    uv = np.asarray(project(ref), float)
    if uv.shape != ref.shape[:1] + (2,) and uv.shape != (ref.shape[0], 2):
        raise ValueError(f"projector returned shape {uv.shape}, expected ({ref.shape[0]}, 2)")
    mask = np.isfinite(uv).all(axis=1)
    if imx is not None:
        mask &= (uv[:, 0] >= 0) & (uv[:, 0] <= float(imx))
    if imy is not None:
        mask &= (uv[:, 1] >= 0) & (uv[:, 1] <= float(imy))
    if int(mask.sum()) < 6:
        raise ValueError(
            f"only {int(mask.sum())} resampled points inside the image; "
            "widen --volume/--grid or check the volume is in front of the camera"
        )
    return ref[mask], uv[mask]


def points_from_proptv_soloff(
    ax: Any, ay: Any, bounds: Any, grid: Any = (5, 5, 5),
    *, imx: int | None = None, imy: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a proPTV Soloff model over ``bounds`` -> ``(ref, img)``."""
    return resample_foreign_model(
        lambda xyz: soloff_project(xyz, ax, ay), bounds, grid, imx=imx, imy=imy
    )


def points_from_myptv_tsai(
    cam: dict[str, Any], bounds: Any, grid: Any = (5, 5, 5),
    *, imx: int | None = None, imy: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a MyPTV Tsai model over ``bounds`` -> ``(ref, img)``.

    ``imx``/``imy`` override the file's resolution for filtering, and supply
    it for legacy files that carry none.
    """
    if imx is None and cam.get("resolution") is not None:
        imx = cam["resolution"][0]
    if imy is None and cam.get("resolution") is not None:
        imy = cam["resolution"][1]
    if cam.get("resolution") is None and imx is not None and imy is not None:
        cam = {**cam, "resolution": (imx, imy)}
    return resample_foreign_model(
        lambda xyz: myptv_tsai_project(xyz, cam), bounds, grid, imx=imx, imy=imy
    )


def points_from_myptv_extended_zolof(
    cam: dict[str, Any], bounds: Any, grid: Any = (5, 5, 5),
    *, imx: int | None = None, imy: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a MyPTV extended-Zolof model over ``bounds`` -> ``(ref, img)``."""
    return resample_foreign_model(
        lambda xyz: myptv_extended_zolof_project(xyz, cam),
        bounds, grid, imx=imx, imy=imy,
    )


def points_from_pyopenlpt(
    cam: dict[str, Any], bounds: Any, grid: Any = (5, 5, 5),
    *, imx: int | None = None, imy: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a pyOpenLPT camera model over ``bounds`` -> ``(ref, img)``."""
    if imx is None:
        imx = cam.get("imx")
    if imy is None:
        imy = cam.get("imy")
    return resample_foreign_model(
        lambda xyz: pyopenlpt_project(xyz, cam), bounds, grid, imx=imx, imy=imy
    )


def points_from_pycalib_calib(
    cam: dict[str, Any], bounds: Any, grid: Any = (5, 5, 5),
    *, scale: float = 1.0, imx: int | None = None, imy: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample one pycalib camera over ``bounds`` (pycalib world units).

    Returned reference points are multiplied by ``scale`` (mm per pycalib
    world unit); image points are unchanged.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    ref, img = resample_foreign_model(
        lambda xyz: pycalib_project(xyz, cam), bounds, grid, imx=imx, imy=imy
    )
    return ref * float(scale), img


# ---------------------------------------------------------------------------
# Frame change (Kabsch) — only if needed; otherwise YAGNI.
# ---------------------------------------------------------------------------


def similarity_from_correspondences(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    with_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Kabsch/Procrustes: returns (A, b, s) with dst ≈ s·A·src + b.

    ``A`` is 3×3 orthonormal ``det=+1``, ``b`` is 3-vector, ``s`` is scalar.
    Apply via ``dm_new = A @ dm_old``, ``C_new = A @ C_old + b`` (hub
    verified 3e-12 px).  If ``with_scale`` is False, ``s`` is 1.0.
    """
    src_a = np.asarray(src, float)
    dst_a = np.asarray(dst, float)
    if src_a.shape != dst_a.shape or src_a.shape[1] != 3:
        raise ValueError(
            f"src/dst must be (n,3) same shape, got {src_a.shape} / {dst_a.shape}"
        )
    if src_a.shape[0] < 3:
        raise ValueError(f"need ≥3 correspondences, got {src_a.shape[0]}")
    cs = src_a.mean(axis=0)
    cd = dst_a.mean(axis=0)
    S = (src_a - cs).T @ (dst_a - cd)
    U, sig, Vt = np.linalg.svd(S)
    A = Vt.T @ U.T
    if float(np.linalg.det(A)) < 0:
        Vt[-1, :] *= -1
        A = Vt.T @ U.T
    if with_scale:
        var = float(np.sum((src_a - cs) ** 2))
        s = float(np.sum(sig) / var) if var > 1e-12 else 1.0
    else:
        s = 1.0
    b = cd - s * (A @ cs)
    return A, b, s
