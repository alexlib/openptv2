"""Leave-one-camera-out (LOCO) consistency: a validation score that needs no truth.

For every 3D point seen by at least four cameras, each camera in turn is held out: the point is
triangulated from the other cameras' pixel positions, projected into the held-out camera, and compared
with the pixel position observed there. The residual (px) measures how well the observations of one
particle agree across cameras; a merged blob (shifted centre) or a wrong match shows up as a large
residual. It works on real recordings, so a correction of merged blobs can be judged without truth:
a corrected centre should agree with the other cameras better than the raw blob centre does.

Pixel positions come in as an array ``(N, C, 2)`` with NaN where a camera is not used.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from openptv2.algorithms.constants import COORD_UNUSED


def project_pixels(pts: np.ndarray, cal: Any, cpar: Any) -> np.ndarray:
    """Pixel positions (N, 2) of 3D points ``pts`` (mm) in the camera ``cal``."""
    from openptv2.algorithms.imgcoord import img_coord_batch

    m = np.asarray(img_coord_batch(np.asarray(pts, float), cal, cpar.mm), float)
    return np.column_stack(
        [m[:, 0] / cpar.pix_x + cpar.imx / 2, cpar.imy / 2 - m[:, 1] / cpar.pix_y]
    )


def pixels_to_flat(pixel_xy: np.ndarray, cal: Any, cpar: Any) -> np.ndarray:
    """Pixel positions (N, 2) -> flat image coordinates (mm) used by the triangulation."""
    from openptv2.transforms import convert_arr_pixel_to_metric, distorted_to_flat

    met = convert_arr_pixel_to_metric(np.asarray(pixel_xy, float), cpar)
    return np.asarray(distorted_to_flat(met, cal), float)


def observation_rays(
    pixel_xy: np.ndarray, cal: Any, cpar: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Exact refracted rays of pixels (N, 2) in one camera: (origins, dirs), each (N, 3).

    Origins lie on the outer glass surface, directions are unit rays in the
    object medium — the same convention as `ray_tracing_batch`. Undistortion
    uses the compiled batch inverse (`correct_brown_affine_batch`) rather
    than the per-point Python loop in `pixels_to_flat`; the two agree to
    their shared solver tolerance.
    """
    from openptv2.algorithms.ray_tracing import ray_tracing_batch
    from openptv2.algorithms.trafo import correct_brown_affine_batch
    from openptv2.transforms import convert_arr_pixel_to_metric

    px = np.asarray(pixel_xy, dtype=np.float64).reshape(-1, 2)
    met = convert_arr_pixel_to_metric(px, cpar)
    ap = cal.added_par
    flat = np.asarray(
        correct_brown_affine_batch(
            np.ascontiguousarray(met, dtype=np.float64),  # type: ignore[arg-type, unused-ignore]
            ap.k1,
            ap.k2,
            ap.k3,
            ap.p1,
            ap.p2,
            ap.scx,
            ap.she,
        ),
        dtype=np.float64,
    )
    flat = flat.copy()
    flat[:, 0] -= cal.int_par.xh
    flat[:, 1] -= cal.int_par.yh
    pos, dirs = ray_tracing_batch(flat, cal, cpar.mm)
    return np.asarray(pos, dtype=np.float64), np.asarray(dirs, dtype=np.float64)


def ray_residuals(
    pts: np.ndarray,
    obs_px: np.ndarray,
    cals: list,
    cpar: Any,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Point-to-ray residuals (px-equivalent), shape (N, C, 2), NaN where unused.

    For each observation the exact refracted ray is traced from the observed
    pixel (`observation_rays`, rebuilt from the *current* parameters on every
    call — no table can go stale during a fit), and the residual is the
    3D point's perpendicular distance to that ray in an orthonormal basis
    perpendicular to the ray, scaled to pixels by ``(cc/pix) / depth`` with
    depth measured from the camera centre along the ray. Zero iff the point
    lies on the ray, i.e. iff its exact reprojection equals the observed
    pixel — the same condition as a reprojection residual, without any
    forward (iterative) projection. Components are basis-dependent (their
    magnitude is not); the reference axis is fixed per camera (the world axis
    least aligned with its optical axis), so the components stay continuous
    while a fit moves the parameters — a per-ray axis choice would flip
    components where a ray crosses the 45-degree boundary between axes.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    obs_px = np.asarray(obs_px, dtype=np.float64)
    n, n_cams, _ = obs_px.shape
    if valid is None:
        valid = np.isfinite(obs_px[:, :, 0])
    out = np.full((n, n_cams, 2), np.nan)
    for c in range(n_cams):
        rows = np.flatnonzero(valid[:, c])
        if len(rows) == 0:
            continue
        cal = cals[c]
        origins, dirs = observation_rays(obs_px[rows, c], cal, cpar)
        centre = np.asarray(cal.get_pos(), dtype=np.float64)
        r = pts[rows] - origins
        optical = np.asarray(cal.get_rotation_matrix(), dtype=np.float64)[:, 2]
        axis = np.eye(3)[int(np.argmin(np.abs(optical)))]
        e1 = np.cross(dirs, axis)
        n1 = np.linalg.norm(e1, axis=1, keepdims=True)
        e1 = np.divide(e1, n1, out=np.full_like(e1, np.nan), where=n1 > 0)
        e2 = np.cross(dirs, e1)
        depth = np.sum((pts[rows] - centre) * dirs, axis=1)
        scale_x = (cal.int_par.cc / cpar.pix_x) / np.maximum(depth, 1e-9)
        scale_y = (cal.int_par.cc / cpar.pix_y) / np.maximum(depth, 1e-9)
        out[rows, c, 0] = np.sum(r * e1, axis=1) * scale_x
        out[rows, c, 1] = np.sum(r * e2, axis=1) * scale_y
    return out


def loco_residuals(
    pixel_xy: np.ndarray,
    cpar: Any,
    cals: list,
    vpar: Any = None,
    method: str = "lsq",
    min_other: int = 3,
) -> np.ndarray:
    """Residual (px) of every observation against the point triangulated without that camera.

    ``pixel_xy`` is ``(N, C, 2)`` with NaN for unused cameras. Returns ``(N, C)``; NaN where the camera is
    unused or fewer than ``min_other`` other cameras are available.
    """
    from openptv2.orientation import point_positions

    pixel_xy = np.asarray(pixel_xy, float)
    n, n_cams, _ = pixel_xy.shape
    valid = ~np.isnan(pixel_xy[:, :, 0])
    flat = np.full((n, n_cams, 2), COORD_UNUSED)
    for c in range(n_cams):
        if valid[:, c].any():
            flat[valid[:, c], c] = pixels_to_flat(pixel_xy[valid[:, c], c], cals[c], cpar)
    out = np.full((n, n_cams), np.nan)
    for c in range(n_cams):
        rows = np.flatnonzero(valid[:, c] & ((valid.sum(1) - 1) >= min_other))
        if len(rows) == 0:
            continue
        held = flat[rows].copy()
        held[:, c] = COORD_UNUSED
        pos, _ = point_positions(held, cpar, cals, vpar, method=method)
        proj = project_pixels(np.asarray(pos, float), cals[c], cpar)
        out[rows, c] = np.linalg.norm(proj - pixel_xy[rows, c], axis=1)
    return out


def summarize(res: np.ndarray) -> dict:
    """Robust summary of a LOCO residual array (px)."""
    r = res[np.isfinite(res)]
    if len(r) == 0:
        return {"n": 0}
    return {"n": int(len(r)), "median_px": float(np.median(r)), "p90_px": float(np.percentile(r, 90)),
            "p99_px": float(np.percentile(r, 99)), "rms_px": float(np.sqrt(np.mean(r**2)))}
