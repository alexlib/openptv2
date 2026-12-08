"""Map one camera's image onto another's through a depth plane, and split match offsets along and across the epipolar
direction (docs/plans/2026-12-08-virtual-observer-and-rectified-overlay.md, part B).

For every pixel of camera ``a`` the ray (refraction included) is followed to the plane ``z = z0`` and the point is
projected into camera ``b``; camera ``b``'s image sampled there is camera ``b`` as camera ``a`` would see it if every
particle were at depth ``z0``. Overlaid on camera ``a``'s image, particles at ``z0`` coincide; particles at other depths
are displaced along the epipolar direction, by an amount that grows with their distance from ``z0``; a displacement
across it, at any depth, is a calibration or detection error.

For matched particles the same split is exact: the blob in camera ``a`` against the epipolar line of its partner in
camera ``b`` (the partner's ray projected into ``a``) gives a signed offset across the line [px] and a position along it
(the depth).

Each particle at its own depth (``transfer``): a pixel of camera ``b`` sees a whole line of points, so one image cannot
be mapped onto another without a depth for every pixel. Matched particles have one: the point triangulated from the
*other* cameras (``predict``, camera ``a`` left out, so that it stays an independent judge). Each matched blob of camera
``b`` is moved, with its surroundings, to where that point appears in camera ``a``. With a right calibration and right
matches every moved blob lands on its blob in camera ``a``.

Pixel convention: a blob at pixel position (x, y) is centred on the image array element (row y - 0.5, column x - 0.5);
``PIXEL_OFFSET`` holds the 0.5.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PIXEL_OFFSET = 0.5


def rays(px: np.ndarray, cal: Any, cpar: Any) -> tuple:
    """(origin (N, 3), direction (N, 3)) in the fluid of the rays of pixel positions ``px`` (N, 2) of camera ``cal``."""
    from openptv2.algorithms.ray_tracing import ray_tracing_batch
    from openptv2.loco import pixels_to_flat

    origin, direction = ray_tracing_batch(pixels_to_flat(np.asarray(px, float), cal, cpar), cal, cpar.mm)
    return np.asarray(origin), np.asarray(direction)


def on_plane(px: np.ndarray, cal: Any, cpar: Any, z0: float) -> np.ndarray:
    """(N, 3) points where the rays of ``px`` cross the plane z = z0 (NaN for rays parallel to it)."""
    origin, direction = rays(px, cal, cpar)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z0 - origin[:, 2]) / direction[:, 2]
    return np.asarray(origin + t[:, None] * direction)


def plane_map(cal_a: Any, cal_b: Any, cpar: Any, z0: float, shape: tuple | None = None) -> np.ndarray:
    """(2, rows, cols) array positions in camera ``b``'s image of every array element of camera ``a``'s image, through
    the plane z = z0 (for ``scipy.ndimage.map_coordinates``)."""
    from openptv2.loco import project_pixels

    rows, cols = shape if shape is not None else (int(cpar.imy), int(cpar.imx))
    r, c = np.mgrid[0:rows, 0:cols]
    px = np.column_stack([c.ravel() + PIXEL_OFFSET, r.ravel() + PIXEL_OFFSET])
    in_b = project_pixels(on_plane(px, cal_a, cpar, z0), cal_b, cpar) - PIXEL_OFFSET
    return np.stack([in_b[:, 1].reshape(rows, cols), in_b[:, 0].reshape(rows, cols)])


def mapped_image(image_b: np.ndarray, cal_a: Any, cal_b: Any, cpar: Any, z0: float) -> np.ndarray:
    """Camera ``b``'s image as camera ``a`` sees it through the plane z = z0 (zero outside camera ``b``'s image)."""
    from scipy.ndimage import map_coordinates

    coords = plane_map(cal_a, cal_b, cpar, z0, image_b.shape[:2])
    return np.asarray(map_coordinates(np.asarray(image_b, float), coords, order=1, cval=0.0))


def overlay(image_a: np.ndarray, image_b_mapped: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """(rows, cols, 3) colour image: camera ``a`` in red, the mapped camera ``b`` in cyan; where both are bright, white."""
    def norm(im: np.ndarray) -> np.ndarray:
        im = np.asarray(im, float)
        top = np.percentile(im, 99.9) or 1.0
        return np.clip(gain * im / top, 0, 1)

    a, b = norm(image_a), norm(image_b_mapped)
    return np.stack([a, b, b], axis=-1)


def epipolar_offsets(px_a: np.ndarray, px_b: np.ndarray, cal_a: Any, cal_b: Any, cpar: Any, z_range: tuple) -> tuple:
    """For blobs ``px_a`` (N, 2) in camera ``a`` matched to ``px_b`` in camera ``b``: (across (N, 2) offset vector [px]
    of the blob from the epipolar line of its partner, signed across distance (N,) [px], position along the line
    (N,) as a fraction from ``z_range[0]`` to ``z_range[1]``, unit direction of the line (N, 2))."""
    from openptv2.loco import project_pixels

    origin, direction = rays(px_b, cal_b, cpar)
    ends = []
    for z in z_range:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - origin[:, 2]) / direction[:, 2]
        ends.append(project_pixels(origin + t[:, None] * direction, cal_a, cpar))
    start, stop = ends
    line = stop - start
    length = np.linalg.norm(line, axis=1)
    unit = line / np.where(length > 0, length, 1.0)[:, None]
    rel = np.asarray(px_a, float) - start
    along = np.sum(rel * unit, axis=1)
    across = rel - along[:, None] * unit
    normal = np.column_stack([-unit[:, 1], unit[:, 0]])
    return across, np.sum(across * normal, axis=1), along / np.where(length > 0, length, np.nan), unit


def predict(obs: np.ndarray, cals: list, cpar: Any, vpar: Any, leave_out: int) -> np.ndarray:
    """(N, 2) where the points of the matches ``obs`` (N, C, 2 pixel positions, NaN: not seen) appear in camera
    ``leave_out``, triangulated from the other cameras only (NaN with fewer than two of them)."""
    from openptv2.loco import project_pixels
    from openptv2.vsc.dumbbell import triangulate

    others = np.array(obs, float)
    others[:, leave_out] = np.nan
    enough = np.isfinite(others[..., 0]).sum(axis=1) >= 2
    out = np.full((len(obs), 2), np.nan)
    if enough.any():
        xyz = triangulate(others[enough], cals, cpar, vpar)
        out[enough] = project_pixels(xyz, cals[leave_out], cpar)
    return out


def transfer(image_b: np.ndarray, px_b: np.ndarray, px_a: np.ndarray, shape: tuple, radius: float = 3.0) -> np.ndarray:
    """An image of camera ``a``'s size in which a disc of ``radius`` px around each blob ``px_b`` of camera ``b`` is
    moved to ``px_a`` (sub-pixel; where two overlap, the brighter wins). Only the disc moves, so that pieces of
    neighbouring blobs do not appear as moved blobs."""
    from scipy.ndimage import map_coordinates

    out = np.zeros(shape)
    rows, cols = shape
    image_b = np.asarray(image_b, float)
    for (xb, yb), (xa, ya) in zip(np.asarray(px_b, float), np.asarray(px_a, float), strict=True):
        if not (np.isfinite(xa) and np.isfinite(ya)):
            continue
        r0, c0 = int(np.floor(ya - PIXEL_OFFSET)), int(np.floor(xa - PIXEL_OFFSET))
        half = int(np.ceil(radius))
        rr, cc = np.mgrid[max(r0 - half, 0) : min(r0 + half + 2, rows), max(c0 - half, 0) : min(c0 + half + 2, cols)]
        if rr.size == 0:
            continue
        src_r, src_c = rr + (yb - ya), cc + (xb - xa)  # the same offset from the blob, in camera b
        disc = np.hypot(cc + PIXEL_OFFSET - xa, rr + PIXEL_OFFSET - ya) <= radius
        patch = map_coordinates(image_b, [src_r, src_c], order=1, cval=0.0) * disc
        out[rr, cc] = np.maximum(out[rr, cc], patch)
    return out


def crosscheck(obs: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    """(N, C) for each match and camera: how far the camera's blob is from where the other cameras put the point
    (triangulated without it) [px]; NaN where the camera has no blob or fewer than two others do. A blob assigned to the
    wrong point (a wrongly numbered calibration dot, a wrong match) is far off; a right one within the noise."""
    obs = np.asarray(obs, float)
    out = np.full(obs.shape[:2], np.nan)
    for c in range(obs.shape[1]):
        use = np.isfinite(obs[:, c, 0]) & (np.isfinite(obs[..., 0]).sum(axis=1) >= 3)
        if use.any():
            out[use, c] = np.linalg.norm(predict(obs[use], cals, cpar, vpar, leave_out=c) - obs[use, c], axis=1)
    return out
