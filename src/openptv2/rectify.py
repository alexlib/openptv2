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
