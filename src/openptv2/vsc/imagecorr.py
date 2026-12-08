"""Calibration error from the images themselves: correlate camera A with camera B mapped through a depth plane, no
particle matching (docs/plans/2026-12-08-image-correlation-self-calibration.md; the method of US 10943369 B2, LaVision).

Camera B's image is mapped into camera A's pixels through the plane z = z0 (``rectify.mapped_image``). A particle on the
plane lands on its own image in A; one in front of or behind it lands shifted *along* A's epipolar line. With a right
calibration it never lands shifted *across* the line.

A window of A is cross-correlated with the same window of the mapped B image, and the correlation maps are summed over
frames. Real particle pairs build a band through the centre of the map along the epipolar direction; wrong pairings
spread at random. The sideways offset of the band is the calibration error in that window, in camera A's pixels.

Sign: the same as ``rectify.epipolar_offsets``. A positive offset means A's blobs lie on the positive-normal side of
their partners' epipolar lines, the normal being the line direction (from ``z_range[0]`` to ``z_range[1]``) turned by
+90 degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2 import rectify


@dataclass
class Bands:
    """Summed correlation maps of the windows of one camera pair and plane, and the band found in each."""

    centres: np.ndarray    # (W, 2) window centres, pixel positions (x, y) in camera A
    corr: np.ndarray       # (W, 2s-1, 2s-1) summed correlation; element [s-1, s-1] is zero shift; rows = y shift
    direction: np.ndarray  # (W, 2) unit epipolar direction (x, y) in camera A
    offset: np.ndarray     # (W,) band offset across the line [px], sign as rectify.epipolar_offsets (NaN: no band)
    strength: np.ndarray   # (W,) band peak over the profile's noise
    coverage: np.ndarray   # (W,) share of the window that camera B sees through the plane
    profile: np.ndarray    # (W, P) the correlation summed along the band, per sideways shift
    shifts: np.ndarray     # (P,) the sideways shifts of ``profile`` [px]
    frames: int


def background(images: list) -> np.ndarray:
    """Per-pixel minimum over ``images``: the steady part (background light, reflections, stuck particles)."""
    return np.min(np.stack([np.asarray(im, float) for im in images]), axis=0)


def window_grid(shape: tuple, size: int, step: int) -> np.ndarray:
    """(W, 2) top-left (row, col) of the windows of ``size`` px every ``step`` px inside an image of ``shape``."""
    rows = np.arange(0, shape[0] - size + 1, step)
    cols = np.arange(0, shape[1] - size + 1, step)
    r, c = np.meshgrid(rows, cols, indexing="ij")
    return np.column_stack([r.ravel(), c.ravel()])


def band_directions(centres: np.ndarray, cal_a: Any, cal_b: Any, cpar: Any, z0: float, z_range: tuple) -> np.ndarray:
    """(W, 2) unit epipolar direction in camera A at ``centres`` (x, y): B's ray through the plane point seen at each
    centre, projected into A from ``z_range[0]`` to ``z_range[1]`` (the convention of ``rectify.epipolar_offsets``)."""
    from openptv2.loco import project_pixels

    pb = project_pixels(rectify.on_plane(centres, cal_a, cpar, z0), cal_b, cpar)
    _, _, _, unit = rectify.epipolar_offsets(centres, pb, cal_a, cal_b, cpar, z_range)
    return np.asarray(unit)


def _cut(image: np.ndarray, corners: np.ndarray, size: int) -> np.ndarray:
    r = corners[:, 0][:, None, None] + np.arange(size)[None, :, None]
    c = corners[:, 1][:, None, None] + np.arange(size)[None, None, :]
    return np.asarray(image[r, c])


def correlate(images_a: list, images_b: list, cal_a: Any, cal_b: Any, cpar: Any, z0: float, *, size: int = 32,
              step: int = 16, subtract_background: bool = True, highpass: float = 4.0) -> tuple:
    """(corners (W, 2) row/col, summed correlation (W, 2s-1, 2s-1), coverage (W,)) of camera A's windows with camera
    B mapped into A through z = z0, over the frames of ``images_a`` / ``images_b`` (same frames, same order).

    Each image: the per-pixel minimum over the frames subtracted (``subtract_background``), then the smooth part (a
    Gaussian blur of ``highpass`` px, 0: none), so that only the particle images correlate, not the edges of the lit
    volume or uneven light, which would draw bands of their own."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    def clean(im: np.ndarray, bg: Any) -> np.ndarray:
        im = np.clip(np.asarray(im, float) - bg, 0, None)
        return np.clip(im - gaussian_filter(im, highpass), 0, None) if highpass > 0 else im

    shape = np.asarray(images_a[0]).shape[:2]
    coords = rectify.plane_map(cal_a, cal_b, cpar, z0, shape)
    seen = ((coords[0] >= 0) & (coords[0] <= shape[0] - 1) & (coords[1] >= 0) & (coords[1] <= shape[1] - 1))
    corners = window_grid(shape, size, step)
    mask = _cut(seen.astype(float), corners, size)
    coverage = mask.mean(axis=(1, 2))
    count = np.maximum(mask.sum(axis=(1, 2), keepdims=True), 1.0)
    bg_a = background(images_a) if subtract_background else 0.0
    bg_b = background(images_b) if subtract_background else 0.0
    n = 2 * size
    lag = size - np.abs(np.arange(-(size - 1), size))
    overlap = np.outer(lag, lag) / float(size * size)  # share of the window that overlaps at each shift
    total = np.zeros((len(corners), 2 * size - 1, 2 * size - 1))
    for im_a, im_b in zip(images_a, images_b, strict=True):
        a, b = clean(im_a, bg_a), clean(im_b, bg_b)
        m = map_coordinates(b, coords, order=1, cval=0.0) * seen
        wa, wm = _cut(a, corners, size), _cut(m, corners, size)
        # only where camera B sees: the edge of its view would otherwise correlate as a bright line of its own
        wa = (wa - (wa * mask).sum(axis=(1, 2), keepdims=True) / count) * mask
        wm = (wm - (wm * mask).sum(axis=(1, 2), keepdims=True) / count) * mask
        norm = np.sqrt((wa**2).sum(axis=(1, 2)) * (wm**2).sum(axis=(1, 2)))
        # C(d) = sum_x A(x) M(x + d), d from -(s-1) to s-1, by zero-padded FFT
        c = np.fft.irfft2(np.conj(np.fft.rfft2(wa, (n, n))) * np.fft.rfft2(wm, (n, n)), (n, n))
        c = np.fft.fftshift(c, axes=(1, 2))[:, 1:, 1:]
        total += c / np.where(norm > 0, norm, np.inf)[:, None, None]
    # undo the fall-off of the overlap with the shift, which would pull every peak towards zero shift
    return corners, total / overlap[None], coverage


def band_offset(corr: np.ndarray, direction: np.ndarray, *, half_length: float, half_width: float = 6.0) -> tuple:
    """(offset (W,) [px, sign as ``rectify.epipolar_offsets``], strength (W,), profile (W, P), shifts (P,)) of the band
    in each summed correlation map: the map summed along ``direction`` within ``half_length`` px of the centre, for
    sideways shifts up to ``half_width`` px; the peak of that profile, to sub-pixel by a three-point Gaussian."""
    from scipy.ndimage import map_coordinates

    size = (corr.shape[1] + 1) // 2
    shifts = np.arange(-half_width, half_width + 0.25, 0.25)
    along = np.arange(-half_length, half_length + 0.5, 0.5)
    offset = np.full(len(corr), np.nan)
    strength = np.zeros(len(corr))
    profile = np.zeros((len(corr), len(shifts)))
    for w, (c, u) in enumerate(zip(corr, direction, strict=True)):
        nrm = np.array([-u[1], u[0]])
        dx = shifts[:, None] * nrm[0] + along[None, :] * u[0]
        dy = shifts[:, None] * nrm[1] + along[None, :] * u[1]
        vals = map_coordinates(c, [dy + size - 1, dx + size - 1], order=1, cval=np.nan)
        p = np.nanmean(vals, axis=1)
        profile[w] = p
        if not np.isfinite(p).all():
            continue
        k = int(np.argmax(p))
        far = np.abs(shifts - shifts[k]) > 3.0
        base, spread = np.median(p[far]), np.std(p[far]) + 1e-12
        strength[w] = (p[k] - base) / spread
        near = np.abs(shifts - shifts[k]) <= 1.0
        if near.sum() >= 5 and 0 < k < len(p) - 1:
            # a Gaussian through the top of the peak: a parabola through the log of the values over the background
            top = np.clip(p[near] - base, 1e-12, None)
            a2, a1, _ = np.polyfit(shifts[near] - shifts[k], np.log(top), 2, w=np.sqrt(top))
            frac = -a1 / (2 * a2) if a2 < 0 else 0.0
            if abs(frac) <= 1.0:
                # the peak is where camera B's particle sits relative to A's: the opposite of A's blob from B's line
                offset[w] = -(shifts[k] + frac)
    return offset, strength, profile, shifts


def measure(images_a: list, images_b: list, cal_a: Any, cal_b: Any, cpar: Any, z0: float, z_range: tuple, *,
            size: int = 32, step: int = 16, half_length: float | None = None, half_width: float = 6.0,
            subtract_background: bool = True, highpass: float = 4.0) -> Bands:
    """The band offset of every window of camera A against camera B through the plane z = z0 (see the module)."""
    corners, corr, coverage = correlate(images_a, images_b, cal_a, cal_b, cpar, z0, size=size, step=step,
                                        subtract_background=subtract_background, highpass=highpass)
    centres = corners[:, ::-1] + size / 2.0  # array index (row, col) -> pixel position (x, y)
    direction = band_directions(centres, cal_a, cal_b, cpar, z0, z_range)
    offset, strength, profile, shifts = band_offset(corr, direction, half_length=half_length or size / 2.0,
                                                    half_width=half_width)
    return Bands(centres, corr, direction, offset, strength, coverage, profile, shifts, len(images_a))
