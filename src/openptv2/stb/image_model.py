"""The particle image model: what a particle looks like in each camera (S1 of docs/plans/2026-12-10-shake-the-box.md).

A particle at pixel position (x, y) of a camera is a round Gaussian spot of that camera's width ``sigma`` and the
particle's own brightness ``amp`` in that camera:

    I(col, row) = amp * exp(-((col + 0.5 - x)^2 + (row + 0.5 - y)^2) / (2 sigma^2))

within ``radius`` px of its centre (openptv2's pixel convention: a pixel's centre is at its index + 0.5). Spots of
several particles add up (``compose="sum"``, as light does on a sensor) or take the brightest (``"max"``, the renderer
of pyOpenLPT's test_STB). The width is measured per camera from isolated blobs (:func:`fit_width`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ParticleImage:
    """Per camera: spot width ``sigma`` [px] and a typical peak brightness ``peak``; one ``radius`` and composition."""

    sigma: np.ndarray
    peak: np.ndarray
    radius: int = 3
    compose: str = "sum"

    def __post_init__(self) -> None:
        self.sigma = np.asarray(self.sigma, float)
        self.peak = np.asarray(self.peak, float)
        if self.compose not in ("sum", "max"):
            raise ValueError("compose must be 'sum' or 'max'")


def window(px: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """(rows, cols), each (N, 2r+1, 2r+1): the pixels within ``radius`` of the pixels holding the points ``px`` (N, 2)."""
    off = np.arange(-radius, radius + 1)
    r0 = np.floor(px[:, 1]).astype(int)
    c0 = np.floor(px[:, 0]).astype(int)
    rows = r0[:, None, None] + off[None, :, None]
    cols = c0[:, None, None] + off[None, None, :]
    rows_b, cols_b = np.broadcast_arrays(rows, cols)
    return rows_b, cols_b


def spot(px: np.ndarray, rows: np.ndarray, cols: np.ndarray, sigma: float) -> np.ndarray:
    """Unit-peak spot values (N, w, w) of points ``px`` (N, 2) on the pixels ``rows``, ``cols``."""
    dx = cols + 0.5 - px[:, 0, None, None]
    dy = rows + 0.5 - px[:, 1, None, None]
    return np.asarray(np.exp(-(dx**2 + dy**2) / (2.0 * sigma**2)), float)


def profile(pos: np.ndarray, first: np.ndarray, width: int, sigma: float) -> np.ndarray:
    """(N, width) one axis of unit-peak spots at ``pos`` (N,) over the pixels ``first`` (N,) ... ``first + width - 1``.
    The spot is the product of its row and column profiles, so a window costs 2 w exponentials instead of w^2."""
    d = first[:, None] + np.arange(width)[None, :] + 0.5 - pos[:, None]
    return np.asarray(np.exp(-(d**2) / (2.0 * sigma**2)), float)


def render(shape: tuple, px: np.ndarray, amp: np.ndarray, sigma: float, radius: int, compose: str = "sum") -> np.ndarray:
    """An image of ``shape`` holding the spots of points ``px`` (N, 2; NaN rows skipped) with brightness ``amp`` (N,)."""
    ok = np.isfinite(px).all(axis=1) & np.isfinite(amp)
    if not ok.any():
        return np.zeros(shape)
    px, amp = px[ok], np.asarray(amp, float)[ok]
    w = 2 * radius + 1
    r0 = np.floor(px[:, 1]).astype(int) - radius
    c0 = np.floor(px[:, 0]).astype(int) - radius
    val = amp[:, None, None] * profile(px[:, 1], r0, w, sigma)[:, :, None] * profile(px[:, 0], c0, w, sigma)[:, None, :]
    rows = r0[:, None, None] + np.arange(w)[None, :, None]
    cols = c0[:, None, None] + np.arange(w)[None, None, :]
    rows, cols = np.broadcast_arrays(rows, cols)
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    flat = rows[inside] * shape[1] + cols[inside]
    if compose == "sum":
        return np.bincount(flat, weights=val[inside], minlength=shape[0] * shape[1]).reshape(shape)
    out = np.zeros(shape[0] * shape[1])
    np.maximum.at(out, flat, val[inside])
    return out.reshape(shape)


def project(points: np.ndarray, cals: list, cpar: Any) -> np.ndarray:
    """(N, C, 2) pixel positions of 3D points (N, 3) in every camera (openptv2's camera model, refraction included)."""
    from openptv2.loco import project_pixels

    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return np.zeros((0, len(cals), 2))
    return np.asarray(np.stack([project_pixels(points, cal, cpar) for cal in cals], axis=1), float)


def render_cameras(shape: tuple, points: np.ndarray, amp: np.ndarray, model: ParticleImage, cals: list,
                   cpar: Any) -> list:
    """One image per camera of the particles ``points`` (N, 3) with brightness ``amp`` (N, C)."""
    px = project(points, cals, cpar)
    return [render(shape, px[:, c], amp[:, c], model.sigma[c], model.radius, model.compose) for c in range(len(cals))]


SIGMA_MIN = 0.3  # px, the smallest width fit_width can return


def fit_width(image: np.ndarray, centres: np.ndarray, *, isolation: float = 6.0, half: int = 2,
              max_blobs: int = 400, details: bool = False) -> Any:
    """(sigma [px], peak) of one camera's particle spots, from up to ``max_blobs`` blobs whose ``centres`` (N, 2, pixel
    positions) have no other blob within ``isolation`` px: a Gaussian with free centre, peak, width and a flat
    background fitted to the (2 half + 1)^2 pixels around each; then the medians over the fifth of the blobs that one
    spot fits best. In dense images many blobs with no neighbour are two merged particles, which one spot fits badly
    and which would widen the median (0.04 particles per pixel: 1.6 px for a true 1.0 px). The misfit is relative to the
    brightest pixel above the background (relative to the fitted peak a vanishing spot with a far higher peak would
    fit "best"), and blobs whose width came out at the lower bound are left out when there are enough others: their
    width was not measured (real recordings: about one blob in eight). ``details``: the per-blob (sigma, peak,
    relative misfit) of all of them instead."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    centres = np.asarray(centres, float)
    centres = centres[np.isfinite(centres).all(axis=1)]
    if len(centres) < 2:
        raise ValueError("too few blobs to measure the particle image")
    d, _ = cKDTree(centres).query(centres, k=2)
    inside = ((centres[:, 0] > half + 2) & (centres[:, 0] < image.shape[1] - half - 2)
              & (centres[:, 1] > half + 2) & (centres[:, 1] < image.shape[0] - half - 2))
    use = centres[(d[:, 1] > isolation) & inside]
    if len(use) == 0:
        raise ValueError("no isolated blobs to measure the particle image")
    use = use[np.random.default_rng(0).permutation(len(use))[:max_blobs]]
    rows, cols = window(use, half)
    sig, peak, misfit = [], [], []
    for k in range(len(use)):
        r, c = rows[k], cols[k]
        z = np.asarray(image[r, c], float)

        def resid(p: np.ndarray, r: np.ndarray = r, c: np.ndarray = c, z: np.ndarray = z) -> np.ndarray:
            x, y, a, s, b = p
            return np.asarray(a * np.exp(-((c + 0.5 - x) ** 2 + (r + 0.5 - y) ** 2) / (2 * s**2)) + b - z, float).ravel()

        p0 = [use[k, 0], use[k, 1], max(float(z.max() - z.min()), 1.0), 1.0, float(z.min())]
        fit = least_squares(resid, p0, bounds=([-np.inf, -np.inf, 0, SIGMA_MIN, -np.inf], [np.inf, np.inf, np.inf, 4.0, np.inf]))
        if fit.success:
            sig.append(fit.x[3])
            peak.append(fit.x[2])
            misfit.append(float(np.sqrt(np.mean(fit.fun**2)) / max(float(z.max()) - fit.x[4], 1e-9)))
    sig_a, peak_a, misfit_a = np.array(sig), np.array(peak), np.array(misfit)
    if details:
        return sig_a, peak_a, misfit_a
    resolved = sig_a > 1.05 * SIGMA_MIN  # at the bound the fit could not tell the width (a spot of one or two pixels)
    if resolved.sum() >= 10:
        sig_a, peak_a, misfit_a = sig_a[resolved], peak_a[resolved], misfit_a[resolved]
    good = misfit_a <= np.percentile(misfit_a, 20)
    return float(np.median(sig_a[good])), float(np.median(peak_a[good]))
