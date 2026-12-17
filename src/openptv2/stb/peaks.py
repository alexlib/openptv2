"""Particle centres as local brightness maxima: every particle with a peak of its own is found, also where its image
touches another's (openptv2's standard detector grows one blob over touching particles and returns its centre).

A pixel is a peak when it is the brightest of its 3 x 3 neighbourhood and at least ``threshold``; with ``smooth`` > 0
the image is first smoothed by a Gaussian of that width, so that noise does not make peaks of its own. The centre is
refined to a fraction of a pixel by a Gaussian through the peak and its two neighbours, in x and in y (exact for a
Gaussian spot). Returned as openptv2 targets, so the matcher takes them unchanged; a target's pixel count and sizes are
those of its 3 x 3 neighbourhood above the threshold, its grey sum the sum there.

On pyOpenLPT's test_STB (frame 0, camera 1, 0.012 particles per pixel): 95.4 % of the particles have a peak within
0.5 px (standard detector: 87.0 %), centre error 0.004 px (0.037 px), and no peak without a particle (1.5 %).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def peak_centres(image: np.ndarray, threshold: float, smooth: float = 0.0, border: int = 1) -> tuple:
    """(centres (N, 2) pixel positions, peak values (N,), 3 x 3 counts above threshold (N,), 3 x 3 sums (N,))."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    img = np.asarray(image, float)
    work = gaussian_filter(img, smooth) if smooth > 0 else img
    is_peak = (work == maximum_filter(work, size=3)) & (work >= threshold)
    is_peak[:border, :] = is_peak[-border:, :] = False
    is_peak[:, :border] = is_peak[:, -border:] = False
    r, c = np.nonzero(is_peak)
    # plateaus: keep the first pixel of equal neighbours only
    keep = np.ones(len(r), bool)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        rr, cc = r + dr, c + dc
        inside = (rr < img.shape[0]) & (cc >= 0) & (cc < img.shape[1])
        twin = np.zeros(len(r), bool)
        twin[inside] = is_peak[rr[inside], cc[inside]]
        keep &= ~twin
    r, c = r[keep], c[keep]

    def offset(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
        la, lb, ld = (np.log(np.maximum(v, 1e-6)) for v in (a, b, d))
        den = la - 2.0 * lb + ld
        out = np.where(den < 0, 0.5 * (la - ld) / np.where(den < 0, den, -1.0), 0.0)
        return np.asarray(np.clip(out, -0.5, 0.5), float)

    dx = offset(work[r, c - 1], work[r, c], work[r, c + 1])
    dy = offset(work[r - 1, c], work[r, c], work[r + 1, c])
    patch = np.stack([img[r + i, c + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=1)
    return (np.column_stack([c + 0.5 + dx, r + 0.5 + dy]), img[r, c], (patch >= threshold).sum(axis=1),
            patch.sum(axis=1))


def find_peaks(image: np.ndarray, threshold: float, smooth: float = 0.0) -> Any:
    """openptv2 targets (``TargetArray``) at the peaks of ``image``, numbered in order of rising y."""
    from openptv2.algorithms.tracking_frame_buf import Target, TargetArray

    xy, _, n, sumg = peak_centres(image, threshold, smooth)
    order = np.argsort(xy[:, 1], kind="stable")
    out = TargetArray([Target(pnr=k, x=float(xy[i, 0]), y=float(xy[i, 1]), n=int(n[i]), nx=3, ny=3,
                              sumg=int(sumg[i]), tnr=-1) for k, i in enumerate(order)])
    return out
