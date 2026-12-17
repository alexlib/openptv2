"""What a corrected camera model could not describe: the part of the particles' residuals that is the same for
neighbouring particles.

The residual of a blob from the reprojection of its point is centroid noise, which differs from particle to particle,
plus what the cameras get wrong there. Averaged over the particles of a cell of the volume the noise cancels and the
camera error stays. With the part that noise alone would leave removed, the RMS of the cells' means follows the true
remaining disagreement of the cameras whatever the noise: at most 0.02 px after correcting a drift, a tilted window
or a wrong fluid index; 0.1-0.25 px for a curved window or lens distortion the camera model does not have
(docs/vsc-applicability.md).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from openptv2.vsc.frame import _project, _triangulate

#: above this the camera model does not describe the rig: the 3D positions keep an error that varies in space
LIMIT_PX = 0.07


def systematic_residual(blobs: np.ndarray, cals: list, cpar: Any, vpar: Any, cells: int = 4, least: int = 10,
                        outlier_px: float = 2.0, max_points: int = 20_000) -> float:
    """[px] from blobs (N, C, 2) of points seen by every camera; NaN with too few points per cell."""
    if len(blobs) > max_points:
        blobs = blobs[np.random.default_rng(0).permutation(len(blobs))[:max_points]]
    x = _triangulate(blobs, cals, cpar, vpar)
    r = blobs - _project(x, cals, cpar)
    keep = np.linalg.norm(r, axis=2).max(axis=1) < outlier_px
    x, r = x[keep], r[keep]
    if len(x) < least:
        return float("nan")
    low, high = np.percentile(x, [1, 99], axis=0)
    cell = np.clip(((x - low) / np.maximum(high - low, 1e-9) * cells).astype(int), 0, cells - 1) @ [cells**2, cells, 1]
    total, count = 0.0, 0
    for k in np.unique(cell):
        mine = r[cell == k]
        if len(mine) >= least:
            mean, var = mine.mean(axis=0), mine.var(axis=0, ddof=1)
            total += len(mine) * float(np.sum(mean**2 - var / len(mine)))
            count += len(mine) * mean.shape[0]
    return float(np.sqrt(max(total / count, 0.0))) if count else float("nan")
