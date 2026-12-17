"""Find single badly placed points on tracks and put them back on the track.

A point whose triangulation went wrong (a bad match in one camera, a blob cut by the threshold) sits off the
curve its neighbours draw, while the link itself is right (the other rig sees the same bubble there). Cutting the
track there loses a good track; smoothing over it bends the track. Here every point with W neighbours on each
side (no frame gaps) is compared with a cubic through those 2W neighbours, the point itself left out. A point
farther than ``max(min_mm, k * sigma)`` is replaced by the cubic's value; sigma is the median of that distance over
all points (the noise). Two passes, so a spike next to a spike is found too.
"""

from __future__ import annotations

import numpy as np


def despike(trajid, time, pos, half_window: int = 4, k: float = 6.0, min_mm: float = 5.0, unit_mm: float = 1.0,
            passes: int = 2):
    """(new positions, number replaced, sigma [mm]). Input rows in any order; output in the same order."""
    order = np.lexsort((time, trajid))
    tj, tm, p = trajid[order], time[order], pos[order].astype(float).copy()
    W = half_window
    ks = np.array([k_ for k_ in range(-W, W + 1) if k_ != 0], float)
    A = np.vstack([np.ones_like(ks), ks, ks**2, ks**3]).T
    P0 = np.linalg.pinv(A)[0]  # value at 0 of the cubic through the neighbours
    n = len(tj)
    ok = np.ones(n, bool)
    ok[:W] = ok[n - W:] = False
    idx = np.arange(n)
    for o in range(-W, W + 1):
        j = np.clip(idx + o, 0, n - 1)
        ok &= (tj[j] == tj) & (tm[j] == tm + o)
    mid = np.flatnonzero(ok)
    total, sigma = 0, float("nan")
    for _ in range(passes):
        nb = np.stack([p[mid + int(o)] for o in ks], axis=1)  # m, 2W, 3
        fit = np.einsum("k,mkd->md", P0, nb)
        r = np.linalg.norm(p[mid] - fit, axis=1) * unit_mm
        sigma = float(np.median(r))
        bad = r > max(min_mm, k * sigma)
        if not bad.any():
            break
        p[mid[bad]] = fit[bad]
        total += int(bad.sum())
    out = np.empty_like(p)
    out[order] = p
    return out, total, sigma
