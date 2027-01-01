"""Symmetric weak-target promotion with one frame of lookahead and no images."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from .stream_peaks import points


def promote(left, center, right, radius=22.0, error=1.5, centroid=True, rank=False):
    """Bound work by considering up to four neighbors per side of each weak peak."""
    weak = np.flatnonzero((center["flags"] & 4) == 0)
    if not len(weak) or not len(left) or not len(right):
        return np.empty(0, int)
    xy = points(center[weak], centroid)

    def offsets(a):
        u = points(a, centroid)
        d, k = cKDTree(u).query(xy, k=4, distance_upper_bound=radius)
        intensity = a["peak"][np.minimum(k, len(u) - 1)].astype(float)
        return intensity, np.where(
            np.isfinite(d[:, :, None]),
            u[np.minimum(k, len(u) - 1)] - xy[:, None],
            np.inf,
        )

    (l, a), (r, b) = offsets(left), offsets(right)
    delta = a[:, :, None, :] + b[:, None, :, :]
    dist = np.einsum("ijkl,ijkl->ijk", delta, delta)
    if rank:
        # Average over a coherent triplet to reduce threshold flicker.
        value = (
            2 * center["peak"][weak, None, None].astype(float)
            + l[:, :, None]
            + r[:, None, :]
        )
        score = np.where(dist <= error**2, value, -np.inf).max((1, 2))
        return weak[
            np.argsort(-score, kind="stable")[: min(600, np.isfinite(score).sum())]
        ]
    best = dist.min((1, 2))
    return weak[best <= error**2]


def select(a, b, c, mode, **kwargs):
    out = b.copy()
    if mode == "all":
        out["flags"] |= 4
    elif mode == "band" and a is not None and c is not None:
        weak = np.flatnonzero((b["flags"] & 4) == 0)
        ordered = weak[np.argsort(-b["peak"][weak].astype(int), kind="stable")]
        band = ordered[450:750]
        coherent = band[promote(a, b[band], c, rank=True, **kwargs)]
        take = np.concatenate([ordered[:450], coherent[:150]])
        out["flags"][take] |= 4
        # Fill any remaining slots by brightness to keep comparisons paired.
        missing = ordered[(out["flags"][ordered] & 4) == 0]
        out["flags"][missing[: 600 - len(take)]] |= 4
    elif mode in ("stable", "top") and a is not None and c is not None:
        if mode == "stable":
            take = promote(a, b, c, rank=True, **kwargs)
        else:
            weak = np.flatnonzero((b["flags"] & 4) == 0)
            take = weak[np.argsort(-b["peak"][weak].astype(int), kind="stable")[:600]]
        out["flags"][take] |= 4
    elif mode in ("motion", "bright") and a is not None and c is not None:
        take = promote(a, b, c, **kwargs)
        if mode == "bright":
            weak = np.flatnonzero((b["flags"] & 4) == 0)
            take = weak[
                np.argsort(-b["peak"][weak].astype(int), kind="stable")[: len(take)]
            ]
        out["flags"][take] |= 4
    elif mode not in ("strong", "motion", "bright", "stable", "top", "band"):
        raise ValueError(mode)
    return out


def windows(stream):
    q = deque([None], maxlen=3)
    for records in stream:
        q.append(records)
        if len(q) == 3:
            yield tuple(q)
    if len(q) > 1:
        yield q[-2], q[-1], None


def seeds(window, mode, **kwargs):
    left, center, right = window
    return [
        select(
            left[i] if left else None, b, right[i] if right else None, mode, **kwargs
        )
        for i, b in enumerate(center)
    ]
