"""Shadow estimates for gaps. All camera assignments remain read-only."""

import numpy as np
from scipy.spatial import cKDTree

from openptv2.loco import observation_rays, project_pixels

from .motion_stereo import project
from .skip_track import intersect


def along_ray(pred, origin, d):
    return origin + d * np.sum((pred - origin) * d, axis=1, keepdims=True)


def frame(pred, x, owners, busy, uv, cs, cp, r):
    px = project(pred, cs, cp)
    ids = np.full(px.shape[:2], -1, int)
    src = ids.copy()
    for c, data in enumerate(uv):
        who = np.full(len(data), -1, int)
        ix = np.flatnonzero(owners[:, c] >= 0)
        who[owners[ix, c]] = ix
        dist, j = cKDTree(data).query(px[:, c], distance_upper_bound=1.0)
        ok = np.isfinite(dist)
        count = np.bincount(j[ok], minlength=len(data) + 1)
        ok &= count[j] == 1
        ids[ok, c] = j[ok]
        src[ok, c] = who[j[ok]]
    free = (ids >= 0) & (src < 0)
    shared = np.zeros_like(free)
    shared[src >= 0] = busy[src[src >= 0]]
    rows = np.flatnonzero(
        (free.sum(1) == 1) & shared.any(1) & (cKDTree(x).query(pred)[0] > 0.05 * r)
    )
    if not len(rows):
        return None
    p = pred[rows]
    owner = src[rows]
    solo = free[rows]
    common = shared[rows]
    use = np.where(solo | common, ids[rows], -1)
    ray = np.empty_like(p)
    direction = np.empty_like(p)
    split = []
    independent = np.zeros_like(common)
    for c, data in enumerate(uv):
        a = solo[:, c]
        if a.any():
            origin, d = observation_rays(data[use[a, c]], cs[c], cp)
            ray[a] = along_ray(p[a], origin, d)
            direction[a] = d
        points = np.zeros((len(p), 2))
        ok = use[:, c] >= 0
        points[ok] = data[use[ok, c]]
        idx = np.flatnonzero(common[:, c])
        if len(idx):
            other = owners[owner[idx, c]].copy()
            other[:, c] = -1
            valid = (other >= 0).sum(1) >= 2
            if valid.any():
                pos = intersect(other[valid], uv, cs, cp)
                ix = idx[valid]
                points[ix] = 2 * points[ix] - project_pixels(pos, cs[c], cp)
                independent[ix, c] = True
        split.append(points)
    naive = intersect(use, uv, cs, cp)
    corrected = intersect(
        np.where(use >= 0, np.arange(len(p))[:, None], -1), split, cs, cp
    )
    return (
        rows,
        owner,
        common,
        independent,
        dict(prior=p, ray=ray, naive=naive, split=corrected),
        direction,
    )


def probes(x, links, edges):
    busy = [np.zeros(len(v), bool) for v in x]
    for t, i, u, j in links:
        busy[t][i] = busy[u][j] = True
    batch = [[] for _ in x]
    for (t, i), (u, j) in sorted(edges):
        for h in range(t + 1, u):
            batch[h].append(((t, i), ((u - h) * x[t][i] + (h - t) * x[u][j]) / (u - t)))
    return busy, batch


def supports(pred, owner, peak):
    """Test a bounded displacement toward a proposed second particle."""
    axis = pred - owner
    length = np.linalg.norm(axis, axis=-1)
    unit = axis / np.maximum(length[..., None], 1e-12)
    delta = peak - owner
    along = (unit * delta).sum(-1)
    across = np.linalg.norm(delta - along[..., None] * unit, axis=-1)
    return (
        (length > 0.2)
        & (along > 0.1)
        & (along < length + 0.1)
        & (across < 0.2)
        & (np.linalg.norm(pred - peak, axis=-1) < 1.0)
    )
