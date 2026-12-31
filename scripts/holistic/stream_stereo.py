"""Stereo from records only, with exclusive weak-view confirmation."""

import numpy as np
from scipy.spatial import cKDTree

from openptv2.algorithms.tracking_frame_buf import Target, TargetArray
from openptv2.correspondences import match_frame_correspondences
from openptv2.loco import project_pixels

from .stream_peaks import points


def targets(data, centroid=True):
    uv = points(data, centroid)
    n = data["area"].astype(int)
    size = np.maximum(1, np.rint(np.sqrt(n)).astype(int))
    brightness = n * (data["peak"].astype(int) - data["bg"])
    return TargetArray(
        [
            Target(i, x, y, int(a), int(s), int(s), int(b), -1)
            for i, ((x, y), a, s, b) in enumerate(zip(uv, n, size, brightness))
        ]
    )


def exclusive(pred, available, radius):
    if not len(pred) or not len(available):
        return np.empty((0, 2), int)
    d, k = cKDTree(available).query(pred, distance_upper_bound=radius)
    order = np.argsort(d, kind="stable")
    order = order[np.isfinite(d[order])]
    _, first = np.unique(k[order], return_index=True)
    keep = order[first]
    return np.column_stack((keep, k[keep]))


def confirm(pos, ids, records, cs, cp, radius=1.5):
    out = ids.copy()
    for c, data in enumerate(records):
        rows = np.flatnonzero((ids[:, c] < 0) & ((ids >= 0).sum(1) == 3))
        weak = np.flatnonzero((data["flags"] & 4) == 0)
        if not len(rows) or not len(weak):
            continue
        pred = project_pixels(pos[rows], cs[c], cp)
        i, k = exclusive(pred, points(data[weak], True), radius).T
        out[rows[i], c] = weak[k]
    return out


def stereo(records, cs, cp, vp, all_peaks=False, centroid=True):
    arrays = []
    lookup = []
    for data in records:
        ix = np.arange(len(data)) if all_peaks else np.flatnonzero(data["flags"] & 4)
        ix = ix[np.argsort(points(data[ix], centroid)[:, 1], kind="stable")]
        lookup.append(ix)
        arrays.append(targets(data[ix], centroid))
    pos, ids = match_frame_correspondences(arrays, cp, cs, vp)
    ids = np.asarray(ids, dtype=int)
    for c, ix in enumerate(lookup):
        m = ids[:, c] >= 0
        ids[m, c] = ix[ids[m, c]]
    return np.asarray(pos), ids
