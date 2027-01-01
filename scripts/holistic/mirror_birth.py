"""Start five-point tracks symmetrically around isolated stereo anchors."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .motion_stereo import project
from .skip_track import intersect


def unique(proposals):
    """Reject both claimants when complete proposals intersect."""
    claims = [
        [
            (t, c, int(j))
            for t, (_, ids) in row.items()
            for c, j in enumerate(ids)
            if j >= 0
        ]
        for _, _, row in proposals
    ]
    count = Counter(k for keys in claims for k in keys)
    return [
        p
        for p, keys in zip(proposals, claims, strict=True)
        if all(count[k] == 1 for k in keys)
    ]


def births(x, g, uv, own, cs, cp, r, limit=None):
    busy = [np.zeros(len(z), bool) for z in x]
    for t, i, u, j in g:
        busy[t][i] = busy[u][j] = True
    trees = []
    for frame, ids in zip(uv, own, strict=True):
        a = []
        for c, v in enumerate(frame):
            free = np.ones(len(v), bool)
            used = ids[:, c]
            free[used[used >= 0]] = False
            a.append((cKDTree(v[free]), np.r_[np.flatnonzero(free), -1]))
        trees.append(a)
    proposals = []
    for t in range(2, len(x) - 2):
        ix = np.flatnonzero(~busy[t])
        if not len(ix):
            continue
        center = x[t][ix]
        px = project(center, cs, cp)
        ids = np.full((2, len(ix), len(cs)), -1, int)
        for c in range(len(cs)):
            a, b = [trees[t + s][c] for s in (-1, 1)]
            # Look for reciprocal offsets on opposite sides of the center.
            if not a[0].n or not b[0].n:
                continue
            da, i = a[0].query(px[:, c], k=4, distance_upper_bound=7)
            db, j = b[0].query(px[:, c], k=4, distance_upper_bound=7)
            left = a[0].data[np.minimum(i, a[0].n - 1)] - px[:, None, c]
            right = b[0].data[np.minimum(j, b[0].n - 1)] - px[:, None, c]
            err = np.linalg.norm(left[:, :, None] + right[:, None, :], axis=-1)
            err[~np.isfinite(da[:, :, None] + db[:, None, :])] = np.inf
            best = err.min((1, 2))
            rows, u, v = np.where(
                (err == best[:, None, None]) & (best[:, None, None] < 1.2)
            )
            keep = np.bincount(rows, minlength=len(ix))[rows] == 1
            rows, u, v = rows[keep], u[keep], v[keep]
            ids[0, rows, c] = a[1][i[rows, u]]
            ids[1, rows, c] = b[1][j[rows, v]]
        ok = ((ids >= 0).sum(2) >= 2).all(0)
        if not ok.any():
            continue
        ix, center, ids = ix[ok], center[ok], ids[:, ok]
        fits = {}
        good = np.ones(len(ix), bool)
        for m, s in enumerate((-1, 1)):
            pos = intersect(ids[m], uv[t + s], cs, cp)
            good &= np.linalg.norm(pos - center, axis=1) < r / 2
            fits[s] = (pos, ids[m])
        good &= np.linalg.norm(fits[-1][0] + fits[1][0] - 2 * center, axis=1) < 0.08 * r
        if not good.any():
            continue
        for s in (-1, 1):
            pred = 2 * fits[s][0] - center
            zz = project(pred, cs, cp)
            out = np.stack(
                [
                    lookup[tree.query(zz[:, c], distance_upper_bound=1)[1]]
                    for c, (tree, lookup) in enumerate(trees[t + 2 * s])
                ],
                1,
            )
            good &= (out >= 0).sum(1) >= 2
            if not good.any():
                break
            pos = pred.copy()
            pos[good] = intersect(out[good], uv[t + 2 * s], cs, cp)
            good &= np.linalg.norm(pos - pred, axis=1) < 0.05 * r
            good &= np.linalg.norm(pos - fits[s][0], axis=1) < r / 2
            fits[2 * s] = (pos, out)
        for s, (pos, _) in fits.items():
            good &= cKDTree(x[t + s]).query(pos)[0] > 0.05 * r
        if limit is not None:
            for s, (pos, target) in fits.items():
                rows = np.flatnonzero(good)
                if not len(rows):
                    break
                projections = project(pos[rows], cs, cp)
                for c, data in enumerate(uv[t + s]):
                    idx = target[rows, c]
                    seen = idx >= 0
                    good[rows[seen]] &= (
                        np.linalg.norm(projections[seen, c] - data[idx[seen]], axis=1)
                        < limit
                    )
        for k in np.flatnonzero(good):
            proposals.append(
                (t, ix[k], {t + s: (p[k], q[k]) for s, (p, q) in fits.items()})
            )
    return unique(proposals)


def append(x, g, proposals):
    y = list(x)
    links = list(g)
    for t, i, row in proposals:
        path = {t: i}
        for u, (p, _) in row.items():
            path[u] = len(y[u])
            y[u] = np.vstack((y[u], p))
        links.extend((u, path[u], u + 1, path[u + 1]) for u in range(t - 2, t + 2))
    return y, links
