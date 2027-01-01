"""Recover only fully measured gaps using free targets or isolated existing points."""

import numpy as np
from scipy.spatial import cKDTree

from .motion_stereo import project
from .skip_track import intersect


def measured(x, links, uv, own, cs, cp, r, edges, tol=0.05, audit=None, ownership=None):
    busy = [np.zeros(len(v), bool) for v in x]
    for t, i, u, j in links:
        busy[t][i] = busy[u][j] = True
    queries = [[] for _ in x]
    paths = {}
    for a, b in sorted(edges):
        t, i = a
        u, j = b
        paths[a, b] = {t: i, u: j}
        for h in range(t + 1, u):
            queries[h].append(
                ((a, b), ((u - h) * x[t][i] + (h - t) * x[u][j]) / (u - t))
            )
    stats = dict(missing=0, isolated=0, free2=0, fit=0)
    for t, batch in enumerate(queries):
        if not batch:
            continue
        keys, p = zip(*batch, strict=True)
        p = np.array(p)
        stats["missing"] += len(p)
        d, k = cKDTree(x[t]).query(p)
        near = d < r * 0.05
        counts = np.bincount(k[near], minlength=len(x[t]) + 1)
        for h in np.flatnonzero(near & (counts[k] == 1)):
            if not busy[t][k[h]] and d[h] < r * tol:
                paths[keys[h]][t] = int(k[h])
                stats["isolated"] += 1
        px = project(p, cs, cp)
        ids = np.full(px.shape[:2], -1, int)
        if audit is not None:
            nearby = np.zeros(len(p), int)
            available = np.zeros(len(p), int)
        for c, data in enumerate(uv[t]):
            free = np.ones(len(data), bool)
            col = own[t][:, c]
            free[col[col >= 0]] = False
            ix = np.flatnonzero(free)
            dist, j = cKDTree(data[ix]).query(px[:, c], distance_upper_bound=1.0)
            if audit is not None:
                nearby += cKDTree(data).query(px[:, c])[0] < 1.0
                available += np.isfinite(dist)
            ok = np.isfinite(dist) & ~near
            count = np.bincount(j[ok], minlength=len(ix) + 1)
            ok &= count[j] == 1
            ids[ok, c] = ix[j[ok]]
        rows = np.flatnonzero((ids >= 0).sum(1) >= 2)
        if audit is not None:
            for h, key in enumerate(keys):
                if t in paths[key]:
                    reason = "isolated"
                elif near[h]:
                    reason = "near_3d"
                elif nearby[h] < 2:
                    reason = "sparse"
                elif available[h] < 2:
                    reason = "claimed"
                elif (ids[h] >= 0).sum() < 2:
                    reason = "competition"
                else:
                    reason = "fit_rejected"
                audit[key, t] = (reason, nearby[h], available[h])
        stats["free2"] += len(rows)
        if not len(rows):
            continue
        fit = intersect(ids[rows], uv[t], cs, cp)
        keep = (np.linalg.norm(fit - p[rows], axis=1) < r * tol) & (
            cKDTree(x[t]).query(fit)[0] > r * 0.05
        )
        if len(rows) > 1:
            keep &= cKDTree(fit).query(fit, k=2)[0][:, 1] > r * 0.05
        for h, v in zip(rows[keep], fit[keep], strict=True):
            if audit is not None:
                audit[keys[h], t] = ("fit", nearby[h], available[h])
            paths[keys[h]][t] = (v, ids[h])
            stats["fit"] += 1
    extra = [[] for _ in x]
    claims = [[] for _ in x]
    out = list(links)
    complete = set()
    for (a, b), path in paths.items():
        if len(path) != b[0] - a[0] + 1:
            continue
        complete.add((a, b))
        for t in sorted(path):
            if isinstance(path[t], tuple):
                v, targets = path[t]
                claims[t].append(targets)
                path[t] = len(x[t]) + len(extra[t])
                extra[t].append(v)
            if t > a[0]:
                out.append((t - 1, path[t - 1], t, path[t]))
    y = [np.vstack([v, *e]) if e else v for v, e in zip(x, extra, strict=True)]
    if ownership is not None:
        ownership.extend(
            np.vstack([v, *e]) if e else v for v, e in zip(own, claims, strict=True)
        )
    return y, out, complete, stats
